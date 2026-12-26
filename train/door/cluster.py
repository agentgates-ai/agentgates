"""One job on several machines: a cluster.

A cluster is machines of one owner, on one private network, each running this
image. Its first machine is the one its owner talks to: its door, its files,
its jobs. The others answer nobody. Each joins the first, fetches the base
model itself, copies the job's files from the first, runs its share of the
job's processes, and says how it goes. When the job ends, however it ends,
the copies are deleted from the others; the base model stays for the next one.

A machine is one of a cluster when its seller set:

  AGENTGATES_CLUSTER_KEY       64 hex digits, the same on every machine of the
                               cluster and on no other
  AGENTGATES_CLUSTER_MACHINES  how many machines (or NUM_NODES)
  AGENTGATES_CLUSTER_RANK      this machine's number, the first one's 0 (or
                               NODE_RANK)
  AGENTGATES_CLUSTER_HEAD      the first machine's address on the private
                               network (or PRIMARY_ADDR, or MASTER_ADDR)
  AGENTGATES_CLUSTER_PORT      where the job's processes meet, on the first
                               machine (29500)

The second names are the ones a provider of clusters sets by itself, the same
settings being given to every machine of one.

The others ask the first, never the other way: one call, held until there is
something to do (POST /cluster/next), and one a file (GET /cluster/file).
Each call carries a time, a number used once and an HMAC under the cluster's
key, over its method, its path and its body's hash. The first machine's https
key is checked before anything is sent: another machine at its address gets
nothing.

The first machine keeps one order, the newest, and every other machine does
what it says and nothing else: whatever it was doing for an older one stops.

  base    fetch the base model, every file checked against its hash
  files   copy the job's files, every one checked against its hash
  run     start the job's processes
  clear   end what runs, delete the copies

A machine that fails, starts again, or is not heard from for a minute ends
the job on all of them, in that machine's words: PyTorch alone would leave
the others waiting for it, on paid time.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import launch
from .models import Models
from .store import read_json, write_json

MEET_PORT = 29500
MACHINES_MAX = 512
HOLD_S = 10.0  # a machine with nothing to do asks again this often
BUSY_S = 2.0  # one at work says how it goes this often
QUIET_S = 60.0  # one not heard from this long is gone
SKEW_S = 300
STOP_GRACE_S = 30
BODY_MAX = 1 << 20
CHUNK = 8 << 20
WORDS_MAX = 600
TAIL_MAX = 2000
ADDRESS = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:_-]{0,252}|[0-9A-Fa-f:]{2,45}")
JOB_ID = re.compile(r"j_[0-9a-f]{10}")


class ClusterError(Exception):
    pass


@dataclass(frozen=True)
class Place:
    """This machine's place in its cluster."""

    machines: int
    rank: int
    head: str
    port: int
    key: bytes

    def env(self, each: int) -> dict:
        """What the job's processes on this machine are told of the cluster,
        by the names PyTorch's own examples use, and the network interface
        that reaches the first machine, where the seller named none (without
        it the GPUs' traffic may take the internet's)."""
        out = {"NUM_NODES": str(self.machines), "NODE_RANK": str(self.rank), "GPUS_PER_NODE": str(each),
               "MASTER_ADDR": self.head, "MASTER_PORT": str(self.port)}
        if not os.environ.get("NCCL_SOCKET_IFNAME") or not os.environ.get("GLOO_SOCKET_IFNAME"):
            name = interface_to(self.head)
            # ("=": NCCL reads a bare name as the beginning of one.)
            for key, value in (("NCCL_SOCKET_IFNAME", f"={name}"), ("GLOO_SOCKET_IFNAME", name)):
                if name and not os.environ.get(key):
                    out[key] = value
        return out


def place_of(env) -> Place | None:
    """This machine's place, from its settings, its cluster's key taken out of
    them (no program the machine starts inherits it); None on a machine of no
    cluster. Settings that do not add up stop the machine, in words."""
    key = env.pop("AGENTGATES_CLUSTER_KEY", None)
    if not key:
        return None
    if not re.fullmatch(r"[0-9a-fA-F]{64}", key.strip()):
        raise SystemExit("AGENTGATES_CLUSTER_KEY is 64 hex digits, the same on every machine of the cluster")

    def number(names: tuple[str, ...], low: int, high: int, default: int | None = None) -> int:
        for name in names:
            raw = (env.get(name) or "").strip()
            if raw:
                if not raw.isdigit() or not low <= int(raw) <= high:
                    raise SystemExit(f"{name} is a whole number from {low} to {high}")
                return int(raw)
        if default is None:
            raise SystemExit(f"a machine of a cluster is told {names[0]}")
        return default

    machines = number(("AGENTGATES_CLUSTER_MACHINES", "NUM_NODES"), 2, MACHINES_MAX)
    rank = number(("AGENTGATES_CLUSTER_RANK", "NODE_RANK"), 0, machines - 1)
    port = number(("AGENTGATES_CLUSTER_PORT",), 1024, 65535, MEET_PORT)
    head = next((env[n].strip() for n in ("AGENTGATES_CLUSTER_HEAD", "PRIMARY_ADDR", "MASTER_ADDR") if (env.get(n) or "").strip()), "")
    if not ADDRESS.fullmatch(head):
        raise SystemExit("a machine of a cluster is told the first machine's address on their network (AGENTGATES_CLUSTER_HEAD)")
    # What a provider of clusters sets for PyTorch on every machine of one: a
    # process started here alone would read itself as one of many, and wait
    # for the others. A job's processes are told their own (Place.env).
    for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "NODE_RANK", "NUM_NODES", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(name, None)
    return Place(machines, rank, head, port, bytes.fromhex(key.strip()))


# ── the network interface that reaches the first machine ────────────────────


def _addresses() -> dict[str, str]:
    """This machine's addresses, each with its interface's name."""
    out: dict[str, str] = {}
    try:
        import fcntl
    except ImportError:  # pragma: no cover - the image is Linux
        return out
    try:
        names = [name for _, name in socket.if_nameindex()]
    except OSError:
        return out
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for name in names:
            try:
                # SIOCGIFADDR
                got = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
                out[socket.inet_ntoa(got[20:24])] = name
            except OSError:
                continue
    try:
        for line in Path("/proc/net/if_inet6").read_text().splitlines():
            fields = line.split()
            if len(fields) == 6:
                out[socket.inet_ntop(socket.AF_INET6, bytes.fromhex(fields[0]))] = fields[5]
    except (OSError, ValueError):
        pass
    return out


def interface_to(head: str) -> str | None:
    """The interface this machine reaches the first one through (the first
    machine itself: the one that holds that address), or None."""
    try:
        found = socket.getaddrinfo(head, 9, type=socket.SOCK_DGRAM)
    except OSError:
        return None
    here = _addresses()
    for family, kind, proto, _, address in found:
        try:
            with socket.socket(family, kind, proto) as s:
                s.connect(address)  # picks the way there, sends nothing
                mine = s.getsockname()[0].split("%")[0]
        except OSError:
            continue
        name = here.get(mine)
        if name and name != "lo":
            return name
    return None


# ── a call between two machines of a cluster ────────────────────────────────


def _mac(key: bytes, method: str, path: str, body_sha256: str, at: str, once: str) -> str:
    return hmac.new(key, "\n".join(("agentgates-cluster-1", method, path, body_sha256, at, once)).encode("utf-8"), hashlib.sha256).hexdigest()


def sign(key: bytes, method: str, path: str, body: bytes = b"", at: float | None = None) -> str:
    when, once = str(int(time.time() if at is None else at)), secrets.token_hex(16)
    return f"{when}:{once}:{_mac(key, method, path, hashlib.sha256(body).hexdigest(), when, once)}"


def machine(rank: int, machines: int) -> str:
    return f"machine {rank + 1} of {machines}"


def _plain(text, limit: int) -> str:
    return " ".join(str(text).split())[:limit]


class Cluster:
    """The first machine's side: who joined, the newest order, and what each
    machine says of it."""

    def __init__(self, place: Place, root: Path, version: str = "dev"):
        self.place = place
        self.root = Path(root).resolve()
        self.version = version
        self.boot = secrets.token_hex(4)
        self.n = 0
        self.cond = threading.Condition()
        self.members: dict[int, dict] = {}
        self.order_now: dict | None = None
        self.paths: list[Path] = []
        self.boots: dict[int, str] = {}  # who the running job started with
        self.once: dict[str, float] = {}
        self.hashes: dict[tuple, str] = {}

    # ── who may call ────────────────────────────────────────────────────────

    def admits(self, method: str, path: str, header: str | None, body: bytes) -> bool:
        """Whether a call carries this cluster's key, is minutes old at most
        and was not seen before."""
        at, _, rest = (header or "").partition(":")
        once, _, mac = rest.partition(":")
        if not at.isdigit() or len(at) > 12 or not re.fullmatch(r"[0-9a-f]{32}", once):
            return False
        if not hmac.compare_digest(mac.encode("utf-8", "replace"), _mac(self.place.key, method, path, hashlib.sha256(body).hexdigest(), at, once).encode()):
            return False
        now = time.time()
        if abs(now - int(at)) > SKEW_S:
            return False
        with self.cond:
            self.once = {k: t for k, t in self.once.items() if now - t < 2 * SKEW_S}
            if once in self.once:
                return False
            self.once[once] = now
        return True

    # ── who is here ─────────────────────────────────────────────────────────

    def _here(self, rank: int) -> dict | None:
        m = self.members.get(rank)
        return m if m is not None and time.time() - m["seen"] <= QUIET_S else None

    def gpus(self, own: list[dict]) -> list[dict]:
        """Every GPU of the cluster, the first machine's first."""
        with self.cond:
            return [*own, *(g for r in range(1, self.place.machines) for g in ((self._here(r) or {}).get("gpus") or []))]

    def missing(self, own: list[dict]) -> str | None:
        """Why no job can start on the whole cluster now, in words; None when
        every machine is here, alike."""
        n = self.place.machines
        with self.cond:
            away = [r for r in range(1, n) if self._here(r) is None]
            if away:
                which = ", ".join(str(r + 1) for r in away[:8]) + (" and more" if len(away) > 8 else "")
                return (f"{n - len(away)} of this cluster's {n} machines are here (not here yet: number{'s' if len(away) > 1 else ''} {which}): "
                        "a job runs on all of them, so start it once they are")
            for r in range(1, n):
                m = self.members[r]
                if m["version"] != self.version:
                    return f"{machine(r, n)} runs another image ({m['version']}) than the first one ({self.version}): a job runs on one"
                if len(m["gpus"]) != len(own):
                    return f"{machine(r, n)} has {len(m['gpus'])} GPUs and the first one has {len(own)}: a job runs on machines alike"
        return None

    def health(self) -> dict:
        """For the open /health: how many machines, how many are here."""
        with self.cond:
            return {"machines": self.place.machines, "here": 1 + sum(1 for r in range(1, self.place.machines) if self._here(r))}

    def state(self, own: list[dict]) -> dict:
        with self.cond:
            each = [{"machine": 1, "here": True, "gpus": own}]
            for r in range(1, self.place.machines):
                m = self._here(r)
                each.append({"machine": r + 1, "here": m is not None, **({"gpus": m["gpus"], "freeGb": m["freeGb"]} if m else {})})
        return {"machines": self.place.machines, "each": each}

    # ── orders ──────────────────────────────────────────────────────────────

    def _sha256(self, path: Path) -> str:
        st = path.stat()
        mark = (str(path), st.st_size, st.st_mtime_ns)
        if mark not in self.hashes:
            h = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(CHUNK), b""):
                    h.update(chunk)
            self.hashes[mark] = h.hexdigest()
        return self.hashes[mark]

    def files_of(self, paths) -> list[Path]:
        """Every file under these paths, each once; ClusterError for one that
        is not under this machine's data."""
        out: dict[str, Path] = {}
        for p in paths:
            p = Path(p)
            for f in (sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]):
                real = f.resolve()
                if self.root not in real.parents or not real.is_file():
                    raise ClusterError(f"{f.name[:80]} is not among this machine's own files, so the cluster's other machines cannot have it")
                out[str(real)] = real
        return list(out.values())

    def order(self, kind: str, job: str, files=(), **fields) -> str:
        """The newest order, for every other machine. Its id."""
        paths = self.files_of(files)
        listed = [{"path": str(p.relative_to(self.root)), "bytes": p.stat().st_size, "sha256": self._sha256(p)} for p in paths]
        with self.cond:
            if self.order_now is None or self.order_now["job"] != job:
                self.boots = {r: m["boot"] for r, m in self.members.items()}
            self.n += 1
            self.order_now = {"id": f"{self.boot}-{self.n}", "kind": kind, "job": job, "root": str(self.root), "files": listed, **fields}
            self.paths = paths
            self.cond.notify_all()
            return self.order_now["id"]

    def clear(self, job: str) -> None:
        """The job is over: whatever of it runs elsewhere ends, and its copies
        go. Nothing waits for it."""
        with self.cond:
            if self.order_now is not None and self.order_now["job"] == job and self.order_now["kind"] != "clear":
                self.n += 1
                self.order_now = {"id": f"{self.boot}-{self.n}", "kind": "clear", "job": job, "root": str(self.root), "files": []}
                self.paths = []
                self.cond.notify_all()

    def said(self, order: str) -> dict[int, dict]:
        """What each machine said of this order last."""
        with self.cond:
            return {r: m["report"] for r, m in self.members.items() if (m.get("report") or {}).get("order") == order}

    def trouble(self, order: str) -> str | None:
        """Why this order will not be done, in words, or None."""
        n = self.place.machines
        with self.cond:
            for r in range(1, n):
                m = self.members.get(r)
                if m is not None and self.boots.get(r) not in (None, m["boot"]):
                    return f"{machine(r, n)} started again while the job ran"
                report = (m or {}).get("report") or {}
                if report.get("order") == order and report.get("state") == "failed":
                    return f"{machine(r, n)}: {report.get('words') or 'it stopped'}"
                if self._here(r) is None:
                    return f"{machine(r, n)} was not heard from for a minute"
        return None

    def tails(self, order: str) -> list[tuple[int, str]]:
        """The last lines of the log of each machine that failed this order."""
        return [(r, str(rep.get("log"))) for r, rep in sorted(self.said(order).items()) if rep.get("state") == "failed" and rep.get("log")]

    def wait(self, order: str, stopped, on_progress=None, limit: float | None = None) -> None:
        """Until every other machine has done this order; ClusterError in
        words when one cannot, or `limit` seconds passed."""
        started = time.time()
        while True:
            words = self.trouble(order)
            if words:
                raise ClusterError(words)
            said = self.said(order)
            done = [r for r, rep in said.items() if rep.get("state") == "done"]
            if len(done) == self.place.machines - 1:
                return
            if stopped():
                raise ClusterError("stopped")
            if limit is not None and time.time() - started > limit:
                late = next(r for r in range(1, self.place.machines) if r not in done)
                raise ClusterError(f"{machine(late, self.place.machines)} did not finish within {limit:.0f} seconds")
            if on_progress:
                on_progress(said)
            with self.cond:
                self.cond.wait(0.5)

    # ── the other machines' calls ───────────────────────────────────────────

    def next(self, body) -> dict:
        """A machine says who it is and how it goes, and hears the newest
        order: at once when it is not the one it holds, else once it changes
        or its call was held long enough."""
        if not isinstance(body, dict):
            raise ClusterError("a call names its machine")
        rank, boot, gpus = body.get("rank"), body.get("boot"), body.get("gpus")
        if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank < self.place.machines:
            raise ClusterError(f"this cluster has {self.place.machines} machines, the others numbered 1 to {self.place.machines - 1}")
        if not isinstance(boot, str) or not re.fullmatch(r"[0-9a-f]{8}", boot) or not isinstance(gpus, list) or len(gpus) > 64:
            raise ClusterError("a call names its machine's start and its GPUs")
        report = body.get("report") if isinstance(body.get("report"), dict) else None
        hold = body.get("hold")
        hold = min(HOLD_S, max(0.0, float(hold))) if isinstance(hold, (int, float)) and not isinstance(hold, bool) else HOLD_S
        free = body.get("freeGb")
        with self.cond:
            self.members[rank] = {
                "boot": boot, "seen": time.time(), "version": _plain(body.get("version") or "", 40),
                "gpus": [{"name": _plain(g.get("name") or "", 80), "memoryGb": g.get("memoryGb") if isinstance(g.get("memoryGb"), (int, float)) else None}
                         for g in gpus if isinstance(g, dict)],
                "freeGb": free if isinstance(free, (int, float)) and not isinstance(free, bool) else None,
                "report": {"order": _plain(report.get("order") or "", 40), "state": report.get("state") if report.get("state") in ("working", "done", "failed") else "working",
                           "words": _plain(report.get("words") or "", WORDS_MAX), "log": str(report.get("log") or "")[-TAIL_MAX:],
                           "got": report.get("got") if isinstance(report.get("got"), int) else None, "of": report.get("of") if isinstance(report.get("of"), int) else None}
                if report else None,
            }
            self.cond.notify_all()
            until = time.time() + hold
            while True:
                order = self.order_now
                if (order or {}).get("id") != body.get("order"):
                    return {"order": order}
                left = until - time.time()
                if left <= 0:
                    return {"order": order}
                self.cond.wait(left)

    def file(self, order: str, n: str) -> tuple[Path, int]:
        """A file of the newest order, by its place in its list: a call never
        names a path."""
        with self.cond:
            if self.order_now is None or self.order_now["id"] != order or not n.isdigit() or int(n) >= len(self.paths):
                raise ClusterError("no such file in the newest order")
            return self.paths[int(n)], self.order_now["files"][int(n)]["bytes"]


# ── the other machines ──────────────────────────────────────────────────────


class Head:
    """The first machine's door, as another machine of its cluster calls it."""

    def __init__(self, key: bytes, host: str, port: int, pin: str | None):
        """`pin`: the first machine's https key (tlsdoor.pin_of_spki). None:
        plain http, which only the image's own check on CPU uses."""
        self.key, self.host, self.port, self.pin = key, host, port, pin

    def _open(self, timeout: float):
        if self.pin is None:
            return http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        import ssl

        from cryptography import x509
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        from .tlsdoor import pin_of_spki

        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        # The key is checked below, and no authority vouches for it.
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        conn = http.client.HTTPSConnection(self.host, self.port, timeout=timeout, context=ctx)
        conn.connect()
        seen = x509.load_der_x509_certificate(conn.sock.getpeercert(binary_form=True)).public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
        if not hmac.compare_digest(pin_of_spki(seen), self.pin):
            conn.close()
            raise ClusterError("another machine answers at the first machine's address: its https key is not this cluster's")
        return conn

    def _send(self, conn, method: str, path: str, body: bytes):
        conn.request(method, path, body=body if method == "POST" else None, headers={"X-Cluster-Auth": sign(self.key, method, path, body), "Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise ClusterError(f"the first machine answered {res.status}: {_plain(res.read(2000).decode('utf-8', 'replace'), 300)}")
        return res

    def next(self, body: dict, hold: float) -> dict:
        conn = self._open(hold + 20)
        try:
            return json.loads(self._send(conn, "POST", "/cluster/next", json.dumps({**body, "hold": hold}).encode("utf-8")).read())
        finally:
            conn.close()

    def copy(self, order: str, n: int, dest: Path, size: int, on_bytes, halted) -> str:
        """One file of an order, written to `dest`. Its sha256."""
        conn = self._open(60)
        h = hashlib.sha256()
        try:
            res = self._send(conn, "GET", f"/cluster/file?order={order}&n={n}", b"")
            left = size
            with dest.open("wb") as f:
                while left > 0:
                    if halted():
                        raise ClusterError("stopped")
                    chunk = res.read(min(CHUNK, left))
                    if not chunk:
                        raise ClusterError("the first machine ended a file early")
                    h.update(chunk)
                    f.write(chunk)
                    left -= len(chunk)
                    on_bytes(len(chunk))
        finally:
            conn.close()
        return h.hexdigest()


class Member:
    """Any machine of a cluster but its first: it asks the first what to do,
    does it, and says how it goes. It listens to nobody."""

    def __init__(self, place: Place, head: Head, root: Path, models: Models, *, version: str, gpus: list[dict], api: str, trainer: list[str] | None = None):
        self.place, self.head = place, head
        # A folder of its own: on a disk it shares with the first machine it
        # never touches that machine's files.
        self.root = Path(root).resolve() / f"machine-{place.rank + 1}"
        self.root.mkdir(parents=True, exist_ok=True)
        models.root = self.root / "models"
        models.root.mkdir(parents=True, exist_ok=True)
        self.models = models
        self.version, self.gpus, self.api, self.trainer = version, gpus, api, trainer
        self.boot = secrets.token_hex(4)
        self.lock = threading.Lock()
        self.order: str | None = None
        self.report: dict | None = None
        self.halt = threading.Event()
        self.group: int | None = None  # the process group of the last run
        self.thread: threading.Thread | None = None
        self.over = threading.Event()  # a test ends the loop with it

    # ── the loop ────────────────────────────────────────────────────────────

    def run(self) -> None:
        self._wipe()
        heard, said = time.time(), None
        while not self.over.is_set():
            with self.lock:
                report = dict(self.report) if self.report else None
            busy = bool(report) and report["state"] == "working"
            try:
                answer = self.head.next({"rank": self.place.rank, "boot": self.boot, "version": self.version, "gpus": self.gpus, "order": self.order, "report": report,
                                         "freeGb": round(shutil.disk_usage(self.root).free / 1e9, 1)}, BUSY_S if busy else HOLD_S)
                heard = time.time()
                if said != "":
                    said = ""
                    print(f"[cluster] {machine(self.place.rank, self.place.machines)}: the first machine answers", flush=True)
            except (OSError, ValueError, ClusterError, http.client.HTTPException) as err:
                words = _plain(err, 200) or type(err).__name__
                if words != said:
                    said = words
                    print(f"[cluster] the first machine does not answer: {words}", flush=True)
                if time.time() - heard > QUIET_S and self.order is not None:
                    # The first machine is gone, and the job with it.
                    self._take(None)
                self.over.wait(2)
                continue
            order = answer.get("order") if isinstance(answer, dict) else None
            if (order or {}).get("id") != self.order:
                self._take(order)
        self._take(None)

    def _say(self, order: str, **fields) -> None:
        with self.lock:
            if self.order == order:
                self.report = {**(self.report or {}), "order": order, **fields}

    def _take(self, order: dict | None) -> None:
        """The newest order: whatever ran for the one before it ends first."""
        self.halt.set()
        if self.thread is not None:
            self.thread.join()
        self.halt = threading.Event()
        with self.lock:
            self.order = order["id"] if order else None
            self.report = {"order": order["id"], "state": "working"} if order else None
        if order is None:
            self._wipe()
            self.thread = None
            return
        self.thread = threading.Thread(target=self._do, args=(order, self.halt), name=f"order-{order['id']}", daemon=True)
        self.thread.start()

    def _do(self, order: dict, halt: threading.Event) -> None:
        try:
            {"base": self._base, "files": self._files, "run": self._run, "clear": lambda o, h: self._wipe()}[order["kind"]](order, halt)
            self._say(order["id"], state="done")
        except Exception as err:  # noqa: BLE001 - the first machine hears every failure in words
            self._say(order["id"], state="failed", words=_plain(err, WORDS_MAX) or type(err).__name__)

    # ── what an order asks ──────────────────────────────────────────────────

    def _wipe(self) -> None:
        """Everything of a job but the base models: what it left running, its
        rows, its model, its log. This folder is this machine's own
        (__init__)."""
        if self.group is not None:
            try:
                os.killpg(self.group, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self.group = None
        for name in ("jobs", "files", "opened-files"):
            shutil.rmtree(self.root / name, ignore_errors=True)

    def _base(self, order: dict, halt: threading.Event) -> None:
        self.models.resolve(order["base"])
        self.models.wait_ready(order["base"], halt.is_set, lambda s: self._say(order["id"], got=int(s.get("fetched") or 0), of=int(s.get("bytes") or 0)))

    def _inside(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if self.root not in path.parents:
            raise ClusterError(f"{name[:80]} is not a name inside this machine's folder")
        return path

    def _files(self, order: dict, halt: threading.Event) -> None:
        files = order["files"]
        total, got = sum(f["bytes"] for f in files), [0]
        free = shutil.disk_usage(self.root).free
        if total + (1 << 30) > free:
            raise ClusterError(f"the disk has {free / 1e9:.1f} GB free and the job's files are {total / 1e9:.1f} GB")

        def on_bytes(n: int) -> None:
            got[0] += n
            self._say(order["id"], got=got[0], of=total)

        for i, f in enumerate(files):
            dest = self._inside(f["path"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            if self.head.copy(order["id"], i, part, f["bytes"], on_bytes, halt.is_set) != f["sha256"]:
                raise ClusterError(f"{dest.name[:80]} did not arrive as the first machine has it")
            os.replace(part, dest)

    def _own(self, value, root: str):
        """A job's settings with the first machine's folder read as this
        machine's own."""
        if isinstance(value, dict):
            return {k: self._own(v, root) for k, v in value.items()}
        if isinstance(value, list):
            return [self._own(v, root) for v in value]
        if isinstance(value, str) and (value == root or value.startswith(root + "/")):
            return str(self.root) + value[len(root):]
        return value

    def _run(self, order: dict, halt: threading.Event) -> None:
        job_id = order["job"]
        if not JOB_ID.fullmatch(job_id):
            raise ClusterError("a job's id is j_ and ten hex digits")
        folder = self.root / "jobs" / job_id
        job = read_json(folder / "job.json")
        if not isinstance(job, dict):
            raise ClusterError("this machine holds no files of the job")
        job = self._own(job, order["root"])
        write_json(folder / "job.json", job)
        (folder / "output").mkdir(exist_ok=True)
        (folder / "data").mkdir(exist_ok=True)
        each = len(self.gpus) or 1
        env = launch.env_of(job_id, job["goal"], folder, files_dir=self.root / "files", data_dir=folder / "data", api=self.api,
                            base_dir=job["base"]["path"] if job.get("base") else None, start_from=job.get("from"))
        env.update(self.place.env(each))
        if job["goal"] == "code":
            code = order["code"]
            cmd, cwd = ["bash", "-lc", code["run"]], launch.unpack_code(folder, self._inside(f"files/{code['file']}") if code.get("file") else None)
        else:
            job_json = str(folder / "job.json")
            cmd, cwd = [*self.trainer, job_json] if self.trainer else launch.across(self.place, each, job_json), folder
        log = folder / "log.txt"
        with log.open("ab") as out:
            proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        self.group = proc.pid
        end(proc, halt)
        if halt.is_set():
            raise ClusterError("stopped")
        if proc.returncode != 0:
            self._say(order["id"], log=_tail(log))
            raise ClusterError(last_words(folder) or f"its processes ended with code {proc.returncode}")


def end(proc: subprocess.Popen, halt: threading.Event) -> None:
    """Waits for a process and everything it started; once `halt` is set it is
    asked to end, then ended."""
    asked = None
    while proc.poll() is None:
        if halt.is_set():
            if asked is None or time.time() - asked > STOP_GRACE_S:
                try:
                    os.killpg(proc.pid, signal.SIGTERM if asked is None else signal.SIGKILL)
                except ProcessLookupError:
                    pass
                asked = asked or time.time()
        time.sleep(0.2)


def _tail(path: Path) -> str:
    try:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 2 * TAIL_MAX))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def stop_words(folder: Path) -> str | None:
    """What the trainer said when it stopped, the first process's first
    (trainer/run.py keeps them, one file a process): on several GPUs the
    log's last line is the launcher's report, a row of "=", not them."""
    for f in sorted(folder.glob("stopped-*.txt"), key=lambda p: (len(p.name), p.name)):
        try:
            words = " ".join(f.read_text("utf-8", "replace").split())
        except OSError:
            continue
        if words:
            return words
    return None


KILLED = re.compile(r"Signal (\d+) \((\w+)\) received by PID")
# What a process says when another one of the same job is gone: the end of a
# job that failed elsewhere, never its reason.
FOLLOWS = re.compile(r"NCCL|async error|[Cc]onnection (?:was )?(?:reset|closed|refused)|recvValue|Broken pipe|TCPStore|heartbeat|remote process|ChildFailedError|SignalException")


def last_words(folder: Path) -> str | None:
    """Why a job's processes ended, by the trainer's own words, else by the
    launcher's report (a process the system killed says nothing itself), else
    the log's last line that says something."""
    words = stop_words(folder)
    if words:
        return words
    tail = _tail(folder / "log.txt")
    killed = KILLED.search(tail.rpartition("Root Cause")[2] or tail)
    if killed:
        return (f"the system ended one of its processes (signal {killed.group(1)}, {killed.group(2)})"
                + (": most often the machine's memory ran out" if killed.group(1) == "9" else ""))
    said = [line.strip() for line in tail.splitlines() if re.search(r"\w", line)]
    return said[-1] if said else None


def reason(theirs: str, own: str | None) -> str:
    """The words a job that failed on several machines ends with: the machine
    that failed first in its own; this one's beside them where its processes
    stopped for a reason of their own, and first where the other's only say
    that this one was gone."""
    if not own or FOLLOWS.search(own):
        return theirs
    return f"{own} ({theirs})" if FOLLOWS.search(theirs) else f"{theirs} (this machine: {own})"


def order_in(path: str) -> tuple[str, str]:
    """The order and the file's place a /cluster/file call names."""
    query = parse_qs(urlsplit(path).query)
    return (query.get("order") or [""])[0], (query.get("n") or [""])[0]
