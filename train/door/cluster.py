"""One job on several machines: a cluster.

A cluster is machines of one owner, on one private network, each running this
image. Its first machine is the one its owner talks to: its door, its files,
its jobs. The others answer nobody. Each joins the first, fetches the base
model itself, copies the job's files from the first, runs its share of the
job's processes, and says how it goes. What the owner's own code wrote on them
is copied back to the first. When the job ends, however it ends, the copies
are deleted from the others; the base model stays for the next one.

A job runs on every machine, or on as many as it names ("machines"): one that
is lost never holds the others, nor the first alone.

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
  AGENTGATES_CLUSTER_DOOR      where the first machine answers the others
                               (8471)

The second names are the ones a provider of clusters sets by itself, the same
settings being given to every machine of one.

The others ask the first, never the other way: one call, held until there is
something to do (POST /cluster/next), one a file it copies (GET /cluster/file)
and one a file it gives back (PUT /cluster/output). They ask on a port of
their own, at the first machine's private address, never the door its owner
uses: that one is open to the internet, and strangers' idle connections there
would shut them out and end a paid job (the second model's review of session
32, finding 1). Each call carries a time, a number used once, its body's hash
and an HMAC of them all under the cluster's key, checked before a byte of the
body is read. The first machine's https key is checked before anything is
sent: another machine at its address gets nothing. A machine whose clock is
wrong is told the first one's time and goes by it.

The first machine keeps one order, the newest, and every machine it is for
does what it says and nothing else: whatever it was doing for an older one
stops, and what is left of another job goes.

  base    fetch the base model, every file checked against its hash
  files   copy the job's files, every one checked against its hash
  run     start the job's processes
  gather  give back what the owner's code wrote (its OUTPUT_DIR)
  clear   end what runs, delete the copies

A machine that fails, starts again, is not heard from for a minute, or whose
download stops moving ends the job on all of them, in that machine's words:
PyTorch alone would leave the others waiting for it, on paid time.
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
from collections import deque
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from . import launch
from .models import Models, net_bytes
from .store import read_json, write_json
from .tlsdoor import CappedServer

MEET_PORT = 29500
DOOR_PORT = 8471
MACHINES_MAX = 512
HOLD_S = 10.0  # a machine with nothing to do asks again this often
BUSY_S = 2.0  # one at work says how it goes this often
QUIET_S = 60.0  # one not heard from this long is gone
STALL_S = 600.0  # a fetch or a copy that moved nothing this long is stuck
SIGN_S = 5.0  # what an owner's code writes is looked at this often
TRIES = 6  # a file whose copy broke off is gone on with, so many times
CALL_S = 20.0  # a caller silent this long is let go
SPARE = 2 << 30  # left free on every disk
SKEW_S = 300
STOP_GRACE_S = 30
BODY_MAX = 1 << 20
CHUNK = 8 << 20
SENT_AT_ONCE = 1 << 20  # a file is sent in blocks of this (Python's own are 8 KB)
ASKED_FROM = 64 << 20  # a file this large is asked room for before it is sent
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
    door: int = DOOR_PORT

    def among(self, who: list[int]) -> Place:
        """This machine's place among those a job runs on."""
        return replace(self, machines=len(who), rank=who.index(self.rank))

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
    door = number(("AGENTGATES_CLUSTER_DOOR",), 1024, 65535, DOOR_PORT)
    head = next((env[n].strip() for n in ("AGENTGATES_CLUSTER_HEAD", "PRIMARY_ADDR", "MASTER_ADDR") if (env.get(n) or "").strip()), "")
    if not ADDRESS.fullmatch(head):
        raise SystemExit("a machine of a cluster is told the first machine's address on their network (AGENTGATES_CLUSTER_HEAD)")
    # What a provider of clusters sets for PyTorch on every machine of one: a
    # process started here alone would read itself as one of many, and wait
    # for the others. A job's processes are told their own (Place.env).
    for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "NODE_RANK", "NUM_NODES", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(name, None)
    return Place(machines, rank, head, port, bytes.fromhex(key.strip()), door)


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


def out_interface(path: Path = Path("/proc/net/route")) -> str | None:
    """The interface this machine goes out to the internet by, or None."""
    try:
        for line in path.read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) > 1 and fields[1] == "00000000":
                return fields[0]
    except OSError:
        pass
    return None


def private_interface(place: Place) -> str | None:
    """The interface of the cluster's private network, where it is not the
    one that goes out: what moves there is no data its host bills by the
    byte (door/models.py DataMeter)."""
    name = interface_to(place.head)
    return name if name and name != out_interface() else None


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
    return hmac.new(key, "\n".join(("agentgates-cluster-2", method, path, body_sha256, at, once)).encode("utf-8"), hashlib.sha256).hexdigest()


def sign(key: bytes, method: str, path: str, body: bytes = b"", at: float | None = None, body_sha256: str | None = None) -> str:
    when, once, digest = str(int(time.time() if at is None else at)), secrets.token_hex(16), body_sha256 or hashlib.sha256(body).hexdigest()
    return f"{when}:{once}:{digest}:{_mac(key, method, path, digest, when, once)}"


def machine(rank: int, machines: int) -> str:
    return f"machine {rank + 1} of {machines}"


def _plain(text, limit: int) -> str:
    return " ".join(str(text).split())[:limit]


def _numbers(ranks) -> str:
    """Machines by the numbers their owner counts them by, the first one 1."""
    ranks = list(ranks)
    return ", ".join(str(r + 1) for r in ranks[:8]) + (" and more" if len(ranks) > 8 else "")


def _kind(gpus: list[dict]) -> list[tuple]:
    return sorted((str(g.get("name") or "").upper(), round(float(g.get("memoryGb") or 0))) for g in gpus)


class Refused(Exception):
    """A call that is not one of this cluster's, or not a right one."""

    def __init__(self, status: int, words: str, code: str, **more):
        super().__init__(words)
        self.status, self.code, self.more = status, code, more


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
        self.once: set[str] = set()  # the numbers of the calls of late
        self.once_at: deque = deque()  # when each came, the oldest first
        self.claims: dict[str, int] = {}  # a file being written here, by whose
        self.hashes: dict[tuple, str] = {}
        # Why calls were turned away, by the address they came from: the
        # owner reads it where a machine is missing.
        self.away: dict[str, dict] = {}

    # ── who may call ────────────────────────────────────────────────────────

    def admit(self, method: str, path: str, header: str | None, address: str = "") -> str:
        """The body's hash a call was signed with; Refused when it does not
        carry this cluster's key, is not of now, or was seen before. Nothing
        of the call but its first lines is read for it."""
        parts = (header or "").split(":")
        at, once, digest, mac = parts if len(parts) == 4 else ("", "", "", "")
        if (not at.isdigit() or len(at) > 12 or not re.fullmatch(r"[0-9a-f]{32}", once) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or not hmac.compare_digest(mac.encode("utf-8", "replace"), _mac(self.place.key, method, path, digest, at, once).encode())):
            self._turned_away(address, "it does not carry this cluster's key")
            raise Refused(401, "this call does not carry this cluster's key", "not_this_cluster")
        now = time.time()
        if abs(now - int(at)) > SKEW_S:
            raise Refused(401, f"this call's time is {abs(now - int(at)):.0f} seconds off", "clock", now=now)
        with self.cond:
            while self.once_at and now - self.once_at[0][0] >= 2 * SKEW_S:
                self.once.discard(self.once_at.popleft()[1])
            if once in self.once:
                raise Refused(401, "this call was made already", "seen")
            self.once.add(once)
            self.once_at.append((now, once))
        return digest

    def _turned_away(self, address: str, why: str) -> None:
        with self.cond:
            if address in self.away or len(self.away) < 32:
                self.away[address] = {"why": why, "at": time.monotonic()}

    # ── who is here ─────────────────────────────────────────────────────────

    def _here(self, rank: int) -> dict | None:
        m = self.members.get(rank)
        return m if m is not None and time.monotonic() - m["seen"] <= QUIET_S else None

    def gpus(self, own: list[dict], who: list[int] | None = None) -> list[dict]:
        """Every GPU of the machines `who` names (the whole cluster's), the
        first machine's first."""
        with self.cond:
            return [*own, *(g for r in range(1, self.place.machines) if who is None or r in who for g in ((self._here(r) or {}).get("gpus") or []))]

    def _unlike(self, rank: int, own: list[dict]) -> str | None:
        """Why a machine that is here cannot share a job with the first."""
        n, m = self.place.machines, self.members[rank]
        if m["version"] != self.version:
            return f"{machine(rank, n)} runs another image ({m['version']}) than the first one ({self.version})"
        if len(m["gpus"]) != len(own):
            return f"{machine(rank, n)} has {len(m['gpus'])} GPUs and the first one has {len(own)}"
        if _kind(m["gpus"]) != _kind(own):
            return f"{machine(rank, n)} has {m['gpus'][0]['name']} GPUs and the first one has {own[0]['name']}"
        return None

    def pick(self, wanted: int | None, own: list[dict], suits=None) -> list[int]:
        """The machines a job runs on, the first always among them: every one,
        or as many as it names, of those that are here and alike.
        ClusterError in words when there are not that many, with the most of
        those here that would do: `suits(n)` says whether the job trains on n
        machines (a mixture's experts do not divide by any number of GPUs)."""
        n = self.place.machines
        if wanted == 1:
            return [0]
        with self.cond:
            away = [r for r in range(1, n) if self._here(r) is None]
            unlike = {r: self._unlike(r, own) for r in range(1, n) if r not in away}
            good = [0, *(r for r in unlike if unlike[r] is None)]
            if len(good) >= (wanted or n):
                return good[:wanted or n]
            why = []
            if away:
                why.append(f"not here: number{'s' if len(away) > 1 else ''} {_numbers(away)}")
            why += [w for w in unlike.values() if w][:2]
            now = time.monotonic()
            why += [f"a machine at {a or 'an address not known'} was turned away: {x['why']}" for a, x in self.away.items() if now - x["at"] < 5 * QUIET_S][:2]
            have, need = len(good), wanted or n
        most = next((m for m in range(have, 0, -1) if suits is None or suits(m)), None)
        on = "" if most is None else f', or start it on {"the first alone" if most == 1 else "those" if most == have else f"{most} of those"} with "machines": {most}'
        raise ClusterError(f"{have} of this cluster's {n} machines can run it now and it asks for {need} ({'; '.join(why)}). "
                           f"Wait for {'them' if need - have > 1 else 'it'}{on}")

    def room(self, who: list[int], base: str | None, base_bytes: int, files_bytes: int) -> str | None:
        """Why the disk of a machine of `who` cannot hold what a job brings
        it, or None. `base`: the base model's folder, which a machine that
        fetched it for an earlier job holds already, whole or in part (a
        fetch goes on where it broke off)."""
        with self.cond:
            for r in who:
                m = self._here(r) if r else None
                if m is None or m["freeGb"] is None:
                    continue
                need = files_bytes + (0 if base is None or base in m["bases"] else max(0, base_bytes - m["parts"].get(base, 0)))
                if m["freeGb"] * 1e9 < need + SPARE:
                    return f"{machine(r, self.place.machines)} has {m['freeGb']:.1f} GB free on its disk, and this job brings it {need / 1e9:.1f} GB"
        return None

    def health(self) -> dict:
        """For the open /health: how many machines, how many are here."""
        with self.cond:
            return {"machines": self.place.machines, "here": 1 + sum(1 for r in range(1, self.place.machines) if self._here(r))}

    def state(self, own: list[dict]) -> dict:
        now = time.monotonic()
        with self.cond:
            each = [{"machine": 1, "here": True, "gpus": own}]
            for r in range(1, self.place.machines):
                m = self._here(r)
                unlike = self._unlike(r, own) if m else None
                each.append({"machine": r + 1, "here": m is not None, **({"gpus": m["gpus"], "freeGb": m["freeGb"]} if m else {}), **({"unlike": unlike} if unlike else {})})
            away = [{"address": a, "why": x["why"], "secondsAgo": round(now - x["at"])} for a, x in self.away.items() if now - x["at"] < 60 * QUIET_S]
        return {"machines": self.place.machines, "each": each, **({"turnedAway": away} if away else {})}

    # ── orders ──────────────────────────────────────────────────────────────

    def _sha256(self, path: Path) -> str:
        st = path.stat()
        mark = (str(path), st.st_size, st.st_mtime_ns)
        if mark not in self.hashes:
            self.hashes[mark] = sha256_of(path)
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

    def order(self, kind: str, job: str, who: list[int], files=(), **fields) -> str:
        """The newest order, for the machines `who` names. Its id."""
        paths = self.files_of(files)
        listed = [{"path": str(p.relative_to(self.root)), "bytes": p.stat().st_size, "sha256": self._sha256(p)} for p in paths]
        with self.cond:
            if self.order_now is None or self.order_now["job"] != job:
                self.boots = {r: self.members[r]["boot"] for r in who if r in self.members}
            self.n += 1
            self.order_now = {"id": f"{self.boot}-{self.n}", "kind": kind, "job": job, "who": list(who), "root": str(self.root), "files": listed, **fields}
            self.paths = paths
            self.cond.notify_all()
            return self.order_now["id"]

    def clear(self, job: str) -> None:
        """The job is over: whatever of it runs elsewhere ends, and its copies
        go. Nothing waits for it."""
        with self.cond:
            now = self.order_now
            if now is not None and now["job"] == job and now["kind"] != "clear":
                self.n += 1
                self.order_now = {"id": f"{self.boot}-{self.n}", "kind": "clear", "job": job, "who": now["who"], "root": str(self.root), "files": []}
                self.paths = []
                self.cond.notify_all()

    def _others(self, order: str) -> list[int]:
        """The machines the newest order is for, but the first; none when
        `order` is not the newest."""
        now = self.order_now
        return [r for r in now["who"] if r] if now is not None and now["id"] == order else []

    def said(self, order: str) -> dict[int, dict]:
        """What each machine said of this order last."""
        with self.cond:
            return {r: self.members[r]["report"] for r in self._others(order) if ((self.members.get(r) or {}).get("report") or {}).get("order") == order}

    def trouble(self, order: str) -> str | None:
        """Why this order will not be done, in words, or None."""
        n = self.place.machines
        now = time.monotonic()
        with self.cond:
            moving = self.order_now is not None and self.order_now["kind"] in ("base", "files", "gather")
            for r in self._others(order):
                m = self.members.get(r)
                if m is not None and self.boots.get(r) not in (None, m["boot"]):
                    return f"{machine(r, n)} started again while the job ran"
                report = (m or {}).get("report") or {}
                if report.get("order") == order and report.get("state") == "failed":
                    return f"{machine(r, n)}: {report.get('words') or 'it stopped'}"
                if self._here(r) is None:
                    return f"{machine(r, n)} was not heard from for a minute"
                if moving and report.get("order") == order and report.get("state") == "working" and now - m["moved"] > STALL_S:
                    return f"{machine(r, n)}: nothing of what it fetches has moved for {STALL_S / 60:.0f} minutes"
        return None

    def started_again(self, rank: int) -> bool:
        """Whether a machine is not the one the newest order's job started
        with: it started again since, and holds nothing of the job."""
        with self.cond:
            m = self.members.get(rank)
            return m is not None and self.boots.get(rank) not in (None, m["boot"])

    def tails(self, order: str) -> list[tuple[int, str]]:
        """The last lines of the log of each machine that failed this order."""
        return [(r, str(rep.get("log"))) for r, rep in sorted(self.said(order).items()) if rep.get("state") == "failed" and rep.get("log")]

    def wait(self, order: str, stopped, on_progress=None, limit: float | None = None, still: float | None = None) -> None:
        """Until every other machine has done this order; ClusterError in
        words when one cannot, `limit` seconds passed, or for `still` seconds
        one that has not done it showed nothing new: nothing written, nothing
        moved over its network."""
        started = time.monotonic()
        with self.cond:
            others = self._others(order)
        while True:
            words = self.trouble(order)
            if words:
                raise ClusterError(words)
            said = self.said(order)
            done = [r for r, rep in said.items() if rep.get("state") == "done"]
            if len(done) == len(others):
                return
            if stopped():
                raise ClusterError("stopped")
            if limit is not None and time.monotonic() - started > limit:
                raise ClusterError(f"{machine(next(r for r in others if r not in done), self.place.machines)} did not finish within {limit:.0f} seconds")
            if still is not None:
                with self.cond:
                    quiet = next((r for r in others if r not in done and time.monotonic() - max(started, (self.members.get(r) or {}).get("moved", 0)) > still), None)
                if quiet is not None:
                    raise ClusterError(f"{machine(quiet, self.place.machines)} was still running and wrote nothing for {still / 60:.0f} minutes")
            if on_progress:
                on_progress(said)
            with self.cond:
                self.cond.wait(0.5)

    # ── the other machines' calls ───────────────────────────────────────────

    def next(self, body, address: str = "") -> dict:
        """A machine says who it is and how it goes, and hears the newest
        order for it: at once when it is not the one it holds, else once it
        changes or its call was held long enough."""
        if not isinstance(body, dict):
            raise ClusterError("a call names its machine")
        rank, boot, gpus = body.get("rank"), body.get("boot"), body.get("gpus")
        if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank < self.place.machines:
            words = f"this cluster has {self.place.machines} machines, the others numbered 1 to {self.place.machines - 1}, and it says it is number {str(rank)[:10]}"
            self._turned_away(address, words)
            raise ClusterError(words)
        if not isinstance(boot, str) or not re.fullmatch(r"[0-9a-f]{8}", boot) or not isinstance(gpus, list) or len(gpus) > 64:
            raise ClusterError("a call names its machine's start and its GPUs")
        report = body.get("report") if isinstance(body.get("report"), dict) else None
        number = lambda x: x if isinstance(x, int) and not isinstance(x, bool) else None
        hold = body.get("hold")
        hold = min(HOLD_S, max(0.0, float(hold))) if isinstance(hold, (int, float)) and not isinstance(hold, bool) else HOLD_S
        free = body.get("freeGb")
        now = time.monotonic()
        with self.cond:
            before = self.members.get(rank) or {}
            kept = {"order": _plain(report.get("order") or "", 40), "state": report.get("state") if report.get("state") in ("working", "done", "failed") else "working",
                    "words": _plain(report.get("words") or "", WORDS_MAX), "log": str(report.get("log") or "")[-TAIL_MAX:],
                    "got": number(report.get("got")), "of": number(report.get("of")), "made": number(report.get("made")), "sign": number(report.get("sign"))} if report else None
            was = before.get("report") or {}
            # Whether what it fetches moves: by what it says it has, or, a
            # large file's bytes being counted once it is whole, by what its
            # network took in.
            net, mark = number(body.get("net")), before.get("net")
            # (While its processes run: by what they wrote, its "sign".)
            still = (kept is not None and (was.get("order"), was.get("got"), was.get("sign")) == (kept["order"], kept["got"], kept["sign"])
                     and (net is None or mark is None or 0 <= net - mark < 8 << 20))
            self.members[rank] = {
                "boot": boot, "seen": now, "moved": before.get("moved", now) if still else now, "net": mark if still else net, "version": _plain(body.get("version") or "", 40),
                "gpus": [{"name": _plain(g.get("name") or "", 80), "memoryGb": g.get("memoryGb") if isinstance(g.get("memoryGb"), (int, float)) else None}
                         for g in gpus if isinstance(g, dict)],
                "freeGb": free if isinstance(free, (int, float)) and not isinstance(free, bool) else None,
                "bases": {str(b)[:300] for b in (body.get("bases") if isinstance(body.get("bases"), list) else [])[:200]},
                "parts": {str(k)[:300]: v for k, v in list((body.get("parts") if isinstance(body.get("parts"), dict) else {}).items())[:200] if number(v) is not None and v >= 0},
                "report": kept,
            }
            self.away.pop(address, None)
            self.cond.notify_all()
            until = now + hold
            while True:
                order = self.order_now if self.order_now is not None and rank in self.order_now["who"] else None
                if (order or {}).get("id") != body.get("order"):
                    return {"order": order}
                left = until - time.monotonic()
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

    def take(self, order: str, rank: str, name: str, size: int, digest: str, stream) -> str:
        """A file the owner's code wrote on another machine, into the job's
        output here: under its own name, or, where this machine or one before
        wrote one of that name, in a folder of that machine's. The name it is
        kept under."""
        name, dest = self._place_for(order, rank, name, size, digest, True)
        if dest is None:
            stream.drop()
            return name
        part = dest.with_name(f".{dest.name}.{secrets.token_hex(4)}.part")
        h, left = hashlib.sha256(), size
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with part.open("wb") as f:
                while left > 0:
                    chunk = stream.read(min(CHUNK, left))
                    if not chunk:
                        raise ClusterError(f"{name[:80]} ended early")
                    h.update(chunk)
                    f.write(chunk)
                    left -= len(chunk)
            if h.hexdigest() != digest:
                raise ClusterError(f"{name[:80]} did not arrive as it was sent")
            os.replace(part, dest)
        finally:
            part.unlink(missing_ok=True)
            with self.cond:
                self.claims.pop(str(dest), None)
        return name

    def _place_for(self, order: str, rank: str, name: str, size: int, digest: str, claim: bool) -> tuple[str, Path | None]:
        """The name a machine's file is kept under, and where; with `claim`
        the name is taken for it until it is written: of two machines that
        send one name at once, one keeps it and the other's goes in its
        machine's folder. No place for a file that is here already.
        ClusterError where it cannot come."""
        with self.cond:
            now = self.order_now
            if now is None or now["id"] != order or now["kind"] != "gather" or not rank.isdigit() or int(rank) not in now["who"][1:]:
                raise ClusterError("no machine is asked for what it wrote now")
            out = (self.root / "jobs" / now["job"] / "output").resolve()
        who, own = int(rank), f"machine-{int(rank) + 1}/{name}"
        for said in (name, own):
            dest = (out / said).resolve()
            if out not in dest.parents:
                raise ClusterError(f"{name[:80]} is not a name inside the job's output")
            with self.cond:
                here = dest.exists()
                free = not here and self.claims.get(str(dest), who) == who
                if free and claim:
                    self.claims[str(dest)] = who
            if here and dest.is_file() and dest.stat().st_size == size and sha256_of(dest) == digest:
                # The same file, or one it sent before its answer was lost.
                return said, None
            if free or said == own:
                break
        if size + SPARE > shutil.disk_usage(self.root).free:
            if claim:
                with self.cond:
                    self.claims.pop(str(dest), None)
            raise ClusterError(f"this machine's disk has no room for {name[:80]} ({size / 1e9:.1f} GB)")
        return said, dest

    def wanted(self, order: str, rank: str, name: str, size: int, digest: str) -> bool:
        """Whether a file a machine is about to send is still to come;
        ClusterError when it cannot: said before its bytes are sent, since a
        caller cut off while it sends reads a broken connection and never the
        reason."""
        return self._place_for(order, rank, name, size, digest, False)[1] is not None


class Body:
    """What a call sends, no byte past its length read."""

    def __init__(self, stream, size: int):
        self.stream, self.left = stream, size

    def read(self, n: int) -> bytes:
        chunk = self.stream.read(min(n, self.left)) if self.left > 0 else b""
        self.left = self.left - len(chunk) if chunk else 0
        return chunk

    def drop(self, most: int | None = None) -> None:
        """The rest read and dropped: closed on before its end, a caller sees
        a broken connection and never the answer."""
        stop = 0 if most is None else max(0, self.left - most)
        while self.left > stop:
            self.read(CHUNK)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


class MemberCalls(BaseHTTPRequestHandler):
    """The first machine's port for the others: four calls, each checked
    before anything of it is read."""

    cluster: Cluster = None  # set by listen()
    server_version = "agentgates-train"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = CALL_S

    def log_message(self, fmt, *args):
        pass

    def answer(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode("utf-8")
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def call(self, method: str) -> None:
        c, address = self.cluster, str(self.client_address[0])
        path = urlsplit(self.path).path
        query = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
        try:
            raw = self.headers.get("Content-Length") or "0"
            if self.headers.get("Transfer-Encoding") or not raw.isdigit() or len(raw) > 15:
                raise Refused(411, "a call says its length", "length_required")
            length = int(raw)
            if method != "PUT" and length > BODY_MAX:
                raise Refused(413, "a call of the cluster's is a short one", "too_large")
            digest = c.admit(method, self.path, self.headers.get("X-Cluster-Auth"), address)
            if method == "PUT" and path == "/cluster/output":
                self.connection.settimeout(120)
                sent = Body(self.rfile, length)
                try:
                    kept = c.take(query.get("order", ""), query.get("rank", ""), query.get("name", ""), length, digest, sent)
                except ClusterError:
                    sent.drop(1 << 30)
                    raise
                return self.answer(200, {"kept": kept})
            body = self.rfile.read(length) if length else b""
            if hashlib.sha256(body).hexdigest() != digest:
                raise Refused(401, "the body is not the one this call was signed for", "not_this_cluster")
            if method == "POST" and path == "/cluster/next":
                try:
                    said = json.loads(body)
                except ValueError:
                    raise Refused(400, "the body is not JSON", "bad_json")
                return self.answer(200, c.next(said, address))
            if method == "GET" and path == "/cluster/room":
                size = query.get("bytes", "")
                return self.answer(200, {"wanted": c.wanted(query.get("order", ""), query.get("rank", ""), query.get("name", ""), int(size) if size.isdigit() else 0, query.get("sha256", ""))})
            if method == "GET" and path == "/cluster/file":
                file, size = c.file(query.get("order", ""), query.get("n", ""))
                begin = int(query["from"]) if query.get("from", "").isdigit() else 0
                with file.open("rb") as f:
                    f.seek(min(begin, size))
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(max(0, size - begin)))
                    self.end_headers()
                    self.connection.settimeout(120)
                    shutil.copyfileobj(f, self.wfile, CHUNK)
                return
            raise Refused(404, "a cluster's calls: POST /cluster/next, GET /cluster/file, GET /cluster/room, PUT /cluster/output", "not_found")
        except Refused as err:
            self.answer(err.status, {"error": str(err), "code": err.code, **err.more})
        except (ClusterError, OSError) as err:
            if isinstance(err, (BrokenPipeError, ConnectionResetError, TimeoutError)):
                self.close_connection = True
                return
            self.answer(409, {"error": str(err), "code": "cluster"})

    def do_GET(self):
        self.call("GET")

    def do_POST(self):
        self.call("POST")

    def do_PUT(self):
        self.call("PUT")


def listen(cluster: Cluster, tls=None, *, host: str | None = None, port: int | None = None, tls_folder: str | None = None) -> CappedServer:
    """The first machine's port for the others, at its private address. Room
    for every machine's calls: one held, one a file, and as many again while
    one is taken up anew. `host`, `port` and `tls_folder` are a test's own."""
    handler = type("BoundMemberCalls", (MemberCalls,), {"cluster": cluster})
    n = cluster.place.machines
    context = tls.context(tls_folder) if tls is not None else None
    room = {"max_connections": max(64, 6 * n), "max_per_address": 8 if host is None else 6 * n}
    where = [host] if host is not None else []
    if host is None:
        try:
            where = sorted({a[4][0] for a in socket.getaddrinfo(cluster.place.head, None, type=socket.SOCK_STREAM)})
        except OSError:
            pass
    for address in where:
        try:
            return CappedServer((address, cluster.place.door if port is None else port), handler, context, **room)
        except OSError as err:
            print(f"[cluster] this machine does not answer at {address}: {err}", flush=True)
    # The address its machines know it by is not one of its own (something in
    # front of it): every one of its addresses answers, the key still asked.
    print("[cluster] the others are answered at every address of this machine", flush=True)
    return CappedServer(("", cluster.place.door), handler, context, **room)


# ── the other machines ──────────────────────────────────────────────────────


class Sent:
    """A file as it is sent, let go of at once when `halted()`: a machine told
    to stop while it sends one of many gigabytes would not be heard from."""

    def __init__(self, f, halted):
        self.f, self.halted = f, halted

    def read(self, n: int = -1) -> bytes:
        if self.halted():
            raise ClusterError("stopped")
        return self.f.read(n)

    def seek(self, at: int) -> int:
        return self.f.seek(at)


class Head:
    """The first machine, as another machine of its cluster calls it."""

    def __init__(self, key: bytes, host: str, port: int, pin: str | None):
        """`pin`: the first machine's https key (tlsdoor.pin_of_spki). None:
        plain http, which only the image's own check on CPU uses."""
        self.key, self.host, self.port, self.pin = key, host, port, pin
        self.ahead = 0.0  # how far the first machine's clock is ahead of this one's
        self.clock = time.time  # (a test's own)

    def _open(self, timeout: float):
        if self.pin is None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout, blocksize=SENT_AT_ONCE)
            conn.connect()
            return conn
        import ssl

        from cryptography import x509
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        from .tlsdoor import pin_of_spki

        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        # The key is checked below, and no authority vouches for it.
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        conn = http.client.HTTPSConnection(self.host, self.port, timeout=timeout, context=ctx, blocksize=SENT_AT_ONCE)
        conn.connect()
        seen = x509.load_der_x509_certificate(conn.sock.getpeercert(binary_form=True)).public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
        if not hmac.compare_digest(pin_of_spki(seen), self.pin):
            conn.close()
            raise ClusterError("another machine answers at the first machine's address: its https key is not this cluster's")
        return conn

    def _send(self, timeout: float, method: str, path: str, body=b"", size: int | None = None, digest: str | None = None):
        """One call, its answer still to be read, and its connection. Told its
        clock is off, it goes by the first machine's and calls once more."""
        for again in (False, True):
            conn = self._open(timeout)
            try:
                auth = sign(self.key, method, path, body if digest is None else b"", self.clock() + self.ahead, digest)
                conn.request(method, path, body=body or None, headers={"X-Cluster-Auth": auth, "Content-Type": "application/json", "Content-Length": str(len(body) if size is None else size)})
                res = conn.getresponse()
                if res.status == 200:
                    return conn, res
                try:
                    said = json.loads(res.read(4000))
                except ValueError:
                    said = {}
                conn.close()
                if said.get("code") == "clock" and isinstance(said.get("now"), (int, float)) and not again:
                    self.ahead = said["now"] - self.clock()
                    print(f"[cluster] this machine's clock is {abs(self.ahead):.0f} seconds off the first one's: it goes by that one", flush=True)
                    if hasattr(body, "seek"):
                        body.seek(0)
                    continue
                raise ClusterError(f"the first machine answered {res.status}: {_plain(said.get('error') or 'nothing', 300)}")
            except BaseException:
                conn.close()
                raise
        raise ClusterError("the first machine does not take this one's time")

    def next(self, body: dict, hold: float) -> dict:
        conn, res = self._send(hold + 20, "POST", "/cluster/next", json.dumps({**body, "hold": hold}).encode("utf-8"))
        try:
            return json.loads(res.read())
        finally:
            conn.close()

    def _tries(self, what: str, once, halted):
        """`once` until it goes through: a connection that breaks is one of
        TRIES, an answer in words is the end."""
        for n in range(1, TRIES + 1):
            try:
                return once()
            except (OSError, http.client.HTTPException) as err:
                if n == TRIES or halted():
                    raise ClusterError(f"{what}: the connection to the first machine broke off {n} times ({_plain(err, 120) or type(err).__name__})") from err
                again = time.monotonic() + min(20, 2 ** n)
                while time.monotonic() < again and not halted():
                    time.sleep(0.2)
                if halted():
                    raise ClusterError("stopped") from err

    def copy(self, order: str, n: int, dest: Path, size: int, on_bytes, halted) -> str:
        """One file of an order, written to `dest`, gone on with where a
        broken connection left it. Its sha256."""
        h, got = hashlib.sha256(), [0]
        dest.unlink(missing_ok=True)

        def once():
            conn, res = self._send(60, "GET", f"/cluster/file?order={order}&n={n}&from={got[0]}")
            try:
                with dest.open("ab") as f:
                    while got[0] < size:
                        if halted():
                            raise ClusterError("stopped")
                        chunk = res.read(min(CHUNK, size - got[0]))
                        if not chunk:
                            raise ConnectionError("the file ended early")
                        f.write(chunk)
                        h.update(chunk)
                        got[0] += len(chunk)
                        on_bytes(len(chunk))
            finally:
                conn.close()

        if size:
            self._tries(dest.name.removesuffix(".part")[:80], once, halted)
        else:
            dest.touch()
        return h.hexdigest()

    def give(self, order: str, rank: int, name: str, path: Path, on_bytes, halted) -> None:
        """One file this machine's code wrote, to the first machine."""
        size, digest = path.stat().st_size, sha256_of(path)
        said = f"order={order}&rank={rank}&name={quote(name, safe='/')}"

        def once():
            if size >= ASKED_FROM:
                # (300: a file of that name there is read whole to compare.)
                conn, res = self._send(300, "GET", f"/cluster/room?{said}&bytes={size}&sha256={digest}")
                try:
                    if not json.loads(res.read()).get("wanted"):
                        return
                finally:
                    conn.close()
            with path.open("rb") as f:
                conn, res = self._send(300, "PUT", f"/cluster/output?{said}", Sent(f, halted), size, digest)
                conn.close()

        self._tries(name[:80], once, halted)
        on_bytes(size)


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
        self.job: str | None = None  # the job its folder holds something of
        self.report: dict | None = None
        self.halt = threading.Event()
        self.group: int | None = None  # the process group of the last run
        self.thread: threading.Thread | None = None
        self.over = threading.Event()  # a test ends the loop with it
        self.parts_now: dict[str, int] = {}
        self.parts_at = -1e9

    # ── the loop ────────────────────────────────────────────────────────────

    def bases(self) -> list[str]:
        """The base models it holds whole, by their folders' names."""
        return [p.parent.name for p in self.models.root.glob("*/.state.json") if (read_json(p) or {}).get("state") == "ready"]

    def parts(self) -> dict[str, int]:
        """The bytes on its disk of each base model it holds in part (a wide
        file's place is taken whole before its pieces come: what counts is
        what the disk gave it). Looked at again every ten seconds."""
        if time.monotonic() - self.parts_at > 10:
            whole = set(self.bases())
            found = {}
            for folder in self.models.root.iterdir() if self.models.root.is_dir() else ():
                if folder.is_dir() and folder.name not in whole:
                    try:
                        found[folder.name] = sum(f.stat().st_blocks * 512 for f in folder.rglob("*") if f.is_file())
                    except OSError:
                        continue
            self.parts_now, self.parts_at = found, time.monotonic()
        return self.parts_now

    def run(self) -> None:
        self._wipe()
        heard, said = time.monotonic(), None
        while not self.over.is_set():
            with self.lock:
                report = dict(self.report) if self.report else None
            busy = bool(report) and report["state"] == "working"
            try:
                answer = self.head.next({"rank": self.place.rank, "boot": self.boot, "version": self.version, "gpus": self.gpus, "order": self.order, "report": report,
                                         "freeGb": round(shutil.disk_usage(self.root).free / 1e9, 1), "bases": self.bases(), "parts": self.parts(), "net": net_bytes()}, BUSY_S if busy else HOLD_S)
                heard = time.monotonic()
                if said != "":
                    said = ""
                    print(f"[cluster] {machine(self.place.rank, self.place.machines)}: the first machine answers", flush=True)
            except (OSError, ValueError, ClusterError, http.client.HTTPException) as err:
                words = _plain(err, 200) or type(err).__name__
                if words != said:
                    said = words
                    print(f"[cluster] the first machine does not answer: {words}", flush=True)
                if time.monotonic() - heard > QUIET_S and self.order is not None:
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
        """The newest order: whatever ran for the one before it ends first,
        and what is left of another job goes (its "clear" may have been
        missed)."""
        self.halt.set()
        if self.thread is not None:
            self.thread.join()
        self.halt = threading.Event()
        if order is None or order["job"] != self.job:
            self._wipe()
        with self.lock:
            self.order = order["id"] if order else None
            self.job = order["job"] if order else None
            self.report = {"order": order["id"], "state": "working"} if order else None
        if order is None:
            self.thread = None
            return
        self.thread = threading.Thread(target=self._do, args=(order, self.halt), name=f"order-{order['id']}", daemon=True)
        self.thread.start()

    def _do(self, order: dict, halt: threading.Event) -> None:
        try:
            {"base": self._base, "files": self._files, "run": self._run, "gather": self._give, "clear": lambda o, h: self._wipe()}[order["kind"]](order, halt)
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
        if total + SPARE > free:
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

    def _written(self, job: str) -> list[Path]:
        """What the owner's code wrote to its OUTPUT_DIR here."""
        out = self.root / "jobs" / job / "output"
        return sorted(p for p in out.rglob("*") if p.is_file() and not p.is_symlink())

    def _sign(self, job: str) -> int:
        """A number that changes whenever the owner's code writes something
        here: to its log, or into its output."""
        size = newest = 0
        for f in [self.root / "jobs" / job / "log.txt", *self._written(job)]:
            try:
                st = f.stat()
            except OSError:
                continue
            size, newest = size + st.st_size, max(newest, st.st_mtime_ns)
        return size + newest

    def _give(self, order: dict, halt: threading.Event) -> None:
        out = self.root / "jobs" / order["job"] / "output"
        files = self._written(order["job"])
        total, got = sum(p.stat().st_size for p in files), [0]

        def on_bytes(n: int) -> None:
            got[0] += n
            self._say(order["id"], got=got[0], of=total)

        for p in files:
            if halt.is_set():
                raise ClusterError("stopped")
            self.head.give(order["id"], self.place.rank, str(p.relative_to(out)), p, on_bytes, halt.is_set)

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
        each, here = len(self.gpus) or 1, self.place.among(order["who"])
        env = launch.env_of(job_id, job["goal"], folder, files_dir=self.root / "files", data_dir=folder / "data", api=self.api,
                            base_dir=job["base"]["path"] if job.get("base") else None, start_from=job.get("from"))
        env.update(here.env(each))
        slow = launch.locked_memory(env)
        if slow:
            print(f"[cluster] {slow}", flush=True)
        if job["goal"] == "code":
            code = order["code"]
            if order.get("grant"):
                env["AGENTGATES_DATA_GRANT"] = order["grant"]
            cmd, cwd = ["bash", "-lc", code["run"]], launch.unpack_code(folder, self._inside(f"files/{code['file']}") if code.get("file") else None)
        else:
            job_json = str(folder / "job.json")
            launch.name_the_network(env, folder)
            cmd, cwd = [*self.trainer, job_json] if self.trainer else launch.across(here, each, job_json), folder
        log = folder / "log.txt"
        with log.open("ab") as out:
            proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        self.group = proc.pid
        end(proc, halt, (lambda: self._say(order["id"], sign=self._sign(job_id))) if job["goal"] == "code" else None)
        if halt.is_set():
            raise ClusterError("stopped")
        if proc.returncode != 0:
            self._say(order["id"], log=_tail(log))
            raise ClusterError(last_words(folder) or f"its processes ended with code {proc.returncode}")
        if job["goal"] == "code":
            self._say(order["id"], made=sum(p.stat().st_size for p in self._written(job_id)))


def end(proc: subprocess.Popen, halt: threading.Event, sign=None) -> None:
    """Waits for a process and everything it started; once `halt` is set it is
    asked to end, then ended. `sign()` is called every five seconds."""
    asked, signed = None, 0.0
    while proc.poll() is None:
        if sign is not None and time.monotonic() - signed > SIGN_S:
            sign()
            signed = time.monotonic()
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
    log's last line is the launcher's report, a row of "=", not them. One
    that only says another process was gone gives way to one with a reason."""
    said = []
    for f in sorted(folder.glob("stopped-*.txt"), key=lambda p: (len(p.name), p.name)):
        try:
            words = " ".join(f.read_text("utf-8", "replace").split())
        except OSError:
            continue
        if words:
            said.append(words)
    return next((w for w in said if not FOLLOWS.search(w)), said[0] if said else None)


KILLED = re.compile(r"Signal (\d+) \((\w+)\) received by PID")
# What a process says when another one of the same job is gone: the end of a
# job that failed elsewhere, never its reason.
FOLLOWS = re.compile(r"NCCL|async error|tensor with negative dimension|[Cc]onnection (?:was )?(?:reset|closed|refused)|recvValue|Broken pipe|TCPStore|heartbeat|remote process|ChildFailedError|SignalException")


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

