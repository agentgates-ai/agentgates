"""The training machine's door: an HTTP API on port 8080, answered only to the
machine's owner.

  GET    /health                    open: the door answers, its version, whether its seal key has a quote, and its
                                    newest job's state (never its words)
  GET    /status                    the machine: GPUs, disk, the job running, the data grant
  GET    /models                    the base models, and which are on the disk
  POST   /models/<id>/fetch         fetch a base model now
  PUT    /files/<name>?sha256=<hex> send a file (training rows, or code)
  GET    /files                     the files sent
  DELETE /files/<name>              delete one
  PUT    /grant?sha256=<hex>        the data grant: reads market data free while the owner rents this machine
  POST   /jobs?sha256=<hex>         start a job
  POST   /jobs/check?sha256=<hex>   check a job without starting it
  GET    /jobs                      every job
  GET    /jobs/<id>                 one job: its state, step, loss or reward
  GET    /jobs/<id>/logs?from=&max= its output, a page at a time
  POST   /jobs/<id>/stop            stop it
  GET    /jobs/<id>/outputs         the files it wrote (they stay on the machine)
  GET    /jobs/<id>/outputs/<name>  one of them, to the owner
  DELETE /jobs/<id>/outputs         delete its plain output from the disk (a sealed copy stays)
  POST   /jobs/<id>/seal?sha256=    seal its output to the owner's key now
  GET    /key                       this machine's own seal key, with its quote
  GET    /sealed                    the sealed models on this machine
  GET    /sealed/<model>/<file>     a sealed model's manifest (sealed.json) or one of its sealed files
  PUT    /sealed/<model>/<file>?sha256=  send a sealed model back: its manifest first, then each file
  DELETE /sealed/<model>            delete one
  POST   /sealed/<model>/open?sha256=    open it with the owner's grant (the CLI makes it)
  POST   /sealed/<model>/store       send it to Agentgates' storage now (a job's model goes by itself)
  POST   /sealed/<model>/fetch       take a stored model from Agentgates' storage onto this machine
  GET    /keep                       what this machine sends to storage or takes from it; GET /keep/<model> one
  PUT    /store-grant?sha256=<hex>   the store grant: this machine keeps its owner's models in Agentgates' storage
  GET    /opened                    the models opened here; GET /opened/<model> one
  DELETE /opened/<model>            delete an opened model's files
  POST   /serve?sha256=<hex>        serve a model to its owner: one opened here (m_…), a done job's (j_…), or a base model;
                                    "engine": auto (the inference engine, else transformers), vllm or transformers
  GET    /serve                     what is served, and its answers and tokens so far
  DELETE /serve                     stop serving it
  GET    /serve/logs?from=&max=     the serving process's own lines
  POST   /v1/chat/completions?sha256=<hex>  a chat with the served model, in the shape of OpenAI's chat API

Every call but /health carries X-Wallet-Auth signed by the owner over its
method, its path with the query, a nonce used once, and a time within five
minutes. A call with a body names the body's sha256 in its query, so the
signature covers the body too. An owner's call names the machine it is for
in its query, under the same signature: for=<the pin of the door's https
key> where the door serves its own https, for=<the machine's app id> behind
a provider's gateway. A call named for another machine is refused, so a
call one machine's host saw is answered on no other; one that names a
machine twice, or holds a "#", is refused too. A call that names none (a
CLI from before this image) is answered as before.

Where the door serves its own https (a machine with no gateway in front of
it, tlsdoor.py), a call may name the https key it sees in its query
(tls=<pin>), under the same signature. The door refuses a call that names
another key: a party in the middle that ends the caller's connection with a
key of its own gets nothing through. GET /key, the machine's proof, must name
it there, since that is the call a caller makes before it has checked
anything.

A machine whose setup names a watcher (AGENTGATES_WATCH, an address:
Agentgates' own key) answers GET /key to that signature too, so the proof is
checked before the machine's paid time starts, and its open health check is
asked over the https key the proof names. The watcher reads the proof and
nothing else. On a machine that serves renters with its own https, the AI
door reads the proof the same way, before it sends a renter's chat there.

A machine whose setup names Agentgates' AI door (AGENTGATES_RENT_DOOR, an
address) serves its owner's model to renters: other people's swarms ask it
through that door, which counts their tokens, charges them and pays the
owner. Such a machine answers POST /v1/chat/completions and GET /serve to the
door's signature as well as the owner's. It trains and serves its owner like
any machine, one at a time (Carlos 2026-12-16: "users should be able to use
it for whatever they want"), and runs its owner's own code too; but once its
owner's code ran ("goal": "code"), it answers the AI door's chats no more
(409 owner_code), so no code of the owner's ever runs beside a renter's
question, even one left running after its job. GET /serve and /health say
it (ownerCode). Every other call stays the owner's.

A plain machine (AGENTGATES_PLAIN=1, __main__.py) has no proof: its GPU is
not in confidential mode, and whoever runs the machine can read it. GET /key
says so beside the machine's two keys (attest.PlainProof), and /health says
"plain". Its https key is the one its seller handed it, whose fingerprint
Agentgates recorded when it made the machine; callers hold the door to that.
It may serve renters, who are told its host can read their questions and
pick it themselves. It runs its owner's own code like any machine, and moves
at most the data its price covers (everything in and out of it, counted by
its own network), then refuses with the reason; once its owner's code ran,
the count is read every second, and at the cap the door ends that code and
every process it left behind.

A chat whose caller closes its connection before its answer is not answered
(Train your AI session 14): it leaves the line, or the model stops answering
it at its next word, and nothing is sent back. The AI door closes its
connection the moment a renter leaves, so an owner's machine never spends
its GPU on an answer nobody can take (door/serving.py).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import agauth
from .cluster import BODY_MAX as CLUSTER_BODY_MAX
from .cluster import Cluster, ClusterError, order_in
from .files import FileError, Files
from .hub import HubError
from .jobs import OWNER_CODE_WORDS, JobError, Jobs
from . import keep as K
from .models import DataCapError, DataMeter, ModelError, Models
from . import seal as S
from .seal import SealError
from .sealed import Sealed
from .serving import CallerGone, ServeError, Serving
from .store import read_json, write_json

SKEW_S = 300
JSON_MAX = 1 << 20
CHAT_MAX = 8 << 20
GRANT_MAX = 4096


class Nonces:
    """Each signed call's nonce is taken once. Kept on disk, so a restart of
    the door inside the five minutes a signature lives does not take one
    twice."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.seen: dict[str, float] = {}
        now = time.time()
        if path.exists():
            for line in path.read_text("utf-8").splitlines():
                try:
                    nonce, at = line.split(" ", 1)
                    if now - float(at) < 2 * SKEW_S:
                        self.seen[nonce] = float(at)
                except ValueError:
                    continue
        path.parent.mkdir(parents=True, exist_ok=True)
        self._rewrite()

    def _rewrite(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text("".join(f"{n} {t}\n" for n, t in self.seen.items()), encoding="utf-8")
        os.replace(tmp, self.path)

    def take(self, nonce: str) -> bool:
        now = time.time()
        with self.lock:
            if nonce in self.seen:
                return False
            self.seen[nonce] = now
            # A full disk must not shut the owner out (a stop, a delete): the
            # nonce is kept in memory, and on disk again once there is room.
            try:
                if len(self.seen) % 500 == 0:
                    self.seen = {n: t for n, t in self.seen.items() if now - t < 2 * SKEW_S}
                    self._rewrite()
                else:
                    with self.path.open("a", encoding="utf-8") as f:
                        f.write(f"{nonce} {now}\n")
            except OSError as err:
                print(f"[door] a nonce was not written to the disk: {err}", flush=True)
            return True


def read_gpus() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0]:
            try:
                gpus.append({"name": parts[0], "memoryGb": round(int(parts[1]) / 1024)})
            except ValueError:
                gpus.append({"name": parts[0]})
    return gpus


def read_gpu_mode(gpus: list[dict]) -> dict:
    """Whether the machine's GPUs run in NVIDIA's confidential mode, asked of
    the driver (nvidia-smi conf-compute): {"cc": "on" | "off" | "unknown",
    "why"}. A machine with no GPU answers "none". "on" is said only when the
    driver says the feature is on and no developer mode is: in developer mode
    the GPU's memory can be read from outside."""
    if not gpus:
        return {"cc": "none"}
    try:
        feature = subprocess.run(["nvidia-smi", "conf-compute", "-f"], capture_output=True, text=True, timeout=20)
        devtools = subprocess.run(["nvidia-smi", "conf-compute", "-d"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as err:
        return {"cc": "unknown", "why": f"the GPU's driver could not be asked ({type(err).__name__})"}
    said = (feature.stdout or "") + (feature.stderr or "")
    dev = (devtools.stdout or "") + (devtools.stderr or "")
    if feature.returncode != 0 or "status" not in said.lower():
        return {"cc": "unknown", "why": "the GPU's driver did not say its confidential mode"}
    on = re.search(r"CC status:\s*ON\b", said, re.IGNORECASE) is not None
    if not on:
        return {"cc": "off", "why": "the GPU's confidential mode is off"}
    # "on" is said only when the driver also SAYS developer mode is off: an
    # answer that failed, or that names no developer mode, is not that.
    dev_said = re.search(r"DevTools Mode:\s*(ON|OFF)\b", dev, re.IGNORECASE)
    if devtools.returncode != 0 or dev_said is None:
        return {"cc": "unknown", "why": "the GPU's driver did not say whether it runs in developer mode"}
    if dev_said.group(1).upper() == "ON":
        return {"cc": "off", "why": "the GPU runs in developer mode"}
    return {"cc": "on"}


GPU_MODE_WORDS = ("this machine's GPU is not in confidential mode, so nothing of yours is loaded onto it: "
                  "tell us (Talk to us on agentgates.ai), and delete the machine")

GPU_CHECK_WORDS = ("this machine's GPU did not pass its check when the machine started, so the machine was given no GPU and nothing of yours is loaded: "
                   "tell us (Talk to us on agentgates.ai), and delete the machine")

GPU_WAIT_WORDS = ("this machine's GPU has not said yet that it is in confidential mode, so nothing of yours is loaded onto it: "
                  "ask again in a minute, and tell us (Talk to us on agentgates.ai) if it stays so")



# A machine's own name, as its seller made it (compute-<up to 40 letters and digits>).
MACHINE_NAME = re.compile(r"compute-[a-z0-9]{1,40}")
# A machine's app id, as its quote service and its gateway address name it.
APP_ID = re.compile(r"[0-9a-f]{40}")


class Door:
    def __init__(self, *, owner: str, data_root: Path, catalog: Path, api: str, version: str, gpus=None, trainer=None, downloader=None, machine_key=None, opened_dir=None, server=None, rent_door: str | None = None,
                 watch: str | None = None, tls_pin: str | None = None, gpu_mode=None, gpu_must_be_confidential: bool = False, starter: dict | None = None,
                 plain: bool = False, data_cap_gb: int | None = None, machine_name: str | None = None, engine: list[str] | None | str = "image",
                 hub_get=None, app_id: str | None = None, place=None):
        key = agauth.owner_key(owner)
        if key is None:
            raise SystemExit("AGENTGATES_OWNER must be the owner's wallet address")
        self.owner = key
        # Who else may read this machine's proof (GET /key), and nothing more:
        # an EVM address set by the machine's setup, never by a call.
        self.watch = None
        if watch is not None:
            watch_key = agauth.owner_key(watch)
            if watch_key is None or not agauth.EVM_ADDRESS.fullmatch(watch.strip()):
                raise SystemExit("AGENTGATES_WATCH must be an EVM address")
            if watch_key != key:
                self.watch = watch_key
        # The pin of the door's own https key, where it serves https itself.
        self.tls_pin = tls_pin
        # Where the machine's GPU must be in confidential mode before a job
        # or a model is loaded onto it (a machine with no gateway in front of
        # it); elsewhere its mode is said on /health and nothing is refused
        # for it yet.
        self.gpu_must_be_confidential = gpu_must_be_confidential
        self._gpu_mode = gpu_mode
        # On the machine system of this repository: what its starter found
        # when the machine started ({"gpu": {"ok", "why", ...}}); None on
        # every other machine.
        self.starter = starter if isinstance(starter, dict) else None
        # The AI door that asks for renters (an EVM address), or None: a
        # training machine. Set by the machine's setup, never by a call.
        self.rent = None
        if rent_door is not None:
            door_key = agauth.owner_key(rent_door)
            if door_key is None or not agauth.EVM_ADDRESS.fullmatch(rent_door.strip()):
                raise SystemExit("AGENTGATES_RENT_DOOR must be the AI door's EVM address")
            if door_key == key:
                raise SystemExit("AGENTGATES_RENT_DOOR is the AI door's address, never the owner's")
            self.rent = door_key
        # A plain machine (no confidential mode, sold as such): no proof, no
        # code of the owner's, and the data it moves capped. It may serve
        # renters: they are told its host can read their questions, and pick
        # it themselves.
        self.plain = bool(plain)
        if self.plain and self.gpu_must_be_confidential:
            raise SystemExit("a plain machine's GPU is not in confidential mode, and nothing is refused for it")
        # This machine's own name, as its seller made it (AGENTGATES_MACHINE_NAME):
        # every call the AI door signs for it names it (`for=` under the
        # signature), and one named for another machine is refused, so a call
        # this machine's host saw is answered nowhere else. None: not checked.
        self.machine_name = None
        if machine_name is not None:
            if not MACHINE_NAME.fullmatch(machine_name):
                raise SystemExit("AGENTGATES_MACHINE_NAME is the machine's own name, compute- and up to 40 letters and digits")
            self.machine_name = machine_name
        # What an owner's call is signed for (`for=` under its signature, Train
        # your AI session 21): the pin of the door's own https key where it
        # serves https itself, else the machine's app id where a quote service
        # names it (a machine behind its provider's gateway). A call signed for
        # another machine, or for none, is refused before its nonce is taken,
        # so a call one machine's host saw is answered on no other machine of
        # the same owner. A door that knows neither (one run by hand) checks
        # nothing.
        self._app_id = None
        if app_id is not None:
            app_id = app_id.strip().lower().removeprefix("0x")
            if not APP_ID.fullmatch(app_id):
                raise SystemExit("an app id is 40 hex digits")
            self._app_id = app_id
        self._dstack_socket = os.environ.get("AGENTGATES_DSTACK_SOCKET", S.DSTACK_SOCKET)
        self._app_id_from_service = self._app_id is None and tls_pin is None and os.path.exists(self._dstack_socket)
        self._app_id_lock = threading.Lock()
        self._app_id_asked = 0.0
        self.root = data_root
        self.version = version
        self.api = api.rstrip("/")
        self.gpus = read_gpus() if gpus is None else gpus
        self._gpu_mode_at = time.time()
        self._gpu_mode_reading = threading.Lock()
        # A test's own readers; the door's are the driver's.
        self._read_gpus = read_gpus
        self._read_gpu_mode = read_gpu_mode
        if self._gpu_mode is None:
            self._gpu_mode = read_gpu_mode(self.gpus)
        self.nonces = Nonces(data_root / "door" / "nonces.log")
        self.grant_path = data_root / "door" / "grant.json"
        self.store_grant_path = data_root / "door" / "store-grant.json"
        self.keep_path = data_root / "door" / "keep.json"
        self.keep_lock = threading.Lock()
        kwargs = {"downloader": downloader} if downloader else {}
        self.models = Models(catalog, data_root / "models", hub_get=hub_get, **kwargs)
        self.meter = None
        # (A cluster's machines have none unless their seller names one: its
        # price covers their data, most of it what they send each other.)
        if self.plain and not (place is not None and data_cap_gb is None):
            if not isinstance(data_cap_gb, int) or data_cap_gb < 1:
                raise SystemExit("a plain machine moves at most the data its price covers: give it a cap in whole GB")
            self.meter = DataMeter(data_cap_gb * 1_000_000_000, data_root / "door" / "data-used.json")
            self.models.meter = self.meter
            # Read every half minute too, so what a job moves on its own is
            # kept on the disk before a restart of the container could lose it.
            threading.Thread(target=self._keep_meter, name="data-meter", daemon=True).start()
        self.files = Files(data_root / "files")
        # On a plain machine an opened model goes to its disk: its memory is
        # no more private than its disk there, and a container's shared memory
        # may be too small to hold a model.
        if self.plain and opened_dir is None:
            opened_dir = data_root / "opened-files"
        self.sealed = Sealed(data_root, self.owner, machine_key, opened_dir)
        # A machine trains or serves, one at a time: both look at the other
        # under this lock before they start.
        self.gate = threading.Lock()
        self.jobs = Jobs(data_root / "jobs", self.models, self.files, api=self.api, grant=self.grant_header, gpus=self.gpus, trainer=trainer, version=version, sealed=self.sealed, owner=self.owner, gate=self.gate)
        self.serving = Serving(data_root, self.models, self.jobs, self.sealed, gpus=self.gpus, gate=self.gate, worker=server, version=version, rent=self.rent is not None, engine=engine)
        self.jobs.serving = self.serving.busy
        # The first machine of a cluster (cluster.py): the others join it here.
        self.cluster = Cluster(place, data_root, version) if place is not None else None
        self.jobs.cluster = self.cluster
        self.jobs.after_seal = lambda job_id, model, base: self.store_model(model, job=job_id, base=base, quiet=True)
        self.jobs.to_store = self.to_store
        self.jobs.plain = self.plain
        self.jobs.rent = self.rent is not None
        self.jobs.owner_code_path = data_root / "door" / "owner-code.json"

    # ── the grant ───────────────────────────────────────────────────────────

    def grant(self) -> dict | None:
        g = read_json(self.grant_path)
        if not g or g.get("until", 0) <= time.time():
            return None
        return g

    def grant_header(self) -> str | None:
        g = self.grant()
        return g["header"] if g else None

    def put_grant(self, body: bytes) -> dict:
        text = body.decode("ascii", "replace").strip()
        if len(text) > GRANT_MAX:
            raise JobError("a data grant is a short signed text", code="bad_grant")
        try:
            claims = json.loads(base64.b64decode(text, validate=True).decode("utf-8"))
        except Exception:
            raise JobError("the data grant does not parse: the CLI makes it (agentgates train start)", code="bad_grant")
        if not isinstance(claims, dict) or agauth.owner_key(str(claims.get("address", ""))) != self.owner:
            raise JobError("the data grant is not the owner's", code="bad_grant")
        until = claims.get("until")
        if not isinstance(until, int) or until <= time.time():
            raise JobError("the data grant is over: the CLI makes a new one", code="bad_grant")
        write_json(self.grant_path, {"header": text, "until": until, "machine": claims.get("machine")})
        return {"until": until, "machine": claims.get("machine")}

    # ── Agentgates' storage (keep.py) ───────────────────────────────────────

    def store_grant(self) -> dict | None:
        g = read_json(self.store_grant_path)
        if not g or g.get("until", 0) <= time.time():
            return None
        return g

    def put_store_grant(self, body: bytes) -> dict:
        text = body.decode("ascii", "replace").strip()
        if len(text) > GRANT_MAX:
            raise JobError("a store grant is a short signed text", code="bad_grant")
        try:
            claims = json.loads(base64.b64decode(text, validate=True).decode("utf-8"))
        except Exception:
            raise JobError("the store grant does not parse: the CLI makes it (agentgates train start)", code="bad_grant")
        if not isinstance(claims, dict) or agauth.owner_key(str(claims.get("address", ""))) != self.owner:
            raise JobError("the store grant is not the owner's", code="bad_grant")
        until = claims.get("until")
        if not isinstance(until, int) or until <= time.time():
            raise JobError("the store grant is over: the CLI makes a new one", code="bad_grant")
        write_json(self.store_grant_path, {"header": text, "until": until, "machine": claims.get("machine")})
        return {"until": until, "machine": claims.get("machine")}

    def keep_states(self) -> dict:
        return read_json(self.keep_path, {}) or {}

    def keep_state(self, model: str) -> dict | None:
        return self.keep_states().get(model)

    def _set_keep(self, model: str, **fields) -> dict:
        with self.keep_lock:
            states = self.keep_states()
            cur = {**(states.get(model) or {}), **fields, "model": model, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            states[model] = cur
            write_json(self.keep_path, states)
            return cur

    def to_store(self) -> int | None:
        """How many bytes of the models being stored are still to be sent, or
        None where this machine holds no store grant and stores none."""
        if self.store_grant() is None:
            return None
        return sum(max(0, int(s.get("total") or 0) - int(s.get("sent") or 0)) for m, s in self.keep_states().items()
                   if s.get("state") == "storing" and self._keep_running(m))

    def _keep_running(self, model: str) -> bool:
        s = self.keep_state(model)
        return bool(s) and s.get("state") in ("storing", "fetching") and s.get("pid") == os.getpid() and s.get("thread") in {t.name for t in threading.enumerate()}

    def store_model(self, model: str, *, job: str | None = None, base: str | None = None, quiet: bool = False) -> dict:
        """Sends a sealed model held whole here to Agentgates' storage, in
        the background. Its state is GET /keep/<model>."""
        g = self.store_grant()
        if g is None:
            if quiet:
                return {}
            raise JobError("this machine holds no store grant: the CLI gives it one (agentgates train start, agentgates train store)", 409, "no_store_grant")
        folder = self.sealed.folder(model)
        manifest = S.read_manifest(folder)
        summary = self.sealed.summary(manifest, folder)
        if not summary.get("complete"):
            raise JobError(f"model {model} is not whole on this machine: it lacks {len(summary.get('missing') or [])} files", 409, "not_whole")
        if self._keep_running(model):
            return self.keep_state(model)
        name = f"store-{model}"
        state = self._set_keep(model, state="storing", sent=0, total=summary.get("sealedBytes"), pid=os.getpid(), thread=name, error=None, code=None)

        def run() -> None:
            try:
                stored = K.store(self.api, g["header"], folder, manifest, job=job, base=base, progress=lambda sent, total: self._set_keep(model, sent=sent, total=total))
                self._set_keep(model, state="stored", keptUntil=stored.get("keptUntil"), storedAt=stored.get("storedAt"), error=None, code=None)
            except Exception as err:  # noqa: BLE001 - said in its state
                self._set_keep(model, state="failed", error=str(err)[:300], code=getattr(err, "code", "store_failed"))

        threading.Thread(target=run, name=name, daemon=True).start()
        return state

    def fetch_model(self, model: str) -> dict:
        """Takes a stored model from Agentgates' storage onto this machine, in
        the background: its manifest first, each file checked as it lands.
        Its state is GET /keep/<model>; once it is fetched, the owner's
        computer grants it as any model here."""
        g = self.store_grant()
        if g is None:
            raise JobError("this machine holds no store grant: the CLI gives it one", 409, "no_store_grant")
        if not S.MODEL_ID.fullmatch(model or ""):
            raise JobError(f'"{str(model)[:40]}" is not an encrypted model id (m_ and 20 hex)', 404, "unknown_model")
        if self.serving.busy() == model:
            raise JobError(f"{model} is served: it is here already", 409, "serving")
        if self._keep_running(model):
            return self.keep_state(model)
        name = f"fetch-{model}"
        state = self._set_keep(model, state="fetching", got=0, total=None, pid=os.getpid(), thread=name, error=None, code=None)

        def keep_file(m: str, file: str, stream, length: int, sha256: str) -> None:
            if self.meter is not None:
                self.meter.fits(length)
            self.sealed.put(m, file, stream, length, sha256)

        def have(m: str, file: str, length: int, sha256: str) -> bool:
            # A file kept here was checked against its manifest as it landed
            # (sealed.py put writes it whole, then names it).
            folder = self.sealed.folder(m)
            try:
                entry = next((x for x in S.read_manifest(folder)["files"] if x["sealed"] == file), None)
                return entry is not None and entry["sha256"] == sha256 and entry["sealedBytes"] == length and (folder / file).stat().st_size == length
            except (OSError, ValueError, KeyError, TypeError):
                return False

        def run() -> None:
            try:
                got = K.fetch(self.api, g["header"], model, keep_file, held=have, progress=lambda got, total: self._set_keep(model, got=got, total=total))
                self._set_keep(model, state="fetched", files=got["files"], total=got["bytes"], error=None, code=None)
            except Exception as err:  # noqa: BLE001 - said in its state
                self._set_keep(model, state="failed", error=str(err)[:300], code=getattr(err, "code", "fetch_failed"))

        threading.Thread(target=run, name=name, daemon=True).start()
        return state

    def seal_health(self) -> dict:
        """Whether this machine can prove its seal key: the quote service
        answered (true), did not (false, and why), or is still asked (null).
        Open, so the sweep that watches training machines tells the founder
        when a machine cannot be granted a sealed model; it never waits on
        the quote service."""
        try:
            return self.sealed.machine_key().health()
        except SealError as err:
            return {"quote": False, "why": str(err)[:200]}

    def own_names(self) -> set[str] | None:
        """What an owner's call may be signed for: this door's https key's pin
        where it serves https itself, else its app id; an empty set where it
        knows neither; None while the quote service has not said the app id
        (asked again at most every five seconds)."""
        if self.tls_pin is not None:
            return {self.tls_pin}
        if self._app_id is not None:
            return {self._app_id}
        if not self._app_id_from_service:
            return set()
        with self._app_id_lock:
            if self._app_id is None and time.time() - self._app_id_asked >= 5:
                self._app_id_asked = time.time()
                try:
                    info = S.dstack_call("/Info", {}, self._dstack_socket)
                    app = str(info.get("app_id") or "").strip().lower().removeprefix("0x")
                    if APP_ID.fullmatch(app):
                        self._app_id = app
                    else:
                        print(f"[door] the quote service names no app id: {app[:60]!r}", flush=True)
                except (OSError, ValueError, SealError) as err:
                    print(f"[door] the quote service did not say this machine's app id: {err}", flush=True)
            return {self._app_id} if self._app_id is not None else None

    def gpu_mode(self) -> dict:
        """The GPU's confidential mode as it was last read. While it is not
        known it is read again, at most once a minute, in a thread of its
        own: no call waits on the driver, the open health check least of all
        (its caller gives it a few seconds). Where the GPU must be
        confidential, a machine that listed no GPU when its door started is
        read again the same way: its driver may have come up since, and a
        job could then reach a GPU nobody checked."""
        cc = self._gpu_mode.get("cc")
        stale = cc == "unknown" or (cc == "none" and self.gpu_must_be_confidential)
        if stale and time.time() - self._gpu_mode_at >= 60 and self._gpu_mode_reading.acquire(blocking=False):
            self._gpu_mode_at = time.time()
            threading.Thread(target=self._reread_gpu_mode, name="gpu-mode", daemon=True).start()
        return self._gpu_mode

    def _reread_gpu_mode(self) -> None:
        try:
            if not self.gpus:
                self.gpus = self._read_gpus()
            self._gpu_mode = self._read_gpu_mode(self.gpus)
        except Exception as err:  # never takes the door down
            self._gpu_mode = {"cc": "unknown", "why": f"the GPU's driver could not be asked ({type(err).__name__})"}
        finally:
            self._gpu_mode_at = time.time()
            self._gpu_mode_reading.release()

    def gpu_refusal(self) -> str | None:
        """Why nothing may be loaded onto this machine's GPU, or None. Where
        the GPU must be confidential, only a driver that says so lets
        anything on: a mode not read yet, or a machine that lists no GPU, is
        not that."""
        if not self.gpu_must_be_confidential:
            return None
        if self.gpu_check() is not None and not self.gpu_check()["ok"]:
            return GPU_CHECK_WORDS
        cc = self.gpu_mode().get("cc")
        if cc == "on":
            return None
        return GPU_MODE_WORDS if cc == "off" else GPU_WAIT_WORDS

    def gpu_check(self) -> dict | None:
        """The starter's check of the GPUs before this image started:
        {"ok", "why"}; None on a machine with no starter. A machine whose
        check did not pass was given no GPU at all."""
        gpu = (self.starter or {}).get("gpu")
        if not isinstance(gpu, dict):
            return None if self.starter is None else {"ok": False, "why": "the machine's starter did not say what its check of the GPUs found"}
        return {"ok": gpu.get("ok") is True, "why": str(gpu.get("why") or "")[:300] or None}

    # ── status ──────────────────────────────────────────────────────────────

    def _keep_meter(self) -> None:
        """Keeps the plain machine's data count on its disk; once its owner's
        code ran, reads it every second and ends that code at the cap."""
        waited = 0.0
        while True:
            time.sleep(1)
            waited += 1
            meter = self.meter
            if meter is None:
                return
            code = self.jobs.owner_code() is not None
            if not code and waited < 30:
                continue
            waited = 0.0
            try:
                meter.sync()
                if code and meter.over():
                    self.end_owner_code(meter.words())
            except Exception as err:  # a failed read or write is tried again next time
                print(f"data meter: {err}", flush=True)

    @staticmethod
    def _other_processes() -> list[int]:
        """The processes of this machine's own container, read from /proc;
        none where the door does not run in a process space of its own (its
        first process is a machine's init), so nothing outside the container
        is ever ended."""
        proc = Path("/proc")
        try:
            first = (proc / "1" / "comm").read_text().strip()
        except OSError:
            return []
        if first in ("systemd", "init", "launchd") and os.getpid() != 1:
            return []
        return [int(e.name) for e in proc.iterdir() if e.name.isdigit()]

    @staticmethod
    def _end_process(pid: int) -> None:
        os.kill(pid, signal.SIGKILL)

    def end_owner_code(self, why: str) -> int:
        """At a plain machine's data cap, after its owner's code ran: the job
        running is stopped, and every process in the machine but the door's
        own and the model it serves is ended (a program its owner's code left
        running could go on moving data). Answers how many were ended."""
        job = self.jobs.running_id()
        if job is not None:
            self.jobs.stop_for(job, why)
        keep = {os.getpid(), 1}
        served = self.serving.proc
        served_group = None
        if served is not None and served.poll() is None:
            try:
                served_group = os.getpgid(served.pid)
            except ProcessLookupError:
                served_group = None
        ended = 0
        for pid in self._other_processes():
            if pid in keep:
                continue
            try:
                if served_group is not None and os.getpgid(pid) == served_group:
                    continue
                self._end_process(pid)
                ended += 1
            except (ProcessLookupError, PermissionError):
                continue
        if ended:
            print(f"data cap: ended {ended} process{'es' if ended != 1 else ''} the owner's code left", flush=True)
        return ended

    def status(self) -> dict:
        usage = shutil.disk_usage(self.root)
        g = self.grant()
        sg = self.store_grant()
        current = self.jobs.current()
        return {
            "version": self.version,
            "owner": self.owner,
            "gpus": self.gpus,
            "disk": {"freeGb": round(usage.free / 1e9, 1), "totalGb": round(usage.total / 1e9, 1)},
            "job": current,
            "serving": self.serving.state(),
            "grant": {"until": g["until"], "machine": g.get("machine")} if g else None,
            "storeGrant": {"until": sg["until"], "machine": sg.get("machine")} if sg else None,
            "rent": {"door": self.rent} if self.rent else None,
            "gpuMode": self.gpu_mode(),
            **({"plain": True, "data": self.meter.state()} if self.meter is not None else {}),
            **({"gpuCheck": self.gpu_check()} if self.gpu_check() is not None else {}),
            **({"cluster": self.cluster.state(self.gpus)} if self.cluster is not None else {}),
        }


class Handler(BaseHTTPRequestHandler):
    door: Door = None  # set by serve()
    server_version = "agentgates-train"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    # A connection silent this long is closed (a slow upload sends on).
    timeout = 120

    def log_message(self, fmt, *args):  # one line a call, no headers, no query
        if os.environ.get("AGENTGATES_DOOR_QUIET") != "1":
            print(f"[door] {self.command} {urlsplit(self.path).path} {args[1] if len(args) > 1 else ''}", flush=True)

    # ── answers ─────────────────────────────────────────────────────────────

    def send_json(self, status: int, body) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path: Path) -> None:
        """A file of the owner's, streamed, with its sha256 in a header the
        CLI checks (computed once and kept beside it)."""
        size = path.stat().st_size
        if self.door.meter is not None:
            self.door.meter.fits(size)
        mark = path.with_name("." + path.name + ".sha256")
        if mark.exists() and mark.stat().st_mtime >= path.stat().st_mtime:
            digest = mark.read_text().strip()
        else:
            h = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    h.update(chunk)
            digest = h.hexdigest()
            try:
                mark.write_text(digest)
            except OSError:
                pass
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.send_header("X-Content-Sha256", digest)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as f:
            shutil.copyfileobj(f, self.wfile, 8 << 20)

    def refuse(self, status: int, words: str, code: str) -> None:
        self.close_connection = True
        self.send_json(status, {"error": words, "code": code})

    def caller_gone(self) -> bool:
        """Whether the caller has closed its connection (sent its end, or a
        reset) while its call waits. Read from the socket's state, never by
        reading from it: nothing the caller sent is taken. Behind a
        provider's gateway the gateway passes a caller's end on to the
        machine as its own; where the door serves its own https, the
        caller's end reaches it directly."""
        try:
            fd = self.connection.fileno()
        except (OSError, ValueError):
            return True
        if fd < 0:
            return True
        rdhup = getattr(select, "POLLRDHUP", 0)
        poller = select.poll()
        # Linux says the caller's end itself (POLLRDHUP), even with bytes
        # still unread before it (a TLS closing alert). Elsewhere a read that
        # would find nothing is the end.
        poller.register(fd, select.POLLHUP | select.POLLERR | (rdhup or select.POLLIN))
        try:
            events = poller.poll(0)
        except OSError:
            return False
        for _, ev in events:
            if ev & (select.POLLHUP | select.POLLERR | select.POLLNVAL | rdhup):
                return True
            if ev & select.POLLIN:
                return self._nothing_left_to_read(fd)
        return False

    def _nothing_left_to_read(self, fd: int) -> bool:
        """Where the system cannot say a caller's end (no POLLRDHUP): a look at
        the bytes waiting, taking none, on a copy of the socket."""
        # A copy of the descriptor shares the socket's flags: they are left as
        # they are, and the look never waits (MSG_DONTWAIT).
        try:
            with socket.socket(fileno=os.dup(fd)) as raw:
                return raw.recv(1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)) == b""
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True

    # ── the owner's signature ───────────────────────────────────────────────

    def signed(self, door_ok: bool = False, watch_ok: bool = False) -> str | None:
        """Who signed this call: "owner", "door" (Agentgates' AI door, asking
        for a renter) where `door_ok`, or "watch" (the watcher the machine's
        setup names) where `watch_ok`; None once refused."""
        claims = agauth.decode_header(self.headers.get("X-Wallet-Auth"))
        if claims is None:
            self.refuse(401, "sign this call with the owner's wallet (X-Wallet-Auth): agentgates train does it", "signature_required")
            return None
        who = agauth.owner_key(claims["address"])
        if who == self.door.owner:
            signer = "owner"
        elif door_ok and self.door.rent is not None and who == self.door.rent:
            signer = "door"
        elif watch_ok and who is not None and (who == self.door.watch or (self.door.tls_pin is not None and self.door.rent is not None and who == self.door.rent)):
            # The watcher the setup names; and, where the door serves its own
            # https, the AI door of a machine that serves renters: it checks
            # this proof before it sends a renter's chat here. Behind a
            # provider's gateway the AI door reads no proof, as before.
            signer = "watch"
        else:
            self.refuse(403, "this machine answers only its owner's wallet", "not_owner")
            return None
        if abs(time.time() - claims["timestamp"]) > SKEW_S:
            self.refuse(401, "the signature's time is more than five minutes off: check this computer's clock", "stale_signature")
            return None
        if not agauth.signature_holds(claims, self.command, self.path):
            self.refuse(401, "the signature does not hold for this call", "bad_signature")
            return None
        # A call names the machine it is for at most once, and holds no
        # fragment: a path the caller was handed (a job id, a file name) that
        # carried a name of its own, or a "#" that hides the name added after
        # it, names no machine twice here (the second model's review of
        # session 21, finding 1).
        named = parse_qs(urlsplit(self.path).query).get("for") or []
        if "#" in self.path or len(named) > 1:
            self.refuse(400, "this call names its machine more than once, or holds a #: nothing in it was done", "bad_machine_name")
            return None
        named_for = named[0] if named else None
        # An owner's call names the machine it is for, under its signature:
        # one named for another machine is refused before its nonce is taken,
        # so a call another machine's host saw is spent there alone. One that
        # names none is a CLI from before train 0.11.0, answered as before
        # (its owner's calls are as open to a replay as they were; a newer
        # CLI's name cannot be taken off a call it signed).
        if signer == "owner" and named_for is not None:
            names = self.door.own_names()
            if names is None:
                self.refuse(503, "this machine has not read its own name from its quote service yet: ask again in a minute", "machine_name_unknown")
                return None
            if names and named_for not in names:
                self.refuse(403, "this call is signed for another machine", "wrong_machine")
                return None
        # A call of the AI door names the machine it is for, under its
        # signature: one named for another machine is refused before its nonce
        # is taken, so its host cannot spend it here.
        if self.door.machine_name is not None and self.door.rent is not None and who == self.door.rent:
            if named_for != self.door.machine_name:
                self.refuse(403, "this call is signed for another machine", "wrong_machine")
                return None
        # The https key the caller says it sees, under its signature: another
        # key than this door's means something stands in between.
        named = (parse_qs(urlsplit(self.path).query).get("tls") or [None])[0]
        if named is not None and self.door.tls_pin is not None and named != self.door.tls_pin:
            self.refuse(421, "this call names another https key than this machine's: something stands between you and it", "wrong_tls_key")
            return None
        if not self.door.nonces.take(claims["nonce"]):
            self.refuse(401, "this signature was used already: sign each call once", "nonce_used")
            return None
        return signer

    def body_hash(self) -> str | None:
        return (parse_qs(urlsplit(self.path).query).get("sha256") or [None])[0]

    def read_json_body(self, limit: int = JSON_MAX):
        length = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("Transfer-Encoding"):
            raise JobError("send the body with a Content-Length", 411, "length_required")
        if length > limit:
            raise JobError(f"the body is over {limit >> 20} MB", 413, "too_large")
        body = self.rfile.read(length) if length else b""
        self.body_read = True
        named = self.body_hash()
        if named != hashlib.sha256(body).hexdigest():
            raise JobError("the call's sha256 query must name its body's hash", code="sha256_mismatch")
        return body

    # ── routes ──────────────────────────────────────────────────────────────

    def route(self, method: str) -> None:
        self.body_read = False
        try:
            self._route(method)
        except (BrokenPipeError, ConnectionResetError):
            # The caller left as its answer was written: nothing more is
            # sent, and no trace is printed for it (second review of
            # session 14).
            self.close_connection = True
            self.log_message('"%s" %s %s', getattr(self, "requestline", ""), "left", "-")
        finally:
            # A body this call did not read would be read as the next call on
            # the same connection: close it instead. A chunked body is never
            # read here.
            if self.headers.get("Transfer-Encoding") or (not self.body_read and int(self.headers.get("Content-Length") or 0) > 0):
                self.close_connection = True

    def _route(self, method: str) -> None:
        parts = urlsplit(self.path)
        path = parts.path
        query = parse_qs(parts.query)
        if method == "GET" and path in ("/", "/health"):
            self.send_json(200, {"ok": True, "name": "Agentgates training machine", "version": self.door.version, "rent": self.door.rent is not None,
                                 "seal": self.door.seal_health(), "serve": self.door.serving.health(), "job": self.door.jobs.health(),
                                 "gpuMode": self.door.gpu_mode().get("cc"),
                                 **({"plain": True} if self.door.plain else {}),
                                 **({"ownerCode": True} if self.door.jobs.owner_code() is not None else {}),
                                 **({"gpuCheck": self.door.gpu_check()} if self.door.gpu_check() is not None else {}),
                                 **({"cluster": self.door.cluster.health()} if self.door.cluster is not None else {})})
            return
        seg = [s for s in path.split("/") if s]
        if seg[:1] == ["cluster"] and self.door.cluster is not None:
            return self.cluster_route(method, seg)
        # On a machine that serves renters, the AI door asks the chat and
        # reads what is served; every other call is the owner's alone.
        door_ok = (method == "POST" and seg == ["v1", "chat", "completions"]) or (method == "GET" and seg == ["serve"])
        # The machine's proof is also the watcher's to read (and, on a
        # machine that serves renters, the AI door's, which sends them here).
        proof_call = method == "GET" and seg == ["key"]
        signer = self.signed(door_ok, watch_ok=proof_call)
        if signer is None:
            return
        d = self.door
        if proof_call and d.tls_pin is not None and "tls" not in query:
            return self.refuse(400, "name the https key your connection sees (tls=<pin>) when you ask this machine for its proof", "tls_key_required")
        # Nothing is loaded onto a GPU that is not in confidential mode, where
        # the door holds that line: a job, a model served, a model opened.
        loads = (method == "POST" and (seg == ["jobs"] or seg == ["serve"] or (len(seg) == 3 and seg[0] == "sealed" and seg[2] == "open")))
        if loads and d.gpu_refusal() is not None:
            return self.refuse(409, d.gpu_refusal(), "gpu_not_confidential")
        # A plain machine past the data its price covers: only its state, its
        # lists, a job's log, a stop and a delete still answer.
        if d.meter is not None and not self.small_call(method, seg) and d.meter.over():
            return self.refuse(409, d.meter.words(), "data_cap")
        try:
            if method == "GET" and seg == ["status"]:
                return self.send_json(200, d.status())
            if method == "GET" and seg == ["models"]:
                return self.send_json(200, {"models": d.models.public()})
            if method == "POST" and len(seg) in (3, 4) and seg[0] == "models" and seg[-1] == "fetch":
                # A listed model's id, or <org>/<name>@<revision>: any open
                # model on Hugging Face, read from its API first.
                model = "/".join(seg[1:-1])
                try:
                    d.models.resolve(model)
                except HubError as err:
                    return self.refuse(err.status, str(err), err.code)
                return self.send_json(202, {"model": model, **d.models.fetch(model)})
            if seg and seg[0] == "files":
                return self.files_route(method, seg)
            if method == "PUT" and seg == ["grant"]:
                return self.send_json(200, d.put_grant(self.read_json_body()))
            if method == "PUT" and seg == ["store-grant"]:
                return self.send_json(200, {"storeGrant": d.put_store_grant(self.read_json_body())})
            if method == "GET" and seg == ["keep"]:
                return self.send_json(200, {"keep": list(d.keep_states().values())})
            if method == "GET" and len(seg) == 2 and seg[0] == "keep":
                kept = d.keep_state(seg[1])
                if kept is None:
                    return self.refuse(404, f"nothing of {seg[1][:40]} was sent to storage or taken from it here", "unknown_model")
                return self.send_json(200, {"keep": kept})
            if method == "POST" and seg == ["jobs"]:
                return self.send_json(201, {"job": d.jobs.start(self.json_of(self.read_json_body()))})
            if method == "POST" and seg == ["jobs", "check"]:
                return self.send_json(200, {"ok": True, "job": d.jobs.check(self.json_of(self.read_json_body()))})
            if method == "GET" and seg == ["jobs"]:
                return self.send_json(200, {"jobs": d.jobs.list(), "running": d.jobs.current()})
            if method == "GET" and seg == ["key"]:
                return self.send_json(200, {"key": d.sealed.published_key()})
            if seg and seg[0] == "sealed":
                return self.sealed_route(method, seg)
            if seg and seg[0] == "opened":
                return self.opened_route(method, seg)
            if seg and seg[0] == "serve":
                return self.serve_route(method, seg, query)
            if method == "POST" and seg == ["v1", "chat", "completions"]:
                if signer == "door" and d.jobs.owner_code() is not None:
                    return self.refuse(409, OWNER_CODE_WORDS, "owner_code")
                return self.send_json(200, d.serving.chat(self.json_of(self.read_json_body(CHAT_MAX)), renter=signer == "door", gone=self.caller_gone))
            if len(seg) >= 2 and seg[0] == "jobs":
                job_id = seg[1]
                if method == "GET" and len(seg) == 2:
                    return self.send_json(200, {"job": d.jobs.get(job_id)})
                if method == "GET" and seg[2:] == ["logs"]:
                    start = int((query.get("from") or ["0"])[0])
                    limit = int((query.get("max") or [str(64 << 10)])[0])
                    return self.send_json(200, d.jobs.logs(job_id, start, limit))
                if method == "POST" and seg[2:] == ["stop"]:
                    return self.send_json(200, {"job": d.jobs.stop(job_id)})
                if method == "POST" and seg[2:] == ["seal"]:
                    return self.send_json(202, {"job": d.jobs.seal(job_id, self.json_of(self.read_json_body()))})
                if method == "GET" and seg[2:] == ["outputs"]:
                    return self.send_json(200, {"outputs": d.jobs.outputs(job_id)})
                if method == "DELETE" and seg[2:] == ["outputs"]:
                    if d.serving.busy() == job_id:
                        return self.refuse(409, f"{job_id}'s model is served: stop serving it first (DELETE /serve)", "serving")
                    return self.send_json(200, {"job": job_id, "deleted": d.jobs.forget(job_id)})
                if method == "GET" and len(seg) >= 4 and seg[2] == "outputs":
                    return self.send_file(d.jobs.output_file(job_id, "/".join(unquote(s) for s in seg[3:])))
            self.refuse(404, f"no door {method} {path}", "not_found")
        except CallerGone:
            # Nobody is there: nothing is sent, and the connection ends.
            self.close_connection = True
            self.log_message('"%s" %s %s', self.requestline, "left", "-")
        except (JobError, FileError, SealError, ServeError) as err:
            self.refuse(err.status, str(err), err.code)
        except DataCapError as err:
            self.refuse(err.status, str(err), err.code)
        except ModelError as err:
            self.refuse(404, str(err), "unknown_base")
        except ValueError:
            self.refuse(400, "a number in the query does not parse", "bad_query")

    def cluster_route(self, method: str, seg: list[str]) -> None:
        """The cluster's other machines, each call under the cluster's key,
        never the owner's signature: what to do next, and the files of it."""
        c = self.door.cluster
        length = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("Transfer-Encoding") or length > CLUSTER_BODY_MAX:
            return self.refuse(413, "a call of the cluster's is a short one", "too_large")
        body = self.rfile.read(length) if length else b""
        self.body_read = True
        if not c.admits(method, self.path, self.headers.get("X-Cluster-Auth"), body):
            return self.refuse(401, "this call does not carry this cluster's key", "not_this_cluster")
        try:
            if method == "POST" and seg == ["cluster", "next"]:
                return self.send_json(200, c.next(self.json_of(body)))
            if method == "GET" and seg == ["cluster", "file"]:
                path, size = c.file(*order_in(self.path))
                with path.open("rb") as f:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    shutil.copyfileobj(f, self.wfile, 8 << 20)
                return
        except (ClusterError, JobError, OSError) as err:
            return self.refuse(409, str(err), "cluster")
        return self.refuse(404, "a cluster's calls: POST /cluster/next, GET /cluster/file", "not_found")

    @staticmethod
    def small_call(method: str, seg: list[str]) -> bool:
        """A call that moves next to nothing: a read of a state or a list,
        a job's log, a job's stop, a delete. A file sent back, a file or
        model taken in, a fetch, a job started, a model served or a chat
        answered moves data."""
        if method == "DELETE":
            return True
        if method == "POST":
            return len(seg) == 3 and seg[0] == "jobs" and seg[2] == "stop"
        if method != "GET":
            return False
        if seg[:1] == ["jobs"] and len(seg) >= 4 and seg[2] == "outputs":
            return False
        if seg[:1] == ["sealed"] and len(seg) == 3:
            return False
        return True

    def json_of(self, body: bytes):
        try:
            return json.loads(body.decode("utf-8"))
        except ValueError:
            raise JobError("the body is not JSON", code="bad_json")

    def files_route(self, method: str, seg: list[str]) -> None:
        d = self.door
        if method == "GET" and seg == ["files"]:
            return self.send_json(200, {"files": d.files.list()})
        if len(seg) != 2:
            return self.refuse(404, "files are flat: /files/<name>", "not_found")
        name = seg[1]
        if method == "PUT":
            if self.headers.get("Transfer-Encoding"):
                return self.refuse(411, "send the file with a Content-Length", "length_required")
            length = int(self.headers.get("Content-Length") or 0)
            if d.meter is not None:
                d.meter.fits(length)
            kept = d.files.put(name, self.rfile, length, self.body_hash() or "")
            self.body_read = True
            return self.send_json(201, {"file": kept})
        if method == "GET":
            info = d.files.info(name)
            return self.send_json(200, {"file": info}) if info else self.refuse(404, f'no file "{name}"', "unknown_file")
        if method == "DELETE":
            if d.jobs.current() is not None:
                job = d.jobs.get(d.jobs.current())
                if name in (job.get("data") or []) or name == (job.get("code") or {}).get("file"):
                    return self.refuse(409, f"job {job['id']} is using {name}", "in_use")
            return self.send_json(200, {"deleted": d.files.delete(name)})
        return self.refuse(405, f"{method} is not a files call", "not_found")

    def sealed_route(self, method: str, seg: list[str]) -> None:
        d = self.door
        if method == "GET" and seg == ["sealed"]:
            return self.send_json(200, {"sealed": d.sealed.list()})
        if len(seg) == 2 and method == "GET":
            folder = d.sealed.folder(seg[1])
            return self.send_json(200, {"sealed": d.sealed.summary(S.read_manifest(folder), folder)})
        # The model served (or being made ready) is never replaced, deleted or
        # opened anew under its name: its listing's fingerprint is taken when
        # serving starts, and an adapter's files are read minutes later (a
        # second model's review of session 18, finding 4).
        if len(seg) >= 2 and method in ("DELETE", "PUT", "POST") and d.serving.holds(seg[1]) and seg[2:] not in (["store"],):
            return self.refuse(409, f"{seg[1]} is served: stop serving it first (DELETE /serve)", "serving")
        if len(seg) == 2 and method == "DELETE":
            return self.send_json(200, {"deleted": d.sealed.delete(seg[1])})
        if len(seg) == 3 and method == "POST" and seg[2] == "open":
            return self.send_json(202, {"opened": d.sealed.open(seg[1], self.json_of(self.read_json_body()), lambda m: d.serving.holds(m) or d.jobs.reads(m) is not None)})
        if len(seg) == 3 and method == "POST" and seg[2] == "store":
            return self.send_json(202, {"keep": d.store_model(seg[1])})
        if len(seg) == 3 and method == "POST" and seg[2] == "fetch":
            return self.send_json(202, {"keep": d.fetch_model(seg[1])})
        if len(seg) == 3 and method == "GET":
            return self.send_file(d.sealed.file_path(seg[1], seg[2]))
        if len(seg) == 3 and method == "PUT":
            if self.headers.get("Transfer-Encoding"):
                return self.refuse(411, "send the file with a Content-Length", "length_required")
            length = int(self.headers.get("Content-Length") or 0)
            if d.meter is not None:
                d.meter.fits(length)
            kept = d.sealed.put(seg[1], seg[2], self.rfile, length, self.body_hash() or "")
            self.body_read = True
            return self.send_json(201, {"sealed": kept})
        return self.refuse(404, "sealed models: GET /sealed, GET|PUT /sealed/<model>/<file>, POST /sealed/<model>/open|store|fetch, DELETE /sealed/<model>", "not_found")

    def opened_route(self, method: str, seg: list[str]) -> None:
        d = self.door
        if method == "GET" and seg == ["opened"]:
            return self.send_json(200, {"opened": d.sealed.opened()})
        if len(seg) == 2 and method == "GET":
            return self.send_json(200, {"opened": d.sealed.opened(seg[1])})
        if len(seg) == 2 and method == "DELETE":
            if d.serving.holds(seg[1]):
                return self.refuse(409, f"{seg[1]} is served: stop serving it first (DELETE /serve)", "serving")
            if d.jobs.reads(seg[1]):
                return self.refuse(409, f"job {d.jobs.reads(seg[1])} goes on from {seg[1]}: it is deleted once the job ends", "busy")
            return self.send_json(200, {"deleted": d.sealed.close(seg[1])})
        return self.refuse(404, "opened models: GET /opened, GET|DELETE /opened/<model>", "not_found")

    def serve_route(self, method: str, seg: list[str], query: dict) -> None:
        d = self.door
        if seg == ["serve"]:
            if method == "POST":
                return self.send_json(202, {"serving": d.serving.start(self.json_of(self.read_json_body()))})
            if method == "GET":
                code = d.jobs.owner_code()
                return self.send_json(200, {"serving": d.serving.state(), **({"ownerCode": code.get("at")} if code else {})})
            if method == "DELETE":
                return self.send_json(200, {"serving": d.serving.stop()})
        if method == "GET" and seg == ["serve", "logs"]:
            start = int((query.get("from") or ["0"])[0])
            limit = int((query.get("max") or [str(64 << 10)])[0])
            return self.send_json(200, d.serving.logs(start, limit))
        return self.refuse(404, "serving: POST|GET|DELETE /serve, GET /serve/logs, POST /v1/chat/completions", "not_found")

    def do_GET(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def do_PUT(self):
        self.route("PUT")

    def do_DELETE(self):
        self.route("DELETE")


def serve(door: Door, port: int, host: str = "0.0.0.0", tls=None, tls_folder: str | None = None) -> ThreadingHTTPServer:
    """The door's server: plain http behind a provider's gateway, or https
    ended here with the door's own key (`tls`, a tlsdoor.DoorKey).
    `tls_folder` is a test's own, on a machine with no memory-backed place to
    load the key from; the door never passes one."""
    handler = type("BoundHandler", (Handler,), {"door": door})
    if tls is not None:
        from .tlsdoor import TlsDoorServer
        return TlsDoorServer((host, port), handler, tls.context(tls_folder))
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server
