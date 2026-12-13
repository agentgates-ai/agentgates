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
  GET    /opened                    the models opened here; GET /opened/<model> one
  DELETE /opened/<model>            delete an opened model's files
  POST   /serve?sha256=<hex>        serve a model to its owner: one opened here (m_…), a done job's (j_…), or a base model
  GET    /serve                     what is served, and its answers and tokens so far
  DELETE /serve                     stop serving it
  GET    /serve/logs?from=&max=     the serving process's own lines
  POST   /v1/chat/completions?sha256=<hex>  a chat with the served model, in the shape of OpenAI's chat API

Every call but /health carries X-Wallet-Auth signed by the owner over its
method, its path with the query, a nonce used once, and a time within five
minutes. A call with a body names the body's sha256 in its query, so the
signature covers the body too.

A machine whose setup names Agentgates' AI door (AGENTGATES_RENT_DOOR, an
address) serves its owner's model to renters: other people's swarms ask it
through that door, which counts their tokens, charges them and pays the
owner. Such a machine answers POST /v1/chat/completions and GET /serve to the
door's signature as well as the owner's, and it trains nothing and runs no
code of the owner's (files, the data grant and jobs are refused), so nobody
else's code ever runs beside the renters' chats. Every other call stays the
owner's.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import agauth
from .files import FileError, Files
from .jobs import JobError, Jobs
from .models import ModelError, Models
from . import seal as S
from .seal import SealError
from .sealed import Sealed
from .serving import ServeError, Serving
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


RENT_WORDS = ("this machine serves your model to renters through Agentgates, so it trains nothing and runs no code of yours: "
              "train on a training machine of your own, then list what it trained here")


class Door:
    def __init__(self, *, owner: str, data_root: Path, catalog: Path, api: str, version: str, gpus=None, trainer=None, downloader=None, machine_key=None, opened_dir=None, server=None, rent_door: str | None = None):
        key = agauth.owner_key(owner)
        if key is None:
            raise SystemExit("AGENTGATES_OWNER must be the owner's wallet address")
        self.owner = key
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
        self.root = data_root
        self.version = version
        self.api = api.rstrip("/")
        self.gpus = read_gpus() if gpus is None else gpus
        self.nonces = Nonces(data_root / "door" / "nonces.log")
        self.grant_path = data_root / "door" / "grant.json"
        kwargs = {"downloader": downloader} if downloader else {}
        self.models = Models(catalog, data_root / "models", **kwargs)
        self.files = Files(data_root / "files")
        self.sealed = Sealed(data_root, self.owner, machine_key, opened_dir)
        # A machine trains or serves, one at a time: both look at the other
        # under this lock before they start.
        self.gate = threading.Lock()
        self.jobs = Jobs(data_root / "jobs", self.models, self.files, api=self.api, grant=self.grant_header, gpus=self.gpus, trainer=trainer, version=version, sealed=self.sealed, owner=self.owner, gate=self.gate)
        self.serving = Serving(data_root, self.models, self.jobs, self.sealed, gpus=self.gpus, gate=self.gate, worker=server, version=version, rent=self.rent is not None)
        self.jobs.serving = self.serving.busy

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

    # ── status ──────────────────────────────────────────────────────────────

    def status(self) -> dict:
        usage = shutil.disk_usage(self.root)
        g = self.grant()
        current = self.jobs.current()
        return {
            "version": self.version,
            "owner": self.owner,
            "gpus": self.gpus,
            "disk": {"freeGb": round(usage.free / 1e9, 1), "totalGb": round(usage.total / 1e9, 1)},
            "job": current,
            "serving": self.serving.state(),
            "grant": {"until": g["until"], "machine": g.get("machine")} if g else None,
            "rent": {"door": self.rent} if self.rent else None,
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

    # ── the owner's signature ───────────────────────────────────────────────

    def signed(self, door_ok: bool = False) -> str | None:
        """Who signed this call: "owner", or "door" (Agentgates' AI door,
        asking for a renter) where `door_ok`; None once refused."""
        claims = agauth.decode_header(self.headers.get("X-Wallet-Auth"))
        if claims is None:
            self.refuse(401, "sign this call with the owner's wallet (X-Wallet-Auth): agentgates train does it", "signature_required")
            return None
        who = agauth.owner_key(claims["address"])
        if who == self.door.owner:
            signer = "owner"
        elif door_ok and self.door.rent is not None and who == self.door.rent:
            signer = "door"
        else:
            self.refuse(403, "this machine answers only its owner's wallet", "not_owner")
            return None
        if abs(time.time() - claims["timestamp"]) > SKEW_S:
            self.refuse(401, "the signature's time is more than five minutes off: check this computer's clock", "stale_signature")
            return None
        if not agauth.signature_holds(claims, self.command, self.path):
            self.refuse(401, "the signature does not hold for this call", "bad_signature")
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
                                 "seal": self.door.seal_health(), "serve": self.door.serving.health(), "job": self.door.jobs.health()})
            return
        seg = [s for s in path.split("/") if s]
        # On a machine that serves renters, the AI door asks the chat and
        # reads what is served; every other call is the owner's alone.
        door_ok = (method == "POST" and seg == ["v1", "chat", "completions"]) or (method == "GET" and seg == ["serve"])
        signer = self.signed(door_ok)
        if signer is None:
            return
        d = self.door
        if d.rent is not None and self.rent_refused(method, seg):
            return self.refuse(409, RENT_WORDS, "rent_machine")
        try:
            if method == "GET" and seg == ["status"]:
                return self.send_json(200, d.status())
            if method == "GET" and seg == ["models"]:
                return self.send_json(200, {"models": d.models.public()})
            if method == "POST" and len(seg) == 3 and seg[0] == "models" and seg[2] == "fetch":
                return self.send_json(202, {"model": seg[1], **d.models.fetch(seg[1])})
            if seg and seg[0] == "files":
                return self.files_route(method, seg)
            if method == "PUT" and seg == ["grant"]:
                return self.send_json(200, d.put_grant(self.read_json_body()))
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
                return self.send_json(200, d.serving.chat(self.json_of(self.read_json_body(CHAT_MAX)), renter=signer == "door"))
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
        except (JobError, FileError, SealError, ServeError) as err:
            self.refuse(err.status, str(err), err.code)
        except ModelError as err:
            self.refuse(404, str(err), "unknown_base")
        except ValueError:
            self.refuse(400, "a number in the query does not parse", "bad_query")

    @staticmethod
    def rent_refused(method: str, seg: list[str]) -> bool:
        """What a machine that serves renters never does: take a file (rows or
        code), a data grant, or a job of any kind. Reading stays open."""
        if seg[:1] == ["files"] and method in ("PUT", "DELETE"):
            return True
        if seg == ["grant"]:
            return True
        if seg[:1] == ["jobs"] and method in ("POST", "DELETE"):
            return True
        return False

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
        if len(seg) == 2 and method == "DELETE":
            return self.send_json(200, {"deleted": d.sealed.delete(seg[1])})
        if len(seg) == 3 and method == "POST" and seg[2] == "open":
            return self.send_json(202, {"opened": d.sealed.open(seg[1], self.json_of(self.read_json_body()))})
        if len(seg) == 3 and method == "GET":
            return self.send_file(d.sealed.file_path(seg[1], seg[2]))
        if len(seg) == 3 and method == "PUT":
            if self.headers.get("Transfer-Encoding"):
                return self.refuse(411, "send the file with a Content-Length", "length_required")
            length = int(self.headers.get("Content-Length") or 0)
            kept = d.sealed.put(seg[1], seg[2], self.rfile, length, self.body_hash() or "")
            self.body_read = True
            return self.send_json(201, {"sealed": kept})
        return self.refuse(404, "sealed models: GET /sealed, GET|PUT /sealed/<model>/<file>, POST /sealed/<model>/open, DELETE /sealed/<model>", "not_found")

    def opened_route(self, method: str, seg: list[str]) -> None:
        d = self.door
        if method == "GET" and seg == ["opened"]:
            return self.send_json(200, {"opened": d.sealed.opened()})
        if len(seg) == 2 and method == "GET":
            return self.send_json(200, {"opened": d.sealed.opened(seg[1])})
        if len(seg) == 2 and method == "DELETE":
            if d.serving.busy() == seg[1]:
                return self.refuse(409, f"{seg[1]} is served: stop serving it first (DELETE /serve)", "serving")
            return self.send_json(200, {"deleted": d.sealed.close(seg[1])})
        return self.refuse(404, "opened models: GET /opened, GET|DELETE /opened/<model>", "not_found")

    def serve_route(self, method: str, seg: list[str], query: dict) -> None:
        d = self.door
        if seg == ["serve"]:
            if method == "POST":
                return self.send_json(202, {"serving": d.serving.start(self.json_of(self.read_json_body()))})
            if method == "GET":
                return self.send_json(200, {"serving": d.serving.state()})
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


def serve(door: Door, port: int, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"door": door})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server
