"""A model served on this machine to its owner: their swarms and their own
calls ask it questions through the door, signed like every other call.

  POST   /serve               {"model": "m_… | j_… | <base model>", "thinking": false}
  GET    /serve               what is served, and how many answers and tokens so far
  DELETE /serve               stop serving it (the GPUs' memory is freed)
  GET    /serve/logs          the serving process's own lines (never a chat)
  POST   /v1/chat/completions a chat, in the shape of OpenAI's chat API, answered whole

What can be served: a model opened here with its owner's grant (m_…, after
`agentgates train load`), the trained model of a job done here whose plain
output is still on the disk (j_…), or a base model the machine lists. A model
trained as an adapter is served on its base, and answers as that base too
with its adapter off when a chat names the base: the same day's prices
judged by both.

The machine trains or serves, one at a time: both want every GPU. The model
is loaded by a process of its own (server/serve.py), which the door talks to
over its stdin and stdout, one answer at a time; a stop ends that process and
frees the GPUs' memory. A served model lives in the machine's memory: a
restart ends it, and it reads stopped, by the restart.

Chats wait their turn in the order they came, the owner's and renters' alike
(a machine that serves renters: door/server.py): at most QUEUE_MAX wait, a
later one is told the model is busy at once, and each waits QUEUE_WAIT_S at
most (a renter's, QUEUE_WAIT_RENT_S). What renters asked is counted apart
from the owner's own answers.

A chat whose caller is gone is not answered (Train your AI session 14): the
door watches the caller's connection while the chat waits its turn and while
the model answers it. Gone while it waits, it leaves the line at once and
the next chat takes its turn; gone while the model answers, the serving
process is told to stop that answer, and stops it at its next word. Nobody
could take that answer: the door keeps no answer, and the AI door that asks
for renters pays for an answer only once it has it. What callers left is
counted (`left`, and renters' apart, `rentLeft`).

What is served carries a fingerprint (`identity`): the sha256 of the model's
name, how it is served (its method, its base, thinking or not) and every file
it loads, taken before it loads. GET /serve says it, and so does every
answer, so the AI door that lists it for renters sees at once when other
weights answer under the same name.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import secrets
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import toolcalls as T
from .jobs import JobError, now_iso
from .models import ModelError
from .seal import SealError
from .store import read_json, write_json

LOAD_TIMEOUT_S = 3600
# One answer's own limit: the serving process ends it there (it reads
# "length"), under ten minutes, which a gateway may give a silent connection.
ANSWER_LIMIT_S = 540
# The door's own: a serving process that has not answered by then is hung,
# and is ended.
ANSWER_TIMEOUT_S = 900
QUEUE_WAIT_S = 300
# A renter's chat waits less: the AI door that asked gives up at 10 minutes,
# and its answer may take most of what is left.
QUEUE_WAIT_RENT_S = 240
# How many chats may wait for the model at once: a renter's swarm asks every
# few minutes, so a longer line only means answers that come too late.
QUEUE_MAX = 32
STOP_GRACE_S = 15
LOG_PAGE_MAX = 1 << 20
LIVE = ("fetching", "loading", "ready")
# How often a waiting chat looks whether its caller is still there.
GONE_POLL_S = 1.0


class ServeError(Exception):
    def __init__(self, words: str, status: int = 400, code: str = "bad_serve"):
        super().__init__(words)
        self.status = status
        self.code = code


class CallerGone(Exception):
    """The chat's caller closed its connection before its answer: nothing is
    sent back, there is nobody to send it to."""


class Line:
    """Chats take the model in the order they came. `enter` waits for this
    chat's turn and answers its ticket, or None when the line is full or the
    wait ran out (that ticket is then skipped); `leave` hands the model on.
    A chat whose caller is gone (`gone`, asked every GONE_POLL_S while it
    waits) leaves the line at once, as a wait that ran out does, and
    CallerGone is raised."""

    def __init__(self, cap: int):
        self.cap = cap
        self.cond = threading.Condition()
        self.head = 0  # the ticket whose turn it is
        self.tail = 0  # the next ticket handed out
        self.gone: set[int] = set()

    def waiting(self) -> int:
        with self.cond:
            return self.tail - self.head - len(self.gone)

    def _skip(self) -> None:
        while self.head in self.gone:
            self.gone.discard(self.head)
            self.head += 1

    def enter(self, timeout: float, gone=None) -> int | None:
        with self.cond:
            if self.tail - self.head - len(self.gone) > self.cap:
                return None
            ticket = self.tail
            self.tail += 1
            end = time.time() + timeout
            while self.head != ticket:
                left = end - time.time()
                try:
                    caller_left = gone is not None and bool(gone())
                except Exception:  # noqa: BLE001 - a look that fails is no leave, and never stops the line
                    caller_left = False
                if left <= 0 or caller_left:
                    self.gone.add(ticket)
                    self._skip()
                    self.cond.notify_all()
                    if caller_left:
                        raise CallerGone()
                    return None
                self.cond.wait(min(left, GONE_POLL_S) if gone is not None else left)
            return ticket

    def leave(self, ticket: int) -> None:
        with self.cond:
            if self.head == ticket:
                self.head += 1
                self._skip()
            self.cond.notify_all()


def worker_command() -> list[str]:
    return [sys.executable, str(Path(__file__).resolve().parent.parent / "server" / "serve.py")]


# What a model served to renters may hold: weights in safetensors and plain
# text (configs, tokenizers, templates). A pickle (.bin, .pt, .pth, .pkl,
# .ckpt) can run code when it loads, and a .py is code: on a machine that
# serves renters, the owner's model brings neither.
RENT_FILE_ENDINGS = (".safetensors", ".json", ".txt", ".jinja", ".model", ".tiktoken", ".md")
# The trainer's own record of its settings, written beside every model it
# saves (transformers' Trainer): no loader that serves reads it.
RENT_FILES_KEPT = ("training_args.bin",)


def rent_refusal(folder: Path) -> str | None:
    """Why a model's folder cannot be served to renters, or None."""
    bad = []
    for f in sorted(folder.rglob("*")):
        name = str(f.relative_to(folder))
        if f.is_symlink() or (f.is_file() and not f.name.lower().endswith(RENT_FILE_ENDINGS) and name not in RENT_FILES_KEPT):
            bad.append(name)
    if bad:
        return f"a model served to renters holds only safetensors weights and text files, and this one holds {', '.join(bad[:5])}{', ...' if len(bad) > 5 else ''}"
    return None


def files_digest(folder: Path) -> str:
    """The sha256 of a folder's files: each one's path and the sha256 of its
    bytes, in order. Links are not followed."""
    h = hashlib.sha256()
    for f in sorted(p for p in folder.rglob("*") if p.is_file() and not p.is_symlink()):
        fh = hashlib.sha256()
        with f.open("rb") as r:
            for chunk in iter(lambda: r.read(8 << 20), b""):
                fh.update(chunk)
        h.update(f"{f.relative_to(folder)}\t{fh.hexdigest()}\n".encode("utf-8"))
    return h.hexdigest()


def identity_of(model: str, target: dict, thinking: bool, files: str) -> str:
    """What is served, as one sha256: its name, how, and its files."""
    return hashlib.sha256(json.dumps({"model": model, "method": target["method"], "base": target["base"], "thinking": thinking, "files": files}, sort_keys=True).encode("utf-8")).hexdigest()


class Serving:
    def __init__(self, root: Path, models, jobs, sealed, *, gpus: list[dict], gate: threading.Lock, worker: list[str] | None = None, version: str = "dev", rent: bool = False):
        self.dir = root / "door"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "serving.json"
        self.log_path = self.dir / "serve.log"
        self.spec_path = self.dir / "serve-spec.json"
        self.models = models
        self.jobs = jobs
        self.sealed = sealed
        self.gpus = gpus
        self.gate = gate  # shared with the jobs: a machine trains or serves
        self.worker = worker or worker_command()
        self.version = version
        # A machine that serves renters (door/server.py): what it serves loads
        # from safetensors and text alone.
        self.rent = rent
        self.lock = threading.Lock()
        # One writer at a time on the serving process's stdin: a chat, or a
        # chat's stop.
        self.stdin_lock = threading.Lock()
        self.line = Line(QUEUE_MAX)
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue | None = None
        self.stopping: threading.Event | None = None
        self._recover()

    # ── reading ─────────────────────────────────────────────────────────────

    def state(self) -> dict | None:
        return read_json(self.state_path)

    def busy(self) -> str | None:
        """What is served or being made ready, or None."""
        s = self.state()
        return s["model"] if s and s.get("state") in LIVE else None

    def health(self) -> dict:
        """For the open /health: the state and, when it failed, a fixed code.
        Never words: those can name the model, and stay behind the owner's
        signature (GET /serve)."""
        s = self.state()
        if not s:
            return {"state": "none"}
        out = {"state": s.get("state")}
        if s.get("state") == "failed":
            out["code"] = s.get("code") or "error"
        return out

    def logs(self, start: int = 0, limit: int = 64 << 10) -> dict:
        size = self.log_path.stat().st_size if self.log_path.exists() else 0
        if start < 0:
            start = max(0, size + start)
        start = min(start, size)
        limit = max(1, min(limit, LOG_PAGE_MAX))
        text = b""
        if size:
            with self.log_path.open("rb") as f:
                f.seek(start)
                text = f.read(limit)
        return {"text": text.decode("utf-8", "replace"), "from": start, "next": start + len(text), "size": size}

    def _set(self, **fields) -> dict:
        with self.lock:
            s = read_json(self.state_path, {}) or {}
            s.update(fields)
            write_json(self.state_path, s)
            return s

    def _fail(self, code: str, why: str) -> None:
        """Failed, in words and a fixed code, unless the owner stopped it or a
        failure was written first (the first one says why)."""
        with self.lock:
            s = read_json(self.state_path, {}) or {}
            if s.get("state") not in LIVE:
                return
            s.update(state="failed", phase="failed", code=code, why=why[:400], endedAt=now_iso(), by="failed")
            write_json(self.state_path, s)

    def _log(self, line: str) -> None:
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(f"[{now_iso()}] [door] {line}\n")
        except OSError:
            pass

    # ── what to serve ───────────────────────────────────────────────────────

    def _trained(self, model: str, kind: str, folder: Path, job_base: str | None) -> dict:
        if self.rent:
            why = rent_refusal(folder)
            if why:
                raise ServeError(why, 409, "rent_files")
        record = read_json(folder / "model.json") or {}
        if self.rent:
            named = (record.get("base") or {}).get("id") if isinstance(record.get("base"), dict) else None
            if not (named or job_base) or self.models.entry(named or job_base) is None:
                raise ServeError("a model served to renters names the base model it came from, one this machine lists (its model.json): it is read with that base's tokenizer and chat template", 409, "rent_base")
        adapter = (folder / "adapter_config.json").is_file()
        method = record.get("method") or ("lora" if adapter else "full")
        base = (record.get("base") or {}).get("id") if isinstance(record.get("base"), dict) else None
        base = base or job_base
        if method == "lora":
            if not adapter:
                raise ServeError(f"{model} was trained as an adapter, and holds no adapter_config.json", 409, "no_model")
            if not base or self.models.entry(base) is None:
                raise ServeError(f"{model} is an adapter, and its base model ({base or 'none named in its model.json'}) is not one this machine lists", 409, "unknown_base")
            return {"kind": kind, "method": "lora", "path": str(folder), "base": base}
        if not (folder / "config.json").is_file():
            raise ServeError(f"{model} holds no model this machine can serve: no adapter_config.json, no config.json", 409, "no_model")
        return {"kind": kind, "method": "full", "path": str(folder), "base": base}

    def _resolve(self, model) -> dict:
        if not isinstance(model, str) or not model:
            raise ServeError('"model" names what to serve: a model opened here (m_…), a done job (j_…), or a base model (GET /models)', code="model_required")
        if model.startswith("m_"):
            try:
                folder = self.sealed.opened_folder(model)
            except SealError as err:
                raise ServeError(f"{model} is not opened on this machine ({err}): load it first (agentgates train load {model})", 409, "not_opened")
            return self._trained(model, "opened", folder, None)
        if model.startswith("j_"):
            try:
                job = self.jobs.get(model)
            except JobError as err:
                raise ServeError(str(err), err.status, err.code)
            if job.get("state") != "done":
                raise ServeError(f"job {model} is {job.get('state')}: a done job's model is served", 409, "not_done")
            folder = Path(job.get("output") or "")
            if job.get("outputDeleted") or not folder.is_dir():
                raise ServeError(f"job {model}'s plain output was deleted from this machine: load its encrypted model (agentgates train load <m_…>) and serve that", 409, "output_deleted")
            return self._trained(model, "job", folder, job.get("base"))
        if self.models.entry(model) is None:
            known = ", ".join(m["id"] for m in self.models.catalog["models"])
            raise ServeError(f'nothing here is named "{model[:60]}": serve a model opened here (m_…), a done job (j_…), or a base model ({known})', 404, "unknown_model")
        return {"kind": "base", "method": "base", "path": None, "base": model}

    # ── serving ─────────────────────────────────────────────────────────────

    def start(self, spec) -> dict:
        if not isinstance(spec, dict):
            raise ServeError('the body is {"model": "<m_…, j_… or a base model>", "thinking": false}')
        thinking = spec.get("thinking", False)
        if not isinstance(thinking, bool):
            raise ServeError('"thinking" is true or false: whether the model thinks before it answers (models that can)')
        model = spec.get("model")
        if not self.gpus and os.environ.get("AGENTGATES_ALLOW_CPU") != "1":
            raise ServeError("this machine sees no GPU, so nothing is served: the machine is told to us, and the GPUs should come back with a restart of the machine", 503, "no_gpu")
        with self.gate:
            cur = self.state()
            if cur and cur.get("state") in LIVE:
                if cur.get("model") == model and cur.get("thinking") == thinking:
                    return cur
                raise ServeError(f"{cur.get('model')} is served on this machine: one model at a time. Stop serving it first (DELETE /serve)", 409, "serving")
            running = self.jobs.current()
            if running:
                raise ServeError(f"job {running} is training: a machine trains or serves, one at a time. Stop the job (POST /jobs/{running}/stop) or wait for its end", 409, "busy")
            target = self._resolve(model)
            fetch = target["base"] is not None and not self.models.ready(target["base"])
            state = {
                "model": model, "kind": target["kind"], "method": target["method"], "base": target["base"], "thinking": thinking,
                "state": "fetching" if fetch else "loading", "phase": f"fetching the base model {target['base']}" if fetch else "loading the model into the GPUs' memory",
                "startedAt": now_iso(), "readyAt": None, "endedAt": None, "by": None, "why": None, "code": None,
                "answered": 0, "tokensIn": 0, "tokensOut": 0, "lastAt": None, "image": self.version,
                "left": 0, "rentLeft": 0,
            }
            with self.lock:
                write_json(self.state_path, state)
                self.stopping = threading.Event()
                stopping = self.stopping
            threading.Thread(target=self._run, args=(target, state, stopping), name="serve", daemon=True).start()
        self._log(f"serving {model} ({target['method']}{', base ' + target['base'] if target['base'] and target['method'] != 'base' else ''})")
        return state

    def _next(self, lines: queue.Queue, timeout: float, stopping: threading.Event):
        end = time.time() + timeout
        while time.time() < end:
            if stopping.is_set():
                return None
            try:
                raw = lines.get(timeout=1)
            except queue.Empty:
                continue
            if raw is None:
                return None
            try:
                return json.loads(raw)
            except ValueError:
                continue
        return None

    def _run(self, target: dict, state: dict, stopping: threading.Event) -> None:
        proc = None
        try:
            base_path = None
            if target["base"] is not None:
                last = {"t": 0.0}

                def progress(s: dict) -> None:
                    if time.time() - last["t"] > 10:
                        last["t"] = time.time()
                        self._set(phase=f"fetching the base model {target['base']}: {s.get('fetched', 0) / 1e9:.1f} of {s['bytes'] / 1e9:.1f} GB")

                self.models.wait_ready(target["base"], stopping.is_set, progress)
                base_path = str(self.models.dir_of(target["base"]))
            if stopping.is_set():
                return
            # Its fingerprint, from the files it is about to load.
            self._set(phase="reading the model's files")
            files = files_digest(Path(target["path"])) if target["path"] else hashlib.sha256(json.dumps(self.models.entry(target["base"]), sort_keys=True).encode("utf-8")).hexdigest()
            identity = identity_of(state["model"], target, state["thinking"], files)
            spec = {"model": state["model"], "method": target["method"], "path": target["path"] or base_path,
                    "base": {"id": target["base"], "path": base_path} if base_path else None,
                    "thinking": state["thinking"], "gpus": len(self.gpus), "safetensors_only": self.rent,
                    # A machine that serves renters reads every model with its base's tokenizer and template.
                    "tokenizer_from_base": self.rent}
            write_json(self.spec_path, spec)
            with self.lock:
                # A stop that came meanwhile stays a stop.
                if stopping.is_set():
                    return
                cur = read_json(self.state_path, {}) or {}
                cur.update(state="loading", phase="loading the model into the GPUs' memory", identity=identity)
                write_json(self.state_path, cur)
            env = {k: v for k, v in os.environ.items() if not k.startswith("AGENTGATES_OWNER")}
            # USE_HUB_KERNELS: offline, transformers' download of GPU kernels
            # fails and the model never loads on a GPU (the Dockerfile says why).
            env.update({"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "0", "TOKENIZERS_PARALLELISM": "false"})
            with self.log_path.open("ab") as log:
                proc = subprocess.Popen([*self.worker, str(self.spec_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                        cwd=str(self.dir), env=env, start_new_session=True)
            lines: queue.Queue = queue.Queue()

            def pump() -> None:
                for raw in proc.stdout:
                    lines.put(raw)
                lines.put(None)

            threading.Thread(target=pump, name="serve-out", daemon=True).start()
            # A stop sees the process here and ends it, or this sees the stop.
            with self.lock:
                self.proc, self.lines = proc, lines
                stopped = stopping.is_set()
            if stopped:
                self._kill(proc)
                return
            first = self._next(lines, LOAD_TIMEOUT_S, stopping)
            if stopping.is_set():
                return
            if not first or not first.get("ready"):
                why = (first or {}).get("failed") or self._last_line() or "the model did not load within the hour"
                self._fail("load_failed", f"the model did not load: {why}")
                self._kill(proc)
                self._log(f"{state['model']} did not load: {why}")
                return
            with self.lock:
                cur = read_json(self.state_path, {}) or {}
                if stopping.is_set() or cur.get("state") not in LIVE:
                    return
                cur.update(state="ready", phase="ready", readyAt=now_iso(), memoryGb=first.get("memoryGb"), context=first.get("context"), device=first.get("device"))
                write_json(self.state_path, cur)
            self._log(f"{state['model']} is ready on {first.get('device')}")
            proc.wait()
            if not stopping.is_set():
                self._fail("process_ended", f"the serving process ended: {self._last_line() or f'its code {proc.returncode}'}")
                self._kill(proc)
        except ModelError as err:
            if not stopping.is_set():
                self._fail("fetch_failed", f"the base model: {err}")
        except Exception as err:  # noqa: BLE001 - every failure is said in words
            if not stopping.is_set():
                self._fail("error", f"{type(err).__name__}: {str(err)[:300]}")
            if proc is not None:
                self._kill(proc)

    def _kill(self, proc: subprocess.Popen) -> None:
        """Ends the serving process (the GPUs' memory goes with it) and
        closes its pipes."""
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=STOP_GRACE_S)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=STOP_GRACE_S)
            except ProcessLookupError:
                pass
        for pipe in (proc.stdin, proc.stdout):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass

    def stop(self, by: str = "owner") -> dict | None:
        """Stops serving. The owner's stop of a model a restart or a failure
        already ended is written as theirs too, so nothing serves it again by
        itself."""
        with self.gate:
            with self.lock:
                s = read_json(self.state_path)
                if not s:
                    return None
                live = s.get("state") in LIVE
                if live and self.stopping is not None:
                    self.stopping.set()
                proc = self.proc if live else None
                if live:
                    self.proc, self.lines = None, None
                s.update(state="stopped", phase="stopped", by=by, **({"endedAt": now_iso(), "why": None, "code": None} if live else {}))
                write_json(self.state_path, s)
            if proc is not None:
                self._kill(proc)
            if live:
                self._log(f"{s.get('model')} is no longer served ({by})")
            return s

    def _last_line(self) -> str | None:
        if not self.log_path.exists():
            return None
        with self.log_path.open("rb") as f:
            f.seek(max(0, self.log_path.stat().st_size - 4096))
            lines = [l.strip() for l in f.read().decode("utf-8", "replace").splitlines() if l.strip() and "[door]" not in l]
        return lines[-1][:300] if lines else None

    def _recover(self) -> None:
        """A model served before a restart is gone with the machine's memory."""
        s = self.state()
        if s and s.get("state") in LIVE:
            s.update(state="stopped", phase="stopped", endedAt=now_iso(), by="restart",
                     why="the machine restarted, and a served model lives in its memory only: serve it again")
            write_json(self.state_path, s)

    # ── a chat ──────────────────────────────────────────────────────────────

    def _send(self, proc: subprocess.Popen, obj: dict) -> bool:
        """One line to the serving process; False when it is gone."""
        try:
            with self.stdin_lock:
                proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
                proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def _left(self, renter: bool, when: str) -> None:
        """Counts a chat whose caller left before its answer, and says when in
        the serving log (never what it asked)."""
        try:
            with self.lock:
                cur = read_json(self.state_path, {}) or {}
                if cur:
                    cur["left"] = int(cur.get("left") or 0) + 1
                    if renter:
                        cur["rentLeft"] = int(cur.get("rentLeft") or 0) + 1
                    write_json(self.state_path, cur)
        except OSError:
            pass
        who = "a renter" if renter else "a caller"
        self._log(f"{who} left {when}")

    def chat(self, body, renter: bool = False, gone=None) -> dict:
        """One chat, answered whole. `renter`: asked by Agentgates' AI door
        for someone renting this model (counted apart from the owner's).
        `gone`: whether the caller has closed its connection (door/server.py
        reads its socket). A chat whose caller is gone leaves the line, or
        its answer is stopped, and CallerGone is raised: there is nobody to
        hand an answer to."""
        s = self.state()
        if not s or s.get("state") not in LIVE:
            was = f" ({s.get('model')} was {s.get('state')}{': ' + str(s['why']) if s and s.get('why') else ''})" if s else ""
            raise ServeError(f"no model is served on this machine{was}: serve one first (POST /serve, or agentgates train serve)", 409, "not_serving")
        if s.get("state") != "ready":
            raise ServeError(f"{s.get('model')} is not ready yet: {s.get('phase')}. Ask again in a minute", 409, "loading")
        try:
            req = T.check_chat(body, s)
        except T.ChatError as err:
            raise ServeError(str(err), err.status, err.code)
        wait = QUEUE_WAIT_RENT_S if renter else QUEUE_WAIT_S
        try:
            ticket = self.line.enter(wait, gone)
        except CallerGone:
            self._left(renter, "while its chat waited its turn: the model was not asked")
            raise
        if ticket is None:
            raise ServeError(f"the model is answering other calls (at most {QUEUE_MAX} wait, each {wait // 60} minutes at most): ask again", 503, "busy")
        def still_there() -> bool:
            try:
                return gone is None or not gone()
            except Exception:  # noqa: BLE001 - a look that fails is no leave
                return True

        try:
            # Gone as its turn came: the model is not asked.
            if not still_there():
                self._left(renter, "as its chat's turn came: the model was not asked")
                raise CallerGone()
            with self.lock:
                proc, lines = self.proc, self.lines
            if proc is None or lines is None or proc.poll() is not None:
                raise ServeError("the model is no longer served on this machine: serve it again", 409, "not_serving")
            rid = secrets.token_hex(8)
            # The answer's own limit: it ends there and reads "length".
            req["max_seconds"] = min(req.get("max_seconds") or ANSWER_LIMIT_S, ANSWER_LIMIT_S)
            if not self._send(proc, {"id": rid, **req}):
                raise ServeError("the serving process is gone: serve the model again", 502, "serve_failed")
            end = time.time() + ANSWER_TIMEOUT_S
            # Set once the caller left while the model answers: the serving
            # process was told to stop this answer, and the line waits for it
            # to say so (at its next word), so the next chat finds the model
            # free.
            stopped = False
            look_at = time.monotonic() + GONE_POLL_S
            while True:
                if gone is not None and not stopped and time.monotonic() >= look_at:
                    look_at = time.monotonic() + GONE_POLL_S
                    if not still_there():
                        stopped = True
                        self._send(proc, {"cancel": rid})
                left = end - time.time()
                if left <= 0:
                    # Written first: the end of the process must not say another reason.
                    self._fail("too_slow", f"one answer took over {ANSWER_TIMEOUT_S // 60} minutes, so the serving process was ended: serve the model again")
                    self._kill(proc)
                    if stopped:
                        self._left(renter, "while the model answered: the answer was stopped")
                        raise CallerGone()
                    raise ServeError(f"the answer took over {ANSWER_TIMEOUT_S // 60} minutes: the serving process was ended; serve the model again", 504, "too_slow")
                try:
                    raw = lines.get(timeout=min(left, GONE_POLL_S if gone is not None and not stopped else 5))
                except queue.Empty:
                    continue
                if raw is None:
                    if stopped:
                        self._left(renter, "while the model answered: the answer was stopped")
                        raise CallerGone()
                    raise ServeError(f"the serving process ended while it answered: {self._last_line() or 'no words'}", 502, "serve_failed")
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if msg.get("id") == rid:
                    break
            if stopped:
                self._left(renter, "while the model answered: the answer was stopped")
                raise CallerGone()
            # The last look, as the answer came: one nobody can take is not
            # counted as answered, and nothing is sent.
            if not still_there():
                self._left(renter, "as its answer came: the answer was not sent")
                raise CallerGone()
            if not msg.get("ok"):
                code = msg.get("code") or "answer_failed"
                raise ServeError(f"the model did not answer: {msg.get('error')}", 400 if code in ("too_long", "bad_messages") else 500, code)
            usage = msg.get("usage") or {}
            with self.lock:
                cur = read_json(self.state_path, {}) or {}
                cur.update(answered=int(cur.get("answered") or 0) + 1, lastAt=now_iso(),
                           tokensIn=int(cur.get("tokensIn") or 0) + int(usage.get("prompt_tokens") or 0),
                           tokensOut=int(cur.get("tokensOut") or 0) + int(usage.get("completion_tokens") or 0))
                if renter:
                    cur.update(rentAnswered=int(cur.get("rentAnswered") or 0) + 1,
                               rentTokensIn=int(cur.get("rentTokensIn") or 0) + int(usage.get("prompt_tokens") or 0),
                               rentTokensOut=int(cur.get("rentTokensOut") or 0) + int(usage.get("completion_tokens") or 0))
                write_json(self.state_path, cur)
            return {
                "id": f"chatcmpl-{rid}", "object": "chat.completion", "created": int(time.time()), "model": req["model"],
                "choices": [{"index": 0, "message": msg.get("message") or {"role": "assistant", "content": ""}, "finish_reason": msg.get("finish_reason") or "stop"}],
                "usage": usage, "seconds": msg.get("seconds"),
                # What answered (the fingerprint taken before it loaded).
                "identity": s.get("identity"),
            }
        except ServeError:
            # A refusal after the line to a caller that left is a leave:
            # nothing is sent (second review of session 14).
            if not still_there():
                self._left(renter, "as its chat was refused: nothing was sent")
                raise CallerGone()
            raise
        finally:
            self.line.leave(ticket)
