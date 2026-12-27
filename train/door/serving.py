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
judged by both. An adapter trained on top of a model trained in full is
served on that model's weights (door/sealed.py weights_under), so with its
adapter off it answers as that model, by its id, and as no base model.

The machine trains or serves, one at a time: both want every GPU. The model
is loaded by a process of its own, which the door talks to over its stdin and
stdout; a stop ends that process and frees the GPUs' memory. A served model
lives in the machine's memory: a restart ends it, and it reads stopped, by
the restart.

Two processes can serve (Train your AI session 19, Carlos 2026-12-16: "if we
dont improve the speed this is never going to take off"):

  vllm          server/engine.py, in the image's own Python for it
                (/opt/engine: vLLM and the PyTorch it was built for). It
                answers ENGINE_SLOTS chats at once, the model's weights read
                once for all of them at each word.
  transformers  server/serve.py, in the image's main Python (the trainer's):
                one chat at a time with transformers' own generate.

POST /serve takes "engine": "auto" (the default: the inference engine, and
transformers when the engine cannot load the model, said in GET /serve's
engineWhy), "vllm" (the engine alone) or "transformers". Both read a chat the
same way: the model's own chat template, written here and turned into tokens
here, and its answer read back by door/toolcalls.py from the tokens it wrote,
in the call form its template writes (GET /serve's "calls": qwen, glm,
llama3, mistral, gemma4, harmony, pythonic, minimax, minicpm, deepseek or
dsml; null when its template writes no call a form reads, and its calls are
read in Qwen's forms). GET /serve's "toolsListed" is false for a model whose
template writes no list of a chat's tools into the prompt (DeepSeek's before
V3.2): it knows its tools from its training and its system message alone. DeepSeek
V3's and R1's distills' templates write no call either ("calls": null). GET
/serve's "template" names the model's type when its chats are written by
the door's own chat template (a model whose repository ships none, and
whose type the door carries one for: deepseek_v32, deepseek_v4), else null.

Chats wait their turn in the order they came, the owner's and renters' alike
(a machine that serves renters: door/server.py), and as many are answered at
once as the serving process takes (its "slots"): at most QUEUE_MAX wait, a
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
from collections import deque
from pathlib import Path

from . import hub
from . import toolcalls as T
from .jobs import JobError, now_iso
from .models import ModelError
from .seal import SealError
from .sealed import base_of
from .store import read_json, write_json

LOAD_TIMEOUT_S = 3600
# The engine's own: a model it has not loaded by then is served with
# transformers instead, so a buyer never waits an hour on an engine that
# hangs (loading, compiling for the GPU and capturing its graphs take
# minutes).
ENGINE_LOAD_TIMEOUT_S = 1200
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
# How a model is served: the inference engine, else transformers ("auto"),
# the engine alone, or transformers alone.
ENGINES = ("auto", "vllm", "transformers")
# How many chats the engine answers at once. More wait their turn.
# A model's weights and a tenth more for what serving holds beside them,
# when deciding whether the GPUs hold it at full width.
SERVE_ROOM = 1.1
ENGINE_SLOTS = 16
# The most an owner may ask the engine to read in one chat (prompt and
# answer), and the least.
CONTEXT_MIN = 4096
CONTEXT_MAX = 1 << 20
# The image's own Python for the engine (Dockerfile).
ENGINE_PYTHON = Path("/opt/engine/bin/python3")


class ServeError(Exception):
    def __init__(self, words: str, status: int = 400, code: str = "bad_serve"):
        super().__init__(words)
        self.status = status
        self.code = code


class CallerGone(Exception):
    """The chat's caller closed its connection before its answer: nothing is
    sent back, there is nobody to send it to."""


class Line:
    """Chats take the model in the order they came, `slots` at a time.
    `enter` waits for this chat's turn and answers its ticket, or None when
    the line is full (`cap` already wait) or the wait ran out (that ticket
    is then skipped); `leave` hands its place on. A chat whose caller is gone
    (`gone`, asked every GONE_POLL_S while it waits) leaves the line at once,
    as a wait that ran out does, and CallerGone is raised."""

    def __init__(self, cap: int, slots: int = 1):
        self.cap = cap
        self.slots = max(1, int(slots))
        self.cond = threading.Condition()
        self.tail = 0  # the next ticket handed out
        self.queue: deque[int] = deque()  # tickets waiting, in the order they came
        self.inside: set[int] = set()  # tickets being answered

    def set_slots(self, slots: int) -> None:
        """How many are answered at once: the serving process says it when
        it is ready."""
        with self.cond:
            self.slots = max(1, int(slots))
            self.cond.notify_all()

    def waiting(self) -> int:
        """The chats in the line: those answered and those waiting."""
        with self.cond:
            return len(self.queue) + len(self.inside)

    def _my_turn(self, ticket: int) -> bool:
        return bool(self.queue) and self.queue[0] == ticket and len(self.inside) < self.slots

    def enter(self, timeout: float, gone=None) -> int | None:
        with self.cond:
            if len(self.queue) >= self.cap:
                return None
            ticket = self.tail
            self.tail += 1
            self.queue.append(ticket)
            end = time.time() + timeout
            while not self._my_turn(ticket):
                left = end - time.time()
                try:
                    caller_left = gone is not None and bool(gone())
                except Exception:  # noqa: BLE001 - a look that fails is no leave, and never stops the line
                    caller_left = False
                if left <= 0 or caller_left:
                    self.queue.remove(ticket)
                    self.cond.notify_all()
                    if caller_left:
                        raise CallerGone()
                    return None
                self.cond.wait(min(left, GONE_POLL_S) if gone is not None else left)
            self.queue.popleft()
            self.inside.add(ticket)
            # The next in line may have a free place too.
            self.cond.notify_all()
            return ticket

    def leave(self, ticket: int) -> None:
        with self.cond:
            self.inside.discard(ticket)
            self.cond.notify_all()


def worker_command() -> list[str]:
    """transformers' serving process, in the door's own Python."""
    return [sys.executable, str(Path(__file__).resolve().parent.parent / "server" / "serve.py")]


def engine_command() -> list[str] | None:
    """The inference engine's serving process, in the image's own Python for
    it, or None where the image has none."""
    if not ENGINE_PYTHON.is_file():
        return None
    return [str(ENGINE_PYTHON), str(Path(__file__).resolve().parent.parent / "server" / "engine.py")]


# What a model served to renters may hold: weights in safetensors and plain
# text (configs, tokenizers, templates). A pickle (.bin, .pt, .pth, .pkl,
# .ckpt) can run code when it loads, and a .py is code: on a machine that
# serves renters, the owner's model brings neither.
RENT_FILE_ENDINGS = (".safetensors", ".json", ".txt", ".jinja", ".model", ".tiktoken", ".md")
# The trainer's own record of its settings, written beside every model it
# saves (transformers' Trainer): no loader that serves reads it.
RENT_FILES_KEPT = ("training_args.bin",)


def never_loaded(rel: Path) -> bool:
    """A file of a job's output that no loader that serves reads: a training
    checkpoint's folder (checkpoint-<step>/, the trainer's state to go on
    from, with its pickles) and the door's own hash marks of a file sent to
    the owner (.<name>.sha256). The second model's review of session 18,
    finding 6: a renting machine refused to serve a job whose folder held
    them."""
    parts = rel.parts
    if len(parts) > 1 and parts[0].startswith("checkpoint-"):
        return True
    return rel.name.startswith(".") and rel.name.endswith(".sha256")


def rent_refusal(folder: Path) -> str | None:
    """Why a model's folder cannot be served to renters, or None."""
    bad = []
    for f in sorted(folder.rglob("*")):
        rel = f.relative_to(folder)
        name = str(rel)
        if not f.is_symlink() and never_loaded(rel):
            continue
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


def trained_four_bits(record: dict) -> dict:
    """What an adapter's model.json says of the 4 bits it trained at: its
    bits, and for a mixture whose experts were made 4 bits, their format
    (hub.FORMATS; train-v0.19.0 wrote none: "layer") and whether they alone
    were (every other weight at 16 bits, trained across GPUs). It is served
    at 4 bits as it trained. A format this image does not know is refused
    before anything loads."""
    out = {"trained_bits": 4 if record.get("bits") == 4 else 16}
    fmt = record.get("experts_format")
    if fmt is not None and fmt not in hub.FORMATS:
        raise ServeError(f"its model.json says its experts were made 4 bits as {str(fmt)[:40]!r}, a format this machine's image does not read", 409, "experts_format")
    if fmt is not None:
        out["experts_format"] = fmt
    if record.get("experts_alone") is True:
        out["experts_alone"] = True
    return out


def identity_of(model: str, target: dict, thinking: bool, files: str, quantize: str | None = None) -> str:
    """What is served, as one sha256: its name, how, and its files; and the
    engine's 8-bit reading of the weights when asked (the same files, other
    numbers), so a listing sees it."""
    what = {"model": model, "method": target["method"], "base": target["base"], "thinking": thinking, "files": files}
    if target.get("on"):
        # An adapter on a model trained in full: that model too, and its
        # files where the adapter's own folder does not hold them.
        what["on"] = target["on"]
    if quantize:
        what["quantize"] = quantize
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode("utf-8")).hexdigest()


class Serving:
    def __init__(self, root: Path, models, jobs, sealed, *, gpus: list[dict], gate: threading.Lock, worker: list[str] | None = None, version: str = "dev", rent: bool = False,
                 engine: list[str] | None | str = "image"):
        self.dir = root / "door"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "serving.json"
        self.log_path = self.dir / "serve.log"
        self.spec_path = self.dir / "serve-spec.json"
        # Where the engine keeps what it builds for a GPU (compiled kernels,
        # never weights or chats), so a model served again starts sooner.
        self.engine_cache = root / "engine-cache"
        self.models = models
        self.jobs = jobs
        self.sealed = sealed
        self.gpus = gpus
        self.gate = gate  # shared with the jobs: a machine trains or serves
        self.worker = worker or worker_command()
        # The inference engine's process: the image's own beside the image's
        # own transformers process; a test's own when it names one; none
        # beside a test's transformers stand-in.
        if engine == "image":
            engine = engine_command() if worker is None else None
        self.engine = engine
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
        # The serving process's answers, each to the chat that waits for it
        # (by its id); its other lines ("ready", "failed") to `lines`.
        self.lines: queue.Queue | None = None
        self.waiters: dict[str, queue.Queue] = {}
        self.ended = threading.Event()
        self.ended.set()
        self.stopping: threading.Event | None = None
        self._recover()

    # ── reading ─────────────────────────────────────────────────────────────

    def state(self) -> dict | None:
        return read_json(self.state_path)

    def busy(self) -> str | None:
        """What is served or being made ready, or None."""
        s = self.state()
        return s["model"] if s and s.get("state") in LIVE else None

    def holds(self, model: str) -> bool:
        """Whether this model is served now, or is the one whose files the
        served adapter reads (one an older image trained on top of it, which
        holds no weights of its own): neither is deleted or opened anew under
        it."""
        served = self.busy()
        return served is not None and model in (served, (self.state() or {}).get("reads"))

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
            named = base_of(record)
            if not (named or job_base) or self._base_entry(named or job_base) is None:
                raise ServeError("a model served to renters names the base model it came from (its model.json), a listed one or one on Hugging Face by its revision: it is read with that base's tokenizer and chat template", 409, "rent_base")
        adapter = (folder / "adapter_config.json").is_file()
        method = record.get("method") or ("lora" if adapter else "full")
        base = base_of(record) or job_base
        if method == "lora":
            if not adapter:
                raise ServeError(f"{model} was trained as an adapter, and holds no adapter_config.json", 409, "no_model")
            if not base or self._base_entry(base) is None:
                raise ServeError(f"{model} is an adapter, and its base model ({base or 'none named in its model.json'}) is neither listed nor named on Hugging Face by its revision", 409, "unknown_base")
            # What it was trained on, when that is a model of the owner's own.
            try:
                under = self.sealed.weights_under(model, folder)
            except SealError as err:
                raise ServeError(str(err), err.status, err.code)
            if under and under["opened"] and self.rent:
                why = rent_refusal(under["path"])
                if why:
                    raise ServeError(why, 409, "rent_files")
            return {"kind": kind, "method": "lora", "path": str(folder), "base": base, **trained_four_bits(record),
                    **({"on": under["model"], "weights": str(under["path"])} if under else {}),
                    # The opened model whose files it reads, where it holds none.
                    **({"reads": under["opened"]} if under and under["opened"] else {})}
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
            if job.get("state") != "done" and not job.get("kept"):
                raise ServeError(f"job {model} is {job.get('state')}: a done job's model is served", 409, "not_done")
            folder = Path(job.get("output") or "")
            if job.get("outputDeleted") or not folder.is_dir():
                raise ServeError(f"job {model}'s plain output was deleted from this machine: load its encrypted model (agentgates train load <m_…>) and serve that", 409, "output_deleted")
            return self._trained(model, "job", folder, job.get("base"))
        if self.models.entry(model) is None and hub.parse_ref(model) is None:
            known = ", ".join(m["id"] for m in self.models.catalog["models"])
            raise ServeError(f'nothing here is named "{model[:60]}": serve a model opened here (m_…), a done job (j_…), a base model ({known}), '
                             "or any open model on Hugging Face as <org>/<name>@<revision>", 404, "unknown_model")
        try:
            self.models.resolve(model)
        except hub.HubError as err:
            raise ServeError(str(err), err.status, err.code)
        return {"kind": "base", "method": "base", "path": None, "base": model}

    def _base_entry(self, base: str) -> dict | None:
        """A base model's entry: listed, read here before, or read from
        Hugging Face now; None when it is none of them."""
        try:
            return self.models.resolve(base)
        except hub.HubError:
            return None

    # ── serving ─────────────────────────────────────────────────────────────

    @staticmethod
    def _options(spec: dict) -> dict:
        """How the model is to be served: which engine, and the engine's own
        settings an owner may give (all optional)."""
        engine = spec.get("engine", "auto")
        if engine not in ENGINES:
            raise ServeError('"engine" is "auto" (the inference engine, and transformers when the engine cannot load the model), "vllm" (the engine alone) or "transformers"', code="bad_engine")
        eager = spec.get("eager", False)
        if not isinstance(eager, bool):
            raise ServeError('"eager" is true or false: true starts the engine sooner and answers slower (no compiled GPU graphs)', code="bad_engine")
        context = spec.get("context")
        if context is not None and (not isinstance(context, int) or isinstance(context, bool) or not CONTEXT_MIN <= context <= CONTEXT_MAX):
            raise ServeError(f'"context" is how many tokens the engine reads in one chat, prompt and answer together: a whole number from {CONTEXT_MIN} to {CONTEXT_MAX}', code="bad_engine")
        quantize = spec.get("quantize")
        if quantize not in (None, "fp8", "4bit"):
            raise ServeError('"quantize" is "fp8": the engine reads the weights at 8 bits, faster on GPUs that have 8-bit units (RTX PRO 6000, RTX 5090, RTX 4090, H100, H200, B200, B300), its answers close to the full weights\' and not the same; '
                             'or "4bit": the weights are read at 4 bits, for a model its GPU cannot hold at 8, its answers further from the full weights\' (the engine reads them so too, many chats at once; transformers where the engine cannot)', code="bad_engine")
        if quantize == "fp8" and engine == "transformers":
            raise ServeError('"quantize": "fp8" is the engine\'s: transformers reads the weights whole, or at 4 bits ("4bit")', code="bad_engine")
        out = {"engine": engine, "eager": eager, "context": context}
        if quantize:
            out["quantize"] = quantize
        return out

    def start(self, spec) -> dict:
        if not isinstance(spec, dict):
            raise ServeError('the body is {"model": "<m_…, j_… or a base model>", "thinking": false}')
        thinking = spec.get("thinking", False)
        if not isinstance(thinking, bool):
            raise ServeError('"thinking" is true or false: whether the model thinks before it answers (models that can)')
        options = self._options(spec)
        model = spec.get("model")
        if not self.gpus and os.environ.get("AGENTGATES_ALLOW_CPU") != "1":
            raise ServeError("this machine sees no GPU, so nothing is served: the machine is told to us, and the GPUs should come back with a restart of the machine", 503, "no_gpu")
        with self.gate:
            cur = self.state()
            if cur and cur.get("state") in LIVE:
                if cur.get("model") == model and cur.get("thinking") == thinking and (cur.get("asked") or {"engine": "auto", "eager": False, "context": None}) == options:
                    return cur
                raise ServeError(f"{cur.get('model')} is served on this machine: one model at a time. Stop serving it first (DELETE /serve)", 409, "serving")
            self.jobs.settle()
            running = self.jobs.current()
            if running:
                raise ServeError(f"job {running} is training: a machine trains or serves, one at a time. Stop the job (POST /jobs/{running}/stop) or wait for its end", 409, "busy")
            target = self._resolve(model)
            if options["engine"] == "vllm":
                refusal = self.engine_refusal(target, options)
                if refusal:
                    raise ServeError(f"the engine does not serve {model}: {refusal}. Serve it with \"engine\": \"auto\" or \"transformers\"", 409, "engine_refused")
            fetch = target["base"] is not None and not self.models.ready(target["base"])
            state = {
                # What it answers as with its adapter off: the model under it.
                "model": model, "kind": target["kind"], "method": target["method"], "base": target.get("on") or target["base"], "thinking": thinking,
                **({"root": target["base"]} if target.get("on") else {}),
                **({"reads": target["reads"]} if target.get("reads") else {}),
                "state": "fetching" if fetch else "loading", "phase": f"fetching the base model {target['base']}" if fetch else "loading the model into the GPUs' memory",
                "startedAt": now_iso(), "readyAt": None, "endedAt": None, "by": None, "why": None, "code": None,
                "answered": 0, "tokensIn": 0, "tokensOut": 0, "lastAt": None, "image": self.version,
                "left": 0, "rentLeft": 0,
                # What was asked for, and what answers once it is ready.
                "asked": options, "engine": None, "engineWhy": None, "slots": None, "calls": None, "toolsListed": None, "template": None,
            }
            with self.lock:
                write_json(self.state_path, state)
                self.stopping = threading.Event()
                stopping = self.stopping
            threading.Thread(target=self._run, args=(target, state, stopping), name="serve", daemon=True).start()
        self._log(f"serving {model} ({target['method']}{', base ' + target['base'] if target['base'] and target['method'] != 'base' else ''}{', on the weights of ' + target['on'] if target.get('on') else ''}; engine {options['engine']})")
        return state

    def _next(self, lines: queue.Queue, timeout: float, stopping: threading.Event):
        """The serving process's next line that answers no chat ("ready" or
        "failed"), or None: it ended, the time ran out, or a stop came."""
        end = time.time() + timeout
        while time.time() < end:
            if stopping.is_set():
                return None
            try:
                msg = lines.get(timeout=1)
            except queue.Empty:
                continue
            return msg
        return None

    def experts_reading(self, target: dict, experts_four: bool) -> dict:
        """How a mixture's experts are read at 4 bits for this target, the
        serving spec's: the format they are made 4 bits in, and whether they
        alone are (every other weight at 16 bits). An adapter trained at 4
        bits is read as it trained (its model.json; train-v0.19.0's names no
        format, and made a layer's experts 4 bits in one call, "layer");
        anything else in the format a new training uses."""
        if not experts_four:
            return {"experts_format": None, "experts_alone": False}
        if target.get("trained_bits") == 4:
            return {"experts_format": target.get("experts_format") or hub.FORMAT_LAYER, "experts_alone": bool(target.get("experts_alone"))}
        return {"experts_format": hub.FORMAT_NEW, "experts_alone": False}

    def four_bits_needed(self, target: dict) -> bool:
        """Whether this model is read at 4 bits with nothing asked: a base
        (dense, or a mixture whose experts the image reads at 4 bits) whose
        weights at full width do not fit the machine's GPUs, and at 4 bits
        do (an adapter trained at 4 bits on a small card is served on that
        card; the second model's review of session 21, finding 6)."""
        if not self.gpus or not target.get("base"):
            return False
        entry = self.models.entry(target["base"])
        # A model trained with its experts alone at 4 bits (spread across
        # GPUs) is read so: its other weights at 16 bits, a checkpoint kept
        # at 8 bits opened to 16 first.
        alone = bool(target.get("trained_bits") == 4 and target.get("experts_alone"))
        if entry is None or hub.four_bit_problem(entry, opened=alone):
            return False
        total = sum(float(g.get("memoryGb") or 0) for g in self.gpus) * 1e9
        if not total:
            return False
        four = hub.alone_bytes(entry) if alone else hub.four_bit_bytes(entry)
        return hub.train_bytes(entry) * SERVE_ROOM > total and four * SERVE_ROOM <= total

    def engine_refusal(self, target: dict, asked: dict | None = None) -> str | None:
        """Why the inference engine does not serve this model as asked, or
        None. With its weights read at 4 bits (`asked`'s "quantize") the
        engine serves a model that one GPU holds, on that GPU: a dense one,
        or a mixture whose experts the image reads at 4 bits as the trainer
        does (server/fourbit_engine.py, Train your AI session 28); 4 bits
        across several GPUs is proven nowhere (the second model's review,
        Train your AI session 24)."""
        if self.engine is None:
            return "this machine's image has no inference engine"
        if not self.gpus:
            return "this machine sees no GPU, and the engine serves on GPUs"
        entry = self.models.entry(target["base"]) if target.get("base") else None
        if entry is not None and entry.get("architecture"):
            support = hub.support_of(entry["architecture"])
            if not support["engine"]:
                return f"the engine (vLLM {hub.architectures().get('vllm')}) does not serve {entry.get('architecture')}"
            if target["method"] == "lora" and not support["engineAdapters"]:
                return f"the engine serves {entry.get('architecture')}, but not with an adapter"
            if target["method"] == "lora" and entry.get("model_type") in hub.SERVED_AT_4_BITS_ALONE and target.get("trained_bits") != 4:
                # It would load the whole model before it turned the adapter down.
                return f"the engine names {entry.get('architecture')}'s layers otherwise than an adapter on it does"
        if (asked or {}).get("quantize") == "4bit":
            if entry is None:
                return "at 4 bits the engine reads a base model whose size is known, on one GPU"
            if target.get("trained_bits") == 4 and target.get("experts_alone"):
                return "this model trained with only its experts at 4 bits, across GPUs, and the engine reads every weight at 4 bits: transformers serves it as it trained"
            problem = hub.four_bit_problem(entry)
            if problem:
                return f"the engine does not read this model at 4 bits: {problem}"
            one = min(float(g.get("memoryGb") or 0) for g in self.gpus) * 1e9
            if hub.four_bit_bytes(entry) * SERVE_ROOM > one:
                return "at 4 bits the engine reads a model on one GPU, and one of this machine's does not hold it"
            if hub.experts_four(entry) and (hub.experts_layer_values(entry) or 0) * 2 // 3 > hub.FOUR_BIT_MAX_VALUES:
                # vllm-bnb-plugin reads a layer's experts back in one call,
                # which counts at most FOUR_BIT_MAX_VALUES values (transformers'
                # serving reads them in runs of whole experts).
                return "at 4 bits the engine reads a layer's experts back in one call, and this model's layers hold more values than that call counts"
        # An adapter on a mixture of experts (attention, linear-attention and
        # shared layers, as the trainer makes it) is the engine's too: proven
        # on a GPU with Qwen3.6 35B-A3B, 17 of 18 trained answers (Train your
        # AI session 20, proof 3d).
        return None

    def _plan(self, target: dict, asked: dict) -> tuple[list[tuple[str, list[str]]], str | None]:
        """Which serving processes to try, in order, and why the engine is
        not among them (None when it is first)."""
        if asked["engine"] == "transformers":
            return [("transformers", self.worker)], "transformers was asked for"
        # Weights read at 4 bits are the engine's too (its bitsandbytes
        # plugin, from train 0.15.0), for a dense model one GPU holds: the
        # engine first, and transformers when the engine cannot read this
        # model so.
        refusal = self.engine_refusal(target, asked)
        if refusal:
            return [("transformers", self.worker)], refusal
        if asked["engine"] == "vllm":
            return [("vllm", self.engine)], None
        return [("vllm", self.engine), ("transformers", self.worker)], None

    def _launch(self, command: list[str], env: dict, stopping: threading.Event, timeout: float = LOAD_TIMEOUT_S):
        """Starts a serving process and waits for its first line. Its answers
        go to the chats that wait for them, by id (`self.waiters`). Answers
        (the process, its first line); the process is ended when a stop came."""
        with self.log_path.open("ab") as log:
            proc = subprocess.Popen([*command, str(self.spec_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                    cwd=str(self.dir), env=env, start_new_session=True)
        lines: queue.Queue = queue.Queue()
        waiters: dict[str, queue.Queue] = {}
        ended = threading.Event()

        def pump() -> None:
            for raw in proc.stdout:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                rid = msg.get("id")
                if rid is None:
                    lines.put(msg)
                    continue
                with self.lock:
                    mine = waiters.get(rid)
                if mine is not None:
                    mine.put(msg)
            lines.put(None)
            # Every chat still waiting hears that the process is gone.
            with self.lock:
                ended.set()
                waiting = list(waiters.values())
            for mine in waiting:
                mine.put(None)

        threading.Thread(target=pump, name="serve-out", daemon=True).start()
        # A stop sees the process here and ends it, or this sees the stop
        # and ends it itself, never having put it here: a stop that came
        # between the state turning to loading and this line found no
        # process to end, and the one put here after it stayed, ended, as
        # the door's own until the next model was served.
        with self.lock:
            stopped = stopping.is_set()
            if not stopped:
                self.proc, self.lines, self.waiters, self.ended = proc, lines, waiters, ended
        if stopped:
            self._kill(proc)
            return proc, None
        return proc, self._next(lines, timeout, stopping)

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
            if target.get("reads"):
                files += files_digest(Path(target["weights"]))
            asked = dict(state.get("asked") or {"engine": "auto", "eager": False, "context": None})
            # Read at 4 bits with nothing asked when only so the GPUs hold it:
            # said in the serving state, apart from what the owner asked.
            # Under "engine": "vllm" only where the engine reads this model
            # at 4 bits: the engine alone was asked for.
            if not asked.get("quantize") and self.four_bits_needed(target) \
                    and (asked.get("engine") != "vllm" or self.engine_refusal(target, {"quantize": "4bit"}) is None):
                asked["quantize"] = "4bit"
                self._set(bits=4, phase="the weights at full width do not fit this machine's GPUs: reading them at 4 bits")
            identity = identity_of(state["model"], target, state["thinking"], files, asked.get("quantize"))
            # The door's own decision, which both serving processes follow: a
            # mixture's experts are read at 4 bits where the door plans a
            # mixture at 4 bits (its model type listed, its experts' size
            # known and within what bitsandbytes counts), from the base's
            # entry; elsewhere they stay at 16 bits, as before (a model's own
            # config can name experts it has none of: a dense Nemotron-H
            # trained in full; the second model's review of Train your AI
            # session 28, second pass).
            base_entry = self.models.entry(target["base"]) if target.get("base") else None
            alone = bool(target.get("trained_bits") == 4 and target.get("experts_alone"))
            experts_four = bool(asked.get("quantize") == "4bit" and base_entry is not None and hub.experts_four(base_entry, opened=alone))
            reading = self.experts_reading(target, experts_four)
            spec = {"model": state["model"], "method": target["method"], "path": target["path"] or base_path,
                    "base": {"id": target["base"], "path": base_path} if base_path else None,
                    # The weights an adapter sits on, when they are not its base's.
                    **({"weights": target["weights"], "on": target["on"]} if target.get("weights") else {}),
                    "thinking": state["thinking"], "gpus": len(self.gpus), "safetensors_only": self.rent,
                    # A machine that serves renters reads every model with its base's tokenizer and template.
                    "tokenizer_from_base": self.rent,
                    # The engine's own: the GPUs it shares the model across, how
                    # many chats it answers at once, what the owner asked of it,
                    # where it keeps what it builds, and the weights' size.
                    "gpu_list": self.gpus, "slots": ENGINE_SLOTS, "eager": asked.get("eager", False), "context": asked.get("context"), "quantize": asked.get("quantize"),
                    "experts_four": experts_four, **reading,
                    "cache": str(self.engine_cache), "bytes": (self.models.entry(target["base"]) or {}).get("bytes") if target["base"] else None}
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
            plan, engine_why = self._plan(target, asked)
            first = None
            served_by = plan[0][0]
            for i, (name, command) in enumerate(plan):
                served_by = name
                if i:
                    self._set(phase="loading the model into the GPUs' memory with transformers (the engine did not load it)")
                proc, first = self._launch(command, env, stopping, ENGINE_LOAD_TIMEOUT_S if name == "vllm" else LOAD_TIMEOUT_S)
                if stopping.is_set():
                    self._kill(proc)
                    return
                if first and first.get("ready"):
                    break
                hung = name == "vllm" and first is None and proc.poll() is None
                why = (first or {}).get("failed") or (f"it had not loaded the model after {ENGINE_LOAD_TIMEOUT_S // 60} minutes" if hung else None) or self._last_line() or "the model did not load within the hour"
                self._kill(proc)
                self._log(f"{state['model']} did not load with {name}: {why}")
                if i + 1 < len(plan):
                    engine_why = f"the engine did not load it: {why}"[:400]
                    continue
                self._fail("load_failed", f"the model did not load: {why}")
                return
            slots = first.get("slots")
            slots = slots if isinstance(slots, int) and not isinstance(slots, bool) and 1 <= slots <= 256 else 1
            self.line.set_slots(slots)
            with self.lock:
                cur = read_json(self.state_path, {}) or {}
                if stopping.is_set() or cur.get("state") not in LIVE:
                    return
                calls, listed, ours = first.get("calls"), first.get("toolsListed"), first.get("template")
                cur.update(state="ready", phase="ready", readyAt=now_iso(), memoryGb=first.get("memoryGb"), context=first.get("context"), device=first.get("device"),
                           engine=str(first.get("engine") or served_by)[:80], engineWhy=engine_why, slots=slots,
                           calls=calls if isinstance(calls, str) and calls in T.FORMS else None,
                           toolsListed=listed if isinstance(listed, bool) else None,
                           # The model's chats are written by the door's own
                           # template (its repository ships none): the type.
                           template=ours if isinstance(ours, str) and ours in T.CARRIED else None)
                write_json(self.state_path, cur)
            self._log(f"{state['model']} is ready on {first.get('device')} ({cur['engine']}, {slots} chat{'s' if slots > 1 else ''} at once)")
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
                    # The chats still waiting hear it from their process's end.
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

        rid: str | None = None
        waiters: dict | None = None
        try:
            # Gone as its turn came: the model is not asked.
            if not still_there():
                self._left(renter, "as its chat's turn came: the model was not asked")
                raise CallerGone()
            rid = secrets.token_hex(8)
            # This chat's answer comes here, whatever else the process answers
            # meanwhile.
            mine: queue.Queue = queue.Queue()
            with self.lock:
                proc, waiters = self.proc, self.waiters
                if proc is None or self.ended.is_set() or proc.poll() is not None:
                    raise ServeError("the model is no longer served on this machine: serve it again", 409, "not_serving")
                waiters[rid] = mine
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
                    msg = mine.get(timeout=min(left, GONE_POLL_S if gone is not None and not stopped else 5))
                except queue.Empty:
                    continue
                if msg is None:
                    if stopped:
                        self._left(renter, "while the model answered: the answer was stopped")
                        raise CallerGone()
                    raise ServeError(f"the serving process ended while it answered: {self._last_line() or 'no words'}", 502, "serve_failed")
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
            if waiters is not None and rid is not None:
                with self.lock:
                    waiters.pop(rid, None)
            self.line.leave(ticket)
