"""Training jobs: one at a time, on every GPU of the machine.

A job is a goal (imitate, prefer, reward, or the owner's own code), a base
model, the owner's files and, if asked, market data fetched on the machine.
It runs in three steps: preparing (the base model fetched and checked, the
data fetched and its rows checked), training (the trainer, or the owner's
command, in a process of its own with its output in the job's log), and an
end: done, failed or stopped. The trained model is written to the job's
output folder on the machine's disk and stays there.

Sealed weights (seal.py, sealed.py): a job that names its owner's key
("sealTo": "k2.…") has its output sealed to that key when it is done, into
/data/sealed/<model>/, before the job reads done; a job's output can also be
sealed later (seal). A job may start from a model opened on this machine with
its owner's grant ("from": "m_…"): an adapter goes on with its own settings,
on the weights it was trained on; from a model trained in full, "method":
"full" goes on with every weight where it ended, and an adapter (the default)
trains on top of it. That adapter's weights are the model's, not the base's:
they are kept at 16 bits in the job's folder before the GPUs start
(trainer/weights16.py), the adapter trains on them, and the trained model
holds them (its "weights" folder), so it is served on what it trained on
whatever becomes of the model it was trained on top of.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import cluster as C
from . import datafeed, hub, launch, rows
from . import seal as S
from .files import FileError, Files
from .models import ModelError, Models
from .sealed import OPENED_MAX, OPEN_SPARE, WEIGHTS, base_of
from .store import read_json, write_json

# What a machine whose owner ran their own code ("goal": "code") says to the
# AI door's chat from then on (Train your AI session 19; Carlos 2026-12-16,
# on a training machine that refused renters: "users should be able to use it
# for whatever they want"). Any machine runs its owner's code, plain or
# confidential, renters or not; a machine where it ran never answers renters
# again, so no code of the owner's ever runs beside a renter's question, even
# one left running after its job.
OWNER_CODE_WORDS = ("this machine ran its owner's own code, so it answers no renters from then on: "
                    "a rented model is asked on a machine where no code of its owner's has run")

STOP_GRACE_S = 30
# A preset on several GPUs whose trainer wrote nothing this long is hung: its
# processes wait for each other, on paid time, up to PyTorch's own limit of
# two hours. Before its first step it reads the model; between steps, never
# less than half an hour, or thirty of its steps (the second model's review
# of Train your AI session 32, finding 8).
SILENT_FIRST_S = 3600
SILENT_S = 1800
# A model one GPU cannot hold trains spread across every GPU (FSDP2), one
# process a GPU: the trainer spreads it as it loads, each process reading
# only its own share of the weights from the files (trainer/spread.py), so
# no process holds the whole model; every layer is gathered when it is
# worked on and its activations worked out again on the way back; the
# trained adapter, the same on every GPU, is saved once. Before Train your
# AI session 22 the first process read the whole model at full width
# (accelerate's FSDP loading), more memory than a machine has for the
# largest models.
LOG_PAGE_MAX = 1 << 20
END_STATES = ("done", "failed", "stopped")
# A job's end is written a moment before its thread is over (its last log
# line, the word to a cluster's other machines). Whoever read "done" and asked
# for the next thing in that moment was told a job is running (the image's own
# tests met it, 2026-12-27): it is waited for, seconds at most.
OVER_S = 5.0

# Each setting a preset takes: (kind, low, high). Anything else is refused.
SETTINGS = {
    "method": ("choice", ("lora", "full")),
    # The base weights read at 4 bits for an adapter (16: never; absent: when
    # nothing at full width fits the machine). Dense models, and the
    # mixtures of experts in architectures.json's fourBitExperts.
    "bits": ("choice", (4, 16)),
    "epochs": ("float", 0.01, 100.0),
    "max_steps": ("int", 1, 10_000_000),
    "learning_rate": ("float", 1e-9, 1e-2),
    "batch_size": ("int", 1, 1024),
    "grad_accum": ("int", 1, 1024),
    "max_length": ("int", 64, 262_144),
    "lora_r": ("int", 1, 1024),
    "lora_alpha": ("int", 1, 4096),
    "lora_dropout": ("float", 0.0, 0.9),
    "warmup": ("float", 0.0, 0.99),
    "seed": ("int", 0, 2**31 - 1),
    "save_every": ("int", 1, 10_000_000),
    "beta": ("float", 0.0, 10.0),
    "generations": ("int", 2, 256),
    "max_completion_length": ("int", 8, 65_536),
    "temperature": ("float", 0.01, 5.0),
    "gradient_checkpointing": ("bool",),
}


class JobError(Exception):
    def __init__(self, words: str, status: int = 400, code: str = "bad_job"):
        super().__init__(words)
        self.status = status
        self.code = code


def now_iso(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t))


def clean_settings(raw) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise JobError('"settings" is an object, like {"epochs": 1, "learning_rate": 0.0001}')
    out = {}
    for key, value in raw.items():
        rule = SETTINGS.get(key)
        if rule is None:
            raise JobError(f'no setting "{key}": the settings are {", ".join(sorted(SETTINGS))}', code="bad_setting")
        kind = rule[0]
        if kind == "choice":
            if isinstance(value, bool) or value not in rule[1]:
                raise JobError(f'"{key}" is one of {", ".join(str(c) for c in rule[1])}', code="bad_setting")
        elif kind == "bool":
            if not isinstance(value, bool):
                raise JobError(f'"{key}" is true or false', code="bad_setting")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise JobError(f'"{key}" is a number', code="bad_setting")
            if kind == "int" and float(value) != int(value):
                raise JobError(f'"{key}" is a whole number', code="bad_setting")
            if not rule[1] <= value <= rule[2]:
                raise JobError(f'"{key}" is from {rule[1]} to {rule[2]}', code="bad_setting")
            value = int(value) if kind == "int" else float(value)
        out[key] = value
    return out


def rows_at_once(goal: str | None, settings: dict | None) -> int:
    """How many rows a step of this goal holds together at the least: a pair's
    two answers, every answer the reward goal writes to a prompt."""
    return int((settings or {}).get("generations") or 8) if goal == "reward" else 2 if goal == "prefer" else 1


def room_words(goal: str | None, settings: dict | None, tokens: int) -> str:
    """What a step has room for, in words, by its goal."""
    rows = rows_at_once(goal, settings)
    if rows == 1:
        return f"rows of about {tokens} tokens"
    return f"{'pairs of answers' if goal == 'prefer' else f'{rows} answers at once'}, each with its prompt about {tokens // rows} tokens"


class Steps:
    """Whether a preset's trainer still says anything: its progress (each
    step, each part of one, each evaluation batch) and its log."""

    def __init__(self, folder: Path):
        self.files = (folder / "progress.json", folder / "log.txt")
        self.seen, self.at, self.step, self.step_at, self.took = None, time.monotonic(), None, 0.0, []

    def hung(self) -> str | None:
        """Why the job is taken for hung, in words, or None."""
        now = time.monotonic()
        seen = tuple((f.stat().st_mtime_ns, f.stat().st_size) if f.exists() else None for f in self.files)
        if seen != self.seen:
            self.seen, self.at = seen, now
            step = (read_json(self.files[0]) or {}).get("step")
            if isinstance(step, int) and step != self.step:
                if self.step is not None and step > self.step:
                    self.took = [*self.took, (now - self.step_at) / (step - self.step)][-20:]
                self.step, self.step_at = step, now
            return None
        limit = SILENT_FIRST_S if self.step is None else max(SILENT_S, 30 * sorted(self.took)[len(self.took) // 2] if self.took else 0)
        if now - self.at <= limit:
            return None
        return (f"its trainer has said nothing for {(now - self.at) / 60:.0f} minutes " + ("before its first step" if self.step is None else f"after step {self.step}")
                + ": its processes wait for each other and would hold the GPUs, so the job was ended")


class Jobs:
    def __init__(self, root: Path, models: Models, files: Files, *, api: str, grant, gpus: list[dict], trainer: list[str] | None = None, version: str = "dev", sealed=None, owner: str = "", gate: threading.Lock | None = None):
        self.root = root
        # A machine trains or serves (serving.py): both take this lock to look
        # at the other before they start, and `serving` says what is served.
        self.gate = gate or threading.Lock()
        self.serving = None  # () -> the model served or being made ready, or None
        # A plain machine (the door sets it): its data meter stops its owner's
        # code at the data its price covers.
        self.plain = False
        # A machine that serves renters (the door sets it): once its owner's
        # code ran, it answers renters no more (OWNER_CODE_WORDS).
        self.rent = False
        # Where it is written, before the owner's code first runs, that it
        # ran (the door sets it beside its other records).
        self.owner_code_path = root / "owner-code.json"
        self.sealed = sealed  # sealed.Sealed: where sealed models are kept and opened
        # (job_id, model, base) once a job's model is sealed: the door sends it
        # to Agentgates' storage when its owner gave it a store grant.
        self.after_seal = None
        self.owner = owner
        self.root.mkdir(parents=True, exist_ok=True)
        self.models = models
        self.files = files
        self.api = api
        self.grant = grant  # () -> the grant header text, or None
        self.gpus = gpus
        self.trainer = trainer
        # How many bytes of earlier models are still on their way to storage,
        # or None where a model encrypted here does not go there by itself
        # (the door says: the owner's computer gave it no store grant).
        self.to_store = lambda: None
        # The step that keeps the weights an adapter trains on, when they are
        # a model's of the owner's own (a test's stand-in when it names one).
        self.keeper: list[str] | None = None
        # The other machines of this one's cluster (cluster.Cluster), or None:
        # the door sets it. A job that takes every GPU then runs on all of
        # them; one that trains on one GPU runs here alone.
        self.cluster: C.Cluster | None = None
        self.version = version
        self.lock = threading.Lock()
        self.running: dict[str, dict] = {}  # id -> {"thread", "proc", "stop"}
        self._recover()

    # ── reading ─────────────────────────────────────────────────────────────

    def _dir(self, job_id: str) -> Path:
        if not (job_id.startswith("j_") and len(job_id) == 12 and all(c in "0123456789abcdef" for c in job_id[2:])):
            raise JobError(f'no job "{job_id[:40]}"', 404, "unknown_job")
        return self.root / job_id

    def get(self, job_id: str) -> dict:
        status = read_json(self._dir(job_id) / "status.json")
        if status is None:
            raise JobError(f'no job "{job_id}"', 404, "unknown_job")
        progress = read_json(self._dir(job_id) / "progress.json")
        if progress and status.get("state") == "training":
            status = {**status, **{k: progress[k] for k in ("step", "steps", "epoch", "loss", "reward") if k in progress}}
        return status

    def health(self) -> dict:
        """For the open /health: how many jobs this machine has taken and the
        state of the newest, so the sweep that watches training machines tells
        the founder when a job ends or fails. Never its words, its name or its
        model: those stay behind the owner's signature."""
        dirs = sorted(self.root.glob("j_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        state = "none"
        for d in dirs:
            status = read_json(d / "status.json")
            if status and isinstance(status.get("state"), str):
                state = status["state"] if status["state"] in ("preparing", "training", "sealing", *END_STATES) else "other"
                break
        return {"n": len(dirs), "state": state}

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.glob("j_*"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                out.append(self.get(d.name))
            except JobError:
                continue
        return out

    def settle(self) -> None:
        """Waits, OVER_S at most, for a job or an encryption whose end is
        written and whose thread is not over yet, so whoever read that end can
        start, serve, encrypt or delete at once. Never called with the lock."""
        with self.lock:
            runs = [(run.get("sealing"), run.get("sealing") or job_id, run["thread"]) for job_id, run in self.running.items() if run["thread"].is_alive() and not run.get("again")]
        for sealing, job_id, thread in runs:
            status = read_json(self.root / job_id / "status.json") or {}
            if ((status.get("sealed") or {}).get("state") not in (None, "sealing")) if sealing else status.get("state") in END_STATES:
                thread.join(OVER_S)

    def current(self) -> str | None:
        with self.lock:
            for job_id, run in self.running.items():
                if run["thread"].is_alive() and not run.get("sealing"):
                    return job_id
        return None

    def logs(self, job_id: str, start: int = 0, limit: int = 64 << 10) -> dict:
        status = self.get(job_id)
        path = self._dir(job_id) / "log.txt"
        size = path.stat().st_size if path.exists() else 0
        if start < 0:
            start = max(0, size + start)
        start = min(start, size)
        limit = max(1, min(limit, LOG_PAGE_MAX))
        text = b""
        if size:
            with path.open("rb") as f:
                f.seek(start)
                text = f.read(limit)
        return {"text": text.decode("utf-8", "replace"), "from": start, "next": start + len(text), "size": size, "done": status["state"] in END_STATES}

    def output_file(self, job_id: str, name: str) -> Path:
        """One file a job wrote, by its name under the output folder; never
        a path outside it."""
        self.get(job_id)
        out_dir = (self._dir(job_id) / "output").resolve()
        path = (out_dir / name).resolve()
        if out_dir not in path.parents or not path.is_file():
            raise JobError(f'no output "{name[:80]}" in job {job_id}', 404, "unknown_output")
        return path

    def outputs(self, job_id: str) -> list[dict]:
        self.get(job_id)
        out_dir = self._dir(job_id) / "output"
        if not out_dir.is_dir():
            return []
        return [
            {"name": str(p.relative_to(out_dir)), "bytes": p.stat().st_size}
            for p in sorted(out_dir.rglob("*")) if p.is_file() and not (p.name.startswith(".") and p.name.endswith(".sha256"))
        ]

    def _all_gpus(self, who: list[int] | None = None) -> list[dict]:
        """The GPUs a job may train on: this machine's, and those of the
        cluster's other machines it runs on (`who`, their numbers from 0)."""
        return self.gpus if self.cluster is None else self.cluster.gpus(self.gpus, who)

    def _across(self, job: dict) -> C.Cluster | None:
        """The cluster whose machines a job runs on, or None: this machine
        alone runs it."""
        return self.cluster if self.cluster is not None and len(job.get("who") or [0]) > 1 else None

    def _who(self, machines, suits=None) -> list[int]:
        """The machines a job runs on, by their numbers from 0: every one of
        the cluster, or as many as the job names of those here (`suits`:
        whether the job trains on so many)."""
        whole = self.cluster.place.machines if self.cluster is not None else 1
        if machines is not None:
            if isinstance(machines, bool) or not isinstance(machines, int) or machines < 1:
                raise JobError('"machines" is how many machines of the cluster the job runs on, a whole number from 1', code="bad_machines")
            if machines > whole:
                raise JobError(f'"machines": {machines}: ' + (f"this cluster has {whole}" if whole > 1 else "this machine is not one of a cluster"), code="bad_machines")
        if self.cluster is None:
            return [0]
        try:
            return self.cluster.pick(machines, self.gpus, suits)
        except C.ClusterError as err:
            raise JobError(str(err), 409, "cluster_not_whole")

    def _room_there(self, who: list[int], base: str | None, entry: dict | None, names: list[str], start_from: dict | None) -> None:
        """JobError when the disk of another machine the job runs on cannot
        hold what it brings: said before anything starts, never once the
        first machine has fetched it all."""
        size = lambda p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size if p.is_file() else 0
        files = sum(size(self.files.path(n)) for n in names)
        for p in {str(x) for x in ((start_from or {}).get("path"), ((start_from or {}).get("on") or {}).get("path")) if x}:
            files += size(Path(p))
        words = self.cluster.room(who, self.models.dir_of(base).name if entry is not None else None, int((entry or {}).get("bytes") or 0), files)
        if words:
            raise JobError(words, 409, "disk_full")

    # ── starting ────────────────────────────────────────────────────────────

    def check(self, spec) -> dict:
        """The job as it will run, or JobError with what is wrong. Nothing is
        started and no GPU time is spent here."""
        if not isinstance(spec, dict):
            raise JobError("a job is a JSON object")
        goal = spec.get("goal")
        if goal not in rows.GOALS:
            raise JobError(f'"goal" is one of {", ".join(rows.GOALS)}', code="bad_goal")
        base = spec.get("base")
        entry = None
        if base is not None:
            if not isinstance(base, str):
                raise JobError('"base" is a listed model\'s id or <org>/<name>@<revision>', code="unknown_base")
            try:
                # A listed model, or any open model on Hugging Face named by
                # its repository and revision, read from its API once.
                entry = self.models.resolve(base)
            except hub.HubError as err:
                raise JobError(str(err), err.status, err.code)
        if goal != "code" and base is None:
            raise JobError('"base" names the model to train (GET /models lists them)', code="base_required")
        if goal != "code" and not self.gpus and os.environ.get("AGENTGATES_ALLOW_CPU") != "1":
            raise JobError("this machine sees no GPU, so nothing is trained: the machine is told to us, and the GPUs should come back with a restart of the machine", 503, "no_gpu")
        names = spec.get("data") or []
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise JobError('"data" is a list of file names sent to the machine (PUT /files/<name>)')
        datasets = spec.get("datasets") or []
        if not isinstance(datasets, list) or len(datasets) > 50:
            raise JobError('"datasets" is a list of at most 50 market data spans to fetch')
        try:
            datasets = [datafeed.check_spec(d) for d in datasets]
        except datafeed.FeedError as err:
            raise JobError(str(err), code="bad_dataset")
        outs = [d["out"] for d in datasets]
        if len(set(outs)) != len(outs):
            raise JobError("two datasets write the same \"out\" file", code="bad_dataset")
        for name in names:
            try:
                if self.files.info(name) is None:
                    raise JobError(f'no file "{name}" on the machine: send it first (PUT /files/{name})', 404, "unknown_file")
            except FileError as err:
                raise JobError(str(err), code="bad_name")
        if goal != "code":
            if not names and not datasets:
                raise JobError('"data" names the files to train on', code="data_required")
            if datasets and not names:
                raise JobError('market data alone is not rows to train on: write rows from it with your own code ("goal": "code"), or send rows in "data"', code="data_required")
            for name in names:
                try:
                    rows.check_file(goal, self.files.path(name))
                except (rows.RowError, ValueError, UnicodeDecodeError) as err:
                    raise JobError(f"{err}", code="bad_rows")
        evals = spec.get("eval") or []
        if not isinstance(evals, list) or not all(isinstance(n, str) for n in evals):
            raise JobError('"eval" is a list of file names')
        for name in evals:
            if self.files.info(name) is None:
                raise JobError(f'no file "{name}" on the machine', 404, "unknown_file")
            if goal != "code":
                try:
                    rows.check_file(goal, self.files.path(name))
                except (rows.RowError, ValueError) as err:
                    raise JobError(f"{err}", code="bad_rows")
        code = spec.get("code")
        if goal == "code":
            if not isinstance(code, dict) or not isinstance(code.get("run"), str) or not code["run"].strip():
                raise JobError('"code" is {"file": "<a .tar.gz, .tgz, .tar or .py you sent>", "run": "<the command>"}', code="code_required")
            if len(code["run"]) > 4000:
                raise JobError('"run" is one command line, 4,000 characters at most', code="code_required")
            if code.get("file") is not None:
                f = code["file"]
                if not isinstance(f, str) or self.files.info(f) is None:
                    raise JobError(f'no file "{str(f)[:60]}" on the machine: send your code first', 404, "unknown_file")
                if not f.endswith((".tar.gz", ".tgz", ".tar", ".py")):
                    raise JobError("the code file is a .tar.gz, .tgz, .tar or .py", code="bad_code")
        elif code is not None:
            raise JobError('"code" goes with "goal": "code"', code="bad_code")
        name = spec.get("name")
        if name is not None and (not isinstance(name, str) or len(name) > 80):
            raise JobError('"name" is a label of 80 characters at most')
        seal_to = spec.get("sealTo")
        if seal_to is not None:
            try:
                S.decode_public_key(seal_to)
            except S.SealError as err:
                raise JobError(f'"sealTo" is the owner\'s version 2 key (k2.…): {err}', err.status if err.code == "seal_unavailable" else 400, err.code)
        start_from = self._check_from(spec.get("from"), goal, base)
        settings = clean_settings(spec.get("settings"))
        if start_from and goal != "code":
            if start_from["method"] == "lora" and settings.get("method") == "full":
                # Said before any other: "every weight needs about 64 GB"
                # first would send its owner to buy a larger machine that
                # then refuses the same job for this.
                raise JobError(f'{start_from["model"]} is an adapter: it goes on as an adapter (leave out "method", or "lora")', code="bad_setting")
            if start_from["method"] != "lora" and settings.get("method", "lora") == "lora":
                # An adapter on top of a model trained in full.
                start_from["on"] = {"model": start_from["model"], "path": start_from["path"], "opened": start_from["model"]}
        if entry is not None and entry.get("moe") and settings.get("lora_dropout", 0) > 0 and settings.get("method", "lora") == "lora":
            raise JobError(f'{base} is a mixture of experts: its adapters take no dropout ("lora_dropout": 0)', code="bad_setting")
        if entry is not None and goal != "code" and start_from and start_from["method"] == "lora" and hub.experts_left(entry) and self._trains_experts(start_from["path"]):
            entry = {**entry, "expertsTrained": True}
        planned = goal != "code" and entry is not None and bool(self.gpus)

        def suits(machines: int) -> bool:
            """Whether the job trains on so many of the cluster's machines,
            its experts whole on their GPUs where they divide by any."""
            if not planned:
                return True
            try:
                plan = self._parallel_for(base, entry, settings, goal, None, self.gpus * machines)
            except JobError:
                return False
            # (A mixture whose experts stay whole where they divide by the
            # GPUs is never sent to a number they do not divide by.)
            return plan.get("parallel") != "shard" or not hub.experts_whole({**entry, "experts": 2}, 2) or hub.experts_whole(entry, machines * len(self.gpus))

        who = self._who(spec.get("machines"), suits)
        parallel = self._parallel_for(base, entry, settings, goal, who) if planned else None
        if parallel and parallel.get("parallel") == "one":
            who = [0]  # one GPU trains it: the first machine's
        if parallel and parallel.get("parallel") == "shard" and hub.experts_left(entry):
            parallel["expertsLeft"] = True
        if parallel and parallel.get("parallel") == "shard" and goal == "reward":
            # Unmeasured, and far from the price of a step: each word the
            # reward goal writes would gather every layer from every GPU (the
            # second model's review of Train your AI session 22).
            raise JobError(f"{base} is spread across this machine's GPUs, and the reward goal writes its answers a word at a time, each word gathering "
                           "every layer of the model from every GPU: train it here with imitate or prefer, or with reward on a machine whose GPU holds it",
                           code="reward_spread")
        if entry is not None:
            self._room_for(base, entry, settings if goal != "code" else {}, start_from if goal != "code" else None, bool(seal_to))
        if len(who) > 1:
            self._room_there(who, base, entry, [*names, *evals, *([code["file"]] if goal == "code" and code.get("file") else [])], start_from)
        if parallel and parallel.get("tokens"):
            how = "at 4 bits" if parallel.get("bits") == 4 else "spread across the GPUs" if parallel["parallel"] == "shard" else "with every weight trained" if settings.get("method") == "full" else "at 16 bits"
            self._rows_fit(base, goal, settings, int(parallel["tokens"]), how, [self.files.path(n) for n in names])
        if parallel and parallel.get("bits") == 4 and entry is not None and entry.get("moe") and settings.get("gradient_checkpointing") is False:
            # Each layer's experts are read back to 16 bits as it computes;
            # without its activations worked out again on the way back, every
            # layer would keep its copy (the second model's review of Train
            # your AI session 28, finding 2).
            raise JobError(f'{base} trains at 4 bits with its activations worked out again on the way back: leave out "gradient_checkpointing", or true',
                           code="bad_setting")
        return {
            "goal": goal, "base": base, "data": names, "eval": evals, "datasets": datasets,
            "settings": settings,
            "code": {"file": code.get("file"), "run": code["run"]} if goal == "code" else None,
            "name": name,
            "sealTo": seal_to,
            "from": start_from,
            "parallel": parallel,
            **({"who": who, "machines": len(who)} if self.cluster is not None else {}),
            **({"note": note} if (note := self._served_note(base, entry, parallel) if goal != "code" else None) else {}),
        }

    def _served_note(self, base: str, entry: dict | None, parallel: dict | None) -> str | None:
        """What the owner is told before they pay or start: a model this
        machine trains and does not answer with (on several machines the
        first one answers, alone)."""
        if entry is None or not parallel or not self.gpus:
            return None
        here = [float(g.get("memoryGb") or 0) for g in self.gpus]
        if entry.get("model_type") in hub.SERVED_AT_4_BITS_ALONE and parallel.get("bits") != 4:
            at_4 = hub.answer_problem(entry, {"parallel": "shard", "bits": 4}, here) is None
            return (f"an adapter trained on {base} at 16 bits is not served on this machine: the serving engine names this model's layers otherwise. It is yours to "
                    "download and serve elsewhere" + ('; trained with its experts at 4 bits ("bits": 4) it is served here' if at_4 else ""))
        problem = hub.answer_problem(entry, parallel, here)
        if problem is None:
            return None
        who = "this machine trains it and cannot answer with it" if self.cluster is None else "these machines train it, and the first one, which answers alone, cannot"
        return f"{base}: {who}: {problem}. The trained adapter is yours to download and serve on larger GPUs"

    def _parallel_for(self, base: str, entry: dict, settings: dict, goal: str | None = None, who: list[int] | None = None, gpus: list[dict] | None = None) -> dict:
        """How the model trains on this machine's GPUs, or those of the
        cluster's machines `who` names, or on `gpus` (door/hub.py plan_for):
        on one, a copy on each, or spread across all; JobError when it does
        not fit. A listed model keeps the machines its list names (measured
        or estimated when it was listed)."""
        method = settings.get("method", "lora")
        bits = settings.get("bits")
        gpus = self._all_gpus(who) if gpus is None else gpus
        n = len(gpus)
        copies = {"parallel": "one" if n == 1 else "replica", "gpus": n}
        if bits == 4:
            if method == "full":
                raise JobError('"bits": 4 trains an adapter on the weights read at 4 bits: leave out "method", or "lora"', code="bad_setting")
            # Across GPUs a mixture's experts alone are read at 4 bits, from
            # a checkpoint kept at 8 bits opened to 16 first (hub.py
            # four_bit_spread_plan).
            problem = hub.four_bit_problem(entry, opened=n > 1 and hub.experts_whole(entry, n))
            if problem:
                raise JobError(f"{base} does not train at 4 bits: {problem}", code="bad_setting")
        shape = self._gpu_shape(n)
        # Each GPU's memory as its kind is sold (the owner's computer decided
        # the purchase on the same number), else as its driver says it.
        kind = shape.split("x", 1)[1] if shape else ""
        sizes = [float(hub.GPU_GB.get(kind) or g.get("memoryGb") or 0) for g in gpus]
        listed = self.models.listed(base) is not None
        # (Every weight trained is always planned: its list says which GPUs
        # hold the weights, never the rows and the goal beside them.)
        if bits != 4 and method != "full" and listed and shape and shape in (entry.get("fits") or []):
            return copies
        if not all(sizes):
            # A GPU of no kind we know, whose memory its driver did not say:
            # a listed model is tried as before, any other is not guessed at.
            if listed and bits != 4:
                return copies
            raise JobError(f"this machine's GPUs did not say their memory, so whether {base} fits is unknown", 409, "gpu_unknown")
        copy = method == "full" and hub.second_copy(goal, settings)
        kept = method == "full" and settings.get("gradient_checkpointing") is False
        if kept and entry.get("moe"):
            # (More than a dense layer's: every expert's own is kept.)
            raise JobError(f'{base} is a mixture of experts: every weight of it trains with each layer\'s work worked out again on the way back. Leave "gradient_checkpointing" out, or true', code="bad_setting")
        plan = hub.plan_for(entry, sizes, method, bits, copy, kept, rows_at_once(goal, settings))
        if plan is not None:
            return plan
        if kept and hub.plan_for(entry, sizes, method, bits, copy) is not None:
            raise JobError(f'every weight of {base} trains on this machine ({n} x {min(sizes):.0f} GB) with each layer\'s work worked out again on the way back: kept on the GPU instead '
                           f'("gradient_checkpointing": false), it leaves no room for a row of {hub.FULL_KEPT_TOKENS} tokens. Leave "gradient_checkpointing" out, or true', code="bad_setting")
        need = hub.train_bytes(entry) * hub.LORA_ROOM / 1e9
        # At 4 bits: the weights, their room, and a row of FOUR_BIT_MIN_TOKENS.
        need4 = (hub.four_bit_need(entry) + hub.row_need(entry, hub.FOUR_BIT_MIN_TOKENS)) / 1e9
        have = f"{n} x {min(sizes):.0f} GB"
        spread4 = hub.four_bit_spread_need(entry, n) if n > 1 and hub.experts_whole(entry, n) and hub.experts_at_4_bits(entry, True) else None
        spread_words = (f", or about {(spread4 + hub.row_need(entry, hub.FOUR_BIT_MIN_TOKENS, spread=True)) / 1e9:.0f} GB on each of this machine's {n} GPUs "
                        "with its experts alone read at 4 bits") if spread4 is not None else ""
        if bits == 4:
            raise JobError(f"at 4 bits {base} needs about {need4:.0f} GB on one GPU to train an adapter on rows of {hub.FOUR_BIT_MIN_TOKENS} tokens{spread_words}, more than this machine holds ({have}): "
                           "a machine with a larger GPU, or more of them, trains it", code="does_not_fit")
        if method == "full":
            # (One GPU's: a copy on each of several needs more.)
            need = (hub.full_need(entry, copy) + hub.FULL_MIN_TOKENS * hub.full_token_bytes(entry)) / 1e9
            each = " on one GPU" if n > 1 else ""
            beside = f', the second copy of the model that "{goal}"{" with a beta" if goal == "reward" else ""} compares its answers with included' if copy else ""
            raise JobError(f'every weight of {base} needs about {need:.0f} GB of GPU memory{each} to train{beside}, more than this machine holds ({have}): '
                           'train adapters ("method": "lora"), or every weight on a machine with more GPU memory', code="does_not_fit")
        experts = entry.get("experts")
        if entry.get("moe") and n > 1 and isinstance(experts, int) and hub.experts_whole({**entry, "experts": 2}, 2) and not hub.experts_whole(entry, n) and need <= sum(sizes):
            # Its GPUs hold it, and not every layer's experts gathered on each.
            each = len(self.gpus) or 1
            fewer = next((m for m in range(n // each, 0, -1) if hub.experts_whole(entry, m * each) and hub.plan_for(entry, sizes[:m * each], method, bits, copy)), None) if self.cluster is not None else None
            raise JobError(f"{base} does not train across {n} GPUs ({have}): its {experts} experts a layer do not divide by {n}, so each GPU would gather every layer's as it works on it, more than it holds"
                           + (f'. It trains on {fewer} of these machines ("machines": {fewer})' if fewer else ": a machine whose GPUs divide them trains it"), code="does_not_fit")
        four = "" if hub.four_bit_problem(entry) else f', or about {need4:.0f} GB on one GPU with its weights read at 4 bits and rows of {hub.FOUR_BIT_MIN_TOKENS} tokens ("bits": 4)'
        raise JobError(f"{base} needs about {need:.0f} GB of GPU memory to train adapters{four}, more than this machine holds ({have}): "
                       "a machine with more GPUs, or larger ones, trains it", code="does_not_fit")

    @staticmethod
    def _rows_fit(base: str, goal: str, settings: dict, tokens: int, how: str = "at 4 bits", files=()) -> None:
        """JobError when a step at 4 bits, or with every weight trained
        (`how`), holds more than the GPU's room for rows (`tokens`, one row a
        step): a pair of answers is two rows, the reward goal writes
        `generations` answers of `max_completion_length` a step, a prompt of
        at least 128 tokens beside each, or as many as the shortest one of
        `files` holds: where even that one does not fit, or is longer than
        the "max_length" the settings name, no prompt is left to train on
        (longer ones are left out and said)."""
        if goal == "reward":
            gens = int(settings.get("generations", 8))
            answer = int(settings.get("max_completion_length", 512))
            room = tokens // gens - answer  # a prompt's (trainer/run.py)
            asked = int(settings.get("max_length") or room)
            shortest = rows.shortest_prompt(files, min(room, asked)) if room >= 128 else 0
            if asked < shortest <= room:
                raise JobError(f'"max_length" {asked} leaves out every prompt: the shortest is about {shortest} tokens. Raise it, or leave it out: {how} this machine\'s GPU holds '
                               f'a prompt of about {room} beside {gens} answers of up to {answer}', 409, "rows_too_long")
            if room < max(128, shortest):
                beside = f", each beside a prompt of about {shortest} tokens or more" if shortest > 128 else ""
                raise JobError(f'{how} this machine\'s GPU holds about {tokens} tokens a step beside {base}\'s weights, and the reward goal writes '
                               f'{gens} answers of up to {answer} tokens a step{beside}: fewer "generations", a shorter "max_completion_length", or a machine with a larger GPU', 409, "rows_too_long")
            return
        per_row = tokens // 2 if goal == "prefer" else tokens
        if int(settings.get("max_length", 0)) > per_row:
            what = "a pair of answers is two rows, so a row" if goal == "prefer" else "a row"
            raise JobError(f'{how} this machine\'s GPU holds about {tokens} tokens a step beside {base}\'s weights ({what} of about {per_row}), and "max_length" asks '
                           f'{settings["max_length"]}: a machine with a larger GPU trains such rows', 409, "rows_too_long")

    def _room_for(self, base: str, entry: dict, settings: dict, start_from: dict | None = None, seals: bool = False) -> None:
        """JobError when the base model still to be fetched is more than this
        machine may move (a plain machine's data cap) or hold (its disk, with
        room for what training writes): said before the job starts, never
        after hours of it (the second model's review of session 21, finding
        2: read at 4 bits, a model's files are about three times what the GPU
        holds). What training writes is counted with nothing left to fetch
        too: a machine that goes on from a model holds its base already. And
        what storing the trained model moves through a plain machine (`seals`:
        it is encrypted, and goes to storage by itself where the owner's
        computer lets it): past its allowance the machine takes no call for
        the rest of its paid time."""
        try:
            missing = self.models._missing(entry)
        except (OSError, KeyError, TypeError):
            return
        meter = getattr(self.models, "meter", None)
        # Beside it, for rows sent and outputs read (the meter counts every
        # byte through the door): a twentieth of the cap, two GB at most.
        if missing > 0 and meter is not None and meter.sync() + missing + min(2_000_000_000, meter.cap // 20) > meter.cap:
            raise JobError(f"{base}'s files are {missing / 1e9:.0f} GB to fetch, and " + meter.words(missing), 409, "data_cap")
        at16 = hub.train_bytes(entry)
        on = (start_from or {}).get("on")
        full = settings.get("method") == "full"
        # At 32 bits, or at 16 where that is more than a confidential
        # machine opens (_opens_in_memory).
        halved = full and 2 * at16 + OPEN_SPARE > OPENED_MAX
        makes = (at16 if halved else 2 * at16) if full else at16 + 200_000_000 if on else 200_000_000
        going = self.to_store() if meter is not None and seals and (full or on) else None
        if going is not None:
            moves = max(0, missing) + going + makes
            if meter.sync() + moves + min(2_000_000_000, meter.cap // 20) > meter.cap:
                holds = "every weight" if full else f"the weights of {on['model']} it trains on"
                raise JobError(f"the model this job makes holds {holds}, about {makes / 1e9:.0f} GB, and sending it to storage once it is trained would take this machine past what it may move: "
                               + meter.words(moves) + ', or leave "sealTo" out, and the model stays on this machine\'s disk alone', 409, "data_cap")
        # What training writes beside the model: an adapter, little; on top
        # of a model trained in full, that model's weights at 16 bits; every
        # weight trained, the model at 32 bits, twice that. Both are written
        # once more when the trained model is encrypted.
        writes, what = 2_000_000_000, ""
        if full:
            # Kept at 16 bits, the most at once is the model at 32 with that
            # copy beside it, before the one goes; else the model and its
            # encrypted copy, which asks for a GB more than it writes
            # (seal.py seal_output; an adapter's 2 GB above hold that GB).
            writes = 3 * at16 if halved else 4 * at16 + OPEN_SPARE
            parts = ["the model at 32 bits", "the copy at 16 it is kept as" if halved else "its encrypted copy"]
            every = int(settings.get("save_every") or 0)
            if every:
                # Each checkpoint holds the weights and Adam's two means at 32
                # bits, six times the 16-bit size: one every `save_every`
                # steps and one at the end, two of them kept (trainer/run.py).
                # A third is written before the oldest goes, and is gone
                # before the trained model is written.
                made = -(-int(settings["max_steps"]) // every) if settings.get("max_steps") else 3
                writes += min(2, made) * 6 * at16
                parts.append("a checkpoint of every weight" if made == 1 else 'the two checkpoints "save_every" keeps')
            what = f" ({', '.join(parts)}{'' if halved else ', and a GB kept free'})"
            if every and made > 2 and 3 * 6 * at16 > writes:
                writes, what = 3 * 6 * at16, ' (three checkpoints of every weight, before the oldest goes)'
        elif on:
            writes, what = 2 * at16 + 2_000_000_000, f" (the weights of {on['model']} it trains on, kept beside it at 16 bits, and their encrypted copy)"
        try:
            free = shutil.disk_usage(self.models.root).free
        except OSError:
            return
        if max(0, missing) + writes > free:
            fetch = f"{base}'s files are {missing / 1e9:.0f} GB to fetch and training" if missing > 0 else "training"
            raise JobError(f"{fetch} writes about {writes / 1e9:.0f} GB{' more' if missing > 0 else ''}{what}, and this machine's disk has {free / 1e9:.0f} GB free: "
                           + ('leave "save_every" out, ' if full and settings.get("save_every") else "")
                           + "delete the output of a job you no longer need there (agentgates train forget <job>), or train it on a machine with a larger disk", 409, "disk_full")

    def _check_from(self, model, goal: str, base) -> dict | None:
        """A model opened on this machine (POST /sealed/<model>/open) to start
        from: its folder, what it is, and its base model, which the job's must
        be."""
        if model is None:
            return None
        if self.sealed is None:
            raise JobError('"from" needs the machine\'s sealed models', 503, "no_sealed")
        try:
            folder = self.sealed.opened_folder(model)
            state = self.sealed.opened(model)
        except S.SealError as err:
            # Said with what to run next: a CLI that buys the machine in the
            # same step opens nothing on it (until CLI 0.218.0).
            more = f": load it first (agentgates train load {model}), then start the job again" if isinstance(model, str) and S.MODEL_ID.fullmatch(model) else ""
            raise JobError(f'"from": {err}{more}', err.status, err.code)
        record = read_json(folder / "model.json") or {}
        method = record.get("method") or ("lora" if (folder / "adapter_config.json").is_file() else "full")
        opened_base = base_of(record)
        on = None
        if goal != "code":
            if not opened_base:
                raise JobError(f'{model} names no base model in its model.json, so no preset can go on from it: start from it with your own code ("goal": "code")', code="bad_from")
            if base != opened_base:
                raise JobError(f'{model} was trained from {opened_base}: name that base ("base": "{opened_base}")', code="bad_from")
            if method == "lora" and not (folder / "adapter_config.json").is_file():
                raise JobError(f"{model} holds no adapter_config.json to go on from", code="bad_from")
            if method != "lora" and not ((folder / "config.json").is_file() and any(folder.glob("*.safetensors"))):
                raise JobError(f"{model} holds no model to go on from: no weights in safetensors beside a config.json", code="bad_from")
        if method == "lora":
            # An adapter trained on top of a model trained in full goes on on
            # that model's weights, never the base's.
            try:
                under = self.sealed.weights_under(model, folder)
            except S.SealError as err:
                if goal != "code":
                    raise JobError(f'"from": {err}', err.status, err.code)
                # Its owner's own code runs all the same, told in its log that
                # what the adapter was trained on is not here, and never given
                # the base's folder for it.
                on = {"model": None, "path": None, "why": str(err)}
            else:
                on = {"model": under["model"], "path": str(under["path"]), "opened": under["opened"]} if under else None
        return {"model": model, "path": str(folder), "method": method, "base": opened_base, "goal": state.get("goal") or record.get("goal"), "on": on}

    @staticmethod
    def _trains_experts(folder: str) -> bool:
        """Whether an adapter trained its mixture's experts themselves (PEFT's
        target_parameters in its adapter_config.json, or, in one its owner's
        own code made, its weights' names: trainer/adapter.py
        experts_untouched reads the same two)."""
        cfg = read_json(Path(folder) / "adapter_config.json") or {}
        if any("gate.weight" not in str(p) for p in cfg.get("target_parameters") or []):
            return True
        for f in sorted(Path(folder).glob("adapter_model*.safetensors")):
            try:
                with f.open("rb") as h:
                    size = int.from_bytes(h.read(8), "little")
                    head = json.loads(h.read(size)) if 0 < size < 100 << 20 else {}
            except (OSError, ValueError):
                continue
            if any(".experts." in k and ".lora_" in k for k in head):
                return True
        return False

    def _gpu_shape(self, n: int | None = None) -> str:
        """This machine's GPUs by the kind they are sold as, `n` of them (its
        own count; a cluster's across the machines a job runs on)."""
        if not self.gpus:
            return ""
        # The driver's own name for the GPU, without its spaces ("NVIDIA RTX
        # PRO 6000 Blackwell Server Edition" names an RTX PRO 6000; "NVIDIA
        # H100 NVL" an H100; "NVIDIA GeForce RTX 4090" an RTX 4090).
        model = self.gpus[0]["name"].upper().replace(" ", "")
        n = n or len(self.gpus)
        for key in ("B300", "B200", "H200", "H100", "RTXPRO6000", "RTX5090", "RTX4090"):
            if key in model:
                return f"{n}x{key.lower()}"
        # An A100, never an RTX A1000: only its 80 GB model is sold, and one
        # with less memory is no machine of a known shape.
        if re.search(r"A100(?!0)", model):
            memory = self.gpus[0].get("memoryGb")
            return f"{n}xa100" if not isinstance(memory, (int, float)) or memory >= 79 else ""
        return ""

    def reads(self, model: str) -> str | None:
        """The job running now that goes on from this model (or trains on its
        weights), or None: until it ends, the model stays opened here."""
        self.settle()
        job_id = self.current()
        start = ((read_json(self.root / job_id / "status.json") or {}).get("from") or {}) if job_id else {}
        return job_id if model in (start.get("model"), (start.get("on") or {}).get("opened")) else None

    def owner_code(self) -> dict | None:
        """When the owner's own code first ran on this machine, or None."""
        return read_json(self.owner_code_path)

    def start(self, spec) -> dict:
        job = self.check(spec)
        with self.gate:
            served = self.serving() if self.serving else None
            if served:
                raise JobError(f"{served} is served on this machine: a machine trains or serves, one at a time. Stop serving it (DELETE /serve, or agentgates train serve --stop), then start the job", 409, "serving")
            return self._start(job)

    def _start(self, job: dict) -> dict:
        self.settle()
        with self.lock:
            for job_id, run in self.running.items():
                if run["thread"].is_alive() and not run.get("sealing"):
                    raise JobError(f"job {job_id} is running: one job at a time on this machine. Stop it (POST /jobs/{job_id}/stop) or wait for its end", 409, "busy")
            job_id = "j_" + secrets.token_hex(5)
            folder = self.root / job_id
            folder.mkdir(parents=True)
            status = {
                "id": job_id, **job, "state": "preparing", "phase": "starting",
                "created": now_iso(), "started": None, "ended": None,
                "exit_code": None, "error": None, "output": str(folder / "output"), "image": self.version,
            }
            write_json(folder / "status.json", status)
            stop = threading.Event()
            thread = threading.Thread(target=self._run, args=(job_id, job, stop), name=f"job-{job_id}", daemon=True)
            self.running[job_id] = {"thread": thread, "proc": None, "stop": stop}
            thread.start()
        return status

    def running_id(self) -> str | None:
        """The job whose process runs now, or None."""
        with self.lock:
            for job_id, run in self.running.items():
                if run["thread"].is_alive() and not run.get("sealing"):
                    return job_id
        return None

    def stop_for(self, job_id: str, why: str) -> None:
        """Stops a job at once for a reason of the machine's own (its data
        cap): said in its log, and it ends "stopped"."""
        self._log(job_id, f"stopped: {why}")
        self._set(job_id, phase=f"stopping: {why}")
        with self.lock:
            run = self.running.get(job_id)
        if run is None:
            return
        run["stop"].set()
        proc = run.get("proc")
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def stop(self, job_id: str) -> dict:
        status = self.get(job_id)
        if status["state"] in END_STATES:
            return status
        with self.lock:
            run = self.running.get(job_id)
        if run is None:
            return status
        run["stop"].set()
        run["stops"] = run.get("stops", 0) + 1
        proc = run.get("proc")
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        return {**status, "phase": "stopping"}

    # ── running ─────────────────────────────────────────────────────────────

    def _set(self, job_id: str, **fields) -> dict:
        path = self.root / job_id / "status.json"
        status = read_json(path, {}) or {}
        status.update(fields)
        write_json(path, status)
        return status

    def _log(self, job_id: str, line: str) -> None:
        with (self.root / job_id / "log.txt").open("a", encoding="utf-8") as f:
            f.write(f"[{now_iso()}] {line}\n")

    def _others(self, others: C.Cluster, job_id: str, order: str, stop: threading.Event, what: str) -> None:
        """Until the cluster's other machines did what they were asked, how
        many have said in the job's phase."""
        n = len(others.order_now["who"]) - 1

        def progress(said: dict) -> None:
            done = sum(1 for r in said.values() if r.get("state") == "done")
            got, of = (sum(r.get(k) or 0 for r in said.values()) for k in ("got", "of"))
            self._set(job_id, phase=f"{what}: {done} of the {n} other machines ready" + (f", {got / 1e9:.1f} of {of / 1e9:.1f} GB" if of else ""))

        others.wait(order, stop.is_set, progress)

    def _gather(self, others: C.Cluster, job_id: str, who: list[int], halted) -> tuple[str | None, str | None]:
        """What the owner's code wrote on the cluster's other machines,
        copied into the job's output here: each file under its own name, or
        in a folder of its machine's where one of that name is here. Why some
        of it was not copied and can be asked for again, or None; and what is
        lost for good, or None: a machine that started again holds nothing of
        the job, and is not asked."""
        lost = [r for r in who if r and others.started_again(r)]
        here = [r for r in who if r == 0 or (r not in lost and others._here(r))]
        gone = [r for r in who if r not in here and r not in lost]
        many = lambda ranks: len(ranks) > 1  # noqa: E731
        lost_words = f"machine{'s' if many(lost) else ''} {C._numbers(lost)} started again, and what {'they' if many(lost) else 'it'} wrote went with {'their' if many(lost) else 'its'} copy of the job" if lost else None
        words = f"machine{'s' if many(gone) else ''} {C._numbers(gone)} cannot be asked for what {'they' if many(gone) else 'it'} wrote" if gone else None
        if len(here) < 2:
            return words, lost_words
        self._set(job_id, phase="copying back what the other machines wrote")
        order = others.order("gather", job_id, here)

        def progress(said: dict) -> None:
            got, of = (sum(r.get(k) or 0 for r in said.values()) for k in ("got", "of"))
            if of:
                self._set(job_id, phase=f"copying back what the other machines wrote: {got / 1e9:.1f} of {of / 1e9:.1f} GB")

        try:
            others.wait(order, halted, progress)
        except C.ClusterError as err:
            return "; ".join(w for w in (words, "it was stopped" if str(err) == "stopped" else str(err)) if w), lost_words
        n = sum(r.get("got") or 0 for r in others.said(order).values())
        if n:
            self._log(job_id, f"what the other machines wrote is copied back, {n / 1e9:.2f} GB")
        return words, lost_words

    def gather(self, job_id: str) -> dict:
        """Asks again for what the other machines wrote, where it was not all
        copied back (the disk here was full, say): it stays on them until
        another job starts."""
        self.settle()
        status = self.get(job_id)
        others = self.cluster
        now = others.order_now if others is not None else None
        if not status.get("notCopied") or now is None or now["job"] != job_id:
            raise JobError(f"nothing of job {job_id} waits on another machine", 409, "nothing_to_gather")
        with self.lock:
            for run in self.running.values():
                if run["thread"].is_alive() and not run.get("sealing"):
                    raise JobError("a job is running", 409, "busy")
            stop = threading.Event()

            def again() -> None:
                left, lost = self._gather(others, job_id, status["who"], stop.is_set)
                self._set(job_id, phase=status["state"], notCopied=left, warning=lost if lost and not left else status.get("warning") if left else None)
                self._log(job_id, f"not all copied back: {left}" if left else f"copied back but for one thing: {lost}" if lost else "all of it is copied back")
                if not left:
                    others.clear(job_id)

            thread = threading.Thread(target=again, name=f"gather-{job_id}", daemon=True)
            self.running[job_id] = {"thread": thread, "proc": None, "stop": stop, "again": True}
            thread.start()
        return {**status, "phase": "copying back what the other machines wrote"}

    def _run(self, job_id: str, job: dict, stop: threading.Event) -> None:
        folder = self.root / job_id
        others = self._across(job)
        who = job.get("who") or [0]
        left_there = None  # what the other machines wrote and could not give back
        owed = False  # whether it is still to be asked for

        def bring_back() -> None:
            """What the owner's code wrote on the other machines, here: it may
            keep a part of its model on every one, and all of it comes,
            however the job ended."""
            nonlocal left_there, owed
            owed = False
            asked = self.running[job_id].get("stops", 0)
            left_there = "it could not be asked for"
            left_there, lost = self._gather(others, job_id, who, lambda: self.running[job_id].get("stops", 0) > asked)
            if lost:
                self._set(job_id, warning=lost)
                self._log(job_id, lost)
            if left_there:
                words = f"what the other machines wrote was not all copied back: {left_there}. It stays on them until another job starts or this machine starts again: ask again with POST /jobs/{job_id}/gather"
                self._set(job_id, notCopied=left_there, warning=words)
                self._log(job_id, words)

        try:
            base_dir = None
            fetching = None
            if others is not None:
                whole = others.place.machines
                self._log(job_id, f"it runs on the cluster's {whole} machines" if len(who) == whole else f"it runs on {len(who)} of the cluster's {whole} machines (numbers {C._numbers(who)})")
                self._log(job_id, f"{len(self.gpus)} GPUs on each")
            if job["base"]:
                entry = self.models.entry(job["base"])
                if others is not None:
                    # Each machine fetches it itself, at the same time.
                    fetching = others.order("base", job_id, who, base=job["base"])
                self._set(job_id, phase=f"fetching the base model {job['base']}")
                self._log(job_id, f"base model {job['base']}: {entry['repo']} at {entry['revision'][:12]}, {entry['license']['spdx']}"
                          + (f" (its license file begins: {entry['license']['first_line']})" if not entry.get("listed", True) and entry["license"].get("first_line") else ""))
                plan = job.get("parallel") or {}
                if plan.get("parallel") == "shard":
                    self._log(job_id, f"it is spread across the {'machine' if others is None else 'cluster'}'s {plan['gpus']} GPUs to train, about {plan.get('perGpuGb')} GB on each (an estimate)"
                              + (f", with room for {room_words(job['goal'], job.get('settings'), plan['tokens'])}" if plan.get("tokens") and plan.get("bits") != 4 else ""))
                if plan.get("bits") == 4:
                    where = (f"its experts alone are read at 4 bits, every other weight at 16, to train an adapter spread across its {plan['gpus']} GPUs, about {plan.get('perGpuGb')} GB on each (an estimate)"
                             if plan.get("parallel") == "shard" else f"its weights are read at 4 bits to train an adapter on one GPU, about {plan.get('perGpuGb')} GB (an estimate)")
                    self._log(job_id, where + (f", with room for {room_words(job['goal'], job.get('settings'), plan['tokens'])}" if plan.get("tokens") else ""))
                elif plan.get("tokens") and plan.get("parallel") != "shard" and (job.get("settings") or {}).get("method") != "full":
                    self._log(job_id, f"about {plan.get('perGpuGb')} GB on {'each GPU, a copy on each' if plan.get('gpus') != 1 else 'the GPU'} (an estimate), with room for {room_words(job['goal'], job.get('settings'), plan['tokens'])}: "
                                      "this model's attention takes memory by the square of a row's length")
                elif plan.get("tokens") and plan.get("parallel") != "shard":
                    where = "each GPU, a copy on each" if plan.get("gpus") != 1 else "the GPU" if len(self.gpus) == 1 else f"the first of its {len(self.gpus)} GPUs (a copy on each would not fit)"
                    self._log(job_id, f"every weight is trained, about {plan.get('perGpuGb')} GB on {where} (an estimate), with room for about {plan['tokens']} tokens a step")
                if job.get("note"):
                    self._log(job_id, job["note"])
                last = {"t": 0.0}

                def progress(s: dict) -> None:
                    if time.time() - last["t"] > 10:
                        last["t"] = time.time()
                        got = s.get("fetched", 0) / 1e9
                        self._set(job_id, phase=f"fetching the base model {job['base']}: {got:.1f} of {s['bytes'] / 1e9:.1f} GB")

                failed = {}

                def ended() -> bool:
                    # Another machine that cannot have the model ends the job
                    # now, never once this one has fetched all of it.
                    if fetching is not None and "words" not in failed:
                        words = others.trouble(fetching)
                        if words:
                            failed["words"] = words
                    return stop.is_set() or "words" in failed

                try:
                    self.models.wait_ready(job["base"], ended, progress)
                except ModelError:
                    if "words" in failed and not stop.is_set():
                        raise C.ClusterError(failed["words"])
                    raise
                base_dir = self.models.dir_of(job["base"])
                if fetching is not None:
                    self._others(others, job_id, fetching, stop, f"fetching the base model {job['base']}")
                self._log(job_id, "base model ready, every file checked against its hash")
            data_dir = folder / "data"
            data_dir.mkdir(exist_ok=True)
            fetched = []
            for spec in job["datasets"]:
                if stop.is_set():
                    raise ModelError("stopped")
                self._set(job_id, phase=f"fetching market data: {spec['dataset']} into {spec['out']}")
                got = datafeed.fetch(self.api, self.grant() or "", spec, data_dir / spec["out"])
                self._log(job_id, f"market data {spec['dataset']}: {got['rows']} rows into data/{spec['out']}")
                fetched.append(str(data_dir / spec["out"]))
            if stop.is_set():
                raise ModelError("stopped")
            out_dir = folder / "output"
            out_dir.mkdir(exist_ok=True)
            trainer_job = {
                "id": job_id, "goal": job["goal"], "name": job["name"],
                "base": {"id": job["base"], "path": str(base_dir), "repo": entry["repo"], "revision": entry["revision"], "license": entry["license"]["spdx"]} if job["base"] else None,
                "data": [str(self.files.path(n)) for n in job["data"]],
                "eval": [str(self.files.path(n)) for n in job["eval"]],
                "fetched": fetched,
                "settings": job["settings"],
                "output": str(out_dir),
                "progress": str(folder / "progress.json"),
                "metrics": str(folder / "metrics.jsonl"),
                "gpus": len(self.gpus) * len(who),
                "machines": len(who),
                "parallel": (job.get("parallel") or {}).get("parallel"),
                "bits": (job.get("parallel") or {}).get("bits") or 16,
                # At 4 bits, or with every weight trained: about how many
                # tokens a step the GPU holds beside the weights.
                **({"tokens": (job.get("parallel") or {}).get("tokens")} if (job.get("parallel") or {}).get("tokens") else {}),
                # At 4 bits, whether a mixture's experts are made 4 bits too:
                # the door's decision from the entry it planned the job on
                # (door/hub.py experts_four), the one both serving processes
                # follow; the trainer never decides it from the model's config.
                "experts_four": bool(job["base"] and (job.get("parallel") or {}).get("bits") == 4
                                     and hub.experts_four(entry, opened=(job.get("parallel") or {}).get("parallel") == "shard")),
                # Spread, an adapter that leaves alone the experts one GPU's
                # adapter would train (door/hub.py experts_left).
                "experts_left": bool((job.get("parallel") or {}).get("expertsLeft")),
                # The format its experts are made 4 bits in (hub.FORMATS): the
                # trainer follows it and writes it into model.json, and the
                # model is served in it.
                "experts_format": hub.FORMAT_NEW,
                "image": self.version,
                "from": job.get("from"),
            }
            on = (job.get("from") or {}).get("on") if job["goal"] != "code" else None
            if on:
                # The weights the adapter trains on, a model's of the owner's
                # own: kept at 16 bits in the job's folder first, so a job
                # that cannot keep them ends before its GPUs start. The
                # trainer loads the model from them, so what it trains on is
                # what the trained model holds and is served on.
                weights = folder / WEIGHTS
                self._set(job_id, phase=f"keeping the weights of {on['model']} it trains on, at 16 bits")
                self._log(job_id, f"an adapter on top of {on['model']}: that model's weights stay as they are, kept at 16 bits with the adapter, and the trained model is served on them"
                          + ("" if job["from"]["method"] == "lora" else ' ("method": "full" goes on with every weight)'))
                code = self._keep_at_16(job_id, on["path"], stop)
                if stop.is_set():
                    raise ModelError("stopped")
                if code != 0:
                    self._end(job_id, "failed", code, f"the weights of {on['model']} could not be kept beside the job: {self._last_line(folder) or f'code {code}'}")
                    return
                trainer_job["from"] = {**job["from"], "weights": str(weights)}
            write_json(folder / "job.json", trainer_job)
            running = None
            if others is not None:
                start_from = trainer_job["from"] or {}
                under = (start_from.get("on") or {}).get("path") if start_from.get("method") == "lora" and not start_from.get("weights") else None
                code = job["code"] or {}
                files = [folder / "job.json", *trainer_job["data"], *trainer_job["eval"], *fetched,
                         *([self.files.path(code["file"])] if code.get("file") else []), *(p for p in (start_from.get("path"), start_from.get("weights"), under) if p)]
                self._set(job_id, phase="copying the job's files to the cluster's other machines")
                self._others(others, job_id, others.order("files", job_id, who, files), stop, "copying the job's files")
            cmd, cwd, env = self._command(job_id, job, trainer_job, base_dir, data_dir)
            if job["goal"] == "code" and self.owner_code() is None:
                # Written before the code runs: a machine where it ran answers
                # renters no more, whatever happens next.
                write_json(self.owner_code_path, {"at": now_iso(), "job": job_id})
            self._set(job_id, state="training", phase="training", started=now_iso())
            missing = ((job.get("from") or {}).get("on") or {}).get("why")
            if missing:
                self._log(job_id, f"FROM_WEIGHTS_DIR is not set: {missing}")
            self._log(job_id, "training starts: " + (job["code"]["run"] if job["goal"] == "code" else f"preset {job['goal']}"))
            if others is not None:
                running = others.order("run", job_id, who, **({"code": job["code"], "grant": self.grant()} if job["goal"] == "code" else {}))
                owed = job["goal"] == "code"
            steps = Steps(folder) if job["goal"] != "code" and (job.get("parallel") or {}).get("parallel") in ("shard", "replica") and (len(self.gpus) > 1 or running) else None
            trouble = (lambda: (others.trouble(running) if running else None) or (steps.hung() if steps else None)) if running or steps else None
            code = self._process(job_id, cmd, cwd, env, stop, trouble)
            ended_badly = None
            if running and not stop.is_set():
                try:
                    self._others_ended(others, job_id, running, code, folder, job["goal"] == "code", stop.is_set)
                except C.ClusterError as err:
                    ended_badly = err
            if owed:
                bring_back()
            if ended_badly is not None:
                raise ended_badly
            if self.running[job_id].get("why") and not stop.is_set():
                raise C.ClusterError(self.running[job_id]["why"])
            if stop.is_set():
                self._end(job_id, "stopped", code, None)
            elif code == 0:
                if on:
                    # The trained model holds the weights it was trained on.
                    os.replace(folder / WEIGHTS, out_dir / WEIGHTS)
                elif job["goal"] != "code" and (job.get("settings") or {}).get("method") == "full":
                    self._opens_in_memory(job_id, out_dir, stop)
                if job.get("sealTo"):
                    self._set(job_id, state="sealing", phase="encrypting the trained model to the owner's key")
                    self._seal(job_id, job["sealTo"], False)
                self._end(job_id, "done", 0, None)
            else:
                why = (C.last_words(folder) or f"the training process ended with code {code}")[:300]
                if job["goal"] != "code" and (out_dir / "model.json").is_file():
                    self._set(job_id, kept=True, warning="the model as its last whole pass left it is kept in the job's outputs: it can be served and downloaded as a done job's")
                    self._log(job_id, "the model as its last whole pass left it is kept in the job's outputs: it can be served and downloaded as a done job's")
                self._end(job_id, "failed", code, why)
        except ModelError as err:
            if str(err) == "stopped" or stop.is_set():
                self._end(job_id, "stopped", None, None)
            else:
                self._end(job_id, "failed", None, f"the base model: {err}")
        except datafeed.FeedError as err:
            self._end(job_id, "stopped" if stop.is_set() else "failed", None, None if stop.is_set() else f"market data: {err}")
        except C.ClusterError as err:
            self._end(job_id, "stopped" if stop.is_set() else "failed", None, None if stop.is_set() else str(err)[:600])
        except Exception as err:  # noqa: BLE001 - every failure ends the job in words
            self._end(job_id, "failed", None, f"{type(err).__name__}: {str(err)[:300]}")
        finally:
            if owed:
                # An error of this machine's own came first: what they wrote
                # is still brought here, or left there to be asked for again.
                try:
                    bring_back()
                except Exception as err:  # noqa: BLE001 - the job's own error is said already
                    print(f"[jobs] {job_id}: what the other machines wrote was not brought back: {type(err).__name__}: {err}", flush=True)
                self._set(job_id, phase=self.get(job_id)["state"])
            if others is not None and not left_there:
                others.clear(job_id)

    def _others_ended(self, others: C.Cluster, job_id: str, order: str, code: int, folder: Path, own_code: bool = False, stopped=lambda: False) -> None:
        """Once this machine's processes ended: what the cluster's other
        machines say of theirs. All went well here, and what the job makes is
        written here: another that ends late or badly is only said. Else the
        job failed, in the words of the machine that failed, this one's own
        beside them. The owner's own code (`own_code`) may still be writing
        its part there: it is waited for while it writes anything, and a stop
        ends the wait."""
        try:
            if own_code and code == 0:
                self._set(job_id, phase="waiting for what still runs on the other machines")
                others.wait(order, stopped, still=C.STALL_S)
            else:
                # (A failure here is often another machine's: its words are on
                # their way.)
                others.wait(order, stopped, limit=120 if code == 0 else 5)
        except C.ClusterError as err:
            if stopped():
                return
            for rank, tail in others.tails(order):
                self._log(job_id, f"{C.machine(rank, others.place.machines)}, the end of its log:\n{tail.rstrip()}")
            if code == 0:
                words = f"this machine's processes ended well, and what they wrote is kept; {err}"
                self._set(job_id, warning=words)
                self._log(job_id, words)
                return
            if others.trouble(order):
                raise C.ClusterError(C.reason(str(err), C.stop_words(folder))) from err

    def _keep_at_16(self, job_id: str, source: str, stop: threading.Event) -> int:
        """A model's weights written again at 16 bits into the job's folder
        (trainer/weights16.py): its exit code."""
        folder = self.root / job_id
        return self._process(job_id, [*(self.keeper or [sys.executable, str(Path(__file__).resolve().parent.parent / "trainer" / "weights16.py")]), source, str(folder / WEIGHTS)],
                             str(folder), {**{k: v for k, v in os.environ.items() if not k.startswith("AGENTGATES_OWNER")},
                                           "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "0"}, stop)

    def _opens_in_memory(self, job_id: str, out_dir: Path, stop: threading.Event) -> None:
        """A model trained in full is saved at 32 bits, so a job that goes on
        with every weight loses nothing of the last one's small steps. One
        that would then be more than a confidential machine opens in its
        memory (OPENED_MAX) is kept at 16 bits instead, half that, the
        numbers it is served with either way: at 32 it opened on no
        confidential machine once this one ended (Train your AI session 31).
        A copy that fails leaves the model as it was saved, and says so."""
        size = sum(p.stat().st_size for p in out_dir.glob("*.safetensors"))
        if size + OPEN_SPARE <= OPENED_MAX:
            return
        words = f"{size / 1e9:.0f} GB at 32 bits, more than a confidential machine opens in its memory ({OPENED_MAX / 1e9:.0f} GB)"
        # Trained: a restart from here on finds it done (_recover), its
        # encryption to ask for again, never a failed job.
        self._set(job_id, state="sealing", phase="keeping the trained model at 16 bits")
        kept = self.root / job_id / WEIGHTS
        code = self._keep_at_16(job_id, str(out_dir), stop)
        made = sorted(kept.glob("*.safetensors")) if code == 0 and not stop.is_set() else []
        if [p.name for p in made] != sorted(p.name for p in out_dir.glob("*.safetensors")):
            self._log(job_id, f"the trained model stays as it was saved, {words}: a plain machine opens it (its copy at 16 bits could not be made: code {code})")
            shutil.rmtree(kept, ignore_errors=True)
            return
        for p in sorted(p for p in kept.iterdir() if p.is_file()):
            os.replace(p, out_dir / p.name)
        shutil.rmtree(kept, ignore_errors=True)
        self._log(job_id, f"the trained model is kept at 16 bits, {sum(p.stat().st_size for p in out_dir.glob('*.safetensors')) / 1e9:.0f} GB, as it is served: it was {words}")

    def _process(self, job_id: str, cmd: list[str], cwd: str, env: dict, stop: threading.Event, trouble=None) -> int:
        """Runs one process of a job to its end, its output in the job's log;
        a stop ends it, and so does `trouble` once it answers why the job
        cannot go on (another machine of the cluster failed, or its trainer
        hangs), kept as the run's "why". Its exit code."""
        with (self.root / job_id / "log.txt").open("ab") as log:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            with self.lock:
                self.running[job_id]["proc"] = proc
            stopping_since = None
            why, since = None, 0.0
            while proc.poll() is None:
                if why is None and trouble is not None:
                    why, since = trouble(), time.time()
                    if why:
                        self.running[job_id]["why"] = why
                        self._log(job_id, f"stopping: {why}")
                # (A moment first, for this machine's processes to say what
                # went wrong here: the other's failure may be theirs.)
                if stop.is_set() or (why and time.time() - since > 3):
                    if stopping_since is None:
                        stopping_since = time.time()
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    elif time.time() - stopping_since > STOP_GRACE_S:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                time.sleep(0.5)
        return proc.returncode

    # ── sealing ─────────────────────────────────────────────────────────────

    def _seal(self, job_id: str, to: str, checkpoints: bool) -> dict:
        """Seals the job's output to the key named, into /data/sealed. A
        failure is said in the job's status and log; the output stays."""
        started = time.time()
        self._set(job_id, sealed={"state": "sealing", "to": None, "at": now_iso()})
        try:
            pk = S.decode_public_key(to)

            def progress(i: int, n: int, name: str) -> None:
                self._set(job_id, sealed={"state": "sealing", "to": pk.key_id(), "at": now_iso(), "file": f"{i + 1} of {n}: {name}"})

            m = self.sealed.seal_output(self._dir(job_id) / "output", pk, job=job_id, checkpoints=checkpoints, progress=progress)
            sealed = {"state": "sealed", "model": m["model"], "to": m["to"], "files": len(m["files"]), "bytes": m["bytes"],
                      "sealedBytes": sum(f["sealedBytes"] for f in m["files"]), "seconds": round(time.time() - started, 1),
                      **({"leftOut": m["leftOut"]} if m.get("leftOut") else {})}
            self._log(job_id, f"encrypted to the owner's key {m['to'][:12]}…: model {m['model']}, {len(m['files'])} files, {m['bytes'] / 1e6:.1f} MB")
            if self.after_seal is not None:
                try:
                    base = (self.get(job_id).get("base") or None)
                    self.after_seal(job_id, m["model"], base if isinstance(base, str) else None)
                except Exception as hook_err:  # noqa: BLE001 - storing is said in its own state, never the job's
                    self._log(job_id, f"not sent to storage: {hook_err}")
        except Exception as err:  # noqa: BLE001 - every failure is said in words
            code = getattr(err, "code", "seal_failed")
            sealed = {"state": "failed", "error": str(err)[:300], "code": code}
            self._log(job_id, f"not encrypted: {err}")
        self._set(job_id, sealed=sealed)
        return sealed

    def seal(self, job_id: str, body) -> dict:
        """Seals an ended job's output now, in the background (a job that names
        its key is sealed when it ends)."""
        self.settle()
        status = self.get(job_id)
        if not isinstance(body, dict) or not isinstance(body.get("to"), str):
            raise JobError('the body is {"to": "<the owner\'s version 2 key, k2.…>", "checkpoints": false}', code="bad_seal")
        if status["state"] not in END_STATES:
            raise JobError(f"job {job_id} is {status['state']}: it is sealed once it ends (a job started with sealTo is sealed when it is done)", 409, "busy")
        if self.sealed is None:
            raise JobError("this machine keeps no sealed models", 503, "no_sealed")
        try:
            pk = S.decode_public_key(body["to"])
        except S.SealError as err:
            raise JobError(f'"to": {err}', err.status if err.code == "seal_unavailable" else 400, err.code)
        checkpoints = body.get("checkpoints", False)
        if not isinstance(checkpoints, bool):
            raise JobError('"checkpoints" is true or false', code="bad_seal")
        with self.lock:
            for run in self.running.values():
                if run.get("sealing") == job_id and run["thread"].is_alive():
                    raise JobError(f"job {job_id} is being encrypted", 409, "busy")
            thread = threading.Thread(target=self._seal, args=(job_id, pk.text(), checkpoints), name=f"seal-{job_id}", daemon=True)
            self.running[f"seal-{job_id}"] = {"thread": thread, "proc": None, "stop": threading.Event(), "sealing": job_id}
            thread.start()
        return {**self.get(job_id), "sealed": {"state": "sealing", "to": pk.key_id(), "at": now_iso()}}

    def forget(self, job_id: str) -> int:
        """Deletes an ended job's plain output from the disk; a sealed copy of
        it (in /data/sealed) stays. Answers how many files went."""
        self.settle()
        status = self.get(job_id)
        if status["state"] not in END_STATES:
            raise JobError(f"job {job_id} is {status['state']}: its output is deleted once it ends", 409, "busy")
        with self.lock:
            for run in self.running.values():
                if run.get("sealing") == job_id and run["thread"].is_alive():
                    raise JobError(f"job {job_id} is being encrypted: delete its output once it is", 409, "busy")
        if (status.get("sealed") or {}).get("state") == "sealing":
            raise JobError(f"job {job_id} is being encrypted: delete its output once it is", 409, "busy")
        out_dir = self._dir(job_id) / "output"
        if not out_dir.is_dir():
            return 0
        n = sum(1 for p in out_dir.rglob("*") if p.is_file() and not (p.name.startswith(".") and p.name.endswith(".sha256")))
        shutil.rmtree(out_dir)
        self._set(job_id, outputDeleted=now_iso())
        self._log(job_id, f"its plain output was deleted ({n} files); an encrypted copy stays where one was made")
        return n

    def _end(self, job_id: str, state: str, code, error) -> None:
        # The weights kept for a job that made no model: gone with it (a
        # model it made holds them already).
        shutil.rmtree(self.root / job_id / WEIGHTS, ignore_errors=True)
        progress = read_json(self.root / job_id / "progress.json") or {}
        # The log's last line first: whoever follows it stops at the end.
        self._log(job_id, f"job {state}" + (f": {error}" if error else ""))
        self._set(job_id, state=state, phase=state, ended=now_iso(), exit_code=code, error=error, **{k: progress[k] for k in ("step", "steps", "epoch", "loss", "reward") if k in progress})

    def _last_line(self, folder: Path) -> str | None:
        path = folder / "log.txt"
        if not path.exists():
            return None
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 4096))
            lines = [l.strip() for l in f.read().decode("utf-8", "replace").splitlines() if l.strip()]
        return lines[-1][:300] if lines else None

    def _command(self, job_id: str, job: dict, trainer_job: dict, base_dir, data_dir: Path):
        folder = self.root / job_id
        env = launch.env_of(job_id, job["goal"], folder, files_dir=self.files.root, data_dir=data_dir, api=self.api, base_dir=base_dir, start_from=job.get("from"))
        grant = self.grant()
        if grant:
            env["AGENTGATES_DATA_GRANT"] = grant
        others = self._across(job)
        if others is not None:
            here = others.place.among(job["who"])
            env.update(here.env(len(self.gpus) or 1))
            slow = launch.locked_memory(env)
            if slow:
                self._log(job_id, slow)
        if job["goal"] == "code":
            f = job["code"]["file"]
            return ["bash", "-lc", job["code"]["run"]], str(launch.unpack_code(folder, self.files.path(f) if f else None)), env
        job_json = str(folder / "job.json")
        if self.trainer:
            return [*self.trainer, job_json], str(folder), env
        if others is not None:
            launch.name_the_network(env, folder)
            return launch.across(here, len(self.gpus) or 1, job_json), str(folder), env
        runner = launch.RUNNER
        if (job.get("parallel") or {}).get("parallel") == "one":
            # One GPU trains it (at 4 bits, or every weight where a copy on
            # each does not fit): one process, on the first.
            if len(self.gpus) > 1:
                env["CUDA_VISIBLE_DEVICES"] = "0"
            return [sys.executable, runner, job_json], str(folder), env
        if len(self.gpus) > 1:
            # One process a GPU, copies or spread alike; the trainer spreads a
            # spread model itself.
            start = ["accelerate", "launch", "--num_processes", str(len(self.gpus)), "--num_machines", "1", "--mixed_precision", "bf16", "--dynamo_backend", "no"]
            return [*start, runner, job_json], str(folder), env
        return [sys.executable, runner, job_json], str(folder), env

    def _recover(self) -> None:
        """A job the machine's restart cut off is over: its process is gone. A
        job cut off while its trained model was sealed is done, its seal failed."""
        cut = {"state": "failed", "error": "the machine restarted while the model was being encrypted: encrypt it again", "code": "seal_failed"}
        for d in self.root.glob("j_*"):
            status = read_json(d / "status.json")
            if not status:
                continue
            if status.get("state") not in END_STATES:
                shutil.rmtree(d / WEIGHTS, ignore_errors=True)
            if status.get("state") == "sealing":
                status.update(state="done", phase="done", ended=now_iso(), **({"sealed": cut} if status.get("sealTo") else {}))
                write_json(d / "status.json", status)
            elif status.get("state") not in END_STATES:
                status.update(state="failed", phase="failed", ended=now_iso(), error="the machine restarted while this job ran")
                write_json(d / "status.json", status)
            elif (status.get("sealed") or {}).get("state") == "sealing":
                status.update(sealed=cut)
                write_json(d / "status.json", status)
