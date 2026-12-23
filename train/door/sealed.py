"""The sealed models on this machine, and the models opened from them.

  /data/sealed/<model>/sealed.json    a sealed model's manifest (seal.py)
  /data/sealed/<model>/NNNN.sealed    its files, sealed
  /dev/shm/agentgates-opened/<model>/ a model opened here with its owner's grant,
                                      in the machine's sealed memory, never on its
                                      disk: a restart wipes it (and makes a new
                                      machine key, so the owner grants again)
  /data/opened/<model>.json           its state: opening, opened, failed, gone

A job sealed here (jobs.py, "sealTo") lands in /data/sealed. A model the owner
kept elsewhere comes back as it was sealed: its manifest first, then each file,
every byte checked against the manifest. It opens only with a grant: its
content key sealed by the owner's computer to this machine's own key, after
that computer checked this machine's quote (GET /key). The grant is used once
and kept nowhere; the content key lives only while the files are opened.

A machine opens only its owner's models: a manifest that names another owner
is refused before any byte of it is kept.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

from . import seal
from .seal import SealError
from .store import read_json, write_json

MANIFEST_MAX = 4 << 20
# The folder of a trained adapter that holds the weights it was trained on,
# when those are a model's of its owner's own (one trained in full), never
# its base model's (trainer/weights16.py writes it, door/jobs.py hands it
# over).
WEIGHTS = "weights"
# What a confidential machine opens models in: its memory, as much as its
# setup gives /dev/shm (32 GiB), a GiB kept free (OPEN_SPARE).
OPENED_MAX = 32 << 30
OPEN_SPARE = 1 << 30
GRANT_MAX = 8192
READ = 1 << 20


def default_opened_dir(root: Path) -> Path:
    """Where opened models go: the machine's memory (/dev/shm), never its
    disk; a folder under the data root only where there is no /dev/shm (a
    test on another system)."""
    named = os.environ.get("AGENTGATES_OPENED_DIR")
    if named:
        return Path(named)
    return Path("/dev/shm/agentgates-opened") if Path("/dev/shm").is_dir() else root / "opened-files"


def base_of(record: dict) -> str | None:
    """The base model's id a model.json names: "base", or "root" where an
    adapter was trained on top of a model trained in full. Such a record
    names no "base": a door from before it could be read (train 0.20.0 and
    older) would serve the adapter on that base, whose weights it never
    trained on, and refuses instead."""
    for key in ("base", "root"):
        named = record.get(key)
        if isinstance(named, dict) and isinstance(named.get("id"), str) and named["id"]:
            return named["id"]
    return None


class Sealed:
    def __init__(self, root: Path, owner: str, machine_key=None, opened_dir: Path | None = None):
        self.sealed_root = root / "sealed"
        self.opened_root = root / "opened"
        self.opened_files = opened_dir or default_opened_dir(root)
        self.sealed_root.mkdir(parents=True, exist_ok=True)
        self.opened_root.mkdir(parents=True, exist_ok=True)
        self.opened_files.mkdir(parents=True, exist_ok=True)
        self.owner = owner
        self._key = machine_key
        self.lock = threading.Lock()
        self.opening: dict[str, threading.Thread] = {}
        self._recover()

    # ── the machine's key, made on first use ────────────────────────────────

    def machine_key(self) -> seal.MachineKey:
        with self.lock:
            if self._key is None:
                self._key = seal.MachineKey()
            return self._key

    def published_key(self) -> dict:
        return self.machine_key().published()

    # ── reading ─────────────────────────────────────────────────────────────

    def folder(self, model: str) -> Path:
        if not isinstance(model, str) or not seal.MODEL_ID.fullmatch(model):
            raise SealError(f'"{str(model)[:40]}" is not an encrypted model id (m_ and 20 hex)', "unknown_model", 404)
        return self.sealed_root / model

    def manifest(self, model: str) -> dict:
        return seal.read_manifest(self.folder(model))

    @staticmethod
    def summary(m: dict, here: Path | None = None) -> dict:
        out = {k: m.get(k) for k in ("model", "owner", "to", "job", "bytes", "sealedAt", "filesHash")}
        out["files"] = len(m["files"])
        out["sealedBytes"] = sum(f["sealedBytes"] for f in m["files"])
        if here is not None:
            missing = [f["sealed"] for f in m["files"] if not (here / f["sealed"]).is_file() or (here / f["sealed"]).stat().st_size != f["sealedBytes"]]
            out["complete"] = not missing
            if missing:
                out["missing"] = missing
        return out

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.sealed_root.glob("m_*"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                out.append(self.summary(seal.read_manifest(d), d))
            except SealError:
                continue
        return out

    def file_path(self, model: str, name: str) -> Path:
        folder = self.folder(model)
        if name == seal.MANIFEST:
            path = folder / name
        elif seal.SEALED_NAME.fullmatch(name or ""):
            path = folder / name
        else:
            raise SealError(f'"{str(name)[:40]}" is not a file of an encrypted model (sealed.json or NNNN.sealed)', "unknown_file", 404)
        if not path.is_file():
            raise SealError(f"model {model} has no {name} on this machine", "unknown_file", 404)
        return path

    def seal_output(self, out_dir: Path, to: seal.PublicKey, *, job: str | None = None, checkpoints: bool = False, progress=None) -> dict:
        return seal.seal_output(out_dir, self.sealed_root, self.owner, to, job=job, checkpoints=checkpoints, progress=progress)

    # ── a sealed model sent back to the machine ─────────────────────────────

    def put(self, model: str, name: str, stream, length: int, sha256: str) -> dict:
        folder = self.folder(model)
        if not re.fullmatch(r"[0-9a-f]{64}", sha256 or ""):
            raise SealError("the call names its body's sha256 in its query", "sha256_required")
        if name == seal.MANIFEST:
            if not 0 < length <= MANIFEST_MAX:
                raise SealError("a manifest is a small JSON file", "bad_manifest", 413)
            body = stream.read(length)
            if len(body) != length or hashlib.sha256(body).hexdigest() != sha256:
                raise SealError("the manifest's sha256 is not the one the call named: nothing was kept", "sha256_mismatch")
            try:
                m = seal.check_manifest(json.loads(body.decode("utf-8")))
            except ValueError:
                raise SealError("the manifest is not JSON", "bad_manifest")
            if m["model"] != model:
                raise SealError(f"that manifest is model {m['model']}'s, not {model}'s", "bad_manifest")
            if m["owner"] != self.owner:
                raise SealError("that model is encrypted for another owner: a machine opens only its owner's models", "not_owner", 403)
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / seal.MANIFEST).is_file():
                if seal.read_manifest(folder) != m:
                    raise SealError(f"model {model} is here with another manifest: delete it first (DELETE /sealed/{model})", "conflict", 409)
            else:
                write_json(folder / seal.MANIFEST, m)
            return self.summary(m, folder)
        if not seal.SEALED_NAME.fullmatch(name or ""):
            raise SealError(f'"{str(name)[:40]}" is not a file of an encrypted model', "unknown_file", 404)
        m = seal.read_manifest(folder)
        entry = next((f for f in m["files"] if f["sealed"] == name), None)
        if entry is None:
            raise SealError(f"model {model} lists no {name}", "unknown_file", 404)
        if length != entry["sealedBytes"] or sha256 != entry["sha256"]:
            raise SealError(f"{name} is {entry['sealedBytes']} bytes with sha256 {entry['sha256'][:12]}… in its manifest", "file_mismatch")
        free = shutil.disk_usage(folder).free
        if length + (1 << 30) > free:
            raise SealError(f"the disk has {free / 1e9:.1f} GB free and this file is {length / 1e9:.1f} GB", "disk_full", 507)
        dest = folder / name
        part = dest.with_name(f"{dest.name}.{secrets.token_hex(6)}.part")
        h = hashlib.sha256()
        left = length
        try:
            with part.open("wb") as f:
                while left > 0:
                    chunk = stream.read(min(READ, left))
                    if not chunk:
                        raise SealError("the upload ended before its length", "short_body")
                    h.update(chunk)
                    f.write(chunk)
                    left -= len(chunk)
            if h.hexdigest() != sha256:
                raise SealError("the file's sha256 is not the one the call named: nothing was kept", "sha256_mismatch")
            part.replace(dest)
        finally:
            part.unlink(missing_ok=True)
        return {"model": model, "file": name, "bytes": length, **self.summary(m, folder)}

    def delete(self, model: str) -> bool:
        folder = self.folder(model)
        if model in self.opening and self.opening[model].is_alive():
            raise SealError(f"model {model} is being opened", "busy", 409)
        if not folder.exists():
            return False
        shutil.rmtree(folder)
        return True

    # ── opening, with the owner's grant ─────────────────────────────────────

    def state_path(self, model: str) -> Path:
        self.folder(model)  # the id's shape
        return self.opened_root / f"{model}.json"

    def opened_dir(self, model: str) -> Path:
        self.folder(model)
        return self.opened_files / model

    def open(self, model: str, body: dict, in_use=lambda model: False) -> dict:
        """Opens the grant now (a grant that does not open is refused before
        anything is written), then every file in the background. One opened
        here already, whole, stays as it is: opened again it would need room
        for a second copy, and one that did not find it read "failed" though
        its files were there. Where there is no room, the models opened here
        before that nobody uses (`in_use`: the one served, the one a job goes
        on from) are closed, the oldest first: each opens again from its
        encrypted copy."""
        if not isinstance(body, dict) or not isinstance(body.get("grant"), str) or len(body["grant"]) > GRANT_MAX:
            raise SealError('the body is {"grant": "v2.…", "key": "<the machine key id it was made for>"}', "bad_grant")
        m = self.manifest(model)
        if m["owner"] != self.owner:
            raise SealError("that model is encrypted for another owner", "not_owner", 403)
        key = self.machine_key()
        key_id = key.public.key_id()
        if body.get("key") is not None and body.get("key") != key_id:
            raise SealError("the grant was made for another key of this machine (it restarted since): ask GET /key and grant again", "grant_for_another_key", 409)
        folder = self.folder(model)
        for f in m["files"]:
            p = folder / f["sealed"]
            if not p.is_file() or p.stat().st_size != f["sealedBytes"]:
                raise SealError(f'{f["sealed"]} ({f["name"]}) is not on this machine yet: send it (PUT /sealed/{model}/{f["sealed"]})', "missing_file", 409)
        with self.lock:
            t = self.opening.get(model)
            if t is not None and t.is_alive():
                raise SealError(f"model {model} is being opened", "busy", 409)
        try:
            content_key = bytearray(seal.content_key_with(key.key, m, grant=body["grant"], machine_key_id=key_id))
        except SealError:
            raise SealError("this machine's key does not open that grant: it was made for another machine, another model or another key", "cannot_open", 403)
        was = read_json(self.state_path(model)) or {}
        if was.get("state") == "opened" and was.get("filesHash") == m["filesHash"] and self._whole(model, m):
            for i in range(len(content_key)):
                content_key[i] = 0
            return was
        if was.get("state") == "opened" and in_use(model):
            for i in range(len(content_key)):
                content_key[i] = 0
            raise SealError(f"{model} is opened here and in use (it is served, or a running job goes on from it), and its files were changed since it was opened: load it again once that ends", "busy", 409)
        state = {"model": m["model"], "state": "opening", "files": len(m["files"]), "bytes": m["bytes"], "filesHash": m["filesHash"], "at": time.time(), "key": key_id}
        write_json(self.state_path(model), state)

        def run() -> None:
            try:
                # What is left of it from before is not whole (above), and
                # nobody reads it: it makes room first.
                shutil.rmtree(self.opened_dir(model), ignore_errors=True)
                self._make_room(model, m["bytes"] + OPEN_SPARE, in_use)
                self._room_or_words(m["bytes"])
                seal.open_sealed(folder, self.opened_dir(model), bytes(content_key))
                record = read_json(self.opened_dir(model) / "model.json") or {}
                on = record.get("on") if isinstance(record.get("on"), dict) else {}
                write_json(self.state_path(model), {**state, "state": "opened", "openedAt": time.time(),
                                                    "base": base_of(record), "method": record.get("method"), "goal": record.get("goal"), "on": on.get("model")})
            except Exception as err:  # noqa: BLE001 - every failure is said in words
                write_json(self.state_path(model), {**state, "state": "failed", "error": str(err)[:300]})
            finally:
                for i in range(len(content_key)):
                    content_key[i] = 0

        thread = threading.Thread(target=run, name=f"open-{model}", daemon=True)
        with self.lock:
            self.opening[model] = thread
        thread.start()
        return state

    def _whole(self, model: str, m: dict) -> bool:
        """Whether an opened model's folder holds every file its manifest
        lists, at its size and not written since it was opened: one whose
        files its owner's own code moved or changed is opened anew."""
        folder, opened = self.opened_dir(model), (read_json(self.state_path(model)) or {}).get("openedAt") or 0
        try:
            files = [(folder / f["name"]).stat() for f in m["files"]]
        except OSError:
            return False
        return folder.is_dir() and all(s.st_size == f["bytes"] and s.st_mtime <= opened for s, f in zip(files, m["files"]))

    def _room_or_words(self, size: int) -> None:
        """SealError when the memory opened models live in does not hold one
        of this size. Said as memory: "the machine's disk has no room" sent
        its owner to a machine with a larger disk, which opens it no more."""
        if not str(self.opened_files).startswith("/dev/shm/"):
            return  # (a folder on the disk: seal.open_sealed says it)
        room = shutil.disk_usage(self.opened_files)
        if room.free < size + OPEN_SPARE:
            raise SealError(f"it is {size / 1e9:.1f} GB, and this machine opens models in its memory: {room.free / 1e9:.1f} of {room.total / 1e9:.1f} GB are free, "
                            f"{OPEN_SPARE / 1e9:.0f} kept so. " + ("The model served now, or the one a running job goes on from, holds the rest: load it again once that ends" if room.total >= size + OPEN_SPARE else
                            "A plain machine opens it on its disk, where that machine's host can read it"), "no_memory", 507)

    def _make_room(self, model: str, need: int, in_use) -> None:
        """Closes models opened here before, the oldest first, while there is
        no room to open this one; never one in use, and none at all where
        closing every one of them would not make the room."""
        def size(folder: Path) -> int:
            return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())

        unused = [p for p in sorted(self.opened_root.glob("m_*.json"), key=lambda p: p.stat().st_mtime)
                  if p.stem != model and (read_json(p) or {}).get("state") == "opened" and not in_use(p.stem)]
        if shutil.disk_usage(self.opened_files).free + sum(size(self.opened_dir(p.stem)) for p in unused) < need:
            return
        for p in unused:
            if shutil.disk_usage(self.opened_files).free >= need:
                return
            other = p.stem
            if in_use(other):
                continue  # (taken up since they were listed)
            shutil.rmtree(self.opened_dir(other), ignore_errors=True)
            write_json(p, {**(read_json(p) or {}), "state": "gone", "error": f"closed to make room for {model}: load it again (agentgates train load {other})"})

    def opened(self, model: str | None = None):
        if model is not None:
            s = read_json(self.state_path(model))
            if not s:
                raise SealError(f"model {model} was not opened on this machine", "unknown_model", 404)
            return s
        out = []
        for p in sorted(self.opened_root.glob("m_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            s = read_json(p)
            if s:
                out.append(s)
        return out

    def opened_folder(self, model: str) -> Path:
        """An opened model's folder, for a job that starts from it."""
        s = self.opened(model)
        if s.get("state") != "opened" or not self.opened_dir(model).is_dir():
            raise SealError(f"model {model} is {s.get('state')}, not opened", "not_opened", 409)
        return self.opened_dir(model)

    def weights_under(self, name: str, folder: Path) -> dict | None:
        """What an adapter in `folder` was trained on, when that is not its
        base model: {"model": the model trained in full under it, "path": the
        folder of its weights, "opened": the opened model that folder is of,
        or None where it is the adapter's own}; None for an adapter on its
        base.

        From train 0.20.1 on the adapter's own folder holds them (WEIGHTS; its
        model.json's "on"). Before, its model.json named the base alone,
        whose weights it never trained on; PEFT wrote the folder it was
        trained on into adapter_config.json, which was the opened model's, by
        its id: that model must be opened here too, or the adapter is refused
        in words, never put on other weights."""
        on = (read_json(folder / "model.json") or {}).get("on")
        if on is not None:
            inside, model = folder / WEIGHTS, on.get("model") if isinstance(on, dict) else None
            if not isinstance(model, str) or not (inside / "config.json").is_file() or not any(inside.glob("*.safetensors")):
                raise SealError(f"{name} was trained on top of {model or 'a model trained in full'}, and its folder does not hold the weights it was trained on", "no_weights", 409)
            return {"model": model, "path": inside, "opened": None}
        where = Path(str((read_json(folder / "adapter_config.json") or {}).get("base_model_name_or_path") or ""))
        if where.name == WEIGHTS and seal.MODEL_ID.fullmatch(where.parent.name):
            # Its owner's own code trained it on the weights an adapter of
            # theirs carries (FROM_WEIGHTS_DIR): served on those, and with
            # its adapter off as the model they are.
            try:
                carrier = self.opened_folder(where.parent.name)
            except SealError:
                raise SealError(f"{name} is an adapter trained on the weights {where.parent.name} carries, and it holds the adapter alone: "
                                f"open {where.parent.name} on this machine too (agentgates train load {where.parent.name}), then ask again", "weights_not_here", 409)
            under = self.weights_under(where.parent.name, carrier)
            if under is None or under["path"] != carrier / WEIGHTS:
                raise SealError(f"{name} is an adapter trained on the weights {where.parent.name} carried, and its folder does not hold them now", "no_weights", 409)
            return {**under, "opened": where.parent.name}
        named = where.name
        if not seal.MODEL_ID.fullmatch(named):
            return None
        try:
            return {"model": named, "path": self.opened_folder(named), "opened": named}
        except SealError:
            raise SealError(f"{name} is an adapter trained on top of {named}, a model trained in full, and it holds the adapter alone (an image before 0.20.1 trained it, or its owner's own code): "
                            f"open {named} on this machine too (agentgates train load {named}), then ask again", "weights_not_here", 409)

    def close(self, model: str) -> bool:
        with self.lock:
            t = self.opening.get(model)
            if t is not None and t.is_alive():
                raise SealError(f"model {model} is being opened", "busy", 409)
        had = self.state_path(model).exists() or self.opened_dir(model).exists()
        shutil.rmtree(self.opened_dir(model), ignore_errors=True)
        self.state_path(model).unlink(missing_ok=True)
        return had

    def _recover(self) -> None:
        """An opening the machine's restart cut off is over, and a model opened
        before a restart is gone with the machine's memory; their half-written
        folders go."""
        for p in self.opened_root.glob("m_*.json"):
            s = read_json(p)
            if not s:
                continue
            if s.get("state") == "opening":
                write_json(p, {**s, "state": "failed", "error": "the machine restarted while the model was opened: load it again"})
            elif s.get("state") == "opened" and not (self.opened_files / s.get("model", "")).is_dir():
                write_json(p, {**s, "state": "gone", "error": "the machine restarted, and an opened model lives in its memory only: load it again"})
        for d in self.opened_files.glob("m_*.opening"):
            shutil.rmtree(d, ignore_errors=True)
        for d in self.sealed_root.glob("m_*"):
            if d.is_dir() and not (d / seal.MANIFEST).exists():
                shutil.rmtree(d, ignore_errors=True)
