"""The owner's files on the machine: training data and code, sent whole.

A file is written to the disk as it arrives, hashed on the way, and kept only
when its hash is the one the owner's signed call named. Names are flat (no
folders), so a name can never reach outside the files folder.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import time
from pathlib import Path

from .store import read_json, write_json

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
CHUNK = 1 << 20


class FileError(Exception):
    def __init__(self, words: str, status: int = 400, code: str = "bad_file"):
        super().__init__(words)
        self.status = status
        self.code = code


class Files:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = root / ".index.json"

    def _index(self) -> dict:
        return read_json(self.index_path, {}) or {}

    def path(self, name: str) -> Path:
        if not NAME.fullmatch(name or "") or name.endswith((".part", ".tmp")):
            raise FileError(f'"{name}" is not a file name here: letters, digits, . _ - and no folders', code="bad_name")
        return self.root / name

    def put(self, name: str, stream, length: int, sha256: str) -> dict:
        dest = self.path(name)
        if not re.fullmatch(r"[0-9a-f]{64}", sha256 or ""):
            raise FileError("the call names its body's sha256 in its query", code="sha256_required")
        if length < 1:
            raise FileError("the file is empty", code="empty")
        free = shutil.disk_usage(self.root).free
        if length + (1 << 30) > free:
            raise FileError(f"the disk has {free / 1e9:.1f} GB free and this file is {length / 1e9:.1f} GB", 507, "disk_full")
        part = dest.with_name(dest.name + ".part")
        h = hashlib.sha256()
        left = length
        try:
            with part.open("wb") as f:
                while left > 0:
                    chunk = stream.read(min(CHUNK, left))
                    if not chunk:
                        raise FileError("the upload ended before its length", code="short_body")
                    h.update(chunk)
                    f.write(chunk)
                    left -= len(chunk)
            if h.hexdigest() != sha256:
                raise FileError("the file's sha256 is not the one the call named: nothing was kept", code="sha256_mismatch")
            part.replace(dest)
        finally:
            part.unlink(missing_ok=True)
        index = self._index()
        index[name] = {"bytes": length, "sha256": sha256, "at": time.time()}
        write_json(self.index_path, index)
        return {"name": name, **index[name]}

    def info(self, name: str) -> dict | None:
        p = self.path(name)
        if not p.is_file():
            return None
        kept = self._index().get(name) or {}
        return {"name": name, "bytes": p.stat().st_size, "sha256": kept.get("sha256"), "at": kept.get("at")}

    def list(self) -> list[dict]:
        out = []
        for p in sorted(self.root.iterdir()):
            if p.is_file() and NAME.fullmatch(p.name) and not p.name.endswith((".part", ".tmp")) and p.name != ".index.json":
                info = self.info(p.name)
                if info:
                    out.append(info)
        return out

    def delete(self, name: str) -> bool:
        p = self.path(name)
        if not p.is_file():
            return False
        p.unlink()
        index = self._index()
        index.pop(name, None)
        write_json(self.index_path, index)
        return True
