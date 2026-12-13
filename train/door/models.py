"""The base models the machine comes with.

models.json names each one: its maker's published weights at one fixed
revision, every file with its size and hash, and its license as read from its
own license file. Only Apache-2.0 and MIT models are listed: their licenses
let the machine host them and let their owner train them and sell the result.

A model is fetched the first time a job or the owner asks for it, onto the
machine's own disk, and every file is checked against its hash before it is
used. A file that does not match is fetched again; one that fails twice
fails the fetch.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .store import read_json, write_json

CHUNK = 8 << 20
PARALLEL = 4


class ModelError(Exception):
    pass


def git_blob_sha1(path: Path) -> str:
    h = hashlib.sha1()
    h.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def file_holds(path: Path, entry: dict) -> bool:
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    if entry.get("sha256"):
        return sha256_of(path) == entry["sha256"]
    if entry.get("blob"):
        return git_blob_sha1(path) == entry["blob"]
    return False


def _download(url: str, dest: Path, size: int, timeout: float = 120.0) -> None:
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have == size:
        part.replace(dest)
        return
    headers = {"User-Agent": "agentgates-train"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resumed = have and r.status == 206
        with part.open("ab" if resumed else "wb") as f:
            for chunk in iter(lambda: r.read(CHUNK), b""):
                f.write(chunk)
    # A stream that ended early is kept as a part, to go on from next time.
    got = part.stat().st_size
    if got != size:
        raise OSError(f"{dest.name}: {got} of {size} bytes arrived")
    part.replace(dest)


class Models:
    def __init__(self, catalog_path: Path, root: Path, downloader=_download):
        self.catalog = json.loads(Path(catalog_path).read_text("utf-8"))
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.download = downloader
        self.lock = threading.Lock()
        self.threads: dict[str, threading.Thread] = {}
        self.progress: dict[str, int] = {}

    # ── the catalog ─────────────────────────────────────────────────────────

    def entry(self, model_id: str) -> dict | None:
        for m in self.catalog["models"]:
            if m["id"] == model_id:
                return m
        return None

    def dir_of(self, model_id: str) -> Path:
        return self.root / model_id

    def state(self, model_id: str) -> dict:
        m = self.entry(model_id)
        if m is None:
            return {"state": "unknown"}
        kept = read_json(self.dir_of(model_id) / ".state.json", {}) or {}
        state = kept.get("state", "absent")
        with self.lock:
            running = model_id in self.threads and self.threads[model_id].is_alive()
            done_bytes = self.progress.get(model_id)
        if running:
            state = "fetching"
        elif state == "fetching":
            state = "absent"  # a fetch the machine's restart cut off
        out = {"state": state, "bytes": m["bytes"]}
        if state == "fetching" and done_bytes is not None:
            out["fetched"] = done_bytes
        if kept.get("error") and state == "failed":
            out["error"] = kept["error"]
        return out

    def public(self) -> list[dict]:
        out = []
        for m in self.catalog["models"]:
            out.append({
                "id": m["id"], "name": m["name"], "maker": m["maker"], "license": m["license"]["spdx"],
                "params": m["params"], "bytes": m["bytes"], "fits": m["fits"], "about": m.get("about", ""),
                **self.state(m["id"]),
            })
        return out

    def ready(self, model_id: str) -> bool:
        return self.state(model_id)["state"] == "ready"

    # ── fetching ────────────────────────────────────────────────────────────

    def fetch(self, model_id: str) -> dict:
        m = self.entry(model_id)
        if m is None:
            raise ModelError(f'no base model "{model_id}"')
        with self.lock:
            t = self.threads.get(model_id)
            if t is not None and t.is_alive():
                return self.state_unlocked(model_id)
            kept = read_json(self.dir_of(model_id) / ".state.json", {}) or {}
            if kept.get("state") == "ready":
                return {"state": "ready", "bytes": m["bytes"]}
            t = threading.Thread(target=self._fetch, args=(m,), name=f"fetch-{model_id}", daemon=True)
            self.threads[model_id] = t
            self.progress[model_id] = 0
            t.start()
        return {"state": "fetching", "bytes": m["bytes"], "fetched": 0}

    def state_unlocked(self, model_id: str) -> dict:
        m = self.entry(model_id)
        return {"state": "fetching", "bytes": m["bytes"] if m else 0, "fetched": self.progress.get(model_id, 0)}

    def _fetch(self, m: dict) -> None:
        folder = self.dir_of(m["id"])
        folder.mkdir(parents=True, exist_ok=True)
        state_path = folder / ".state.json"
        write_json(state_path, {"state": "fetching", "revision": m["revision"], "at": time.time()})
        try:
            need = 0
            todo = []
            for f in m["files"]:
                dest = folder / f["name"]
                if dest.is_file() and dest.stat().st_size == f["size"]:
                    continue
                part = dest.with_name(dest.name + ".part")
                need += f["size"] - (part.stat().st_size if part.exists() else 0)
                todo.append(f)
            free = shutil.disk_usage(folder).free
            if need + (1 << 30) > free:
                raise ModelError(f"the disk has {free / 1e9:.1f} GB free and this model needs {need / 1e9:.1f} GB more")
            done = {"bytes": m["bytes"] - need}

            def one(f: dict) -> None:
                dest = folder / f["name"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                url = self.catalog["weights_url"].format(repo=m["repo"], revision=m["revision"], name=f["name"])
                for attempt in range(2):
                    # A broken stream is taken up again where it stopped,
                    # five times, before the fetch fails.
                    for tries in range(5):
                        try:
                            self.download(url, dest, f["size"])
                            break
                        except Exception:
                            if tries == 4:
                                raise
                            time.sleep(min(60, 2 ** (tries + 1)))
                    if file_holds(dest, f):
                        with self.lock:
                            done["bytes"] += f["size"]
                            self.progress[m["id"]] = done["bytes"]
                        return
                    dest.unlink(missing_ok=True)
                raise ModelError(f"{f['name']} did not match its hash twice")

            with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
                for future in [pool.submit(one, f) for f in todo]:
                    future.result()
            # Every file, including the ones already on disk, checked once.
            for f in m["files"]:
                if not file_holds(folder / f["name"], f):
                    raise ModelError(f"{f['name']} does not match its hash")
            write_json(state_path, {"state": "ready", "revision": m["revision"], "at": time.time()})
        except Exception as err:  # noqa: BLE001 - the state says it in words
            write_json(state_path, {"state": "failed", "error": str(err)[:300], "at": time.time()})

    def wait_ready(self, model_id: str, stopped, on_progress=None, poll: float = 2.0) -> None:
        """Blocks until the model is ready; raises ModelError when its fetch
        fails or `stopped()` says the job was stopped."""
        self.fetch(model_id)
        while True:
            s = self.state(model_id)
            if s["state"] == "ready":
                return
            if s["state"] == "failed":
                raise ModelError(s.get("error", "the fetch failed"))
            if s["state"] == "absent":
                self.fetch(model_id)
            if stopped():
                raise ModelError("stopped")
            if on_progress:
                on_progress(s)
            time.sleep(poll)
