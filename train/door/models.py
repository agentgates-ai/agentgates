"""The base models the machine comes with.

models.json names each one: its maker's published weights at one fixed
revision, every file with its size and hash, and its license as read from its
own license file. Only Apache-2.0 and MIT models are listed: their licenses
let the machine host them and let their owner train them and sell the result.

Any other open model on Hugging Face is named `<org>/<name>@<revision>`
(door/hub.py): its entry is read from Hugging Face's API at that revision,
kept beside its files, and fetched and checked the same way.

A model is fetched the first time a job or the owner asks for it, onto the
machine's own disk, and every file is checked against its hash before it is
used. A file of a gigabyte or more comes in pieces over several connections
at once, and a stopped fetch goes on from the pieces it has. A file that
does not match is fetched again; one that fails twice fails the fetch.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path

from . import hub
from .store import read_json, write_json

CHUNK = 8 << 20
PARALLEL = 4
# A wide file's pieces, and how many come at once.
PIECE = 64 << 20
PIECES_AT_ONCE = 8


class ModelError(Exception):
    pass


class DataCapError(ModelError):
    """A plain machine has moved all the data its price covers."""

    status = 409
    code = "data_cap"


def net_bytes(path: Path = Path("/proc/net/dev"), but: str | None = None) -> int | None:
    """Every byte in and out of this machine's network so far, every
    interface but its own loopback (and `but`, a cluster's private one), from
    the kernel's own counters (in a container: its own network, which starts
    at zero). None where they cannot be read."""
    try:
        lines = path.read_text().splitlines()[2:]
    except OSError:
        return None
    total = 0
    for line in lines:
        name, sep, rest = line.partition(":")
        fields = rest.split()
        if not sep or name.strip() in ("lo", but) or len(fields) < 9:
            continue
        try:
            total += int(fields[0]) + int(fields[8])
        except ValueError:
            return None
    return total


class DataMeter:
    """What a plain machine moves over its network: every byte in and out
    (base models fetched, files sent to it and from it, answers, market data
    a job reads), read from the kernel's own counters of its network.

    On a plain machine every byte in and out is billed by the byte, at a rate
    its host sets, so the machine moves no more than its price covers
    (AGENTGATES_DATA_CAP_GB, set when the machine is sold). A transfer the
    door knows the size of is refused before it starts when it would pass
    the cap; once the cap is reached the door refuses every call that moves
    data, and says why. The count is kept on the machine's disk, so a restart
    of the door or of its container keeps it. A machine with a gateway in
    front of it, or a confidential one, has no meter."""

    def __init__(self, cap_bytes: int, path: Path, counters=None):
        if cap_bytes < 1:
            raise ValueError("a data cap is a positive number of bytes")
        self.cap = int(cap_bytes)
        self.path = path
        self.counters = counters or net_bytes
        self.lock = threading.Lock()
        kept = read_json(path, {}) or {}
        used, last = kept.get("used"), kept.get("last")
        self.used = int(used) if isinstance(used, int) and used >= 0 else 0
        self.last = int(last) if isinstance(last, int) and last >= 0 else None
        self.sync()

    def sync(self) -> int:
        """Counts what the network moved since the last reading, and keeps
        it. The first reading ever is where counting starts: nothing of the
        door's moved before it ran, and its image came in outside its
        network. A reading lower than the last one is a new network (the
        container started again), so all of it is new. Unreadable counters
        change nothing."""
        with self.lock:
            now = self.counters()
            if now is None:
                return self.used
            moved = 0 if self.last is None else (now - self.last if now >= self.last else now)
            if moved or self.last is None:
                self.used += moved
                self.last = now
                write_json(self.path, {"used": self.used, "last": self.last, "cap": self.cap, "at": time.time()})
            return self.used

    def fits(self, n: int) -> None:
        """Refuses a transfer of `n` bytes the door is about to make when it
        would pass the cap. It counts nothing itself: the network's counters
        count it as it moves."""
        n = max(0, int(n))
        if self.sync() + n > self.cap:
            raise DataCapError(self.words(n))

    def over(self) -> bool:
        return self.sync() >= self.cap

    def words(self, n: int = 0) -> str:
        need = f", and this needs {n / 1e9:.1f} GB more" if n else ""
        return (f"this plain machine has moved {self.used / 1e9:.1f} GB of the {self.cap / 1e9:.0f} GB its price covers "
                f"(everything in and out of it: base models, files, answers, market data){need}: start a new machine to move more")

    def state(self) -> dict:
        used = self.sync()
        return {"usedGb": round(used / 1e9, 2), "capGb": round(self.cap / 1e9, 2)}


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


def _final_url(url: str, timeout: float) -> str:
    """Where the file's bytes are served once Hugging Face's redirect is
    followed: asked once, so every piece goes there directly."""
    req = urllib.request.Request(url, headers={"User-Agent": "agentgates-train", "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.geturl()


class WholeAnswer(OSError):
    """A server that answers a piece with the whole file: no piece is
    asked of it again."""


def _download_wide(url: str, dest: Path, size: int, timeout: float = 120.0, piece: int = PIECE, at_once: int = PIECES_AT_ONCE) -> None:
    """A large file in pieces, several at once, each written at its place in
    the part file; the pieces done are kept beside it, so a fetch the
    machine's restart cut off goes on from them."""
    part = dest.with_name(dest.name + ".part")
    # A hidden file: a repository's own files never are (door/hub.py kept).
    marks = dest.with_name("." + dest.name + ".pieces.json")
    count = (size + piece - 1) // piece
    kept = read_json(marks, {}) or {}
    done = set(kept.get("done") or []) if kept.get("size") == size and kept.get("piece") == piece and part.exists() else set()
    if not done:
        part.unlink(missing_ok=True)
    with part.open("ab") as f:
        f.truncate(size)
    lock = threading.Lock()
    where = {"url": _final_url(url, timeout)}

    def one(i: int) -> None:
        start, end = i * piece, min(size, (i + 1) * piece) - 1
        for attempt in range(6):
            req = urllib.request.Request(where["url"], headers={"User-Agent": "agentgates-train", "Range": f"bytes={start}-{end}"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if r.status != 206:
                        raise WholeAnswer(f"{dest.name}: a piece came back whole ({r.status}), not as the range asked")
                    fd = os.open(part, os.O_WRONLY)
                    try:
                        at = start
                        for chunk in iter(lambda: r.read(CHUNK), b""):
                            os.pwrite(fd, chunk, at)
                            at += len(chunk)
                    finally:
                        os.close(fd)
                if at != end + 1:
                    raise OSError(f"{dest.name}: piece {i} ended at byte {at} of {end + 1}")
                with lock:
                    done.add(i)
                    write_json(marks, {"size": size, "piece": piece, "done": sorted(done)})
                return
            except WholeAnswer:
                raise
            except urllib.error.HTTPError as e:
                # The served address is signed for a while: asked again.
                if e.code in (401, 403) and attempt < 5:
                    with lock:
                        where["url"] = _final_url(url, timeout)
                    continue
                if attempt == 5:
                    raise
            except Exception:  # noqa: BLE001 - tried again, then raised
                if attempt == 5:
                    raise
            time.sleep(min(30, 2 ** attempt))

    todo = [i for i in range(count) if i not in done]
    with ThreadPoolExecutor(max_workers=max(1, at_once)) as pool:
        for future in [pool.submit(one, i) for i in todo]:
            future.result()
    part.replace(dest)
    marks.unlink(missing_ok=True)


def _download(url: str, dest: Path, size: int, timeout: float = 120.0) -> None:
    if size >= hub.WIDE_FILE:
        return _download_wide(url, dest, size, timeout)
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
    def __init__(self, catalog_path: Path, root: Path, downloader=_download, hub_get=None):
        self.catalog = json.loads(Path(catalog_path).read_text("utf-8"))
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.download = downloader
        # How Hugging Face's API is read for a model the machine does not
        # list (door/hub.py); a stand-in in tests.
        self.hub_get = hub_get
        self.lock = threading.Lock()
        self.threads: dict[str, threading.Thread] = {}
        self.progress: dict[str, int] = {}
        # A plain machine's data meter (DataMeter), set by the door; None
        # everywhere else.
        self.meter: DataMeter | None = None

    # ── the catalog ─────────────────────────────────────────────────────────

    def listed(self, model_id: str) -> dict | None:
        for m in self.catalog["models"]:
            if m["id"] == model_id:
                return m
        return None

    def entry(self, model_id: str) -> dict | None:
        """A listed model's entry, or that of a model named by its
        repository and revision once it was read (resolve); None else."""
        m = self.listed(model_id) if isinstance(model_id, str) else None
        if m is not None:
            return m
        ref = hub.parse_ref(model_id)
        if ref is None:
            return None
        kept = read_json(self.dir_of(model_id) / ".entry.json", None)
        if not isinstance(kept, dict) or kept.get("id") != model_id or (kept.get("repo"), kept.get("revision")) != ref:
            return None
        if not all(isinstance(f, dict) and hub.safe_name(str(f.get("name") or "")) for f in kept.get("files") or [None]):
            return None
        if kept.get("moe") and "expert_width" not in kept:
            # Kept by an image before train 0.19.0, which read no expert
            # width: read from the model's own config.json beside it.
            config = read_json(self.dir_of(model_id) / "config.json", None)
            kept = {**kept, "expert_width": hub.expert_width_of(config) if isinstance(config, dict) else None}
        if "chosen" not in kept:
            # Before train 0.21.0, which reads what a row's memory hangs on.
            config = read_json(self.dir_of(model_id) / "config.json", None)
            kept = {**kept, **(hub.attention_of(config) if isinstance(config, dict) else {})}
        return kept

    def resolve(self, model_id: str) -> dict:
        """The entry of a listed model, or of any open model named
        `<org>/<name>@<revision>`, read from Hugging Face once and kept
        beside its files; HubError (door/hub.py) in words when the machine
        cannot fetch it or this image cannot train it."""
        m = self.entry(model_id)
        if m is not None:
            return m
        ref = hub.parse_ref(model_id)
        if ref is None:
            known = ", ".join(x["id"] for x in self.catalog["models"])
            raise hub.HubError(f'no base model "{str(model_id)[:80]}": the machine lists {known}, and takes any open model on '
                               "Hugging Face named <org>/<name>@<revision>, the revision a commit's 40 hex characters", 400, "unknown_base")
        entry = hub.read_entry(*ref, **({"get": self.hub_get} if self.hub_get else {}))
        folder = self.dir_of(model_id)
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / ".entry.json", entry)
        return entry

    def dir_of(self, model_id: str) -> Path:
        ref = hub.parse_ref(model_id)
        if ref is not None and self.listed(model_id) is None:
            return self.root / hub.folder_name(*ref)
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
        # The models named by their repository that this machine read.
        for kept in sorted(self.root.glob("hf--*/.entry.json")):
            m = read_json(kept, None)
            if not isinstance(m, dict) or not m.get("id") or self.dir_of(m["id"]) != kept.parent:
                continue
            out.append({
                "id": m["id"], "name": m["name"], "maker": m["maker"], "license": m["license"]["spdx"],
                "licenseFirstLine": m["license"].get("first_line"), "params": m.get("params"), "bytes": m["bytes"],
                "architecture": m.get("architecture"), "listed": False, "engine": m.get("engine"), "engineAdapters": m.get("engineAdapters"),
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
            if self.meter is not None:
                # On a plain machine: refused before it starts when what it
                # still has to bring in would pass the machine's data cap.
                self.meter.fits(self._missing(m))
            t = threading.Thread(target=self._fetch, args=(m,), name=f"fetch-{model_id}", daemon=True)
            self.threads[model_id] = t
            self.progress[model_id] = 0
            t.start()
        return {"state": "fetching", "bytes": m["bytes"], "fetched": 0}

    def _missing(self, m: dict) -> int:
        """The bytes a fetch of this model still has to bring in."""
        folder = self.dir_of(m["id"])
        need = 0
        for f in m["files"]:
            dest = folder / f["name"]
            if dest.is_file() and dest.stat().st_size == f["size"]:
                continue
            part = dest.with_name(dest.name + ".part")
            need += f["size"] - (part.stat().st_size if part.exists() else 0)
        return max(0, need)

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

            root = folder.resolve()

            def one(f: dict) -> None:
                dest = folder / f["name"]
                # Never a file outside the model's folder, whatever its name.
                if root not in dest.resolve().parents:
                    raise ModelError(f"{str(f['name'])[:80]} is not a name inside the model's folder")
                dest.parent.mkdir(parents=True, exist_ok=True)
                url = self.catalog["weights_url"].format(repo=m["repo"], revision=m["revision"], name=urllib.parse.quote(f["name"], safe="/"))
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

            def held(f: dict) -> None:
                # Already on the disk when the fetch began: checked once, as
                # each file that came was when it came.
                if not file_holds(folder / f["name"], f):
                    raise ModelError(f"{f['name']} does not match its hash")
                with self.lock:
                    self.progress[m["id"]] = self.progress.get(m["id"], 0) + 1  # it moves

            here = [f for f in m["files"] if f not in todo]
            # The first that fails ends the fetch: files not begun are dropped,
            # never fetched for a model that will not come, and those under
            # way are not waited for.
            pool = ThreadPoolExecutor(max_workers=PARALLEL)
            try:
                asked = [*(pool.submit(one, f) for f in todo), *(pool.submit(held, f) for f in here)]
                ended, _ = wait(asked, return_when=FIRST_EXCEPTION)
                failed = next((a.exception() for a in ended if a.exception() is not None), None)
                if failed is not None:
                    raise failed
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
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
