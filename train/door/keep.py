"""A sealed model kept in Agentgates' storage, so it outlives this machine.

The owner's CLI hands the machine a store grant: the owner's wallet signs
that this machine may keep that owner's encrypted models in Agentgates'
storage until a time. The machine sends it to the API as X-Store-Grant, and
the API answers links that put (or get) one file of one model in that
owner's folder, for an hour: a model that takes longer to move asks for
links as it goes. The files are the sealed ones (sealed.py):
encrypted to the owner's key, so nobody at Agentgates or at the storage can
open them, and only a machine the owner's computer grants a model to opens
it.

  store(...)  every file of a sealed model, its manifest last, a few files
              at a time; what the store holds already is not sent again,
              so an upload that stopped goes on where it was; the API reads
              each file back and keeps the model
  fetch(...)  every file of a stored model onto this machine, its manifest
              first, each checked against the manifest as it lands; a file
              this machine holds whole already is not taken again
"""

from __future__ import annotations

import hashlib
import http.client
import json
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from . import seal as S

USER_AGENT = "agentgates-train"
BLOCK = 1 << 20
TIMEOUT = 600.0
# A call to the API or the store is tried this many times when the connection
# fails or the far side answers 5xx: connections to the store drop now and
# then (measured from one computer on 2026-12-16: a connect timeout on one
# call of six), and a model not stored is lost when its machine ends.
TRIES = 4


class KeepError(Exception):
    def __init__(self, message: str, code: str = "store_failed"):
        super().__init__(message)
        self.code = code


# Codes that say the connection or the far side failed, not the request.
AGAIN = {"store_unreachable", "store_busy", "short_body"}
# Links are asked for again this long before they end: a link must start its
# request while it holds, and a big model takes hours to move.
LINK_SLACK = 600.0
# One ask names the next files up to about this much (one file at least), so
# the API answers fast and its links are used while they hold.
ASK_BYTES = 32 << 30
ASK_FILES = 64


def again(fn, *, tries: int = TRIES, wait: float = 2.0, sleep=None):
    """fn(), tried again while it fails on the way (AGAIN), up to `tries`
    times, waiting 2, 4, 8 seconds between."""
    import time as _time
    sleep = sleep or _time.sleep
    for n in range(1, tries + 1):
        try:
            return fn()
        except Exception as err:  # noqa: BLE001 - only the way's failures are tried again
            if n >= tries or getattr(err, "code", None) not in AGAIN:
                raise
            sleep(wait * (2 ** (n - 1)))


def _api(api: str, path: str, grant: str, body: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{api}{path}",
        data=data,
        method="POST",
        headers={"X-Store-Grant": grant, "Content-Type": "application/json", "Accept": "application/json", "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            answer = json.loads(e.read().decode("utf-8"))
            words, code = answer.get("error") or f"HTTP {e.code}", answer.get("code") or "store_failed"
        except Exception:
            words, code = f"the store answered HTTP {e.code}", "store_failed"
        finally:
            e.close()
        raise KeepError(words, "store_busy" if e.code >= 500 else code)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise KeepError(f"the store did not answer: {e}", "store_unreachable")


class _Slice:
    """A file's bytes from `start` for `length`, read a block at a time."""

    def __init__(self, path: Path, start: int, length: int, on_bytes=None):
        self.f = path.open("rb")
        self.f.seek(start)
        self.left = length
        self.on_bytes = on_bytes

    def read(self, n: int = -1) -> bytes:
        if self.left <= 0:
            return b""
        want = self.left if n is None or n < 0 else min(n, self.left)
        chunk = self.f.read(min(want, BLOCK))
        self.left -= len(chunk)
        if self.on_bytes and chunk:
            self.on_bytes(len(chunk))
        return chunk

    def close(self) -> None:
        self.f.close()


def _put(url: str, path: Path, start: int, length: int, on_bytes=None, timeout: float = TIMEOUT) -> str:
    """One PUT of a file's bytes to a link; its ETag."""
    u = urlsplit(url)
    target = u.path + (f"?{u.query}" if u.query else "")
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    kwargs = {"timeout": timeout, "blocksize": BLOCK}
    if u.scheme == "https":
        kwargs["context"] = ssl.create_default_context()
    conn = conn_cls(u.hostname, u.port, **kwargs)
    body = _Slice(path, start, length, on_bytes)
    try:
        conn.putrequest("PUT", target, skip_accept_encoding=True)
        conn.putheader("Content-Length", str(length))
        conn.putheader("User-Agent", USER_AGENT)
        conn.endheaders()
        while True:
            chunk = body.read(BLOCK)
            if not chunk:
                break
            conn.send(chunk)
        r = conn.getresponse()
        answer = r.read(4096)
        if r.status >= 300:
            raise KeepError(f"the store refused a file ({r.status}): {answer[:200].decode('utf-8', 'replace')}", "store_busy" if r.status >= 500 else "store_put_refused")
        return (r.getheader("ETag") or "").strip()
    except (OSError, http.client.HTTPException) as e:
        raise KeepError(f"a file could not be sent to the store: {e}", "store_unreachable")
    finally:
        body.close()
        conn.close()


def files_of(folder: Path, manifest: dict) -> list[dict]:
    """The files of a sealed model as the API takes them: its manifest, and
    each sealed file with its size and sha256 from the manifest."""
    m_path = folder / S.MANIFEST
    m_bytes = m_path.read_bytes()
    out = [{"name": S.MANIFEST, "bytes": len(m_bytes), "sha256": hashlib.sha256(m_bytes).hexdigest()}]
    for f in manifest["files"]:
        out.append({"name": f["sealed"], "bytes": f["sealedBytes"], "sha256": f["sha256"]})
    return out


class _Kept(Exception):
    """The API says the model is stored already."""

    def __init__(self, stored: dict):
        super().__init__("stored")
        self.stored = stored


def _until(answer: dict, now: float) -> float:
    """When an answer's links end, in this machine's seconds: its linksUntil,
    or an hour from now when it names none."""
    raw = answer.get("linksUntil")
    if isinstance(raw, str):
        try:
            from datetime import datetime
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return now + 3600.0


def store(api: str, grant: str, folder: Path, manifest: dict, *, job: str | None = None, base: str | None = None, progress=None, clock=None) -> dict:
    """Every file of the sealed model in `folder` into the owner's storage,
    the manifest last. Links are asked for the next few files and asked for
    again before they end; a file or part the store holds already is not
    sent again; each file sent in parts is joined at the next ask. The model
    as the API keeps it."""
    import time as _time
    clock = clock or _time.time
    model = manifest["model"]
    files = files_of(folder, manifest)
    for f in files:
        if (folder / f["name"]).stat().st_size != f["bytes"]:
            raise KeepError(f"{f['name']} is not its manifest's size on this disk", "file_mismatch")
    body = {"model": model, "job": job, "base": base, "files": files}
    total = sum(f["bytes"] for f in files)
    sent = [0]

    def moved(n: int) -> None:
        sent[0] += n
        if progress:
            progress(sent[0], total)

    links: dict = {}
    until = [0.0]
    every_part: dict[str, list] = {}  # each file sent in parts, for the last step
    finished: dict[str, list] = {}  # sent in parts since the last ask: joined at the next

    def ask(names: list[str]) -> None:
        call = {**body, "only": names, **({"finished": dict(finished)} if finished else {})}
        answer = again(lambda: _api(api, "/api/train/store", grant, call))
        if isinstance(answer.get("stored"), dict):
            raise _Kept(answer["stored"])
        finished.clear()
        links.update(answer.get("links") or {})
        until[0] = _until(answer, clock())

    def link_of(name: str) -> dict:
        if clock() > until[0] - LINK_SLACK or not isinstance(links.get(name), dict):
            ask([name])
        link = links.get(name)
        if not isinstance(link, dict):
            raise KeepError(f"the store gave no link for {name}", "store_failed")
        return link

    def send(f: dict) -> None:
        name, path = f["name"], folder / f["name"]
        link = link_of(name)
        method = link.get("method")
        if method == "HAVE":
            moved(f["bytes"])
        elif method == "PUT":
            again(lambda: _put(link["url"], path, 0, f["bytes"], moved))
        elif method == "PARTS":
            done = []
            for k in range(len(link.get("parts") or [])):
                p = link_of(name)["parts"][k]
                if p.get("etag") and not p.get("url"):
                    moved(p["to"] - p["from"])
                    done.append({"partNumber": p["partNumber"], "etag": p["etag"]})
                    continue
                etag = again(lambda: _put(p["url"], path, p["from"], p["to"] - p["from"], moved))
                if not etag:
                    raise KeepError(f"the store gave no ETag for part {p['partNumber']} of {name}", "store_failed")
                done.append({"partNumber": p["partNumber"], "etag": etag})
            every_part[name] = done
            finished[name] = done
        else:
            raise KeepError(f"the store's link for {name} is not one this machine knows", "store_failed")

    # The manifest goes last: the store reads it back once every file is there.
    order = sorted(files, key=lambda x: x["name"] == S.MANIFEST)
    try:
        i = 0
        while i < len(order):
            batch, size = [], 0
            for f in order[i:]:
                if batch and (size + f["bytes"] > ASK_BYTES or len(batch) >= ASK_FILES):
                    break
                batch.append(f)
                size += f["bytes"]
            ask([f["name"] for f in batch])
            for f in batch:
                send(f)
            i += len(batch)
    except _Kept as kept:
        return kept.stored
    ended = again(lambda: _api(api, "/api/train/store/done", grant, {"model": model, "parts": every_part}, timeout=600.0))
    stored = ended.get("stored")
    if not isinstance(stored, dict):
        raise KeepError("the store did not say the model is kept", "store_failed")
    return stored


def fetch(api: str, grant: str, model: str, put, *, opener=urllib.request.urlopen, progress=None, held=None, clock=None) -> dict:
    """Every file of a stored model onto this machine, the manifest first.
    `put(model, name, stream, length, sha256)` keeps each file (sealed.py's
    put: a manifest of another owner, or a file not its manifest's, is
    refused before it is kept). `held(model, name, bytes, sha256)` says a
    file is here whole already: it is not taken again. Links are asked for
    again before they end."""
    import time as _time
    clock = clock or _time.time
    links = again(lambda: _api(api, "/api/train/store/fetch", grant, {"model": model}))
    until = [_until(links, clock())]
    files = links.get("files") or []
    if not files or files[0].get("name") != S.MANIFEST:
        raise KeepError("the store's answer does not start with the model's manifest", "store_failed")
    total = sum(int(f.get("bytes") or 0) for f in files)
    urls = {f["name"]: f.get("url") for f in files}
    got = 0
    for f in files:
        if f["name"] != S.MANIFEST and held is not None and held(model, f["name"], int(f["bytes"]), f["sha256"]):
            got += int(f["bytes"])
            if progress:
                progress(got, total)
            continue
        if clock() > until[0] - LINK_SLACK:
            fresh = again(lambda: _api(api, "/api/train/store/fetch", grant, {"model": model}))
            urls.update({x["name"]: x.get("url") for x in fresh.get("files") or []})
            until[0] = _until(fresh, clock())

        def one(f=f) -> None:
            req = urllib.request.Request(urls[f["name"]], headers={"User-Agent": USER_AGENT})
            try:
                with opener(req, timeout=TIMEOUT) as r:
                    put(model, f["name"], r, int(f["bytes"]), f["sha256"])
            except urllib.error.HTTPError as e:
                e.close()
                raise KeepError(f"the store did not give {f['name']} ({e.code})", "store_busy" if e.code >= 500 else "store_get_refused")
            except (urllib.error.URLError, OSError) as e:
                raise KeepError(f"{f['name']} could not be read from the store: {e}", "store_unreachable")

        again(one)
        got += int(f["bytes"])
        if progress:
            progress(got, total)
    return {"model": model, "files": len(files), "bytes": total}
