"""A sealed model kept in Agentgates' storage, so it outlives this machine.

The owner's CLI hands the machine a store grant: the owner's wallet signs
that this machine may keep that owner's encrypted models in Agentgates'
storage until a time. The machine sends it to the API as X-Store-Grant, and
the API answers links that put (or get) one file of one model in that
owner's folder, for an hour. The files are the sealed ones (sealed.py):
encrypted to the owner's key, so nobody at Agentgates or at the storage can
open them, and only a machine the owner's computer grants a model to opens
it.

  store(...)  every file of a sealed model, its manifest last; the API reads
              each back and keeps the model
  fetch(...)  every file of a stored model onto this machine, its manifest
              first, each checked against the manifest as it lands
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


def store(api: str, grant: str, folder: Path, manifest: dict, *, job: str | None = None, base: str | None = None, progress=None) -> dict:
    """Every file of the sealed model in `folder` into the owner's storage,
    the manifest last. The model as the API keeps it."""
    model = manifest["model"]
    files = files_of(folder, manifest)
    begun = again(lambda: _api(api, "/api/train/store", grant, {"model": model, "job": job, "base": base, "files": files}))
    if isinstance(begun.get("stored"), dict):
        return begun["stored"]
    links = begun.get("links") or {}
    total = sum(f["bytes"] for f in files)
    sent = [0]

    def moved(n: int) -> None:
        sent[0] += n
        if progress:
            progress(sent[0], total)

    parts: dict[str, list] = {}
    # The manifest goes last: the store reads it back once every file is there.
    for f in sorted(files, key=lambda x: x["name"] == S.MANIFEST):
        link = links.get(f["name"])
        if not isinstance(link, dict):
            raise KeepError(f"the store gave no link for {f['name']}", "store_failed")
        path = folder / f["name"]
        if path.stat().st_size != f["bytes"]:
            raise KeepError(f"{f['name']} is not its manifest's size on this disk", "file_mismatch")
        if link.get("method") == "PUT":
            again(lambda: _put(link["url"], path, 0, f["bytes"], moved))
        elif link.get("method") == "PARTS":
            done = []
            for p in link.get("parts") or []:
                etag = again(lambda: _put(p["url"], path, p["from"], p["to"] - p["from"], moved))
                if not etag:
                    raise KeepError(f"the store gave no ETag for part {p['partNumber']} of {f['name']}", "store_failed")
                done.append({"partNumber": p["partNumber"], "etag": etag})
            parts[f["name"]] = done
        else:
            raise KeepError(f"the store's link for {f['name']} is not one this machine knows", "store_failed")
    ended = again(lambda: _api(api, "/api/train/store/done", grant, {"model": model, "parts": parts}, timeout=600.0))
    stored = ended.get("stored")
    if not isinstance(stored, dict):
        raise KeepError("the store did not say the model is kept", "store_failed")
    return stored


def fetch(api: str, grant: str, model: str, put, *, opener=urllib.request.urlopen, progress=None) -> dict:
    """Every file of a stored model onto this machine, the manifest first.
    `put(model, name, stream, length, sha256)` keeps each file (sealed.py's
    put: a manifest of another owner, or a file not its manifest's, is
    refused before it is kept)."""
    links = again(lambda: _api(api, "/api/train/store/fetch", grant, {"model": model}))
    files = links.get("files") or []
    if not files or files[0].get("name") != S.MANIFEST:
        raise KeepError("the store's answer does not start with the model's manifest", "store_failed")
    total = sum(int(f.get("bytes") or 0) for f in files)
    got = 0
    for f in files:

        def one(f=f) -> None:
            req = urllib.request.Request(f["url"], headers={"User-Agent": USER_AGENT})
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
