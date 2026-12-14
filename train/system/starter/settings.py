"""The settings a machine is started with, and the one document every report
carries.

Whoever starts the machine passes four settings and no other: who owns it,
which API it reads, the AI door it serves renters for, and who else may read
its proof. They arrive on the small read-only disk a machine gets its first
network address from (its "config disk"), inside the start-up text, as one
line:

    agentgates-machine-settings-v1 <base64url of a JSON object>

The host that carries that disk is not trusted, and does not have to be:
the starter writes what it read into every report the processor signs, so
the owner's computer sees exactly which owner, API and AI door this machine
obeys, and refuses a machine that names another.

Nothing here is ever run or evaluated: the disk's files are searched as
bytes for that one line.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import zlib
from pathlib import Path

MARK = b"agentgates-machine-settings-v1"
LINE = re.compile(rb"agentgates-machine-settings-v1[ \t]+([A-Za-z0-9_-]{16,8192}={0,2})")
# A run of base64 long enough to hold the line, for a start-up text that was
# wrapped once more before it reached the disk.
WRAPPED = re.compile(rb"[A-Za-z0-9+/]{80,}={0,2}")
EVM = re.compile(r"0x[0-9a-f]{40}")
ORIGIN = re.compile(r"https://[a-z0-9.-]{1,200}(:[0-9]{1,5})?")
MAX_FILE = 4 * 1024 * 1024
DEFAULT_API = "https://api.agentgates.ai"


class SettingsError(Exception):
    pass


def _unb64url(text: bytes) -> bytes:
    raw = text.rstrip(b"=")
    return base64.urlsafe_b64decode(raw + b"=" * (-len(raw) % 4))


def _lines_in(data: bytes, depth: int = 0) -> set[bytes]:
    """Every settings line in these bytes: as they are, and inside one more
    layer of base64 or gzip (a start-up text some hosts wrap before it
    reaches the disk). Two layers deep at most."""
    found = {m.group(1) for m in LINE.finditer(data)}
    if depth >= 2:
        return found
    if data[:2] == b"\x1f\x8b":
        found |= _lines_in(_gunzip(data), depth + 1)
    for m in WRAPPED.finditer(data):
        try:
            inner = base64.b64decode(m.group(0) + b"=" * (-len(m.group(0)) % 4), validate=False)
        except (binascii.Error, ValueError):
            continue
        if MARK in inner or inner[:2] == b"\x1f\x8b":
            found |= _lines_in(inner[:MAX_FILE], depth + 1)
    return found


def _gunzip(data: bytes) -> bytes:
    """The first MAX_FILE bytes a gzip file opens to, and never more held in
    memory: a small file that opens to gigabytes costs this machine nothing."""
    try:
        return zlib.decompressobj(wbits=31).decompress(data, MAX_FILE)
    except zlib.error:
        return b""


def find_line(folder: Path) -> bytes:
    """The one settings line on a mounted config disk. None, or two that
    differ, is an error: the starter never guesses whose machine this is."""
    found: set[bytes] = set()
    for path in sorted(folder.rglob("*")):
        try:
            if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_FILE:
                continue
            found |= _lines_in(path.read_bytes())
        except OSError:
            continue
    if not found:
        raise SettingsError("the machine was started with no settings: its config disk holds no settings line")
    if len(found) > 1:
        raise SettingsError("the machine's config disk holds two different settings lines")
    return next(iter(found))


def parse(line: bytes) -> dict:
    """The four settings, checked. Anything else in the object is refused: a
    setting the starter does not know is never passed on."""
    try:
        obj = json.loads(_unb64url(line))
    except (ValueError, binascii.Error, RecursionError) as err:
        # RecursionError: a line nested deeper than this reads is no settings.
        raise SettingsError(f"the settings line does not read ({type(err).__name__})")
    if not isinstance(obj, dict):
        raise SettingsError("the settings are no object")
    unknown = set(obj) - {"v", "owner", "api", "rentDoor", "watch"}
    if unknown:
        raise SettingsError(f"a setting this machine does not take: {sorted(unknown)[0][:40]}")
    if obj.get("v") != 1:
        raise SettingsError("the settings are of a version this machine does not read")
    owner = obj.get("owner")
    if not isinstance(owner, str) or not EVM.fullmatch(owner):
        raise SettingsError("the owner is a wallet address, lowercased")
    api = obj.get("api", DEFAULT_API)
    if not isinstance(api, str) or not ORIGIN.fullmatch(api):
        raise SettingsError("the API is an https origin")
    out = {"owner": owner, "api": api, "rentDoor": None, "watch": None}
    for name in ("rentDoor", "watch"):
        value = obj.get(name)
        if value is None:
            continue
        if not isinstance(value, str) or not EVM.fullmatch(value):
            raise SettingsError(f"{name} is a wallet address, lowercased")
        if value == owner:
            raise SettingsError(f"{name} is never the owner's own address")
        out[name] = value
    return out


def encode(settings: dict) -> str:
    """The line's value for these settings: what the one who starts the
    machine writes (the tests' and the build's check; the starter only
    reads)."""
    doc = {"v": 1, "owner": settings["owner"], "api": settings.get("api", DEFAULT_API)}
    for name in ("rentDoor", "watch"):
        if settings.get(name):
            doc[name] = settings[name]
    return base64.urlsafe_b64encode(json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()).rstrip(b"=").decode()


def document(settings: dict, *, image: str, image_version: str, system: str, gpu: dict, data: str, boot: str) -> bytes:
    """The document every report carries, as the exact bytes that are hashed
    into the report: the settings as read, the image this system was built
    with, and what the starter found before it started it.

    owner, api, rentDoor, watch   the settings above
    image, imageVersion           the training image, by digest, and its version
    system                        this system's version
    gpu                           the starter's check of the GPUs before the
                                  image started: {"ok", "mode", "count",
                                  "names", "attested", "why"}
    data                          where /data lives: "disk" (a disk encrypted
                                  with a key made at this start) or "memory"
    boot                          a value made at this start
    """
    doc = {
        "v": 1,
        "owner": settings["owner"],
        "api": settings["api"],
        "rentDoor": settings.get("rentDoor"),
        "watch": settings.get("watch"),
        "image": image,
        "imageVersion": image_version,
        "system": system,
        "gpu": gpu,
        "data": data,
        "boot": boot,
    }
    return json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()
