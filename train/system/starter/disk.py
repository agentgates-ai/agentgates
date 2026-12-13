"""Where the machine keeps /data: a disk encrypted with a key made at this
start.

The system's own disk is read-only and checked block by block against a hash
the start-up files hold (dm-verity), so nothing on it can change. Everything
the machine writes (base models, the owner's files, jobs and their outputs,
the image's own scratch) goes to a second disk, which the starter takes
whole at every start:

  - a key of 64 random bytes, made here, kept in the machine's memory only;
  - the disk opened with it (dm-crypt, AES-XTS), and a new filesystem made
    on it. Whatever the disk held before is unreadable noise under the new
    key: a restart keeps nothing.

The host can see and damage the encrypted blocks, never read them. A machine
with no second disk keeps /data in its memory.
"""

from __future__ import annotations

import os
import re
import secrets
import subprocess
from pathlib import Path

MAPPED = "agentgates-data"
DATA = "/data"
MIN_BYTES = 8 * 1024 ** 3
KEY_FILE = "/run/agentgates-data.key"


class DiskError(Exception):
    pass


def _run(args: list[str], timeout: float = 600, input_bytes: bytes | None = None) -> None:
    res = subprocess.run(args, capture_output=True, timeout=timeout, input=input_bytes)
    if res.returncode != 0:
        raise DiskError(f"{args[0]}: {res.stderr.decode('utf-8', 'replace').strip()[:240]}")


def disks(sys_block: str = "/sys/block", mounted: set[str] | None = None) -> list[dict]:
    """Every whole disk the machine has: its name, size, and whether any
    partition or the disk itself is in use (mounted, or under a mapped
    device)."""
    mounted = mounted_devices() if mounted is None else mounted
    out = []
    for name in sorted(os.listdir(sys_block)):
        if not re.fullmatch(r"vd[a-z]+|sd[a-z]+|nvme[0-9]+n[0-9]+", name):
            continue
        base = Path(sys_block) / name
        try:
            if (base / "removable").read_text().strip() == "1" or (base / "ro").read_text().strip() == "1":
                continue
            size = int((base / "size").read_text().strip()) * 512
        except (OSError, ValueError):
            continue
        parts = [p.name for p in base.iterdir() if p.name.startswith(name) and (p / "partition").exists()]
        holders = any((base / "holders").iterdir()) if (base / "holders").is_dir() else False
        for p in parts:
            hp = base / p / "holders"
            holders = holders or (hp.is_dir() and any(hp.iterdir()))
        held = holders or any(f"/dev/{n}" in mounted for n in [name, *parts])
        out.append({"name": name, "dev": f"/dev/{name}", "bytes": size, "parts": parts, "held": held})
    return out


def mounted_devices(mounts: str = "/proc/self/mounts") -> set[str]:
    """Every device something is mounted from."""
    try:
        return {line.split()[0] for line in Path(mounts).read_text().splitlines() if line.startswith("/dev/")}
    except OSError:
        return set()


def pick_data_disk(all_disks: list[dict], system_disk: str | None) -> dict | None:
    """PURE. The disk /data takes: the largest whole disk that is not the
    system's, holds nothing in use, and is at least MIN_BYTES."""
    free = [d for d in all_disks if d["name"] != system_disk and not d["held"] and d["bytes"] >= MIN_BYTES]
    return max(free, key=lambda d: d["bytes"]) if free else None


def system_disk_of(mapped_backing: str | None) -> str | None:
    """PURE. The whole disk a partition lies on (`vda4` -> `vda`,
    `nvme0n1p4` -> `nvme0n1`)."""
    if not mapped_backing:
        return None
    name = os.path.basename(mapped_backing)
    m = re.fullmatch(r"(nvme[0-9]+n[0-9]+)p[0-9]+|((?:vd|sd)[a-z]+)[0-9]+", name)
    return (m.group(1) or m.group(2)) if m else name


def open_data(system_disk: str | None, log=print) -> str:
    """/data mounted. Returns "disk" or "memory"."""
    os.makedirs(DATA, exist_ok=True)
    disk = pick_data_disk(disks(), system_disk)
    if disk is None:
        _run(["mount", "-t", "tmpfs", "-o", "size=50%,mode=0755,nosuid,nodev", "data", DATA])
        log("[starter] /data: in memory (this machine has no second disk)")
        return "memory"
    # The key touches only memory: /run is memory, and the file is gone as
    # soon as the kernel holds the key.
    fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, secrets.token_bytes(64))
    finally:
        os.close(fd)
    try:
        _run(["cryptsetup", "open", "--type", "plain", "--cipher", "aes-xts-plain64", "--key-size", "512", "--key-file", KEY_FILE, "--allow-discards", disk["dev"], MAPPED])
    finally:
        try:
            os.unlink(KEY_FILE)
        except OSError:
            pass
    mapped = f"/dev/mapper/{MAPPED}"
    _run(["mkfs.ext4", "-q", "-F", "-m", "0", "-L", "data", "-E", "lazy_itable_init=1,lazy_journal_init=1,nodiscard", mapped])
    _run(["mount", "-t", "ext4", "-o", "noatime,nosuid,nodev", mapped, DATA])
    log(f"[starter] /data: {disk['bytes'] // 1024 ** 3} GB, encrypted with a key made at this start")
    return "disk"
