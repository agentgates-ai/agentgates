"""The training image, started in its one container.

The image's files are on the system's own disk, read-only and checked block
by block against a hash the system holds (the build wrote them there from the
image's digest), so the container runs exactly the image the system was
built with: nothing is fetched at a start. What it writes goes to a layer on
/data, the disk encrypted at this start.

What the container gets, and nothing more:

  - the image's own command and environment, plus the settings the starter
    read (who owns the machine, which API, the AI door, the watcher) and the
    starter's socket;
  - /data, and the socket's folder;
  - the GPUs (their device nodes) and the driver's programs and libraries,
    only when the starter's check of the GPUs passed;
  - the machine's network.

What it never gets: the processor's report device (no device rule names it,
and the container may make no device node), any capability to load kernel
code, mount, or reach raw memory or disks, and any way to gain more than it
starts with.
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import time
from pathlib import Path

BUNDLE = "/run/agentgates-bundle"
ROOTFS = BUNDLE + "/rootfs"
IMAGE_MOUNT = "/image"
LAYER = "/data/.machine"
NAME = "door"
DRIVER_DIR = "/usr/local/nvidia"

# What a container's root may do. No MKNOD (no device nodes of its own), no
# SYS_ADMIN, SYS_MODULE, SYS_RAWIO, SYS_PTRACE over the host, NET_ADMIN, and
# no NET_RAW (the container shares the machine's own network: it opens
# ordinary connections there, never raw ones).
CAPABILITIES = [
    "CAP_CHOWN", "CAP_DAC_OVERRIDE", "CAP_FSETID", "CAP_FOWNER", "CAP_SETGID", "CAP_SETUID", "CAP_SETFCAP",
    "CAP_SETPCAP", "CAP_NET_BIND_SERVICE", "CAP_SYS_CHROOT", "CAP_KILL", "CAP_AUDIT_WRITE", "CAP_SYS_NICE", "CAP_IPC_LOCK",
]

# System calls a training job has no use for and a way out of a container
# often starts with: refused, whatever else is allowed.
REFUSED_CALLS = [
    "bpf", "perf_event_open", "userfaultfd", "kexec_load", "kexec_file_load", "init_module", "finit_module", "delete_module",
    "open_by_handle_at", "name_to_handle_at", "add_key", "request_key", "keyctl", "mount", "umount2", "pivot_root", "setns", "unshare",
    "swapon", "swapoff", "reboot", "acct", "quotactl", "lookup_dcookie", "io_uring_setup", "io_uring_enter", "io_uring_register",
    "move_mount", "open_tree", "fsopen", "fsconfig", "fsmount", "fspick", "mount_setattr", "iopl", "ioperm", "settimeofday", "clock_settime",
    "clock_adjtime", "adjtimex", "vhangup", "nfsservctl", "create_module", "get_kernel_syms", "query_module", "uselib", "ustat", "sysfs", "_sysctl",
    "process_madvise", "pidfd_getfd",
]

# A new namespace is how a container's root gets rights it was not given (a
# user namespace above all). `unshare` and `setns` are refused above; these
# are the flags of `clone` that make the same namespaces, each refused. And
# `clone3` hides its flags in a structure the filter cannot read, so it is
# answered as a call this kernel does not have (ENOSYS, 38): every C library
# then falls back to `clone`, which the filter reads.
NEW_NAMESPACE_FLAGS = [0x00020000, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000]  # mount, cgroup, uts, ipc, user, pid, net
ENOSYS = 38


def seccomp_rules() -> list[dict]:
    """PURE. The filter's rules: everything is allowed but these."""
    rules = [{"names": REFUSED_CALLS, "action": "SCMP_ACT_ERRNO", "errnoRet": 1}]
    rules.append({"names": ["clone3"], "action": "SCMP_ACT_ERRNO", "errnoRet": ENOSYS})
    for flag in NEW_NAMESPACE_FLAGS:
        # (flags & flag) == flag: this namespace was asked for.
        rules.append({"names": ["clone"], "action": "SCMP_ACT_ERRNO", "errnoRet": 1,
                      "args": [{"index": 0, "value": flag, "valueTwo": flag, "op": "SCMP_CMP_MASKED_EQ"}]})
    return rules


# Devices every container has. Each is (type, major, minor).
BASE_DEVICES = [
    ("c", 1, 3, "null"), ("c", 1, 5, "zero"), ("c", 1, 7, "full"), ("c", 1, 8, "random"), ("c", 1, 9, "urandom"), ("c", 5, 0, "tty"),
]


class ContainerError(Exception):
    pass


def gpu_device_nodes(dev: str = "/dev") -> list[dict]:
    """The GPUs' device nodes as the driver made them on the system: every
    character device whose name starts with nvidia, and those under
    nvidia-caps. Nothing else in /dev is ever passed on."""
    out = []
    names = [n for n in sorted(os.listdir(dev)) if n.startswith("nvidia")]
    paths = []
    for n in names:
        p = os.path.join(dev, n)
        if os.path.isdir(p):
            paths += [os.path.join(p, c) for c in sorted(os.listdir(p))]
        else:
            paths.append(p)
    for p in paths:
        try:
            st = os.stat(p)
        except OSError:
            continue
        if not stat.S_ISCHR(st.st_mode):
            continue
        out.append({"path": "/dev/" + os.path.relpath(p, dev), "type": "c", "major": os.major(st.st_rdev), "minor": os.minor(st.st_rdev), "fileMode": 0o666, "uid": 0, "gid": 0})
    return out


def shm_bytes(mem_total_kb: int) -> int:
    """PURE. Shared memory for the container: 32 GB, or half the machine's
    memory where that is less (several GPUs training together run out of the
    default)."""
    return min(32 * 1024 ** 3, mem_total_kb * 1024 // 2)


def mem_total_kb(meminfo: str = "/proc/meminfo") -> int:
    try:
        m = re.search(r"^MemTotal:\s+(\d+) kB", Path(meminfo).read_text(), re.M)
        return int(m.group(1)) if m else 0
    except OSError:
        return 0


def spec(image: dict, settings: dict, *, gpu_nodes: list[dict], driver: bool, socket_dir: str, shm: int, hostname: str = "train") -> dict:
    """PURE. The container's description (the OCI runtime's config.json).
    `image`: {"cmd", "env", "cwd"} as the build read them off the image.
    `gpu_nodes`: empty when the starter's GPU check did not pass."""
    env = [e for e in image.get("env", []) if not e.startswith("AGENTGATES_OWNER=") and not e.startswith("AGENTGATES_API=")
           and not e.startswith("AGENTGATES_RENT_DOOR=") and not e.startswith("AGENTGATES_WATCH=") and not e.startswith("AGENTGATES_STARTER_SOCKET=")]
    env = [e for e in env if not e.startswith("AGENTGATES_DOOR_QUIET=")]
    # The container's output is the machine's console, which its host reads:
    # the door prints no line a call here (a call's path names the owner's
    # files, jobs and models).
    env += [f"AGENTGATES_OWNER={settings['owner']}", f"AGENTGATES_API={settings['api']}", f"AGENTGATES_STARTER_SOCKET={socket_dir}/starter.sock", "AGENTGATES_DOOR_QUIET=1"]
    if settings.get("rentDoor"):
        env.append(f"AGENTGATES_RENT_DOOR={settings['rentDoor']}")
    if settings.get("watch"):
        env.append(f"AGENTGATES_WATCH={settings['watch']}")
    if not any(e.startswith("HOME=") for e in env):
        env.append("HOME=/root")
    mounts = [
        {"destination": "/proc", "type": "proc", "source": "proc", "options": ["nosuid", "noexec", "nodev"]},
        {"destination": "/dev", "type": "tmpfs", "source": "tmpfs", "options": ["nosuid", "strictatime", "mode=755", "size=65536k"]},
        {"destination": "/dev/pts", "type": "devpts", "source": "devpts", "options": ["nosuid", "noexec", "newinstance", "ptmxmode=0666", "mode=0620", "gid=5"]},
        {"destination": "/dev/shm", "type": "tmpfs", "source": "shm", "options": ["nosuid", "nodev", "mode=1777", f"size={shm}"]},
        {"destination": "/dev/mqueue", "type": "mqueue", "source": "mqueue", "options": ["nosuid", "noexec", "nodev"]},
        {"destination": "/sys", "type": "sysfs", "source": "sysfs", "options": ["nosuid", "noexec", "nodev", "ro"]},
        {"destination": "/sys/fs/cgroup", "type": "cgroup", "source": "cgroup", "options": ["nosuid", "noexec", "nodev", "relatime", "ro"]},
        {"destination": "/tmp", "type": "tmpfs", "source": "tmpfs", "options": ["nosuid", "nodev", "mode=1777"]},
        {"destination": "/data", "type": "bind", "source": "/data", "options": ["rbind", "rw", "nosuid", "nodev"]},
        {"destination": socket_dir, "type": "bind", "source": socket_dir, "options": ["bind", "ro", "nosuid", "nodev", "noexec"]},
        {"destination": "/etc/resolv.conf", "type": "bind", "source": "/etc/resolv.conf", "options": ["bind", "ro"]},
        {"destination": "/etc/hosts", "type": "bind", "source": "/etc/hosts", "options": ["bind", "ro"]},
    ]
    if driver:
        for sub in ("bin", "lib64"):
            mounts.append({"destination": f"{DRIVER_DIR}/{sub}", "type": "bind", "source": f"{DRIVER_DIR}/{sub}", "options": ["bind", "ro", "nosuid", "nodev"]})
    allowed = [{"allow": False, "access": "rwm"}]
    for kind, major, minor, _name in BASE_DEVICES:
        allowed.append({"allow": True, "type": kind, "major": major, "minor": minor, "access": "rwm"})
    allowed.append({"allow": True, "type": "c", "major": 136, "access": "rwm"})  # the container's own terminals
    allowed.append({"allow": True, "type": "c", "major": 5, "minor": 2, "access": "rwm"})
    for node in gpu_nodes:
        allowed.append({"allow": True, "type": "c", "major": node["major"], "minor": node["minor"], "access": "rw"})
    return {
        "ociVersion": "1.0.2",
        "process": {
            "terminal": False,
            "user": {"uid": 0, "gid": 0},
            "args": list(image["cmd"]),
            "env": env,
            "cwd": image.get("cwd") or "/",
            "capabilities": {k: CAPABILITIES for k in ("bounding", "effective", "permitted")},
            "rlimits": [{"type": "RLIMIT_NOFILE", "hard": 1048576, "soft": 1048576}, {"type": "RLIMIT_MEMLOCK", "hard": 18446744073709551615, "soft": 18446744073709551615}],
            "noNewPrivileges": True,
        },
        "root": {"path": "rootfs", "readonly": False},
        "hostname": hostname,
        "mounts": mounts,
        "linux": {
            "namespaces": [{"type": "pid"}, {"type": "ipc"}, {"type": "uts"}, {"type": "mount"}, {"type": "cgroup"}],
            "devices": gpu_nodes,
            "resources": {"devices": allowed},
            "maskedPaths": ["/proc/acpi", "/proc/kcore", "/proc/keys", "/proc/latency_stats", "/proc/timer_list", "/proc/timer_stats", "/proc/sched_debug", "/proc/scsi", "/sys/firmware", "/sys/devices/virtual/powercap"],
            "readonlyPaths": ["/proc/bus", "/proc/fs", "/proc/irq", "/proc/sys", "/proc/sysrq-trigger"],
            "seccomp": {
                "defaultAction": "SCMP_ACT_ALLOW",
                "architectures": ["SCMP_ARCH_X86_64"],
                "syscalls": seccomp_rules(),
            },
        },
    }


def _run(args: list[str], timeout: float = 120) -> None:
    res = subprocess.run(args, capture_output=True, timeout=timeout)
    if res.returncode != 0:
        raise ContainerError(f"{' '.join(args[:3])}: {res.stderr.decode('utf-8', 'replace').strip()[:300]}")


def prepare_rootfs() -> None:
    """The image's files with a layer of the machine's own on top: the image
    read-only underneath (checked block by block), what the container writes
    on /data. A new layer at every start."""
    for sub in ("upper", "work"):
        path = Path(LAYER) / sub
        if path.exists():
            _run(["rm", "-rf", str(path)])
        path.mkdir(parents=True)
    os.makedirs(ROOTFS, exist_ok=True)
    _run(["mount", "-t", "overlay", "overlay", "-o", f"lowerdir={IMAGE_MOUNT},upperdir={LAYER}/upper,workdir={LAYER}/work", ROOTFS])


def write_bundle(config: dict) -> None:
    os.makedirs(BUNDLE, exist_ok=True)
    tmp = BUNDLE + "/config.json.new"
    with open(tmp, "w") as f:
        json.dump(config, f)
    os.replace(tmp, BUNDLE + "/config.json")


def run_forever(log=print, runtime: str = "runc") -> None:
    """The container, started and kept running: when its command ends, it is
    started again (the image's door makes new keys at each start, and its
    owner proves it again). Never returns."""
    wait = 2.0
    while True:
        started = time.monotonic()
        # Nothing here ends the starter: a runtime that does not answer in
        # time, or cannot be started, is said and tried again.
        try:
            subprocess.run([runtime, "delete", "--force", NAME], capture_output=True, timeout=60)
            log("[starter] the image's container starts")
            code: object = subprocess.run([runtime, "run", "--bundle", BUNDLE, NAME]).returncode
        except (subprocess.SubprocessError, OSError) as err:
            code = f"no result ({type(err).__name__})"
        ran = time.monotonic() - started
        log(f"[starter] the image's container ended after {ran:.0f} s with {code}")
        wait = 2.0 if ran > 300 else min(wait * 2, 60.0)
        time.sleep(wait)
