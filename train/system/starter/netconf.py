"""The machine's network address, at its start.

A machine gets its address one of two ways, and the starter takes whichever
its host offers:

  the config disk   a small read-only disk labelled `cidata` whose
                    `network-config` file names a fixed address, its gateway
                    and its name servers
  DHCP              where the config disk names no fixed address

The config disk is the host's, so it is read as text and never run: the few
values taken from it must parse as addresses, and are passed to `ip` as
arguments, never through a shell.
"""

from __future__ import annotations

import ipaddress
import os
import re
import subprocess
import time
from pathlib import Path

CONFIG_MOUNT = "/run/agentgates-config"
INTERFACE = "eth0"
RESOLV = "/etc/resolv.conf"

_CIDR = re.compile(r"^\s*-\s*\"?([0-9]{1,3}(?:\.[0-9]{1,3}){3}/[0-9]{1,2})\"?\s*$", re.M)
_VIA = re.compile(r"^\s*(?:-\s*)?(?:via|gateway4|gateway)\s*:\s*\"?([0-9]{1,3}(?:\.[0-9]{1,3}){3})\"?\s*$", re.M)
_BARE = re.compile(r"^\s*-\s*\"?([0-9]{1,3}(?:\.[0-9]{1,3}){3})\"?\s*$", re.M)
_MTU = re.compile(r"^\s*mtu\s*:\s*\"?([0-9]{3,5})\"?\s*$", re.M)


class NetError(Exception):
    pass


def run(args: list[str], timeout: float = 30, check: bool = True, input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    res = subprocess.run(args, capture_output=True, timeout=timeout, input=input_bytes)
    if check and res.returncode != 0:
        raise NetError(f"{args[0]} {' '.join(args[1:3])}: {res.stderr.decode('utf-8', 'replace').strip()[:200]}")
    return res


def parse_network_config(text: str) -> dict | None:
    """PURE. {"cidr", "gateway", "dns", "mtu"} from a config disk's
    network-config, or None when it names no fixed address. Every value is
    parsed as an address before it is used."""
    cidr = _CIDR.search(text)
    via = _VIA.search(text)
    if not cidr or not via:
        return None
    try:
        iface = ipaddress.ip_interface(cidr.group(1))
        gateway = ipaddress.ip_address(via.group(1))
    except ValueError:
        return None
    if iface.version != 4 or gateway.version != 4:
        return None
    dns = []
    for m in _BARE.finditer(text):
        try:
            addr = ipaddress.ip_address(m.group(1))
        except ValueError:
            continue
        if str(addr) not in dns:
            dns.append(str(addr))
    mtu = _MTU.search(text)
    size = int(mtu.group(1)) if mtu and 576 <= int(mtu.group(1)) <= 9000 else None
    return {"cidr": str(iface), "gateway": str(gateway), "dns": dns[:3], "mtu": size}


def find_config_disk() -> str | None:
    """The block device labelled cidata, or None. Asked of each candidate by
    its label; nothing is mounted to find it."""
    candidates = [f"/dev/{name}" for name in sorted(os.listdir("/sys/block")) if re.fullmatch(r"sr[0-9]+|vd[a-z]+|sd[a-z]+", name)]
    for dev in candidates:
        res = subprocess.run(["blkid", "-o", "value", "-s", "LABEL", dev], capture_output=True, timeout=20)
        if res.returncode == 0 and res.stdout.decode("utf-8", "replace").strip().lower() == "cidata":
            return dev
    return None


def mount_config_disk(wait_s: float = 30) -> Path | None:
    """The config disk mounted read-only, with nothing on it runnable; None
    when the machine has none. Mounted once: a later call (a start that is
    tried again) finds it where it is, since the kernel mounts no filesystem
    a second time on the same folder."""
    if os.path.ismount(CONFIG_MOUNT):
        return Path(CONFIG_MOUNT)
    deadline = time.monotonic() + wait_s
    dev = find_config_disk()
    while dev is None and time.monotonic() < deadline:
        time.sleep(1)
        dev = find_config_disk()
    if dev is None:
        return None
    os.makedirs(CONFIG_MOUNT, exist_ok=True)
    for fstype in ("iso9660", "vfat"):
        res = subprocess.run(["mount", "-t", fstype, "-o", "ro,nosuid,nodev,noexec", dev, CONFIG_MOUNT], capture_output=True, timeout=30)
        if res.returncode == 0:
            return Path(CONFIG_MOUNT)
    return None


def wait_for_interface(name: str = INTERFACE, wait_s: float = 30) -> bool:
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if os.path.exists(f"/sys/class/net/{name}"):
            return True
        time.sleep(0.5)
    return False


def apply_static(conf: dict, name: str = INTERFACE) -> None:
    run(["ip", "link", "set", name, "up"])
    if conf.get("mtu"):
        run(["ip", "link", "set", name, "mtu", str(conf["mtu"])], check=False)
    run(["ip", "addr", "replace", conf["cidr"], "dev", name])
    # A gateway outside the address's own network is reached on the link.
    run(["ip", "route", "replace", conf["gateway"], "dev", name], check=False)
    run(["ip", "route", "replace", "default", "via", conf["gateway"], "dev", name])
    write_resolv(conf.get("dns") or [])


def write_resolv(dns: list[str]) -> None:
    servers = []
    for d in dns:
        try:
            servers.append(str(ipaddress.ip_address(d)))
        except ValueError:
            continue
    if not servers:
        servers = ["1.1.1.1", "8.8.8.8"]
    tmp = RESOLV + ".new"
    with open(tmp, "w") as f:
        f.write("".join(f"nameserver {s}\n" for s in servers[:3]))
    os.replace(tmp, RESOLV)


DHCP_PID = "/run/agentgates-udhcpc.pid"


def dhcp_running(pidfile: str = DHCP_PID) -> bool:
    """Whether the DHCP client this starter began is still there."""
    try:
        pid = int(Path(pidfile).read_text().strip())
        return pid > 1 and "udhcpc" in Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    except (OSError, ValueError):
        return False


def apply_dhcp(name: str = INTERFACE, script: str = "/usr/local/lib/agentgates/dhcp-lease", pidfile: str = DHCP_PID) -> None:
    """One lease from the network's DHCP server, kept renewed in the
    background (busybox udhcpc; its lease script applies the address, the
    route, the name servers and the MTU, each parsed before it is used).
    One client a machine: a start that is tried again begins no second."""
    run(["ip", "link", "set", name, "up"])
    if dhcp_running(pidfile):
        return
    run(["udhcpc", "-i", name, "-s", script, "-p", pidfile, "-t", "10", "-T", "3", "-A", "5", "-b", "-S", "-O", "mtu"], timeout=90)


def bring_up(log=print) -> dict:
    """The machine on the network. Returns how: {"how": "static" | "dhcp",
    "config": <the config disk's folder or None>}."""
    run(["ip", "link", "set", "lo", "up"], check=False)
    folder = mount_config_disk()
    if not wait_for_interface():
        raise NetError("this machine has no network interface")
    conf = None
    if folder is not None:
        try:
            conf = parse_network_config((folder / "network-config").read_text("utf-8", "replace"))
        except OSError:
            conf = None
    if conf is not None:
        apply_static(conf)
        log(f"[starter] network: {conf['cidr']} by the config disk")
        return {"how": "static", "config": folder}
    apply_dhcp()
    log("[starter] network: by DHCP")
    return {"how": "dhcp", "config": folder}
