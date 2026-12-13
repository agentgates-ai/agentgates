"""What the DHCP client calls when a lease comes, is renewed or ends
(busybox udhcpc: the event is its first argument, the lease is in its
environment). The server's values are the host's: each is parsed as an
address before it is passed on, and passed to `ip` as an argument, never
through a shell."""

from __future__ import annotations

import ipaddress
import os
import sys

from . import netconf


def lease_of(env: dict) -> dict | None:
    """PURE. The lease in the client's environment, checked; None when it is
    not a usable one."""
    try:
        ip = ipaddress.ip_address(env.get("ip", ""))
        mask = env.get("mask") or ""
        if mask.isdigit():
            prefix = int(mask)
        else:
            prefix = ipaddress.ip_network(f"0.0.0.0/{env.get('subnet', '')}").prefixlen
        if ip.version != 4 or not 1 <= prefix <= 32:
            return None
        routers = [str(ipaddress.ip_address(r)) for r in (env.get("router") or "").split()[:1]]
        dns = [str(ipaddress.ip_address(d)) for d in (env.get("dns") or "").split()[:3]]
    except ValueError:
        return None
    mtu = env.get("mtu") or ""
    return {"cidr": f"{ip}/{prefix}", "gateway": routers[0] if routers else None, "dns": dns, "mtu": int(mtu) if mtu.isdigit() and 576 <= int(mtu) <= 9000 else None}


def main(argv: list[str]) -> int:
    event = argv[1] if len(argv) > 1 else ""
    name = os.environ.get("interface") or netconf.INTERFACE
    if name != netconf.INTERFACE:
        return 0
    if event in ("bound", "renew"):
        lease = lease_of(dict(os.environ))
        if lease is None:
            return 1
        netconf.run(["ip", "link", "set", name, "up"], check=False)
        if lease["mtu"]:
            netconf.run(["ip", "link", "set", name, "mtu", str(lease["mtu"])], check=False)
        netconf.run(["ip", "addr", "replace", lease["cidr"], "dev", name])
        if lease["gateway"]:
            netconf.run(["ip", "route", "replace", lease["gateway"], "dev", name], check=False)
            netconf.run(["ip", "route", "replace", "default", "via", lease["gateway"], "dev", name])
        netconf.write_resolv(lease["dns"])
    elif event == "deconfig":
        netconf.run(["ip", "link", "set", name, "up"], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
