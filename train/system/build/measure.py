#!/usr/bin/env python3
"""Computes the launch measurements of the machine system, for each size of
machine it is sold on.

    MACHINE_CMDLINE='<the host's kernel command line>' \
    measure.py <out dir of build.sh> <the machines' firmware file> > measurements.json

A confidential machine's processor (AMD SEV-SNP) hashes, when the machine
starts, the firmware its host loads, and through it the kernel, the start-up
files and the kernel command line the host passes: the launch measurement.
The processor then signs it into every report. The same number can be
computed ahead of time from the same inputs, which is what this does, with
the tool the processor's maker's community keeps for it (sev-snp-measure,
installed by the workflow at one exact version).

The measurement also depends on how many processors the machine has and on
the processor model its host shows it, so one is computed for each size the
system is sold on and each model a host may show. A machine whose report
carries any other measurement runs something else, and the owner's computer
refuses it.

What goes in:
  - vmlinuz and initrd.img, as build.sh wrote them;
  - the machines' firmware, the public build their host loads, as a file;
  - the kernel command line their host passes, in MACHINE_CMDLINE, with
    {boot_fs_uuid} where the host writes the boot filesystem's id.

The last two are the machines' provider's own, and we name no provider: the
workflow is given them privately and publishes the measurements alone. An
owner who wants to compute a measurement again asks us for both.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

# The sizes of machine the system is sold on, by their processors: 30 with
# one GPU; 60, 120 and 240 with two, four and eight; and 4 and 8, the small
# machines with no GPU the system itself is tried on.
VCPUS = (4, 8, 30, 60, 120, 240)
# The processor models a host may show the machine: the virtual model of the
# processor family (family 26, model 0, stepping 0), and that family's own
# first model as some hosts pass it through (26, 2, 1).
CPUS = ((26, 0, 0), (26, 2, 1))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def measure(firmware: Path, kernel: Path, initrd: Path, cmdline: str, vcpus: int, cpu: tuple[int, int, int]) -> str:
    # Neither the command nor what the tool prints is ever shown: the command
    # holds the machines' kernel command line, which this repository keeps
    # private, and a failed run would print it whole.
    res = subprocess.run(
        ["sev-snp-measure", "--mode", "snp", "--vmm-type", "QEMU", "--guest-features", "0x1",
         "--vcpus", str(vcpus), "--vcpu-family", str(cpu[0]), "--vcpu-model", str(cpu[1]), "--vcpu-stepping", str(cpu[2]),
         "--ovmf", str(firmware), "--kernel", str(kernel), "--initrd", str(initrd), "--append", cmdline, "--output-format", "hex"],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise SystemExit(f"the measuring tool failed (it ended with {res.returncode}) for a machine of {vcpus} processors")
    out = res.stdout.strip().lower()
    if len(out) != 96 or any(c not in "0123456789abcdef" for c in out):
        raise SystemExit(f"the measuring tool answered something that is no measurement ({len(out)} characters)")
    return out


def main(out_dir: str, firmware_path: str) -> None:
    out = Path(out_dir)
    firmware = Path(firmware_path)
    manifest = json.loads((out / "manifest.json").read_text())
    template = os.environ.get("MACHINE_CMDLINE", "")
    if "{boot_fs_uuid}" not in template or "\n" in template:
        raise SystemExit("MACHINE_CMDLINE is the host's kernel command line on one line, with {boot_fs_uuid} in it")
    cmdline = template.replace("{boot_fs_uuid}", manifest["bootFsUuid"])
    rows = []
    for vcpus in VCPUS:
        for cpu in CPUS:
            rows.append({
                "vcpus": vcpus,
                "cpu": {"family": cpu[0], "model": cpu[1], "stepping": cpu[2]},
                "measurement": measure(firmware, out / "vmlinuz", out / "initrd.img", cmdline, vcpus, cpu),
            })
    if len({r["measurement"] for r in rows}) != len(rows):
        raise SystemExit("two sizes of machine came out with one measurement: the tool did not take the size in")
    print(json.dumps({
        "system": manifest["system"],
        "image": manifest["image"],
        "imageVersion": manifest["imageVersion"],
        "kernel": {"version": manifest["kernel"], "sha256": sha256(out / "vmlinuz")},
        "startupFiles": {"sha256": sha256(out / "initrd.img")},
        "systemRootHash": manifest["systemRootHash"],
        "imageRootHash": manifest["imageRootHash"],
        "guestFeatures": "0x1",
        "measurements": rows,
    }, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
