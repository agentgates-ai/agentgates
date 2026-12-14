"""The starter's run, from the machine's start to the training image's door.

In order, each step finding what an earlier run of the starter already did
(the system starts it again if it ever ends):

  1. the network, by the machine's config disk or DHCP;
  2. the settings the machine was started with, off its config disk: whose
     it is, which API, the AI door, the watcher;
  3. the processor's report device, opened by the starter and by nothing
     else (on a machine started for a test of the system itself, a stand-in
     that no owner's computer accepts);
  4. the GPUs: their mode and their own signed reports, before anything of
     an owner's can reach them;
  5. /data, on a disk encrypted with a key made at this start;
  6. the training image's files, opened through dm-verity with the root hash
     the system holds;
  7. the settings document, and the report service on its socket;
  8. the image's container, kept running.

Anything that cannot be done is said on the machine's console, in plain
words, and the starter tries again: a machine with no settings or no image
never starts a door.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import container, disk, gpu, kds, netconf, reports, settings, snp

IMAGE_JSON = "/etc/agentgates/image.json"
STATE = "/run/agentgates-state.json"
SYSTEM_PARTITION = "/run/agentgates-system-partition"
TEST_FLAG = "agentgates.test=1"
# Whether this build of the system serves renters (see read_settings).
SERVES_RENTERS = False
IMAGE_MAPPED = "agentgates-image"


def log(line: str) -> None:
    """One line on the machine's console, once: the console itself on a
    machine (root on Linux), else wherever this program's output goes (a
    test, a developer's computer)."""
    if sys.platform == "linux" and os.geteuid() == 0:
        try:
            with open("/dev/console", "w") as console:
                console.write(line + "\n")
            return
        except OSError:
            pass
    print(line, flush=True)


def load_state() -> dict:
    try:
        return json.loads(Path(STATE).read_text())
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    tmp = STATE + ".new"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, STATE)


def is_test_start(cmdline: str = "/proc/cmdline") -> bool:
    """A machine started to test the system itself: its kernel command line
    says so. The command line is part of the launch measurement, so such a
    machine's measurement is on no list an owner's computer holds."""
    try:
        return TEST_FLAG in Path(cmdline).read_text().split()
    except OSError:
        return False


class TestDevice:
    """A stand-in for the processor on a machine started to test the system
    (no confidential processor under it): a report of the same size that
    carries the 64 bytes asked, signed by nothing. The report service names
    its kind "test", which no owner's computer accepts."""

    def report(self, report_data: bytes, vmpl: int = 0) -> bytes:
        out = bytearray(snp.REPORT_SIZE)
        out[snp.OFF_REPORT_DATA:snp.OFF_REPORT_DATA + 64] = report_data
        return bytes(out)


def find_partition(name: str, wait_s: float = 30) -> str | None:
    """A partition of the machine's disks by the name its partition table
    gives it."""
    deadline = time.monotonic() + wait_s
    while True:
        for uevent in sorted(Path("/sys/class/block").glob("*/uevent")):
            try:
                if f"PARTNAME={name}" in uevent.read_text().splitlines():
                    return f"/dev/{uevent.parent.name}"
            except OSError:
                continue
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.5)


def mount_image(image: dict) -> None:
    """The training image's files at /image: its partition opened through
    dm-verity with the root hash this system was built with, so every block
    read from it is checked, and a block that does not check out stops the
    machine."""
    if os.path.ismount(container.IMAGE_MOUNT):
        return
    mapped = f"/dev/mapper/{IMAGE_MAPPED}"
    if not os.path.exists(mapped):
        part = find_partition(str(image["partition"]))
        if part is None:
            raise RuntimeError("this machine's disk holds no training image partition")
        res = subprocess.run(
            ["veritysetup", "open", "--panic-on-corruption", f"--hash-offset={int(image['hashOffset'])}", part, IMAGE_MAPPED, part, str(image["rootHash"])],
            capture_output=True, text=True, timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"the training image's partition does not check out against the root hash the system holds: {res.stderr.strip()[:200]}")
    os.makedirs(container.IMAGE_MOUNT, exist_ok=True)
    res = subprocess.run(["mount", "-t", "squashfs", "-o", "ro,nodev", mapped, container.IMAGE_MOUNT], capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"the training image's partition does not mount: {res.stderr.strip()[:200]}")


def read_settings(config_folder: Path | None, state: dict) -> dict:
    """Whose machine this is, decided ONCE a start. The line read first is
    kept (in memory that ends with the machine, where nothing the image runs
    can write), and a later run of this program in the same start takes that
    line and never looks at the config disk again: its host can change that
    disk at any moment, and the disk at /data holds what the first owner put
    there."""
    kept = state.get("settings")
    if isinstance(kept, str):
        return settings.parse(kept.encode())
    if config_folder is None:
        raise settings.SettingsError("the machine was started with no settings: it has no config disk")
    line = settings.find_line(config_folder)
    machine = settings.parse(line)
    # This system is the one built for training, where the owner's own code
    # runs. A machine that serves other people's chats needs a system built
    # for that, with a launch measurement of its own, so that nothing a
    # training machine could ever write passes for one.
    if machine.get("rentDoor") and not SERVES_RENTERS:
        raise settings.SettingsError("this system is built for training and serves no renters: its settings name an AI door")
    state["settings"] = line.decode()
    save_state(state)
    return machine


def main() -> None:
    image = json.loads(Path(IMAGE_JSON).read_text())
    test = is_test_start()
    state = load_state()
    log(f"[starter] system {image.get('system')}, training image {image.get('version')} ({str(image.get('image'))[-20:]}){' (a test start: no computer of an owner accepts this machine)' if test else ''}")

    # 1 and 2: the network and the settings. Neither can be skipped: tried
    # again until both are there.
    net = None
    machine = None
    while machine is None:
        try:
            net = netconf.bring_up(log)
            machine = read_settings(net.get("config"), state)
        except (netconf.NetError, settings.SettingsError, OSError, subprocess.SubprocessError) as err:
            log(f"[starter] not started: {err}. Trying again in 30 seconds.")
            time.sleep(30)
    log(f"[starter] this machine is {machine['owner']}'s; API {machine['api']}{'; serves renters for ' + machine['rentDoor'] if machine['rentDoor'] else ''}")

    # 3: the processor.
    device = TestDevice() if test else snp.Device()
    if not test:
        subprocess.run(["modprobe", "-q", "sev-guest"], capture_output=True, timeout=60)
        while True:
            try:
                device.open()
                break
            except snp.SnpError as err:
                log(f"[starter] not started: {err}. Trying again in 30 seconds.")
                time.sleep(30)

    # 4: the GPUs, once a start.
    verdict = state.get("gpu")
    if not isinstance(verdict, dict):
        verdict = gpu.check(log)
        state["gpu"] = verdict
        save_state(state)

    # 5: /data, once a start.
    data = state.get("data")
    if data not in ("disk", "memory") or not os.path.ismount(disk.DATA):
        try:
            system_part = Path(SYSTEM_PARTITION).read_text().strip()
        except OSError:
            system_part = None
        data = disk.open_data(disk.system_disk_of(system_part), log)
        state["data"] = data
        save_state(state)

    # 6: the image's files.
    while True:
        try:
            mount_image(image)
            break
        except (RuntimeError, OSError, subprocess.SubprocessError) as err:
            log(f"[starter] not started: {err}. Trying again in 30 seconds.")
            time.sleep(30)

    # 7: the document every report carries, and the report service.
    boot = state.get("boot")
    if not isinstance(boot, str):
        boot = secrets.token_hex(8)
        state["boot"] = boot
        save_state(state)
    doc = settings.document(machine, image=str(image["image"]), image_version=str(image["version"]), system=str(image["system"]), gpu=verdict, data=data, boot=boot)
    chip = kds.ChipCertificate(device.report if not test else None, log)
    service = reports.Reports(doc, device.report, kind="test" if test else "amd-sev-snp", certs=chip.certs, info={"gpu": verdict, "data": data, "system": image.get("system"), "image": image.get("image")})
    reports.serve(service)
    threading.Thread(target=chip.fetch_forever, name="chip-certificate", daemon=True).start()
    log(f"[starter] every report of this machine carries: {doc.decode()}")

    # 8: the image's container.
    nodes = container.gpu_device_nodes() if verdict.get("ok") else []
    spec = container.spec(image, machine, gpu_nodes=nodes, driver=bool(nodes), socket_dir=reports.SOCKET_DIR, shm=container.shm_bytes(container.mem_total_kb()))
    if not os.path.ismount(container.ROOTFS):
        container.prepare_rootfs()
    container.write_bundle(spec)
    container.run_forever(log)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
