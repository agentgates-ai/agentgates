"""The starter's check of the GPUs, before the training image starts.

The image's container is given a GPU only when every step here passed:

  1. the driver loads (the open kernel modules built into the system, with
     the kernel's own cryptography loaded first, as the driver's guide for
     confidential machines asks);
  2. the driver says the GPUs run in confidential mode and not in developer
     mode (`nvidia-smi conf-compute -f` and `-d`);
  3. the GPU maker's attestation tool checks each GPU's own signed report
     against the maker's reference values and its revocation service
     (`nvattest attest --device gpu --verifier local`): the GPU is a real
     one, with firmware and a driver the maker lists;
  4. the GPUs are told they may take work (`nvidia-smi conf-compute -srs 1`):
     a GPU in confidential mode refuses work until then.

What it found goes into the settings document every report carries, so the
owner's computer reads it under the processor's signature, and the door says
it on its health check. A machine whose check did not pass still starts its
door, with no GPU at all: its owner and we can then read why.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

NVIDIA_VENDOR = "0x10de"
# PCI classes of a GPU: display controllers (0x03....) and processing
# accelerators (0x12....).
GPU_CLASSES = ("0x03", "0x12")


def run(args: list[str], timeout: float = 120) -> tuple[int, str]:
    try:
        res = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return res.returncode, ((res.stdout or "") + (res.stderr or "")).strip()
    except subprocess.TimeoutExpired:
        return 124, f"{args[0]} gave no answer in {int(timeout)} s"
    except OSError as err:
        return 127, f"{args[0]}: {err.strerror or err}"


def pci_gpus(sys_pci: str = "/sys/bus/pci/devices") -> int:
    """How many NVIDIA GPUs the machine's PCI bus shows."""
    count = 0
    try:
        devices = sorted(os.listdir(sys_pci))
    except OSError:
        return 0
    for dev in devices:
        base = Path(sys_pci) / dev
        try:
            vendor = (base / "vendor").read_text().strip().lower()
            klass = (base / "class").read_text().strip().lower()
        except OSError:
            continue
        if vendor == NVIDIA_VENDOR and klass[:4] in GPU_CLASSES:
            count += 1
    return count


def parse_mode(feature: tuple[int, str], devtools: tuple[int, str]) -> tuple[str, str | None]:
    """PURE. ("on" | "off" | "unknown", why) from the driver's two answers.
    "on" only when it says the feature is on AND says developer mode is off:
    in developer mode the GPU's memory can be read from outside."""
    code, said = feature
    if code != 0 or "status" not in said.lower():
        return "unknown", "the GPU's driver did not say its confidential mode"
    if re.search(r"CC status:\s*ON\b", said, re.IGNORECASE) is None:
        return "off", "the GPU's confidential mode is off"
    dcode, dsaid = devtools
    dev = re.search(r"DevTools Mode:\s*(ON|OFF)\b", dsaid, re.IGNORECASE)
    if dcode != 0 or dev is None:
        return "unknown", "the GPU's driver did not say whether it runs in developer mode"
    if dev.group(1).upper() == "ON":
        return "off", "the GPU runs in developer mode"
    return "on", None


def claim_refusal(c: dict) -> str | None:
    """PURE. Why one GPU's claims are no pass, or None. Beyond the tool's own
    verdict (its default policy checks the measurements and the certificate
    chains), what the GPU itself signed must say: the report answered this
    very request (its nonce), its signature was verified, the GPU started
    from its maker's firmware (secure boot on), and its debug access is
    disabled. The last two are the GPU maker's own example of a policy for
    whoever relies on a report."""
    if str(c.get("measres", "")).lower() != "success":
        return "a GPU's measurements did not match the maker's reference values"
    if c.get("x-nvidia-gpu-attestation-report-nonce-match") is not True:
        return "a GPU's report did not answer this request (its nonce did not match)"
    if c.get("x-nvidia-gpu-attestation-report-signature-verified") is not True:
        return "a GPU's report did not come with a verified signature"
    if c.get("secboot") is not True:
        return "a GPU's own report does not say it started from its maker's firmware (secure boot)"
    if str(c.get("dbgstat", "")).lower() != "disabled":
        return "a GPU's own report does not say its debug access is disabled"
    return None


def parse_attestation(code: int, said: str, count: int) -> tuple[bool, str | None]:
    """PURE. Whether the attestation tool's JSON answer says every GPU passed:
    its result code 0, and one claim set for each GPU that passes
    claim_refusal. Anything else, or an answer that does not read, is no
    pass."""
    start = said.find("{")
    try:
        out = json.loads(said[start:]) if start >= 0 else None
    except ValueError:
        out = None
    if not isinstance(out, dict):
        return False, f"the GPU maker's attestation tool gave no answer that reads (exit {code}): {said[-160:]}"
    if code != 0 or out.get("result_code") != 0:
        return False, f"the GPU's own report did not pass ({out.get('result_code')}: {str(out.get('result_message'))[:120]})"
    claims = out.get("claims")
    sets = claims if isinstance(claims, list) else list(claims.values()) if isinstance(claims, dict) else []
    sets = [c for c in sets if isinstance(c, dict)]
    if len(sets) < count:
        return False, f"the attestation tool answered for {len(sets)} of {count} GPUs"
    for c in sets:
        why = claim_refusal(c)
        if why:
            return False, why
    return True, None


def names() -> list[str]:
    code, said = run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], timeout=60)
    return [line.strip() for line in said.splitlines() if line.strip()] if code == 0 else []


def check(log=print, tools=run, count_gpus=pci_gpus, sleep=time.sleep) -> dict:
    """The verdict: {"ok", "mode", "count", "names", "attested", "why"}."""
    count = count_gpus()
    verdict = {"ok": False, "mode": "none", "count": count, "names": [], "attested": False, "why": None}
    if count == 0:
        verdict["why"] = "this machine has no GPU"
        return verdict

    def fail(why: str, **more) -> dict:
        verdict.update(more)
        verdict["why"] = why[:300]
        log(f"[starter] GPUs: not given to the image: {verdict['why']}")
        return verdict

    # The driver. One GPU has no links to other GPUs to bring up.
    code, said = tools(["modprobe", "nvidia", *(["NVreg_NvLinkDisable=1"] if count == 1 else [])], 180)
    if code != 0:
        return fail(f"the GPU's driver did not load: {said[-200:]}")
    code, said = tools(["modprobe", "nvidia-uvm"], 120)
    if code != 0:
        return fail(f"the GPU driver's memory module did not load: {said[-200:]}")
    tools(["nvidia-modprobe", "-u", "-c=0"], 60)
    # Keeps the driver's state for the GPUs while no program holds them, as
    # confidential mode needs.
    code, said = tools(["nvidia-persistenced", "--uvm-persistence-mode", "--verbose"], 120)
    if code != 0:
        log(f"[starter] GPUs: the driver's keeper did not start ({said[-120:]}); going on")
    mode, why = "unknown", "the GPU's driver was not asked"
    for attempt in range(6):
        mode, why = parse_mode(tools(["nvidia-smi", "conf-compute", "-f"], 60), tools(["nvidia-smi", "conf-compute", "-d"], 60))
        if mode != "unknown":
            break
        sleep(10)
    verdict["mode"] = mode
    verdict["names"] = names()[:16]
    if mode != "on":
        return fail(why or "the GPU's confidential mode is not on")
    ok, why = False, None
    for attempt in range(3):
        code, said = tools(["nvattest", "attest", "--device", "gpu", "--verifier", "local", "--format", "json"], 300)
        ok, why = parse_attestation(code, said, count)
        if ok:
            break
        sleep(20)
    if not ok:
        return fail(why or "the GPU's own report did not pass")
    verdict["attested"] = True
    code, said = tools(["nvidia-smi", "conf-compute", "-srs", "1"], 60)
    if code != 0:
        return fail(f"the GPUs did not take their ready state: {said[-160:]}")
    verdict["ok"] = True
    log(f"[starter] GPUs: {count} in confidential mode, their own reports checked, ready ({', '.join(verdict['names']) or 'names unread'})")
    return verdict
