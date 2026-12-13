"""The chip's certificate, fetched from the chip maker's key service.

A report is signed by a key that belongs to this one chip at its firmware's
versions (the "VCEK"). The chip maker (AMD) certifies that key: its key
service answers the certificate for a chip id and the firmware versions the
report names. The owner's computer needs it to check a report's signature up
to AMD's root key, so the starter fetches it once and hands it out with every
report. Nothing here is trusted by anyone: a wrong certificate just fails the
owner's check, and the owner's computer can fetch the same certificate
itself.

The service (AMD's "VCEK Certificate and KDS Interface Specification"):

    https://kdsintf.amd.com/vcek/v1/<product>/<chip id, hex>?<firmware versions>

where the product is read off the processor's family and model, and the
versions are the bytes of the report's REPORTED_TCB:

    family 19h, models 00h-0Fh  Milan    blSPL teeSPL snpSPL ucodeSPL   chip id 64 bytes
    family 19h, models 10h-1Fh  Genoa    the same
    family 19h, models A0h-AFh  Genoa    (the same root keys)
    family 1Ah, models 00h-1Fh  Turin    fmcSPL blSPL teeSPL snpSPL ucodeSPL   chip id 8 bytes
"""

from __future__ import annotations

import base64
import threading
import time
import urllib.error
import urllib.request

from . import snp

KDS = "https://kdsintf.amd.com/vcek/v1"
PROBE = b"agentgates/starter/chip-certificate/v1".ljust(64, b"\x00")


def product_of(family: int, model: int) -> str | None:
    """PURE. The key service's name for a processor, or None for one this
    system does not know."""
    ext = model >> 4
    if family == 0x19:
        return {0x0: "Milan", 0x1: "Genoa", 0xA: "Genoa"}.get(ext)
    if family == 0x1A and ext in (0x0, 0x1):
        return "Turin"
    return None


def tcb_of(product: str, tcb: bytes) -> dict:
    """PURE. The firmware versions in a report's REPORTED_TCB (8 bytes, as
    they lie in the report), by the product's own layout."""
    if product == "Turin":
        return {"fmcSPL": tcb[0], "blSPL": tcb[1], "teeSPL": tcb[2], "snpSPL": tcb[3], "ucodeSPL": tcb[7]}
    return {"blSPL": tcb[0], "teeSPL": tcb[1], "snpSPL": tcb[6], "ucodeSPL": tcb[7]}


def vcek_url(report: bytes) -> str | None:
    """PURE. Where the chip's certificate for this report is asked."""
    f = snp.fields(report)
    if f["version"] < 3:
        return None  # an older report names no processor: the owner's computer asks by its own means
    product = product_of(f["cpuid"]["family"], f["cpuid"]["model"])
    if product is None:
        return None
    chip = bytes.fromhex(f["chipId"])
    chip_hex = (chip[:8] if product == "Turin" else chip).hex()
    versions = tcb_of(product, bytes.fromhex(f["reportedTcb"]))
    query = "&".join(f"{name}={value}" for name, value in versions.items())
    return f"{KDS}/{product}/{chip_hex}?{query}"


def looks_like_certificate(der: bytes) -> bool:
    """PURE. A DER certificate: one SEQUENCE that is the whole answer."""
    if len(der) < 300 or der[0] != 0x30 or der[1] != 0x82:
        return False
    return 4 + int.from_bytes(der[2:4], "big") == len(der)


def fetch(url: str, timeout: float = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "agentgates-starter", "Accept": "application/x-x509-ca-cert, application/octet-stream"})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return res.read(64 * 1024)


class ChipCertificate:
    """The chip's certificate, asked in the background until it came. `ask`
    is the processor (a report is asked once, to learn the chip and its
    firmware versions); None on a machine with no processor device."""

    def __init__(self, ask, log=print, get=fetch):
        self.ask = ask
        self.log = log
        self.get = get
        self.lock = threading.Lock()
        self.der: bytes | None = None

    def certs(self) -> dict:
        with self.lock:
            return {"vcek": base64.b64encode(self.der).decode() if self.der else None}

    def try_once(self) -> bool:
        if self.ask is None:
            return True
        report = self.ask(PROBE)
        url = vcek_url(report)
        if url is None:
            self.log("[starter] the chip's certificate: this processor is not one the key service is asked for by this system; the owner's computer asks for it itself")
            return True
        der = self.get(url)
        if not looks_like_certificate(der):
            raise ValueError("the key service answered something that is no certificate")
        with self.lock:
            self.der = der
        self.log(f"[starter] the chip's certificate: fetched ({len(der)} bytes)")
        return True

    def fetch_forever(self) -> None:
        wait = 20.0
        while True:
            try:
                if self.try_once():
                    return
            except urllib.error.HTTPError as err:
                # 429: the service asks every caller to slow down.
                self.log(f"[starter] the chip's certificate: the key service answered {err.code}; asked again in {int(wait)} s")
            except Exception as err:  # noqa: BLE001 - never ends the starter
                self.log(f"[starter] the chip's certificate: not fetched ({type(err).__name__}: {str(err)[:120]}); asked again in {int(wait)} s")
            time.sleep(wait)
            wait = min(wait * 2, 600.0)
