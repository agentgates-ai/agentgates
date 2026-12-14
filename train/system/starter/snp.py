"""The processor's signed report (AMD SEV-SNP), asked through the kernel's
guest device.

Only the starter opens the device. The image's container never gets it: its
device list does not name it and it may make no device node, so a job's own
code cannot ask the processor for a report that names another owner.

A report is 1184 bytes the processor's own key signs. It holds the machine's
launch measurement (its firmware, kernel, start-up files and kernel command
line, hashed when it started) and 64 bytes the asker chose: the starter puts
there the hash of the settings document and of the values the door asked it
to bind (reports.report_data).

The kernel's interface (include/uapi/linux/sev-guest.h):

    struct snp_report_req  { u8 user_data[64]; u32 vmpl; u8 rsvd[28]; }
    struct snp_report_resp { u8 data[4000]; }
    struct snp_guest_request_ioctl { u8 msg_version; u64 req_data;
                                     u64 resp_data; u64 exitinfo2; }
    SNP_GET_REPORT = _IOWR('S', 0x0, struct snp_guest_request_ioctl)

and what the firmware answers in `data`: a status (u32), the report's size
(u32), 24 reserved bytes, then the report.
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import struct
import threading
import time

DEVICE = "/dev/sev-guest"
REPORT_SIZE = 1184
SNP_GET_REPORT = 0xC0205300  # _IOWR('S', 0, 32 bytes)
RESP_SIZE = 4000

# Where each field sits in a report (the firmware's ABI, table "ATTESTATION_REPORT").
OFF_VERSION = 0x000
OFF_POLICY = 0x008
OFF_VMPL = 0x030
OFF_REPORT_DATA = 0x050
OFF_MEASUREMENT = 0x090
OFF_REPORTED_TCB = 0x180
OFF_CPUID = 0x188
OFF_CHIP_ID = 0x1A0
OFF_SIGNATURE = 0x2A0


# The request's key choice (the firmware's ABI specification, table 26):
# 1 asks for a report signed by the chip's own key.
KEY_SEL_CHIP = 1


class SnpError(Exception):
    pass


class _ReportReq(ctypes.Structure):
    _fields_ = [("user_data", ctypes.c_uint8 * 64), ("vmpl", ctypes.c_uint32), ("rsvd", ctypes.c_uint8 * 28)]


class _GuestRequest(ctypes.Structure):
    _fields_ = [("msg_version", ctypes.c_uint8), ("req_data", ctypes.c_uint64), ("resp_data", ctypes.c_uint64), ("exitinfo2", ctypes.c_uint64)]


assert ctypes.sizeof(_ReportReq) == 96
assert ctypes.sizeof(_GuestRequest) == 32


class Device:
    """The guest device, held open by the starter for as long as it runs.
    One report at a time: the firmware counts its messages, and two askers at
    once would put the count out of step."""

    def __init__(self, path: str = DEVICE):
        self.path = path
        self.lock = threading.Lock()
        self.fd: int | None = None

    def open(self) -> None:
        if self.fd is None:
            try:
                self.fd = os.open(self.path, os.O_RDWR | os.O_CLOEXEC)
            except OSError as err:
                raise SnpError(f"this machine has no processor report device ({err.strerror or err})")

    def report(self, report_data: bytes, vmpl: int = 0) -> bytes:
        if len(report_data) != 64:
            raise SnpError("a report carries exactly 64 bytes of the asker's")
        with self.lock:
            self.open()
            last = ""
            # The host may ask a guest to slow down: the same ask again, a
            # few times, a little later each time. The report is asked signed
            # by the chip's own key (KEY_SEL 1, the request's byte 44h): left
            # at 0 the firmware signs with a key the host loaded, when it
            # loaded one, and no owner's computer takes such a report. A
            # firmware that refuses the choice is asked once more without it.
            for wait, key_sel in ((0, KEY_SEL_CHIP), (0.5, KEY_SEL_CHIP), (2, 0), (5, 0)):
                if wait:
                    time.sleep(wait)
                req = _ReportReq()
                ctypes.memmove(req.user_data, report_data, 64)
                req.vmpl = vmpl
                req.rsvd[0] = key_sel
                resp = (ctypes.c_uint8 * RESP_SIZE)()
                call = _GuestRequest()
                call.msg_version = 1
                call.req_data = ctypes.addressof(req)
                call.resp_data = ctypes.addressof(resp)
                try:
                    fcntl.ioctl(self.fd, SNP_GET_REPORT, call)
                except OSError as err:
                    last = f"{err.strerror or err} (firmware answer {call.exitinfo2:#x})"
                    continue
                raw = bytes(resp)
                status, size = struct.unpack_from("<II", raw, 0)
                if status != 0:
                    last = f"the firmware refused (status {status:#x})"
                    continue
                if size != REPORT_SIZE:
                    raise SnpError(f"the firmware gave a report of {size} bytes, not {REPORT_SIZE}")
                report = raw[32:32 + size]
                if report[OFF_REPORT_DATA:OFF_REPORT_DATA + 64] != report_data:
                    raise SnpError("the firmware's report does not carry what was asked")
                return report
            raise SnpError(f"the processor gave no report: {last}")


def fields(report: bytes) -> dict:
    """What the starter itself reads of a report: enough to find the chip's
    certificate, and for its own log. The owner's computer checks the rest."""
    if len(report) != REPORT_SIZE:
        raise SnpError("no report")
    fam, model, step = report[OFF_CPUID], report[OFF_CPUID + 1], report[OFF_CPUID + 2]
    return {
        "version": struct.unpack_from("<I", report, OFF_VERSION)[0],
        "policy": struct.unpack_from("<Q", report, OFF_POLICY)[0],
        "vmpl": struct.unpack_from("<I", report, OFF_VMPL)[0],
        "measurement": report[OFF_MEASUREMENT:OFF_MEASUREMENT + 48].hex(),
        "reportedTcb": report[OFF_REPORTED_TCB:OFF_REPORTED_TCB + 8].hex(),
        "cpuid": {"family": fam, "model": model, "stepping": step},
        "chipId": report[OFF_CHIP_ID:OFF_CHIP_ID + 64].hex(),
    }
