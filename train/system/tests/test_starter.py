"""The starter's own tests: Python's standard library, no processor device,
no GPU, no outside package.

    python3 -I tests/test_starter.py
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from starter import container, dhcp_lease, disk, gpu, kds, netconf, reports, settings, snp  # noqa: E402

OWNER = "0x" + "ab" * 20
DOOR = "0x" + "cd" * 20
WATCH = "0x" + "ef" * 20


def line_for(obj: dict) -> bytes:
    return b"agentgates-machine-settings-v1 " + base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=")


class SettingsTests(unittest.TestCase):
    """Whose machine this is comes from one line on the config disk, read as
    bytes; anything unclear starts nothing."""

    def disk_with(self, files: dict[str, bytes]) -> Path:
        folder = Path(tempfile.mkdtemp())
        for name, data in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(data)
        return folder

    def test_the_line_is_found_in_a_start_up_text(self):
        folder = self.disk_with({"user-data": b"#!/bin/sh\n# " + line_for({"v": 1, "owner": OWNER}) + b"\nexit 0\n", "meta-data": b"instance-id: x\n"})
        got = settings.parse(settings.find_line(folder))
        self.assertEqual(got, {"owner": OWNER, "api": "https://api.agentgates.ai", "rentDoor": None, "watch": None})

    def test_what_encode_writes_parse_reads(self):
        want = {"owner": OWNER, "api": "https://api.example.test", "rentDoor": DOOR, "watch": WATCH}
        line = ("agentgates-machine-settings-v1 " + settings.encode(want)).encode()
        folder = self.disk_with({"user-data": b"#!/bin/sh\n# " + line + b"\n"})
        self.assertEqual(settings.parse(settings.find_line(folder)), want)

    def test_a_start_up_text_wrapped_in_base64_or_gzip_is_still_read(self):
        script = b"#!/bin/sh\n# " + line_for({"v": 1, "owner": OWNER, "watch": WATCH}) + b"\n"
        wrapped = b"#cloud-config\nwrite_files:\n- encoding: b64\n  content: " + base64.b64encode(script) + b"\n  path: /run/x\n"
        self.assertEqual(settings.parse(settings.find_line(self.disk_with({"user-data": wrapped})))["watch"], WATCH)
        gz = b"#cloud-config\nwrite_files:\n- encoding: gz+b64\n  content: " + base64.b64encode(gzip.compress(script)) + b"\n"
        self.assertEqual(settings.parse(settings.find_line(self.disk_with({"user-data": gz})))["owner"], OWNER)
        self.assertEqual(settings.parse(settings.find_line(self.disk_with({"user-data": gzip.compress(script)})))["owner"], OWNER)

    def test_no_line_starts_nothing(self):
        with self.assertRaises(settings.SettingsError):
            settings.find_line(self.disk_with({"user-data": b"#!/bin/sh\necho hi\n"}))

    def test_two_different_lines_start_nothing(self):
        data = b"# " + line_for({"v": 1, "owner": OWNER}) + b"\n# " + line_for({"v": 1, "owner": "0x" + "11" * 20}) + b"\n"
        with self.assertRaises(settings.SettingsError):
            settings.find_line(self.disk_with({"user-data": data}))

    def test_the_same_line_twice_is_one(self):
        data = b"# " + line_for({"v": 1, "owner": OWNER}) + b"\n"
        self.assertEqual(settings.parse(settings.find_line(self.disk_with({"user-data": data, "vendor-data": data})))["owner"], OWNER)

    def test_a_setting_it_does_not_know_is_refused(self):
        for bad in (
            {"v": 1, "owner": OWNER, "cmd": ["sh"]},
            {"v": 1, "owner": OWNER.upper()},
            {"v": 1, "owner": OWNER, "api": "http://api.agentgates.ai"},
            {"v": 1, "owner": OWNER, "api": "https://api.agentgates.ai/x"},
            {"v": 1, "owner": OWNER, "rentDoor": OWNER},
            {"v": 1, "owner": OWNER, "watch": "0x12"},
            {"v": 2, "owner": OWNER},
            {"v": 1},
            ["not", "an", "object"],
        ):
            with self.assertRaises(settings.SettingsError, msg=str(bad)):
                settings.parse(line_for(bad).split(b" ", 1)[1])

    def test_a_link_on_the_disk_is_never_followed(self):
        folder = self.disk_with({"user-data": b"nothing here\n"})
        secret = Path(tempfile.mkdtemp()) / "elsewhere"
        secret.write_bytes(b"# " + line_for({"v": 1, "owner": OWNER}) + b"\n")
        os.symlink(secret, folder / "link")
        with self.assertRaises(settings.SettingsError):
            settings.find_line(folder)

    def test_the_document_reads_one_way(self):
        s = {"owner": OWNER, "api": "https://api.agentgates.ai", "rentDoor": None, "watch": WATCH}
        gpu = {"ok": True, "mode": "on", "count": 1, "names": ["RTX"], "attested": True, "why": None}
        a = settings.document(s, image="ghcr.io/agentgates-ai/train@sha256:" + "0" * 64, image_version="0.6.0", system="1", gpu=gpu, data="disk", boot="aa")
        b = settings.document(dict(reversed(list(s.items()))), image="ghcr.io/agentgates-ai/train@sha256:" + "0" * 64, image_version="0.6.0", system="1", gpu=gpu, data="disk", boot="aa")
        self.assertEqual(a, b)
        self.assertNotIn(b"\x00", a)
        self.assertEqual(json.loads(a)["owner"], OWNER)


class ReportTests(unittest.TestCase):
    """Every report carries the starter's own settings, whoever asks."""

    DOC = b'{"owner":"0x' + b"ab" * 20 + b'","v":1}'
    NONCES = ["k1" + "0" * 64, "t1" + "1" * 64]

    def fake(self, limit_clock=None):
        asked = []

        def ask(data: bytes) -> bytes:
            asked.append(data)
            return b"R" * 0x50 + data + b"S" * (snp.REPORT_SIZE - 0x50 - 64)

        kwargs = {"clock": limit_clock} if limit_clock else {}
        return reports.Reports(self.DOC, ask, certs=lambda: {"vcek": "Y2VydA=="}, info={"gpu": {"ok": True}}, **kwargs), asked

    def test_the_report_binds_the_settings_and_the_nonces(self):
        r, asked = self.fake()
        got = r.report(self.NONCES)
        want = hashlib.sha512(b"\x00".join([b"agentgates/starter/report/v1", self.DOC, self.NONCES[0].encode(), self.NONCES[1].encode()])).digest()
        self.assertEqual(asked, [want])
        self.assertEqual(base64.b64decode(got["settings"]), self.DOC)
        self.assertEqual(base64.b64decode(got["report"])[0x50:0x90], want)
        self.assertEqual(got["certs"], {"vcek": "Y2VydA=="})
        self.assertEqual(got["kind"], "amd-sev-snp")

    def test_the_bytes_the_owners_computer_recomputes(self):
        # The checker on the owner's computer holds the same value for the same input.
        got = reports.report_data(b'{"v":1}', ["k1" + "0" * 64, "t1" + "1" * 64])
        self.assertEqual(got.hex(), "7b989cf63cf9c0271e11b71f412ecbd407abe2cf583189caf2e324e309a4078760d805f01c03cb0364934f59977801294c1d0914aa55be981ba4504802e16015")

    def test_no_caller_can_have_other_settings_written(self):
        r, asked = self.fake()
        for body in ({"nonces": self.NONCES, "settings": "other"}, {"nonces": self.NONCES, "owner": "0x" + "11" * 20}):
            r.report(body["nonces"])
        self.assertEqual(len(set(asked)), 1)

    def test_the_same_ask_does_not_ask_the_processor_again(self):
        r, asked = self.fake()
        r.report(self.NONCES)
        r.report(self.NONCES)
        self.assertEqual(len(asked), 1)

    def test_other_nonces_other_report_and_the_order_counts(self):
        a = reports.report_data(self.DOC, self.NONCES)
        b = reports.report_data(self.DOC, list(reversed(self.NONCES)))
        c = reports.report_data(self.DOC + b" ", self.NONCES)
        self.assertEqual(len({a, b, c}), 3)

    def test_nonces_that_could_read_two_ways_are_refused(self):
        r, _ = self.fake()
        for bad in ([], ["short"], ["a" * 75], ["has space " * 2], ["zero\x00byte12"], "k1" + "0" * 64, ["k1" + "0" * 64] * 7, [1234567890]):
            with self.assertRaises(reports.ReportError, msg=str(bad)):
                r.report(bad)

    def test_a_few_new_reports_a_minute(self):
        now = [0.0]
        r, asked = self.fake(limit_clock=lambda: now[0])
        for i in range(reports.NEW_A_MINUTE):
            r.report([f"n{i:010d}"])
        with self.assertRaises(reports.ReportError) as cm:
            r.report(["one-too-many"])
        self.assertEqual(cm.exception.status, 429)
        now[0] = 61.0
        r.report(["one-too-many"])
        self.assertEqual(len(asked), reports.NEW_A_MINUTE + 1)

    def test_the_processors_refusal_is_said_and_not_kept(self):
        calls = []

        def ask(data):
            calls.append(data)
            raise snp.SnpError("the processor gave no report: busy")

        r = reports.Reports(self.DOC, ask)
        with self.assertRaises(reports.ReportError) as cm:
            r.report(self.NONCES)
        self.assertEqual(cm.exception.status, 503)
        with self.assertRaises(reports.ReportError):
            r.report(self.NONCES)
        self.assertEqual(len(calls), 2)

    def test_over_its_socket(self):
        r, _ = self.fake()
        folder = tempfile.mkdtemp(dir="/tmp")
        path = os.path.join(folder, "s.sock")
        server = reports.serve(r, path)
        try:
            client = reports.UnixHTTP(path)
            status, body = client.call("POST", "/v1/report", {"nonces": self.NONCES})
            self.assertEqual(status, 200)
            self.assertEqual(base64.b64decode(body["settings"]), self.DOC)
            self.assertEqual(client.call("GET", "/v1/info"), (200, {"gpu": {"ok": True}}))
            self.assertEqual(client.call("POST", "/v1/report", {"nonces": ["x"]})[0], 400)
            self.assertEqual(client.call("POST", "/v1/other", {})[0], 404)
            self.assertEqual(client.call("GET", "/v1/report")[0], 404)
        finally:
            server.shutdown()
            server.server_close()


class SnpTests(unittest.TestCase):
    def test_the_kernels_numbers(self):
        # _IOWR('S', 0, 32): direction 3, size 32, type 0x53, number 0.
        self.assertEqual(snp.SNP_GET_REPORT, (3 << 30) | (32 << 16) | (0x53 << 8) | 0)

    def test_a_machine_with_no_device_says_so(self):
        with self.assertRaises(snp.SnpError):
            snp.Device("/nonexistent/sev-guest").report(b"\x00" * 64)

    def test_only_64_bytes_are_asked(self):
        with self.assertRaises(snp.SnpError):
            snp.Device("/nonexistent/sev-guest").report(b"\x00" * 63)

    def test_the_fields_it_reads(self):
        report = bytearray(snp.REPORT_SIZE)
        report[0:4] = (3).to_bytes(4, "little")
        report[snp.OFF_MEASUREMENT:snp.OFF_MEASUREMENT + 48] = b"\x11" * 48
        report[snp.OFF_CPUID:snp.OFF_CPUID + 3] = bytes([26, 2, 1])
        report[snp.OFF_CHIP_ID:snp.OFF_CHIP_ID + 64] = b"\x22" * 64
        got = snp.fields(bytes(report))
        self.assertEqual((got["version"], got["measurement"], got["cpuid"], got["chipId"]), (3, "11" * 48, {"family": 26, "model": 2, "stepping": 1}, "22" * 64))


class NetTests(unittest.TestCase):
    """The config disk and the DHCP server are the host's: their values are
    parsed as addresses, or not used."""

    def test_a_fixed_address(self):
        text = "version: 2\nethernets:\n  eth0:\n    addresses:\n      - \"203.0.113.7/24\"\n    routes:\n      - to: default\n        via: 203.0.113.1\n    nameservers:\n      addresses:\n        - 1.1.1.1\n        - 8.8.8.8\n"
        self.assertEqual(netconf.parse_network_config(text), {"cidr": "203.0.113.7/24", "gateway": "203.0.113.1", "dns": ["1.1.1.1", "8.8.8.8"], "mtu": None})

    def test_no_fixed_address_means_dhcp(self):
        self.assertIsNone(netconf.parse_network_config("version: 2\nethernets:\n  eth0:\n    dhcp4: true\n"))

    def test_what_is_no_address_is_not_used(self):
        self.assertIsNone(netconf.parse_network_config("addresses:\n  - \"999.1.1.1/24\"\nvia: 1.1.1.1\n"))
        self.assertIsNone(netconf.parse_network_config("addresses:\n  - \"10.0.0.2/24; rm -rf /\"\nvia: 10.0.0.1\n"))
        self.assertIsNone(netconf.parse_network_config("addresses:\n  - \"10.0.0.2/24\"\nvia: $(reboot)\n"))

    def test_a_lease(self):
        self.assertEqual(dhcp_lease.lease_of({"ip": "10.0.0.5", "subnet": "255.255.240.0", "router": "169.254.0.1", "dns": "169.254.169.254", "mtu": "8950"}),
                         {"cidr": "10.0.0.5/20", "gateway": "169.254.0.1", "dns": ["169.254.169.254"], "mtu": 8950})
        self.assertEqual(dhcp_lease.lease_of({"ip": "10.0.0.5", "mask": "24"})["cidr"], "10.0.0.5/24")
        self.assertIsNone(dhcp_lease.lease_of({"ip": "10.0.0.5; reboot", "subnet": "255.255.255.0"}))
        self.assertIsNone(dhcp_lease.lease_of({"ip": "10.0.0.5", "subnet": "255.255.255.0", "router": "$(x)"}))


class DiskTests(unittest.TestCase):
    """/data never lands on the system's own disk, nor on one in use."""

    DISKS = [
        {"name": "vda", "dev": "/dev/vda", "bytes": 16 * 1024 ** 3, "parts": ["vda1", "vda2", "vda3", "vda4"], "held": True},
        {"name": "vdb", "dev": "/dev/vdb", "bytes": 200 * 1024 ** 3, "parts": [], "held": False},
        {"name": "vdc", "dev": "/dev/vdc", "bytes": 2 * 1024 ** 3, "parts": [], "held": False},
    ]

    def test_the_largest_free_disk(self):
        self.assertEqual(disk.pick_data_disk(self.DISKS, "vda")["name"], "vdb")

    def test_never_the_systems_disk_even_when_nothing_holds_it(self):
        only = [{**self.DISKS[0], "held": False}]
        self.assertIsNone(disk.pick_data_disk(only, "vda"))

    def test_never_a_disk_in_use_nor_a_small_one(self):
        self.assertIsNone(disk.pick_data_disk([{**self.DISKS[1], "held": True}, self.DISKS[2]], "vda"))

    def test_the_disk_a_partition_lies_on(self):
        self.assertEqual(disk.system_disk_of("/dev/vda4"), "vda")
        self.assertEqual(disk.system_disk_of("/dev/nvme0n1p4"), "nvme0n1")
        self.assertEqual(disk.system_disk_of("/dev/sdb12"), "sdb")
        self.assertIsNone(disk.system_disk_of(None))

    def test_a_mounted_disk_reads_as_in_use(self):
        root = Path(tempfile.mkdtemp())
        for name, size in (("vdb", 400_000_000), ("sr0", 1000)):
            d = root / name
            (d / "holders").mkdir(parents=True)
            (d / "removable").write_text("0\n")
            (d / "ro").write_text("0\n")
            (d / "size").write_text(f"{size}\n")
        free = disk.disks(str(root), mounted=set())
        self.assertEqual([(d["name"], d["held"]) for d in free], [("vdb", False)])
        used = disk.disks(str(root), mounted={"/dev/vdb"})
        self.assertEqual([(d["name"], d["held"]) for d in used], [("vdb", True)])


class ContainerTests(unittest.TestCase):
    """What the image's container is given, and what it never is."""

    IMAGE = {"cmd": ["python3", "-m", "door"], "env": ["PATH=/usr/bin", "AGENTGATES_OWNER=0xevil", "AGENTGATES_TRAIN_DATA=/data"], "cwd": "/opt/train"}
    SETTINGS = {"owner": OWNER, "api": "https://api.agentgates.ai", "rentDoor": None, "watch": WATCH}
    GPU = [{"path": "/dev/nvidia0", "type": "c", "major": 195, "minor": 0, "fileMode": 0o666, "uid": 0, "gid": 0}]

    def spec(self, **over):
        args = {"gpu_nodes": self.GPU, "driver": True, "socket_dir": "/run/agentgates", "shm": 1 << 30}
        args.update(over)
        return container.spec(self.IMAGE, self.SETTINGS, **args)

    def test_the_settings_are_the_starters_never_the_images(self):
        env = self.spec()["process"]["env"]
        self.assertIn(f"AGENTGATES_OWNER={OWNER}", env)
        self.assertNotIn("AGENTGATES_OWNER=0xevil", env)
        self.assertIn(f"AGENTGATES_WATCH={WATCH}", env)
        self.assertFalse(any(e.startswith("AGENTGATES_RENT_DOOR=") for e in env))
        self.assertIn("AGENTGATES_STARTER_SOCKET=/run/agentgates/starter.sock", env)
        self.assertIn("AGENTGATES_TRAIN_DATA=/data", env)

    def test_no_device_but_the_gpus_and_the_plain_ones(self):
        s = self.spec()
        rules = s["linux"]["resources"]["devices"]
        self.assertEqual(rules[0], {"allow": False, "access": "rwm"})
        allowed = {(r.get("major"), r.get("minor")) for r in rules[1:]}
        self.assertIn((195, 0), allowed)
        # The processor's report device is a misc device (major 10): never allowed.
        self.assertFalse(any(major == 10 for major, _ in allowed))
        self.assertEqual([d["path"] for d in s["linux"]["devices"]], ["/dev/nvidia0"])

    def test_no_capability_to_make_devices_load_code_or_mount(self):
        caps = self.spec()["process"]["capabilities"]
        for kind in ("bounding", "effective", "permitted"):
            for never in ("CAP_MKNOD", "CAP_SYS_ADMIN", "CAP_SYS_MODULE", "CAP_SYS_RAWIO", "CAP_SYS_PTRACE", "CAP_NET_ADMIN", "CAP_SYS_BOOT", "CAP_DAC_READ_SEARCH"):
                self.assertNotIn(never, caps[kind])
        self.assertNotIn("ambient", caps)
        self.assertNotIn("inheritable", caps)
        self.assertTrue(self.spec()["process"]["noNewPrivileges"])

    def test_a_gpu_that_did_not_pass_is_not_given(self):
        s = self.spec(gpu_nodes=[], driver=False)
        self.assertEqual(s["linux"]["devices"], [])
        self.assertFalse(any(m["destination"].startswith("/usr/local/nvidia") for m in s["mounts"]))
        self.assertFalse(any(r.get("major") == 195 for r in s["linux"]["resources"]["devices"]))

    def test_it_sees_data_the_socket_and_nothing_else_of_the_system(self):
        binds = {m["destination"]: m for m in self.spec()["mounts"] if m["type"] == "bind"}
        self.assertEqual(set(binds), {"/data", "/run/agentgates", "/etc/resolv.conf", "/etc/hosts", "/usr/local/nvidia/bin", "/usr/local/nvidia/lib64"})
        self.assertIn("ro", binds["/run/agentgates"]["options"])
        self.assertNotIn({"type": "network"}, self.spec()["linux"]["namespaces"])

    def test_calls_out_of_a_container_are_refused(self):
        rule = self.spec()["linux"]["seccomp"]["syscalls"][0]
        self.assertEqual(rule["action"], "SCMP_ACT_ERRNO")
        for name in ("bpf", "mount", "unshare", "setns", "init_module", "finit_module", "kexec_load", "io_uring_setup", "open_by_handle_at"):
            self.assertIn(name, rule["names"])

    def test_shared_memory(self):
        self.assertEqual(container.shm_bytes(90 * 1024 * 1024), 32 * 1024 ** 3)
        self.assertEqual(container.shm_bytes(16 * 1024 * 1024), 8 * 1024 ** 3)


def report_with(version=3, family=0x1A, model=0x02, step=1, tcb=bytes([1, 2, 3, 8, 0, 0, 0, 72]), chip=bytes(range(64))) -> bytes:
    report = bytearray(snp.REPORT_SIZE)
    report[0:4] = version.to_bytes(4, "little")
    report[snp.OFF_REPORTED_TCB:snp.OFF_REPORTED_TCB + 8] = tcb
    report[snp.OFF_CPUID:snp.OFF_CPUID + 3] = bytes([family, model, step])
    report[snp.OFF_CHIP_ID:snp.OFF_CHIP_ID + 64] = chip
    return bytes(report)


class ChipCertificateTests(unittest.TestCase):
    """The chip's certificate is asked of the chip maker's key service by
    what the report itself names."""

    def test_the_processors_the_key_service_names(self):
        self.assertEqual(kds.product_of(0x19, 0x01), "Milan")
        self.assertEqual(kds.product_of(0x19, 0x11), "Genoa")
        self.assertEqual(kds.product_of(0x19, 0xA0), "Genoa")
        self.assertEqual(kds.product_of(0x1A, 0x02), "Turin")
        self.assertEqual(kds.product_of(0x1A, 0x11), "Turin")
        self.assertIsNone(kds.product_of(0x1A, 0x50))
        self.assertIsNone(kds.product_of(0x17, 0x31))

    def test_a_newer_processors_versions_and_short_chip_id(self):
        url = kds.vcek_url(report_with())
        self.assertEqual(url, "https://kdsintf.amd.com/vcek/v1/Turin/0001020304050607?fmcSPL=1&blSPL=2&teeSPL=3&snpSPL=8&ucodeSPL=72")

    def test_an_older_processors_versions_and_whole_chip_id(self):
        url = kds.vcek_url(report_with(family=0x19, model=0x11, tcb=bytes([4, 0, 0, 0, 0, 0, 30, 91])))
        self.assertEqual(url, "https://kdsintf.amd.com/vcek/v1/Genoa/" + bytes(range(64)).hex() + "?blSPL=4&teeSPL=0&snpSPL=30&ucodeSPL=91")

    def test_a_report_that_names_no_processor_is_not_asked_for(self):
        self.assertIsNone(kds.vcek_url(report_with(version=2)))
        self.assertIsNone(kds.vcek_url(report_with(family=0x17)))

    def test_fetched_once_and_handed_out(self):
        asked = []
        der = b"\x30\x82" + (400).to_bytes(2, "big") + b"\x00" * 400
        chip = kds.ChipCertificate(lambda data: report_with(), log=lambda line: None, get=lambda url: asked.append(url) or der)
        self.assertEqual(chip.certs(), {"vcek": None})
        self.assertTrue(chip.try_once())
        self.assertEqual(base64.b64decode(chip.certs()["vcek"]), der)
        self.assertEqual(len(asked), 1)

    def test_an_answer_that_is_no_certificate_is_not_kept(self):
        chip = kds.ChipCertificate(lambda data: report_with(), log=lambda line: None, get=lambda url: b"<html>slow down</html>")
        with self.assertRaises(ValueError):
            chip.try_once()
        self.assertEqual(chip.certs(), {"vcek": None})
        self.assertFalse(kds.looks_like_certificate(b"\x30\x82\x01\x90" + b"\x00" * 399))

    def test_a_test_start_asks_nothing(self):
        chip = kds.ChipCertificate(None, log=lambda line: None, get=lambda url: self.fail("asked"))
        self.assertTrue(chip.try_once())
        self.assertEqual(chip.certs(), {"vcek": None})


class GpuCheckTests(unittest.TestCase):
    """A GPU reaches the image only when its mode is on and its own signed
    report passed; anything unclear is no pass."""

    GOOD = json.dumps({"claims": [{"x-nvidia-device-type": "gpu", "measres": "success"}], "result_code": 0, "result_message": "Ok"})

    def tools(self, answers: dict, calls: list):
        def run(args, timeout=120):
            calls.append(args)
            key = " ".join(args[:3]) if args[0] == "nvidia-smi" else args[0]
            for prefix, answer in answers.items():
                if " ".join(args).startswith(prefix):
                    return answer
            return (0, "")
        return run

    def good(self, **over):
        answers = {
            "nvidia-smi conf-compute -f": (0, "CC status: ON"),
            "nvidia-smi conf-compute -d": (0, "DevTools Mode: OFF"),
            "nvattest": (0, self.GOOD),
        }
        answers.update(over)
        return answers

    def run_check(self, answers, count=1):
        calls = []
        verdict = gpu.check(log=lambda line: None, tools=self.tools(answers, calls), count_gpus=lambda: count, sleep=lambda s: None)
        return verdict, calls

    def test_every_step_passed(self):
        verdict, calls = self.run_check(self.good())
        self.assertEqual((verdict["ok"], verdict["mode"], verdict["count"], verdict["attested"], verdict["why"]), (True, "on", 1, True, None))
        flat = [" ".join(c) for c in calls]
        self.assertEqual(flat[0], "modprobe nvidia NVreg_NvLinkDisable=1")
        self.assertIn("nvidia-smi conf-compute -srs 1", flat)
        # The ready state is set only after the GPU's own report passed.
        self.assertLess(flat.index("nvattest attest --device gpu --verifier local --format json"), flat.index("nvidia-smi conf-compute -srs 1"))

    def test_no_gpu_is_not_a_failure_of_the_machine_but_no_pass(self):
        verdict, calls = self.run_check(self.good(), count=0)
        self.assertEqual((verdict["ok"], verdict["mode"], verdict["why"]), (False, "none", "this machine has no GPU"))
        self.assertEqual(calls, [])

    def test_a_mode_that_is_off_or_developer_or_unsaid(self):
        for over, mode in (
            ({"nvidia-smi conf-compute -f": (0, "CC status: OFF")}, "off"),
            ({"nvidia-smi conf-compute -d": (0, "DevTools Mode: ON")}, "off"),
            ({"nvidia-smi conf-compute -d": (1, "")}, "unknown"),
            ({"nvidia-smi conf-compute -f": (0, "nothing")}, "unknown"),
        ):
            verdict, calls = self.run_check(self.good(**over))
            self.assertEqual((verdict["ok"], verdict["mode"]), (False, mode), str(over))
            flat = [" ".join(c) for c in calls]
            self.assertNotIn("nvidia-smi conf-compute -srs 1", flat)
            self.assertFalse(any(c.startswith("nvattest") for c in flat))

    def test_a_report_that_did_not_pass(self):
        for said in (
            json.dumps({"claims": [{"measres": "fail"}], "result_code": 0, "result_message": "Ok"}),
            json.dumps({"claims": [{"measres": "success"}], "result_code": 12, "result_message": "overall result false"}),
            json.dumps({"claims": [], "result_code": 0, "result_message": "Ok"}),
            "not json at all",
        ):
            verdict, calls = self.run_check(self.good(nvattest=(0, said)))
            self.assertFalse(verdict["ok"], said)
            self.assertFalse(verdict["attested"])
            self.assertNotIn("nvidia-smi conf-compute -srs 1", [" ".join(c) for c in calls])
        verdict, _ = self.run_check(self.good(nvattest=(1, self.GOOD)))
        self.assertFalse(verdict["ok"])

    def test_every_gpu_must_answer(self):
        two = json.dumps({"claims": [{"measres": "success"}, {"measres": "success"}], "result_code": 0, "result_message": "Ok"})
        verdict, calls = self.run_check(self.good(nvattest=(0, two)), count=2)
        self.assertTrue(verdict["ok"])
        self.assertEqual(calls[0], ["modprobe", "nvidia"])
        verdict, _ = self.run_check(self.good(), count=2)
        self.assertFalse(verdict["ok"])
        self.assertIn("1 of 2", verdict["why"])

    def test_a_driver_that_does_not_load(self):
        verdict, calls = self.run_check(self.good(**{"modprobe nvidia": (1, "modprobe: ERROR: could not insert 'nvidia'")}))
        self.assertFalse(verdict["ok"])
        self.assertIn("did not load", verdict["why"])
        self.assertEqual(len(calls), 1)

    def test_a_ready_state_that_is_refused(self):
        verdict, _ = self.run_check(self.good(**{"nvidia-smi conf-compute -srs": (1, "failed")}))
        self.assertEqual((verdict["ok"], verdict["attested"]), (False, True))

    def test_the_gpus_on_the_bus(self):
        root = Path(tempfile.mkdtemp())
        for name, vendor, klass in (("0000:00:01.0", "0x10de", "0x030200"), ("0000:00:02.0", "0x10de", "0x040300"), ("0000:00:03.0", "0x1af4", "0x030000"), ("0000:00:04.0", "0x10de", "0x120000")):
            (root / name).mkdir()
            (root / name / "vendor").write_text(vendor + "\n")
            (root / name / "class").write_text(klass + "\n")
        self.assertEqual(gpu.pci_gpus(str(root)), 2)
        self.assertEqual(gpu.pci_gpus("/nonexistent"), 0)


class StartTests(unittest.TestCase):
    def test_a_test_start_is_said_by_the_measured_command_line(self):
        from starter.__main__ import TestDevice, is_test_start
        folder = Path(tempfile.mkdtemp())
        (folder / "a").write_text("console=ttyS0 root=UUID=x ro agentgates.test=1\n")
        (folder / "b").write_text("console=ttyS0 root=UUID=x ro xagentgates.test=10\n")
        self.assertTrue(is_test_start(str(folder / "a")))
        self.assertFalse(is_test_start(str(folder / "b")))
        self.assertFalse(is_test_start(str(folder / "none")))
        data = bytes(range(64))
        report = TestDevice().report(data)
        self.assertEqual((len(report), report[snp.OFF_REPORT_DATA:snp.OFF_REPORT_DATA + 64]), (snp.REPORT_SIZE, data))
        # Signed by nothing: its signature is all zero.
        self.assertEqual(report[snp.OFF_SIGNATURE:], bytes(snp.REPORT_SIZE - snp.OFF_SIGNATURE))


if __name__ == "__main__":
    unittest.main(verbosity=1)
