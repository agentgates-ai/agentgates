"""Sealed weights: seal v2 against the vectors every repo of ours opens, the
sealed-weights format against every way it can be tampered with, and the
door's flow from a job sealed on one machine to the same model opened on
another with its owner's grant.

Needs the image's seal library (pyca/cryptography), so it runs inside the
built image (and in the workflow's seal job), not with the standard library
alone:

    python3 -I tests/test_seal.py
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from door import seal as S  # noqa: E402
from door.seal import SealError  # noqa: E402
from door.server import Door, serve  # noqa: E402
from test_door import OWNER, OWNER_KEY, OTHER_KEY, DoorCase, fake_catalog, Downloader  # noqa: E402
from door import agauth  # noqa: E402

VECTORS = json.loads((HERE / "seal2-vectors.json").read_text())
SEALED_VECTORS = HERE / "sealed-weights-vectors.json"


def account_key(owner: str = OWNER) -> S.SecretKey:
    """The owner's key as the CLI derives it from its twelve words."""
    root = S.seal_root_from_seed(bytes.fromhex(VECTORS["bip39SeedHex"]))
    return S.key_from_root(root, f"agentgates.ai/account-seal|{owner.lower()}")


def machine(label: str = "") -> S.MachineKey:
    def quote(report_data: bytes) -> dict:
        return {"quote": "stand-in:" + report_data.hex() + label, "eventLog": "[]", "appId": "ab" * 20, "composeHash": "cd" * 32, "appCompose": "{}"}
    return S.MachineKey(quote_fn=quote)


def write_output(folder: Path) -> dict[str, bytes]:
    """A job's output: an empty file, one of exactly a chunk, one a byte over,
    a nested one, and a checkpoint that is left out by default."""
    files = {
        "adapter_model.safetensors": os.urandom(S.CHUNK + 1),
        "adapter_config.json": json.dumps({"r": 4}).encode(),
        "model.json": json.dumps({"base": {"id": "toy-1b"}, "method": "lora", "goal": "imitate"}).encode(),
        "empty.txt": b"",
        "exact.bin": os.urandom(S.CHUNK),
        "tokenizer/vocab.json": b'{"a": 1}',
        "checkpoint-2/optimizer.pt": b"state",
    }
    for name, data in files.items():
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (folder / ".adapter_model.safetensors.sha256").write_text("0" * 64)
    (folder / ".cache").mkdir()
    (folder / ".cache" / "x").write_text("left out")
    (folder / "my notes.txt").write_text("left out")
    return files


class Seal2VectorTests(unittest.TestCase):
    def test_keys_from_their_roots_are_the_vectors_keys(self):
        roots = {
            "account": (S.seal_root_from_seed(bytes.fromhex(VECTORS["bip39SeedHex"])), "agentgates.ai/account-seal"),
            "data": (bytes.fromhex(VECTORS["dataRootHex"]), "agentgates.ai/account-data"),
            "cvm": (bytes.fromhex(VECTORS["cvmRootHex"]), "cvm/passwords-seal"),
        }
        self.assertEqual(S.seal_root_from_seed(bytes.fromhex(VECTORS["bip39SeedHex"])).hex(), VECTORS["sealRootHex"])
        for k in VECTORS["keys"]:
            if k["suite"] != 1:
                continue
            root, purpose = roots[k["name"]]
            key = S.key_from_root(root, purpose)
            self.assertEqual(key.public.text(), k["publicKey"], k["name"])
            self.assertEqual(S.hkdf_sha512(root, b"seal-v2/x25519", purpose.encode(), 32).hex(), k["curveSecretHex"])
            self.assertEqual(S.hkdf_sha512(root, b"seal-v2/ml-kem-1024", purpose.encode(), 64).hex(), k["kemSeedHex"])
            self.assertEqual(S.decode_public_key(k["publicKey"]), key.public)

    def test_every_suite_1_vector_opens_here(self):
        keys = {k["name"]: S.SecretKey(bytes.fromhex(k["curveSecretHex"]), bytes.fromhex(k["kemSeedHex"])) for k in VECTORS["keys"] if k["suite"] == 1}
        opened = 0
        for v in VECTORS["seals"]:
            if v["key"] not in keys:
                continue
            self.assertEqual(S.open2(keys[v["key"]], v["blob"], v["context"]).hex(), v["plaintextHex"])
            with self.assertRaises(SealError):
                S.open2(keys[v["key"]], v["blob"], v["context"] + "!")
            opened += 1
        self.assertEqual(opened, 4)

    def test_a_seal_made_here_opens_with_both_halves_only(self):
        key = account_key()
        blob = S.seal2(key.public.text(), b"weights key", "ctx")
        self.assertEqual(S.open2(key, blob, "ctx"), b"weights key")
        self.assertEqual(len(S.unb64u(blob[3:])), S.SEAL_OVERHEAD + len(b"weights key"))
        other = S.key_from_root(b"\x07" * 32, "x")
        with self.assertRaises(SealError):
            S.open2(other, blob, "ctx")
        # The curve half alone (the right X25519, another ML-KEM) opens nothing,
        # and the ML-KEM half alone neither.
        half_curve = S.SecretKey(S.hkdf_sha512(S.seal_root_from_seed(bytes.fromhex(VECTORS["bip39SeedHex"])), b"seal-v2/x25519", f"agentgates.ai/account-seal|{OWNER.lower()}".encode(), 32), b"\x01" * 64)
        with self.assertRaises(SealError):
            S.open2(half_curve, blob, "ctx")
        raw = bytearray(S.unb64u(blob[3:]))
        for at in (1, 40, 1605, len(raw) - 1):  # the curve key, the ML-KEM ciphertext, the body, the tag
            bad = bytearray(raw)
            bad[at] ^= 1
            with self.assertRaises(SealError):
                S.open2(key, "v2." + S.b64u(bytes(bad)), "ctx")

    def test_bad_public_keys_are_refused(self):
        key = account_key()
        raw = bytearray(key.public.raw())
        for bad in (b"", raw[:-1], bytes([2]) + raw[1:]):
            with self.assertRaises(SealError):
                S.decode_public_key("k2." + S.b64u(bytes(bad)))
        small = bytearray(raw)
        small[1:33] = b"\x00" * 32  # the zero point: every secret with it is zero
        with self.assertRaises(SealError):
            S.decode_public_key("k2." + S.b64u(bytes(small)))
        high = bytearray(raw)
        high[33] = 0xFF
        high[34] |= 0x0F  # a coefficient of 4095, over q
        with self.assertRaises(SealError):
            S.decode_public_key("k2." + S.b64u(bytes(high)))
        with self.assertRaises(SealError):
            S.decode_public_key(key.public.text() + "A")
        with self.assertRaises(SealError):
            S.decode_public_key("k1." + S.b64u(bytes(raw)))


class SealedWeightsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out = self.root / "output"
        self.out.mkdir()
        self.files = write_output(self.out)
        self.owner = account_key()
        self.m = S.seal_output(self.out, self.root / "sealed", OWNER.lower(), self.owner.public, job="j_0123456789")
        self.folder = self.root / "sealed" / self.m["model"]

    def tearDown(self):
        self.tmp.cleanup()

    def open_as_owner(self, dest: Path | None = None) -> Path:
        dest = dest or self.root / "opened"
        k = S.content_key_with(self.owner, S.read_manifest(self.folder))
        S.open_sealed(self.folder, dest, k)
        return dest

    def test_the_owner_opens_every_file_and_the_checkpoints_stay_out(self):
        names = [f["name"] for f in self.m["files"]]
        self.assertNotIn("checkpoint-2/optimizer.pt", names)
        self.assertNotIn(".adapter_model.safetensors.sha256", names)
        self.assertEqual(sorted(names), sorted(n for n in self.files if not n.startswith("checkpoint-")))
        self.assertEqual(self.m["to"], self.owner.public.key_id())
        dest = self.open_as_owner()
        for name in names:
            self.assertEqual((dest / name).read_bytes(), self.files[name], name)
        for f in self.m["files"]:
            p = self.folder / f["sealed"]
            self.assertEqual(p.stat().st_size, f["sealedBytes"])
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), f["sha256"])
        self.assertEqual(S.sealed_size(0), 16)
        self.assertEqual(S.sealed_size(S.CHUNK), S.CHUNK + 16)
        self.assertEqual(S.sealed_size(S.CHUNK + 1), S.CHUNK + 1 + 32)

    def test_hidden_files_odd_names_and_checkpoints_are_left_out_and_said(self):
        self.assertEqual(sorted(self.m["leftOut"]), [".cache/x", "checkpoint-2/", "my notes.txt"])

    def test_a_job_whose_weights_are_only_in_a_checkpoint_seals_its_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "output"
            (out / "checkpoint-9").mkdir(parents=True)
            (out / "checkpoint-9" / "adapter_model.safetensors").write_bytes(b"w" * 100)
            (out / "trainer_log.txt").write_text("stopped")
            m = S.seal_output(out, Path(tmp) / "sealed", OWNER.lower(), self.owner.public)
            self.assertIn("checkpoint-9/adapter_model.safetensors", [f["name"] for f in m["files"]])
            self.assertNotIn("leftOut", m)

    def test_a_bad_key_or_grant_is_a_seal_refusal_in_words(self):
        for bad in ("k2.%%%", "k2.A", "k2." + "A" * 5):
            with self.assertRaises(SealError):
                S.decode_public_key(bad)
        with self.assertRaises(SealError):
            S.open2(self.owner, "v2.@@@", "ctx")
        bad = dict(json.loads((self.folder / S.MANIFEST).read_text()), bytes=1)
        with self.assertRaises(SealError):
            S.check_manifest(bad)

    def test_checkpoints_are_sealed_when_asked(self):
        m = S.seal_output(self.out, self.root / "sealed", OWNER.lower(), self.owner.public, checkpoints=True)
        self.assertIn("checkpoint-2/optimizer.pt", [f["name"] for f in m["files"]])
        self.assertNotEqual(m["model"], self.m["model"])

    def test_a_grant_opens_on_its_machine_only(self):
        a, b = machine("a"), machine("b")
        grant = S.make_grant(self.owner, self.m, a.public)
        k = S.content_key_with(a.key, self.m, grant=grant, machine_key_id=a.public.key_id())
        S.open_sealed(self.folder, self.root / "on-a", k)
        self.assertEqual((self.root / "on-a" / "exact.bin").read_bytes(), self.files["exact.bin"])
        with self.assertRaises(SealError):
            S.content_key_with(b.key, self.m, grant=grant, machine_key_id=b.public.key_id())
        with self.assertRaises(SealError):  # a's key, but the grant's context names another key
            S.content_key_with(a.key, self.m, grant=grant, machine_key_id=b.public.key_id())
        with self.assertRaises(SealError):  # the owner's wrap is not a grant
            S.content_key_with(a.key, self.m, grant=self.m["wrap"], machine_key_id=a.public.key_id())
        with self.assertRaises(SealError):  # a machine's key does not open the owner's wrap
            S.content_key_with(a.key, self.m)

    def test_a_changed_byte_in_any_chunk_fails(self):
        f = next(x for x in self.m["files"] if x["name"] == "adapter_model.safetensors")
        p = self.folder / f["sealed"]
        good = p.read_bytes()
        for at in (0, S.CHUNK + 5, len(good) - 1):
            bad = bytearray(good)
            bad[at] ^= 0x80
            p.write_bytes(bytes(bad))
            with self.assertRaises(SealError):
                self.open_as_owner(self.root / f"x{at}")
        p.write_bytes(good)
        self.open_as_owner()

    def test_swapped_files_and_moved_chunks_fail(self):
        f0, f1 = self.m["files"][0], self.m["files"][1]
        a, b = self.folder / f0["sealed"], self.folder / f1["sealed"]
        da, db = a.read_bytes(), b.read_bytes()
        a.write_bytes(db)
        b.write_bytes(da)
        with self.assertRaises(SealError):
            self.open_as_owner(self.root / "swapped")
        a.write_bytes(da)
        b.write_bytes(db)
        # The two chunks of one file in the other order.
        f = next(x for x in self.m["files"] if x["name"] == "adapter_model.safetensors")
        p = self.folder / f["sealed"]
        good = p.read_bytes()
        first, second = good[:S.CHUNK + 16], good[S.CHUNK + 16:]
        p.write_bytes(second + first)
        with self.assertRaises(SealError):
            self.open_as_owner(self.root / "reordered")
        # The last chunk dropped, and the manifest's size cut to match: the
        # first chunk is not marked last, and the list hash changed.
        p.write_bytes(first)
        m = json.loads((self.folder / S.MANIFEST).read_text())
        for x in m["files"]:
            if x["name"] == "adapter_model.safetensors":
                x["bytes"] = S.CHUNK
                x["sealedBytes"] = S.CHUNK + 16
                x["sha256"] = hashlib.sha256(first).hexdigest()
        m["filesHash"] = S.list_hash(m["chunk"], m["files"])
        m["bytes"] = sum(x["bytes"] for x in m["files"])
        (self.folder / S.MANIFEST).write_text(json.dumps(m))
        with self.assertRaises(SealError):
            self.open_as_owner(self.root / "cut")

    def test_a_manifest_changed_in_any_way_does_not_open(self):
        base = json.loads((self.folder / S.MANIFEST).read_text())

        def changed(fn) -> dict:
            m = json.loads(json.dumps(base))
            fn(m)
            return m

        def rename(m):
            m["files"][0]["name"] = "other.bin"
            m["filesHash"] = S.list_hash(m["chunk"], m["files"])

        def drop(m):
            m["files"].pop()
            m["filesHash"] = S.list_hash(m["chunk"], m["files"])

        def owner(m):
            m["owner"] = "0x" + "9" * 40

        def model(m):
            m["model"] = "m_" + "1" * 20

        for fn in (rename, drop, owner, model):
            m = changed(fn)
            with self.assertRaises(SealError, msg=fn.__name__):
                S.content_key_with(self.owner, S.check_manifest(m))
        for bad in ({**base, "v": 2}, {**base, "filesHash": "0" * 64}, {**base, "chunk": 1}, {**base, "files": []},
                    changed(lambda m: m["files"][0].__setitem__("name", "../x")), changed(lambda m: m["files"][0].__setitem__("sealed", "0009.sealed"))):
            with self.assertRaises(SealError):
                S.check_manifest(bad)

    def test_names_that_would_leave_the_folder_are_refused(self):
        for name in ("../x", "/etc/passwd", "a/../../b", "a//b", ".hidden", "a b", "", "x" * 600):
            with self.assertRaises(SealError, msg=name):
                S.check_name(name)
        S.check_name("tokenizer/vocab.json")

    def test_the_cli_vectors_open_here(self):
        """A sealed model the CLI's code sealed (fixed key and randomness),
        opened by this code: the two sides read one format."""
        if not SEALED_VECTORS.exists():
            self.skipTest("no sealed-weights vectors from the CLI yet")
        v = json.loads(SEALED_VECTORS.read_text())
        owner = S.key_from_root(bytes.fromhex(v["ownerRootHex"]), v["ownerPurpose"])
        self.assertEqual(owner.public.text(), v["ownerPublicKey"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "sealed" / v["manifest"]["model"]
            folder.mkdir(parents=True)
            (folder / S.MANIFEST).write_text(json.dumps(v["manifest"]))
            for name, hexdata in v["sealedFiles"].items():
                (folder / name).write_bytes(bytes.fromhex(hexdata))
            k = S.content_key_with(owner, S.read_manifest(folder))
            self.assertEqual(k.hex(), v["contentKeyHex"])
            S.open_sealed(folder, Path(tmp) / "opened", k)
            for name, hexdata in v["plainFiles"].items():
                self.assertEqual((Path(tmp) / "opened" / name).read_bytes().hex(), hexdata, name)
            mk = S.key_from_root(bytes.fromhex(v["machineRootHex"]), S.MACHINE_KEY_PURPOSE)
            self.assertEqual(mk.public.text(), v["machinePublicKey"])
            self.assertEqual(S.content_key_with(mk, v["manifest"], grant=v["grant"], machine_key_id=mk.public.key_id()).hex(), v["contentKeyHex"])


class FromMachineTests(unittest.TestCase):
    def test_a_sealed_model_for_the_cli_to_open(self):
        """With SEALED_OUT set (the workflow's seal job), a model this code
        sealed with its own randomness is written out for the CLI's test to
        open (Agentgates-AI-CLI test/fixtures/sealed-weights-from-machine.json)."""
        out = os.environ.get("SEALED_OUT")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "output"
            src.mkdir()
            plain = {"adapter_config.json": b'{"r": 4}', "adapter_model.safetensors": os.urandom(9000), "empty.txt": b"", "nested/model.json": b'{"goal": "imitate"}'}
            for name, data in plain.items():
                (src / name).parent.mkdir(parents=True, exist_ok=True)
                (src / name).write_bytes(data)
            root = hashlib.sha256(b"machine-sealed owner root").digest()
            owner = "0x" + "ab" * 20
            purpose = f"agentgates.ai/account-seal|{owner}"
            key = S.key_from_root(root, purpose)
            m = S.seal_output(src, Path(tmp) / "sealed", owner, key.public, job="j_aaaaaaaaaa", chunk=4096)
            folder = Path(tmp) / "sealed" / m["model"]
            S.open_sealed(folder, Path(tmp) / "back", S.content_key_with(key, S.read_manifest(folder)))
            for name, data in plain.items():
                self.assertEqual((Path(tmp) / "back" / name).read_bytes(), data)
            if out:
                Path(out).mkdir(parents=True, exist_ok=True)
                (Path(out) / "sealed-weights-from-machine.json").write_text(json.dumps({
                    "about": "A sealed model the training machine's code sealed (train/door/seal.py, its own randomness), for the CLI's test to open.",
                    "ownerRootHex": root.hex(), "ownerPurpose": purpose, "ownerPublicKey": key.public.text(),
                    "manifest": json.loads((folder / S.MANIFEST).read_text()),
                    "sealedFiles": {f["sealed"]: (folder / f["sealed"]).read_bytes().hex() for f in m["files"]},
                    "plainFiles": {name: data.hex() for name, data in plain.items()},
                }, indent=1))


SEAL_TRAINER = r'''
import json, sys, os
job = json.load(open(sys.argv[1]))
os.makedirs(job["output"], exist_ok=True)
open(os.path.join(job["output"], "adapter_model.safetensors"), "wb").write(b"\x07" * 5000)
open(os.path.join(job["output"], "adapter_config.json"), "w").write("{}")
json.dump({"base": {"id": job["base"]["id"]}, "method": "lora", "goal": job["goal"], "from": (job.get("from") or {}).get("model")}, open(os.path.join(job["output"], "model.json"), "w"))
print("trained", flush=True)
'''


class DoorSealTests(DoorCase):
    def setUp(self):
        super().setUp()
        trainer_py = self.root / "seal_trainer.py"
        trainer_py.write_text(SEAL_TRAINER)
        self.door.jobs.trainer = [sys.executable, str(trainer_py)]
        self.door.sealed._key = machine("one")
        self.owner_key = account_key()
        self.put_file("rows.jsonl", b'{"prompt": "a", "completion": "b"}\n')

    def second_door(self, owner: str = OWNER, label: str = "two"):
        (self.root / f"cat-{label}").mkdir(parents=True, exist_ok=True)
        catalog, files = fake_catalog(self.root / f"cat-{label}")
        door = Door(owner=owner, data_root=self.root / f"data-{label}", catalog=catalog, api="http://127.0.0.1:9", version="test",
                    gpus=[{"name": "NVIDIA H200", "memoryGb": 141}], trainer=self.door.jobs.trainer, downloader=Downloader(files), machine_key=machine(label),
                    opened_dir=self.root / f"memory-{label}")
        server = serve(door, 0, "127.0.0.1")
        import threading
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return door, server.server_address[1]

    def call_at(self, port: int, method: str, path: str, body: bytes | None = None, key: int = OWNER_KEY):
        saved = self.port
        self.port = port
        try:
            return self.call(method, path, body, key=key)
        finally:
            self.port = saved

    def sealed_job(self) -> tuple[dict, dict]:
        (self.root / "data" / "models").mkdir(parents=True, exist_ok=True)
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["rows.jsonl"], "sealTo": self.owner_key.public.text()})
        self.assertEqual(status, 201, body)
        job = self.wait_state(body["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        self.assertEqual(job["sealed"]["state"], "sealed", job)
        return job, job["sealed"]

    def test_a_job_naming_its_key_is_sealed_before_it_reads_done(self):
        job, sealed = self.sealed_job()
        self.assertEqual(sealed["to"], self.owner_key.public.key_id())
        status, body = self.call("GET", "/sealed")
        self.assertEqual(status, 200)
        self.assertEqual([m["model"] for m in body["sealed"]], [sealed["model"]])
        self.assertTrue(body["sealed"][0]["complete"])
        self.assertEqual(body["sealed"][0]["job"], job["id"])
        # Only the owner reads it.
        status, _ = self.call("GET", f"/sealed/{sealed['model']}/sealed.json", key=OTHER_KEY)
        self.assertEqual(status, 403)

    def test_a_bad_seal_key_is_refused_before_any_gpu_time(self):
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["rows.jsonl"], "sealTo": "k2.AAAA"})
        self.assertEqual(status, 400, body)
        self.assertEqual(body["code"], "bad_public_key")

    def test_a_job_is_sealed_later_on_its_owners_word(self):
        (self.root / "data" / "models").mkdir(parents=True, exist_ok=True)
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["rows.jsonl"]})
        job = self.wait_state(body["job"]["id"])
        self.assertNotIn("sealed", job)
        status, body = self.post_json(f"/jobs/{job['id']}/seal", {"to": self.owner_key.public.text()})
        self.assertEqual(status, 202, body)
        end = time.time() + 20
        while time.time() < end:
            _, body = self.call("GET", f"/jobs/{job['id']}")
            if body["job"].get("sealed", {}).get("state") in ("sealed", "failed"):
                break
            time.sleep(0.1)
        self.assertEqual(body["job"]["sealed"]["state"], "sealed", body)

    def test_a_model_sealed_here_opens_on_another_machine_with_the_owners_grant_only(self):
        job, sealed = self.sealed_job()
        model = sealed["model"]
        # The owner keeps it: the manifest and each sealed file, read back.
        status, manifest = self.call_raw("GET", f"/sealed/{model}/sealed.json")
        self.assertEqual(status, 200)
        m = json.loads(manifest)
        blobs = {}
        for f in m["files"]:
            status, data = self.call_raw("GET", f"/sealed/{model}/{f['sealed']}")
            self.assertEqual(status, 200)
            self.assertEqual(hashlib.sha256(data).hexdigest(), f["sha256"])
            blobs[f["sealed"]] = data
        # A second machine of the same owner takes it back, byte for byte.
        door2, port2 = self.second_door()
        for name, data in [("sealed.json", manifest)] + list(blobs.items()):
            status, body = self.call_at(port2, "PUT", f"/sealed/{model}/{name}?sha256={hashlib.sha256(data).hexdigest()}", data)
            self.assertEqual(status, 201, body)
        status, body = self.call_at(port2, "PUT", f"/sealed/{model}/0000.sealed?sha256={'0' * 64}", b"x" * 10)
        self.assertEqual(status, 400)
        # No grant, a grant for machine one, a grant for an old key: refused.
        status, body = self.call_at(port2, "GET", "/key")
        self.assertEqual(status, 200)
        key2 = body["key"]
        self.assertEqual(key2["reportData"], hashlib.sha512(S.MACHINE_KEY_LABEL.encode() + S.decode_public_key(key2["publicKey"]).raw()).hexdigest())
        wrong = S.make_grant(self.owner_key, m, self.door.sealed.machine_key().public)
        body = json.dumps({"grant": wrong}).encode()
        status, out = self.call_at(port2, "POST", f"/sealed/{model}/open?sha256={hashlib.sha256(body).hexdigest()}", body)
        self.assertEqual(status, 403, out)
        self.assertEqual(out["code"], "cannot_open")
        body = json.dumps({"grant": wrong, "key": "old"}).encode()
        status, out = self.call_at(port2, "POST", f"/sealed/{model}/open?sha256={hashlib.sha256(body).hexdigest()}", body)
        self.assertEqual(out["code"], "grant_for_another_key")
        self.assertFalse((self.root / "memory-two" / model).exists())
        # The owner's grant for this machine's key opens it.
        grant = S.make_grant(self.owner_key, m, S.decode_public_key(key2["publicKey"]))
        body = json.dumps({"grant": grant, "key": key2["keyId"]}).encode()
        status, out = self.call_at(port2, "POST", f"/sealed/{model}/open?sha256={hashlib.sha256(body).hexdigest()}", body)
        self.assertEqual(status, 202, out)
        end = time.time() + 20
        while time.time() < end:
            _, out = self.call_at(port2, "GET", f"/opened/{model}")
            if out["opened"]["state"] != "opening":
                break
            time.sleep(0.05)
        self.assertEqual(out["opened"]["state"], "opened", out)
        self.assertEqual(out["opened"]["base"], "toy-1b")
        opened = self.root / "memory-two" / model
        self.assertFalse((self.root / "data-two" / "opened" / model).exists())  # never on the disk
        self.assertEqual((opened / "adapter_model.safetensors").read_bytes(), b"\x07" * 5000)
        # A job goes on from it there; the owner's code sees its folder.
        (self.root / "data-two" / "models").mkdir(parents=True, exist_ok=True)
        rows = b'{"prompt": "a", "completion": "b"}\n'
        self.call_at(port2, "PUT", f"/files/rows.jsonl?sha256={hashlib.sha256(rows).hexdigest()}", rows)
        spec = json.dumps({"goal": "imitate", "base": "toy-1b", "data": ["rows.jsonl"], "from": model}).encode()
        status, out = self.call_at(port2, "POST", f"/jobs?sha256={hashlib.sha256(spec).hexdigest()}", spec)
        self.assertEqual(status, 201, out)
        self.assertEqual(out["job"]["from"]["path"], str(opened))
        bad = json.dumps({"goal": "imitate", "base": "other", "data": ["rows.jsonl"], "from": model}).encode()
        status, out = self.call_at(port2, "POST", f"/jobs?sha256={hashlib.sha256(bad).hexdigest()}", bad)
        self.assertEqual(status, 400)

    def test_a_machine_takes_no_other_owners_model(self):
        job, sealed = self.sealed_job()
        status, manifest = self.call_raw("GET", f"/sealed/{sealed['model']}/sealed.json")
        other = agauth.evm_address_of(OTHER_KEY)
        door3, port3 = self.second_door(owner=other, label="three")
        status, body = self.call_at(port3, "PUT", f"/sealed/{sealed['model']}/sealed.json?sha256={hashlib.sha256(manifest).hexdigest()}", manifest, key=OTHER_KEY)
        self.assertEqual(status, 403, body)
        self.assertEqual(body["code"], "not_owner")

    def test_health_says_whether_the_seal_key_has_a_quote_and_never_waits(self):
        none = S.MachineKey(quote_fn=lambda rd: {"quote": None, "why": "no quote service"})
        none.published()
        self.door.sealed._key = none
        status, body = self.call("GET", "/health", key=None)
        self.assertEqual(body["seal"], {"quote": False, "why": "no quote service"})
        self.assertIsNone(none.answer)  # a missing quote is never kept as the answer
        good = S.MachineKey(quote_fn=lambda rd: {"quote": "00" * 10, "eventLog": "[]"})
        good.published()
        self.door.sealed._key = good
        status, body = self.call("GET", "/health", key=None)
        self.assertEqual(body["seal"], {"quote": True})
        # A quote service that hangs: /health answers at once, "still asked".
        import threading as _t
        gate = _t.Event()
        slow = S.MachineKey(quote_fn=lambda rd: (gate.wait(5), {"quote": "11" * 10})[1])
        self.door.sealed._key = slow
        t0 = time.time()
        status, body = self.call("GET", "/health", key=None)
        self.assertLess(time.time() - t0, 2)
        self.assertEqual(body["seal"]["quote"], None)
        gate.set()

    def test_the_key_says_why_when_there_is_no_quote_service(self):
        self.door.sealed._key = S.MachineKey(socket_path=str(self.root / "no-socket"))
        status, body = self.call("GET", "/key")
        self.assertEqual(status, 200)
        self.assertIsNone(body["key"]["quote"])
        self.assertIn("quote service", body["key"]["why"])
        self.assertTrue(body["key"]["publicKey"].startswith("k2."))

    def call_raw(self, method: str, path: str):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, headers={"X-Wallet-Auth": agauth.header_for(OWNER_KEY, method, path, int(time.time()))})
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return res.status, data


class OwnHttpsKeyTests(unittest.TestCase):
    """The door's own https key, made by the image's certificate library, and
    the machine key's proof as a signed token that names both keys."""

    def test_the_door_makes_a_key_whose_pin_is_the_keys_and_serves_https_with_it(self):
        import http.client
        import ssl
        import threading
        from door import attest, tlsdoor
        from cryptography import x509
        from cryptography.hazmat.primitives import serialization
        made = tlsdoor.make_door_key()
        cert = x509.load_pem_x509_certificate(made.cert_pem)
        spki = cert.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        self.assertEqual(made.pin, "t1" + hashlib.sha256(spki).hexdigest())
        self.assertTrue(cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca)
        self.assertNotEqual(tlsdoor.make_door_key().pin, made.pin)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            catalog, files = fake_catalog(root)
            door = Door(owner=OWNER, data_root=root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                        downloader=Downloader(files), tls_pin=made.pin)
            key = door.sealed.machine_key()
            token = "h" * 40 + "." + "c" * 60 + "." + "s" * 40
            key.token_proof = attest.TokenProof(key.public.raw(), made.pin, ask=lambda path, kind, nonces, sock: token)
            server = serve(door, 0, "127.0.0.1", tls=made)
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                # A caller that trusts this one certificate and nothing else:
                # the connection holds only with the key the pin names.
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ctx.check_hostname = False
                ctx.load_verify_locations(cadata=made.cert_pem.decode())
                conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=ctx)
                # The owner's call names this machine by its https key's pin.
                path = f"/key?tls={made.pin}&for={made.pin}"
                conn.request("GET", path, headers={"X-Wallet-Auth": agauth.header_for(OWNER_KEY, "GET", path, int(time.time()))})
                res = conn.getresponse()
                body = json.loads(res.read())
                served = conn.sock.getpeercert(True)
                conn.close()
                self.assertEqual(res.status, 200)
                self.assertEqual(x509.load_der_x509_certificate(served).public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo), spki)
                published = body["key"]
                self.assertEqual(published["proof"], "token")
                self.assertEqual(published["token"], token)
                self.assertEqual(published["signer"], "intel")
                self.assertEqual(published["publicKey"], key.public.text())
                self.assertEqual(published["nonces"], [attest.key_nonce(key.public.raw()), made.pin])
                self.assertNotIn("quote", published)
                # Another door's certificate does not open this connection.
                other = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                other.check_hostname = False
                other.load_verify_locations(cadata=tlsdoor.make_door_key().cert_pem.decode())
                conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=other)
                with self.assertRaises(ssl.SSLError):
                    conn.request("GET", "/health")
                conn.close()
                # The open health check says the proof is there.
                conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=ctx)
                conn.request("GET", "/health")
                health = json.loads(conn.getresponse().read())
                conn.close()
                self.assertEqual(health["seal"], {"quote": True})
            finally:
                server.shutdown()
                server.server_close()

    def test_a_machine_with_no_token_says_why(self):
        from door import attest

        def ask(path, kind, nonces, sock):
            raise attest.AttestError("the machine's token service answered 500")

        key = S.MachineKey()
        key.token_proof = attest.TokenProof(key.public.raw(), "t1" + "ab" * 32, ask=ask)
        published = key.published()
        self.assertIsNone(published["token"])
        self.assertIn("token service", published["why"])
        self.assertEqual(key.health()["quote"], False)

    def test_a_plain_machine_serves_https_with_the_key_it_was_handed_and_says_it_has_no_proof(self):
        import http.client
        import ssl
        import threading
        from door import attest, tlsdoor
        from cryptography import x509
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        handed = ec.generate_private_key(ec.SECP256R1())
        pem = handed.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        spki = handed.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        made = tlsdoor.make_door_key(handed=pem)
        # Its pin is the handed key's, the one its seller recorded; a restart
        # of the door makes a new certificate for the same key, same pin.
        self.assertEqual(made.pin, "t1" + hashlib.sha256(spki).hexdigest())
        self.assertEqual(tlsdoor.make_door_key(handed=pem).pin, made.pin)
        # Handed as one line (PKCS#8, base64url with no padding), as a plain
        # machine's settings carry it: the same key, the same pin.
        der = handed.private_bytes(serialization.Encoding.DER, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        one_line = base64.urlsafe_b64encode(der).rstrip(b"=")
        self.assertEqual(tlsdoor.make_door_key(handed=one_line).pin, made.pin)
        # A key that does not read, or one on another curve, stops the door.
        with self.assertRaises(tlsdoor.TlsError):
            tlsdoor.make_door_key(handed=b"-----BEGIN PRIVATE KEY-----\nnot a key\n-----END PRIVATE KEY-----\n")
        other = ec.generate_private_key(ec.SECP384R1()).private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        with self.assertRaises(tlsdoor.TlsError):
            tlsdoor.make_door_key(handed=other)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            catalog, files = fake_catalog(root)
            door = Door(owner=OWNER, data_root=root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                        downloader=Downloader(files), tls_pin=made.pin, gpu_mode={"cc": "off"}, plain=True, data_cap_gb=40)
            key = door.sealed.machine_key()
            key.token_proof = attest.PlainProof(key.public.raw(), made.pin)
            server = serve(door, 0, "127.0.0.1", tls=made)
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ctx.check_hostname = False
                ctx.load_verify_locations(cadata=made.cert_pem.decode())
                conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=ctx)
                # The owner's call names this machine by its https key's pin.
                path = f"/key?tls={made.pin}&for={made.pin}"
                conn.request("GET", path, headers={"X-Wallet-Auth": agauth.header_for(OWNER_KEY, "GET", path, int(time.time()))})
                res = conn.getresponse()
                body = json.loads(res.read())
                served = conn.sock.getpeercert(True)
                conn.close()
                self.assertEqual(res.status, 200)
                self.assertEqual(x509.load_der_x509_certificate(served).public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo), spki)
                published = body["key"]
                self.assertEqual(published["proof"], "none")
                self.assertTrue(published["plain"])
                self.assertEqual(published["tls"], made.pin)
                self.assertEqual(published["publicKey"], key.public.text())
                for field in ("quote", "token", "report"):
                    self.assertNotIn(field, published)
                conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=ctx)
                conn.request("GET", "/health")
                health = json.loads(conn.getresponse().read())
                conn.close()
                self.assertTrue(health["plain"])
                self.assertTrue(health["seal"]["plain"])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=1)
