"""An adapter trained on top of a model trained in full: the weights it trains
on, the record of it, and what it is served on (door/jobs.py, door/sealed.py,
door/serving.py, trainer/weights16.py, trainer/run.py's own two rules).
Python's standard library alone, stand-ins for the trainer and the model.

    python3 -I tests/test_on_top.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from door import sealed as sealed_module  # noqa: E402
from test_serve import ROWS, WAIT, ServeCase  # noqa: E402

TRAIN = HERE.parent
os.environ["TRAIN_DIR"] = str(TRAIN)


def module(name: str):
    spec = importlib.util.spec_from_file_location(f"on_top_{name}", TRAIN / "trainer" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


weights16 = module("weights16")


def bf16(value: float) -> int:
    """bf16 of a 32-bit number, to the nearest, ties to the even one."""
    u = struct.unpack("<I", struct.pack("<f", value))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def plain_sixteen(data: bytes, dtype: str) -> bytes:
    size, code = {"F64": (8, "d"), "F32": (4, "f"), "F16": (2, "e")}[dtype]
    values = struct.unpack(f"<{len(data) // size}{code}", data)
    return b"".join(struct.pack("<H", bf16(v)) for v in values)


def tensors_file(path: Path, tensors: dict, meta: dict | None = None) -> None:
    """A safetensors file: {name: (dtype, shape, bytes)}."""
    head, at, body = ({"__metadata__": meta} if meta else {}), 0, b""
    for name, (dtype, shape, data) in tensors.items():
        head[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(data)]}
        at += len(data)
        body += data
    text = json.dumps(head).encode()
    path.write_bytes(len(text).to_bytes(8, "little") + text + body)


def read_tensors(path: Path) -> dict:
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    head = json.loads(raw[8:8 + n])
    body = raw[8 + n:]
    return {k: (v["dtype"], v["shape"], body[v["data_offsets"][0]:v["data_offsets"][1]]) for k, v in head.items() if k != "__metadata__"}


VALUES = [1.0, 1.00390625, 1.001953125, 1.005859375, -0.02, 0.1, 3e-5, 65504.0, 1.0000001, 0.0]
F32 = struct.pack(f"<{len(VALUES)}f", *VALUES)

# The step that keeps the weights, its rounding in plain Python and nothing
# asked of transformers.
KEEPER = r'''
import importlib.util, os, sys
sys.path.insert(0, os.path.join(os.environ["TRAIN_DIR"], "tests"))
import test_on_top as t
from pathlib import Path
if os.environ.get("HF_HUB_OFFLINE") != "1" or any(k.startswith("AGENTGATES_OWNER") for k in os.environ):
    print("[trainer] the step would ask the network, or was told its owner", flush=True)
    sys.exit(5)
if os.environ.get("KEEPER_FAILS"):
    print("[trainer] a stand-in failure", flush=True)
    sys.exit(4)
made = t.weights16.write(Path(sys.argv[1]), Path(sys.argv[2]), [], t.plain_sixteen)
print("kept", made["files"], "files", flush=True)
'''

# The trainer's stand-in: run.py's own two rules, for the folder it loads its
# model from and the record it writes, and what PEFT writes of that folder.
TRAINER = r'''
import hashlib, json, os, sys, time
sys.path.insert(0, os.path.join(os.environ["TRAIN_DIR"], "tests"))
import test_on_top as t
run = t.module("run")
job = json.load(open(sys.argv[1]))
where = run.weights_of(job)
print("loaded from " + where, flush=True)
if job["settings"].get("max_steps") == 9:
    time.sleep(60)
out = job["output"]
os.makedirs(out, exist_ok=True)
full = job["settings"].get("method") == "full"
if full:
    open(os.path.join(out, "config.json"), "w").write("{}")
    t.tensors_file(t.Path(out, "model.safetensors"), {"a.weight": ("F32", [len(t.VALUES)], t.F32)})
    # The template a chat with tools is written by, in a file of its own.
    os.makedirs(os.path.join(out, "additional_chat_templates"), exist_ok=True)
    open(os.path.join(out, "additional_chat_templates", "tool_use.jinja"), "w").write("with tools")
else:
    open(os.path.join(out, "adapter_model.safetensors"), "wb").write(b"adapter")
    json.dump({"r": 16, "base_model_name_or_path": where}, open(os.path.join(out, "adapter_config.json"), "w"))
open(os.path.join(out, "tokenizer.json"), "w").write("{}")
record = {"goal": job["goal"], "method": "full" if full else "lora", "bits": job["bits"], **run.base_record(job), "from": (job.get("from") or {}).get("model"),
          "loaded": hashlib.sha256(open(os.path.join(where, "model.safetensors"), "rb").read()).hexdigest()}
json.dump(record, open(os.path.join(out, "model.json"), "w"))
'''

A, B, C = "m_" + "a" * 20, "m_" + "b" * 20, "m_" + "c" * 20


class Case(ServeCase):
    def setUp(self):
        super().setUp()
        os.environ.pop("KEEPER_FAILS", None)
        # Where this computer has /dev/shm (Linux), every test opens models in
        # one folder there: none starts with what another left in it.
        opened = self.door.sealed.opened_files
        shutil.rmtree(opened, ignore_errors=True)
        opened.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, opened, ignore_errors=True)
        for name, text in (("keeper.py", KEEPER), ("trainer.py", TRAINER)):
            (self.root / name).write_text(text)
        self.door.jobs.keeper = [sys.executable, str(self.root / "keeper.py")]
        self.door.jobs.trainer = [sys.executable, str(self.root / "trainer.py")]
        self.call("PUT", f"/files/train.jsonl?sha256={hashlib.sha256(ROWS).hexdigest()}", ROWS)

    def opened(self, model: str, files: dict | None = None, copy: Path | None = None) -> Path:
        """A model opened on this machine, as its grant would open it."""
        folder = self.door.sealed.opened_dir(model)
        shutil.rmtree(folder, ignore_errors=True)
        if copy is not None:
            shutil.copytree(copy, folder)
        else:
            folder.mkdir(parents=True)
        for name, data in (files or {}).items():
            (folder / name).write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
        self.door.sealed.state_path(model).write_text(json.dumps({"model": model, "state": "opened"}))
        return folder

    def trained_in_full(self, model: str = A, values: bytes = F32) -> Path:
        folder = self.opened(model, {"config.json": {"model_type": "toy"}, "tokenizer.json": {}, "training_args.bin": b"\x80pickle",
                                     "model.json": {"method": "full", "base": {"id": "toy-1b"}, "goal": "imitate", "bits": 16}})
        tensors_file(folder / "model.safetensors", {"a.weight": ("F32", [len(VALUES)], values)}, {"format": "pt"})
        return folder

    def job(self, start: str | None, settings: dict | None = None, wait: bool = True, **more) -> dict:
        status, body = self.post("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], **({"from": start} if start else {}), "settings": settings or {}, **more})
        self.assertEqual(status, 201, body)
        job_id = body["job"]["id"]
        end = time.time() + 60
        while wait and time.time() < end:
            job = self.call("GET", f"/jobs/{job_id}")[1]["job"]
            if job["state"] in ("done", "failed", "stopped"):
                return job
            time.sleep(0.05)
        return body["job"]

    def output(self, job: dict) -> Path:
        return self.root / "data" / "jobs" / job["id"] / "output"

    def serve(self, model: str) -> tuple[dict, dict]:
        status, body = self.post("/serve", {"model": model})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        self.assertEqual(s["state"], "ready", s)
        spec = json.loads(self.door.serving.spec_path.read_text())
        return s, spec


class Weights16Tests(unittest.TestCase):
    def test_a_models_files_are_written_again_at_16_bits(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            src.mkdir()
            tensors_file(src / "model-00001-of-00002.safetensors", {"a.weight": ("F32", [2, 5], F32), "b.odd": ("F32", [3], F32[:12]), "mlp.gate.weight": ("F32", [10], F32)}, {"format": "pt"})
            tensors_file(src / "model-00002-of-00002.safetensors", {"n": ("I64", [1], struct.pack("<q", 7)), "b": ("BF16", [2], b"\x01\x02\x03\x04"), "h": ("F16", [1], struct.pack("<e", 0.5))})
            for name, text in {"config.json": "{}", "tokenizer.json": "{}", "chat_template.jinja": "x", "model.json": "{}",
                               "model.safetensors.index.json": json.dumps({"metadata": {"total_size": 80}, "weight_map": {"a.weight": "model-00001-of-00002.safetensors"}})}.items():
                (src / name).write_text(text)
            (src / "training_args.bin").write_bytes(b"\x80")
            # The template a chat with tools is written by, where the
            # tokenizer keeps it in a file of its own.
            (src / "additional_chat_templates").mkdir()
            (src / "additional_chat_templates" / "tool_use.jinja").write_text("with tools")
            with mock.patch.object(weights16, "VALUES", 3):  # pieces that do not line up with a tensor's end
                made = weights16.write(src, dst, ["gate.weight"], plain_sixteen)
            first = read_tensors(dst / "model-00001-of-00002.safetensors")
            self.assertEqual(first["a.weight"], ("BF16", [2, 5], b"".join(struct.pack("<H", bf16(v)) for v in VALUES)))
            # A part the model's own code keeps at 32 bits stays as it is.
            self.assertEqual(first["mlp.gate.weight"], ("F32", [10], F32))
            self.assertEqual(first["b.odd"][:2], ("BF16", [3]))
            # Each value starts where its kind can be read from.
            raw = (dst / "model-00001-of-00002.safetensors").read_bytes()
            head = json.loads(raw[8:8 + int.from_bytes(raw[:8], "little")])
            self.assertEqual((8 + int.from_bytes(raw[:8], "little")) % 8, 0)
            self.assertEqual([t["data_offsets"][0] % (4 if t["dtype"] == "F32" else 2) for k, t in head.items() if k != "__metadata__"], [0, 0, 0])
            ends = sorted(t["data_offsets"] for k, t in head.items() if k != "__metadata__")
            self.assertEqual([a for a, _ in ends] + [len(raw) - 8 - int.from_bytes(raw[:8], "little")], [0] + [b for _, b in ends])
            self.assertEqual(head["__metadata__"], {"format": "pt"})
            second = read_tensors(dst / "model-00002-of-00002.safetensors")
            self.assertEqual(second, {"n": ("I64", [1], struct.pack("<q", 7)), "b": ("BF16", [2], b"\x01\x02\x03\x04"), "h": ("BF16", [1], b"\x00\x3f")})
            self.assertEqual(sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file()),
                             ["additional_chat_templates/tool_use.jinja", "chat_template.jinja", "config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                              "model.json", "model.safetensors.index.json", "tokenizer.json"])
            self.assertEqual((dst / "additional_chat_templates" / "tool_use.jinja").read_text(), "with tools")
            self.assertEqual(json.loads((dst / "model.safetensors.index.json").read_text())["metadata"]["total_size"], made["bytes"])
            self.assertEqual(made["bytes"], 20 + 6 + 40 + 8 + 4 + 2)
            # Written again from its own output, nothing changes.
            weights16.write(dst, Path(tmp) / "again", ["gate.weight"], plain_sixteen)
            for p in (p for p in dst.rglob("*") if p.is_file()):
                self.assertEqual(p.read_bytes(), (Path(tmp) / "again" / p.relative_to(dst)).read_bytes(), p.name)

    def test_rounding_goes_to_the_nearest_and_ties_to_the_even_one(self):
        # 1.00390625 lies halfway between two bf16 numbers, 1 and 1.0078125.
        self.assertEqual([bf16(v) for v in (1.0, 1.00390625, 1.004, 1.01171875)], [0x3F80, 0x3F80, 0x3F81, 0x3F82])


class OnTopTests(Case):
    def test_an_adapter_on_top_of_a_model_trained_in_full_keeps_and_is_served_on_that_models_weights(self):
        full = self.trained_in_full()
        job = self.job(A)
        self.assertEqual(job["state"], "done", (job, self.call("GET", f"/jobs/{job['id']}/logs?from=0&max=9999")[1]["text"]))
        self.assertEqual(job["from"]["on"], {"model": A, "path": str(full), "opened": A})
        out = self.output(job)
        # Trained on the weights the trained model holds, at 16 bits: that
        # model's, never the base's.
        kept = out / "weights" / "model.safetensors"
        record = json.loads((out / "model.json").read_text())
        self.assertEqual(record["loaded"], hashlib.sha256(kept.read_bytes()).hexdigest())
        self.assertEqual(read_tensors(kept)["a.weight"][0], "BF16")
        self.assertEqual((record["method"], record["base"], record["root"]["id"], record["on"], record["from"]), ("lora", None, "toy-1b", {"model": A, "folder": "weights"}, A))
        self.assertFalse((out / "weights" / "training_args.bin").exists())
        self.assertFalse((out.parent / "weights").exists())
        log = self.call("GET", f"/jobs/{job['id']}/logs?from=0&max=9999")[1]["text"]
        self.assertIn(f"an adapter on top of {A}: that model's weights stay as they are, kept at 16 bits with the adapter, and the trained model is served on them (\"method\": \"full\" goes on with every weight)", log)
        # It outlives the model it was trained on top of, which may go, while
        # it is served too: nothing reads that model's own files any more.
        s, spec = self.serve(job["id"])
        self.assertNotIn("reads", s)
        self.assertEqual(self.call("DELETE", f"/opened/{A}")[0], 200)
        self.assertEqual((s["method"], s["base"], s["root"]), ("lora", A, "toy-1b"))
        self.assertEqual((spec["weights"], spec["on"], spec["base"]["id"]), (str(out / "weights"), A, "toy-1b"))
        # With its adapter off it answers as the model under it; it does not
        # answer as the base model, whose weights are not there.
        ask = lambda model: self.chat({"model": model, "messages": [{"role": "user", "content": "BTC?"}], "tools": [WAIT]})  # noqa: E731
        said = lambda a: json.loads(a[1]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])["reason"]  # noqa: E731
        self.assertEqual((said(ask(job["id"])), said(ask(A)), ask(A)[1]["model"]), ("adapter True", "adapter False", A))
        status, body = ask("toy-1b")
        self.assertEqual((status, body["code"]), (409, "not_served"))
        self.assertIn(A, body["error"])
        self.call("DELETE", "/serve")
        # Other weights under it, another fingerprint.
        first = s["identity"]
        kept.write_bytes(kept.read_bytes()[:-1] + b"\x01")
        self.assertNotEqual(self.serve(job["id"])[0]["identity"], first)

    def test_a_job_goes_on_from_such_a_model_on_its_own_weights(self):
        self.trained_in_full()
        first = self.job(A)
        folder = self.opened(B, copy=self.output(first))
        self.assertEqual(self.call("DELETE", f"/opened/{A}")[0], 200)
        job = self.job(B)
        self.assertEqual(job["state"], "done", job)
        self.assertEqual((job["from"]["method"], job["from"]["on"]), ("lora", {"model": A, "path": str(folder / "weights"), "opened": None}))
        record = json.loads((self.output(job) / "model.json").read_text())
        self.assertEqual((record["on"]["model"], record["from"], record["root"]["id"]), (A, B, "toy-1b"))
        self.assertEqual(record["loaded"], json.loads((folder / "model.json").read_text())["loaded"])
        self.assertEqual((self.output(job) / "weights" / "model.safetensors").read_bytes(), (folder / "weights" / "model.safetensors").read_bytes())
        # Its folder without its weights is refused, never put on the base's.
        shutil.rmtree(folder / "weights")
        status, body = self.post("/serve", {"model": B})
        self.assertEqual((status, body["code"]), (409, "no_weights"))
        status, body = self.post("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "from": B})
        self.assertEqual((status, body["code"]), (409, "no_weights"))
        # Nor with a record of it that names no model.
        (folder / "model.json").write_text(json.dumps({"method": "lora", "root": {"id": "toy-1b"}, "on": {}}))
        self.assertEqual(self.post("/serve", {"model": B})[1]["code"], "no_weights")

    def test_one_an_older_image_trained_is_known_by_the_folder_peft_wrote_and_served_on_that_model_or_refused(self):
        self.opened(B, {"adapter_config.json": {"r": 16, "base_model_name_or_path": f"/dev/shm/agentgates-opened/{A}"}, "adapter_model.safetensors": b"adapter",
                        "model.json": {"method": "lora", "base": {"id": "toy-1b"}, "from": A, "goal": "imitate", "bits": 16}})
        for status, body in (self.post("/serve", {"model": B}), self.post("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "from": B})):
            self.assertEqual((status, body["code"]), (409, "weights_not_here"), body)
            self.assertIn(f"agentgates train load {A}", body["error"])
        # Its owner's own code reads its folder as it likes.
        self.assertEqual(self.post("/jobs/check", {"goal": "code", "base": "toy-1b", "from": B, "code": {"run": "true"}})[0], 200)
        full = self.trained_in_full()
        s, spec = self.serve(B)
        self.assertEqual((s["base"], s["root"], spec["weights"]), (A, "toy-1b", str(full)))
        # The model under it is not taken away while it is served.
        for method, path in (("DELETE", f"/opened/{A}"), ("POST", f"/sealed/{A}/open")):
            status, body = self.call(method, path, b"{}" if method == "POST" else None)
            self.assertEqual((status, body["code"]), (409, "serving"), path)
        self.call("DELETE", "/serve")
        # Its fingerprint holds that model's files too.
        self.trained_in_full(values=F32[:-4] + struct.pack("<f", 2.0))
        self.assertNotEqual(self.serve(B)[0]["identity"], s["identity"])
        self.call("DELETE", "/serve")
        # A job that goes on from it makes one that holds its weights.
        job = self.job(B)
        self.assertEqual(job["state"], "done", job)
        self.assertTrue((self.output(job) / "weights" / "model.safetensors").is_file())
        # An adapter on its base is known as one, whatever it goes on from.
        self.opened(C, {"adapter_config.json": {"base_model_name_or_path": "/data/models/toy-1b"}, "adapter_model.safetensors": b"adapter",
                        "model.json": {"method": "lora", "base": {"id": "toy-1b"}, "from": B, "goal": "imitate", "bits": 16}})
        s, spec = self.serve(C)
        self.assertEqual((s["base"], s.get("root"), spec.get("weights")), ("toy-1b", None, None))

    def test_every_weight_goes_on_as_before_and_is_a_model_of_its_own(self):
        full = self.trained_in_full()
        job = self.job(A, {"method": "full"})
        self.assertEqual(job["state"], "done", job)
        self.assertIsNone(job["from"]["on"])
        log = self.call("GET", f"/jobs/{job['id']}/logs?from=0&max=9999")[1]["text"]
        self.assertIn(f"loaded from {full}\n", log)
        record = json.loads((self.output(job) / "model.json").read_text())
        self.assertEqual((record["base"]["id"], record.get("on"), record["from"]), ("toy-1b", None, A))
        self.assertFalse((self.output(job) / "weights").exists())
        # And with no model to go on from, nothing changes.
        job = self.job(None)
        record = json.loads((self.output(job) / "model.json").read_text())
        self.assertEqual((record["base"]["id"], "root" in record, "on" in record), ("toy-1b", False, False))
        self.assertIn("loaded from " + str(self.door.models.dir_of("toy-1b")), self.call("GET", f"/jobs/{job['id']}/logs?from=0&max=9999")[1]["text"])

    def test_an_adapter_asked_to_go_on_in_full_is_told_so_before_it_is_told_to_buy_a_larger_machine(self):
        self.opened(B, {"adapter_config.json": {"base_model_name_or_path": "/data/models/toy-1b"}, "adapter_model.safetensors": b"a",
                        "model.json": {"method": "lora", "base": {"id": "toy-1b"}}})
        catalog = json.loads(self.catalog.read_text())
        catalog["models"][0].update(params=20_000_000_000, full_fits=[])
        self.door.models.catalog = catalog
        status, body = self.post("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "from": B, "settings": {"method": "full"}})
        self.assertEqual((status, body["code"]), (400, "bad_setting"), body)
        self.assertIn("is an adapter: it goes on as an adapter", body["error"])

    def test_a_disk_that_cannot_hold_what_training_writes_is_said_before_it_starts(self):
        self.trained_in_full()
        catalog = json.loads(self.catalog.read_text())
        catalog["models"][0].update(params=4_000_000_000)
        self.door.models.catalog = catalog
        self.door.models.fetch("toy-1b")
        self.wait_until(lambda: self.door.models.ready("toy-1b"), what="the base model")
        free = lambda gb: mock.patch("door.jobs.shutil.disk_usage", return_value=mock.Mock(free=int(gb * 1e9)))  # noqa: E731
        ask = lambda **more: self.post("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], **more})  # noqa: E731
        with free(17):  # the weights at 16 bits (8 GB), twice, and the adapter
            status, body = ask(**{"from": A})
        self.assertEqual((status, body["code"]), (409, "disk_full"), body)
        self.assertIn(f"writes about 18 GB (the weights of {A} it trains on", body["error"])
        self.assertIn("agentgates train forget", body["error"])
        with free(19):
            self.assertEqual(ask(**{"from": A})[0], 200)
        # Its owner's own code keeps none of them.
        with free(3):
            self.assertEqual(ask(goal="code", data=[], code={"run": "true"}, **{"from": A})[0], 200)
        with free(34):  # every weight at 32 bits (16 GB), encrypted, and the GB encrypting keeps free
            self.assertEqual(ask(settings={"method": "full"})[0], 200)
        with free(32.5):
            status, body = ask(settings={"method": "full"})
        self.assertEqual((status, body["code"]), (409, "disk_full"), body)
        self.assertIn("writes about 33 GB (the model at 32 bits, its encrypted copy, and a GB kept free)", body["error"])
        # Checkpoints of every weight, 48 GB each: three at once before the
        # oldest goes, and the trained model written once two are left.
        with free(140):
            status, body = ask(settings={"method": "full", "save_every": 10})
        self.assertEqual((status, body["code"]), (409, "disk_full"), body)
        self.assertIn("writes about 144 GB (three checkpoints of every weight, before the oldest goes)", body["error"])
        self.assertIn('leave "save_every" out, delete the output of a job', body["error"])
        with free(150):
            self.assertEqual(ask(settings={"method": "full", "save_every": 10})[0], 200)
        # As many as the steps make: one every 100 and one at the end.
        with free(125):
            status, body = ask(settings={"method": "full", "save_every": 100, "max_steps": 150})
        self.assertEqual((status, body["code"]), (409, "disk_full"), body)
        self.assertIn('writes about 129 GB (the model at 32 bits, its encrypted copy, the two checkpoints "save_every" keeps, and a GB kept free)', body["error"])
        with free(130):
            self.assertEqual(ask(settings={"method": "full", "save_every": 100, "max_steps": 150})[0], 200)
        with free(82):
            self.assertEqual(ask(settings={"method": "full", "save_every": 100, "max_steps": 100})[0], 200)
        with free(80):
            self.assertIn("writes about 81 GB (the model at 32 bits, its encrypted copy, a checkpoint of every weight, and a GB kept free)", ask(settings={"method": "full", "save_every": 100, "max_steps": 100})[1]["error"])
        with free(3):  # an adapter's checkpoints are small
            self.assertEqual(ask(settings={"save_every": 10})[0], 200)
        with free(3):
            self.assertEqual(ask()[0], 200)
        # One a confidential machine's memory would not open at 32 bits is
        # kept at 16 (Qwen3 14B's size): the most at once is the two, 59 and
        # 30 GB, and never its encrypted copy beside the one at 32.
        catalog["models"][0].update(params=14_768_307_200)
        self.door.jobs.gpus = [{"name": "NVIDIA B300", "memoryGb": 268}]
        with free(92):
            self.assertEqual(ask(settings={"method": "full"})[0], 200)
        with free(80):
            status, body = ask(settings={"method": "full"})
        self.assertEqual((status, body["code"]), (409, "disk_full"), body)
        self.assertIn("writes about 89 GB (the model at 32 bits, the copy at 16 it is kept as)", body["error"])

    def test_what_storing_the_trained_model_moves_is_counted_before_a_plain_machine_trains_it(self):
        # A plain machine moves no more than its price covers, and past that
        # it takes no call for the rest of its paid time. (The second model's
        # review of Train your AI session 31: two jobs on top of a full
        # Qwen3 4B took a 40 GB machine past it, the second without a word.)
        from door.jobs import JobError
        from door.models import DataMeter

        self.door.models.fetch("toy-1b")
        self.wait_until(lambda: self.door.models.ready("toy-1b"), what="the base model")
        net = [0]

        def moved(gb: float) -> None:
            net[0] = 0
            self.door.meter = self.door.models.meter = DataMeter(40 * 10**9, self.root / "data" / "door" / f"meter-{gb}.json", counters=lambda: net[0])
            net[0] = int(gb * 1e9)

        entry = {**json.loads(self.catalog.read_text())["models"][0], "params": 4_000_000_000}

        def refused(seals=True, on=A, **settings):
            try:
                with mock.patch("door.jobs.shutil.disk_usage", return_value=mock.Mock(free=10**12)):
                    self.door.jobs._room_for("toy-1b", entry, settings, {"on": {"model": on}} if on else None, seals)
            except JobError as err:
                self.assertEqual((err.status, err.code), (409, "data_cap"), err)
                return str(err)
            return None

        moved(31)
        self.assertIsNone(refused(), "with no store grant nothing goes to storage by itself")
        self.door.store_grant_path.write_text(json.dumps({"header": "x", "until": time.time() + 3600}))
        said = refused()
        self.assertIn(f"the model this job makes holds the weights of {A} it trains on, about 8 GB, and sending it to storage once it is trained would take this machine past what it may move", said)
        self.assertIn("has moved 31.0 GB of the 40 GB its price covers", said)
        self.assertIn('or leave "sealTo" out, and the model stays on this machine\'s disk alone', said)
        self.assertIsNone(refused(seals=False), "kept on this machine alone")
        self.assertIsNone(refused(on=None), "an adapter on its base is small")
        self.assertIn("holds every weight, about 16 GB", refused(on=None, method="full"))
        moved(24)
        self.assertIsNone(refused())
        # An earlier job's model still on its way there counts too.
        self.door._set_keep(B, state="storing", sent=200_000_000, total=8_200_000_000, pid=os.getpid(), thread=threading.current_thread().name)
        self.assertEqual(self.door.to_store(), 8_000_000_000)
        self.assertIn("this needs 16.2 GB more", refused())
        self.door._set_keep(B, state="stored", sent=8_200_000_000)
        self.assertIsNone(refused())
        moved(39)
        self.assertIsNotNone(refused())
        self.door.meter = self.door.models.meter = None
        self.assertIsNone(refused(), "a confidential machine has no such cap")

    def test_an_adapter_the_owners_own_code_trains_on_the_weights_another_carries_is_served_on_those(self):
        # Their code loads FROM_WEIGHTS_DIR and saves an adapter, whose config
        # names that folder: known by the folder above it, and never put on
        # the base's weights.
        self.trained_in_full()
        folder = self.opened(B, copy=self.output(self.job(A)))
        self.assertEqual(self.call("DELETE", f"/opened/{A}")[0], 200)
        code = ("import json, os; o = os.environ['OUTPUT_DIR']; "
                "json.dump({'r': 16, 'base_model_name_or_path': os.environ['FROM_WEIGHTS_DIR']}, open(os.path.join(o, 'adapter_config.json'), 'w')); "
                "open(os.path.join(o, 'adapter_model.safetensors'), 'wb').write(b'theirs')")
        job = self.job(B, goal="code", data=[], code={"run": f'{sys.executable} -c "{code}"'})
        self.assertEqual(job["state"], "done", job)
        s, spec = self.serve(job["id"])
        self.assertEqual((s["base"], s["root"], s["reads"], spec["weights"]), (A, "toy-1b", B, str(folder / "weights")))
        # The model whose folder holds them is not taken away meanwhile.
        status, body = self.call("DELETE", f"/opened/{B}")
        self.assertEqual((status, body["code"]), (409, "serving"), body)
        self.call("DELETE", "/serve")
        # Not here, or here without them: refused, naming the one to open.
        shutil.rmtree(folder / "weights")
        self.assertEqual(self.post("/serve", {"model": job["id"]})[1]["code"], "no_weights")
        self.assertEqual(self.call("DELETE", f"/opened/{B}")[0], 200)
        status, body = self.post("/serve", {"model": job["id"]})
        self.assertEqual((status, body["code"]), (409, "weights_not_here"), body)
        self.assertIn(f"agentgates train load {B}", body["error"])

    def test_a_job_that_makes_no_model_leaves_no_weights_and_one_that_cannot_keep_them_never_trains(self):
        self.trained_in_full()
        os.environ["KEEPER_FAILS"] = "1"
        job = self.job(A)
        self.assertEqual((job["state"], job["started"]), ("failed", None), job)
        self.assertIn(f"the weights of {A} could not be kept beside the job", job["error"])
        self.assertNotIn("training starts", self.call("GET", f"/jobs/{job['id']}/logs?from=0&max=9999")[1]["text"])
        os.environ.pop("KEEPER_FAILS")
        job = self.job(A, {"max_steps": 9}, wait=False)
        folder = self.root / "data" / "jobs" / job["id"]
        self.wait_until(lambda: self.call("GET", f"/jobs/{job['id']}")[1]["job"]["state"] == "training", 30, "training")
        self.assertTrue((folder / "weights" / "model.safetensors").is_file())
        # The model it goes on from is not taken away while it runs.
        status, body = self.call("DELETE", f"/opened/{A}")
        self.assertEqual((status, body["code"]), (409, "busy"), body)
        self.call("POST", f"/jobs/{job['id']}/stop", b"")
        self.wait_until(lambda: self.call("GET", f"/jobs/{job['id']}")[1]["job"]["state"] == "stopped", 40, "its stop")
        self.assertFalse((folder / "weights").exists())
        self.assertEqual(self.call("DELETE", f"/opened/{A}")[0], 200)

    def test_its_owners_own_code_is_told_where_the_weights_under_it_are(self):
        self.trained_in_full()
        folder = self.opened(B, copy=self.output(self.job(A)))
        job = self.job(B, goal="code", data=[], code={"run": "echo weights $FROM_WEIGHTS_DIR; echo from $FROM_MODEL_DIR"})
        log = self.call("GET", f"/jobs/{job['id']}/logs?from=0&max=9999")[1]["text"]
        self.assertIn(f"weights {folder / 'weights'}\n", log)
        self.assertIn(f"from {folder}\n", log)
        # One an older image trained, its model not opened here: the base's
        # folder is never given as what it was trained on.
        self.call("DELETE", f"/opened/{A}")
        self.opened(C, {"adapter_config.json": {"base_model_name_or_path": f"/dev/shm/agentgates-opened/{A}"}, "adapter_model.safetensors": b"adapter",
                        "model.json": {"method": "lora", "base": {"id": "toy-1b"}, "from": A, "goal": "imitate", "bits": 16}})
        job = self.job(C, goal="code", data=[], code={"run": "echo weights [$FROM_WEIGHTS_DIR] base [$BASE_MODEL_DIR]"})
        log = self.call("GET", f"/jobs/{job['id']}/logs?from=0&max=9999")[1]["text"]
        self.assertIn("weights [] base [/", log)
        self.assertIn(f"FROM_WEIGHTS_DIR is not set: {C} is an adapter trained on top of {A}", log)
        # On its base: that base's.
        self.opened(C, {"adapter_config.json": {"base_model_name_or_path": "/data/models/toy-1b"}, "adapter_model.safetensors": b"adapter",
                        "model.json": {"method": "lora", "base": {"id": "toy-1b"}, "goal": "imitate", "bits": 16}})
        job = self.job(C, goal="code", data=[], code={"run": "echo same $([ \"$FROM_WEIGHTS_DIR\" = \"$BASE_MODEL_DIR\" ] && echo yes)"})
        self.assertIn("same yes\n", self.call("GET", f"/jobs/{job['id']}/logs?from=0&max=9999")[1]["text"])


class OpenTests(Case):
    """Opening, with the encryption's own calls stood in for (it needs a
    package this test does without)."""

    def grant(self, model: str, size: int, files_hash: str = "h") -> dict:
        from door import seal

        def write(folder, dest, key, progress=None):
            if shutil.disk_usage(dest.parent).free < size + (1 << 30):
                raise seal.SealError(f"the machine's disk has no room to open {size / 1e9:.1f} GB", "disk_full", 507)
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "config.json").write_text("{}")
            (dest / "model.json").write_text(json.dumps({"method": "full", "base": {"id": "toy-1b"}}))
            with (dest / "model.safetensors").open("wb") as f:
                f.truncate(size)  # its size, and no disk

        sealed = self.door.sealed.sealed_root / model
        sealed.mkdir(parents=True, exist_ok=True)
        (sealed / "0000.sealed").write_bytes(b"x")
        key = mock.Mock()
        key.public.key_id.return_value = "k"
        self.door.sealed._key = key
        files = [{"name": "config.json", "bytes": 2, "sealed": "0000.sealed", "sealedBytes": 1}, {"name": "model.safetensors", "bytes": size, "sealed": "0000.sealed", "sealedBytes": 1}]
        manifest = {"model": model, "owner": self.door.owner, "files": files, "bytes": size, "filesHash": files_hash}
        with mock.patch.object(seal, "read_manifest", return_value=manifest), mock.patch.object(seal, "content_key_with", return_value=b"0" * 32), mock.patch.object(seal, "open_sealed", write):
            status, body = self.post(f"/sealed/{model}/open", {"grant": "v2.x"})
            self.assertEqual(status, 202, body)
            self.wait_until(lambda: self.door.sealed.opened(model)["state"] != "opening", what="its opening")
        return self.door.sealed.opened(model)

    def test_a_model_opened_here_is_not_opened_again_and_one_nobody_uses_makes_room(self):
        # What is free, by what is opened: memory for two such models, and
        # the GB that is kept free.
        size = 50_000_000
        total = (1 << 30) + 2 * size + 10_000_000
        held = lambda: sum(1 for m in (A, B, C) if self.door.sealed.opened_dir(m).is_dir())  # noqa: E731
        with mock.patch("door.sealed.shutil.disk_usage", side_effect=lambda p: mock.Mock(free=total - held() * size, total=total)):
            self.assertEqual(self.grant(A, size)["state"], "opened")
            at = self.door.sealed.opened(A)["openedAt"]
            self.assertEqual(self.grant(B, size)["state"], "opened")
            # Asked again with no room for a second copy, it stays opened.
            self.assertEqual((self.grant(A, size)["state"], self.door.sealed.opened(A)["openedAt"]), ("opened", at))
            # A third: the oldest nobody uses is closed, and says what to run.
            self.serve(A)
            self.assertEqual(self.grant(C, size)["state"], "opened")
            self.assertEqual([self.door.sealed.opened(m)["state"] for m in (A, B, C)], ["opened", "gone", "opened"])
            status, body = self.post("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "from": B})
            self.assertEqual(status, 409)
            self.assertIn(f"agentgates train load {B}", body["error"])
            # One that closing every unused model would not make room for
            # fails, and closes none.
            self.call("DELETE", "/serve")
            big = self.grant("m_" + "d" * 20, 4 * size)
            self.assertEqual(big["state"], "failed", big)
            self.assertEqual([self.door.sealed.opened(m)["state"] for m in (A, C)], ["opened", "opened"])

    def test_one_taken_up_while_room_is_made_is_not_closed(self):
        size = 50_000_000
        total = (1 << 30) + 2 * size + 10_000_000
        held = lambda: sum(1 for m in (A, B, C) if self.door.sealed.opened_dir(m).is_dir())  # noqa: E731
        with mock.patch("door.sealed.shutil.disk_usage", side_effect=lambda p: mock.Mock(free=total - held() * size, total=total)):
            self.grant(A, size)
            self.grant(B, size)
            # A job starts on the oldest between the count and the closing.
            asked = []
            with mock.patch.object(self.door.jobs, "reads", side_effect=lambda m: (asked.append(m), "j_now" if m == A and asked.count(A) > 1 else None)[1]):
                self.assertEqual(self.grant(C, size)["state"], "opened")
            self.assertEqual([self.door.sealed.opened(m)["state"] for m in (A, B, C)], ["opened", "gone", "opened"])

    def test_one_whose_files_changed_since_it_was_opened_is_opened_anew(self):
        # Its owner's own code may have written over them, or moved them:
        # asked for again, it is the model its encrypted copy holds.
        size = 50_000_000
        total = (1 << 30) + 2 * size + 10_000_000
        held = lambda: sum(1 for m in (A, B) if self.door.sealed.opened_dir(m).is_dir())  # noqa: E731
        with mock.patch("door.sealed.shutil.disk_usage", side_effect=lambda p: mock.Mock(free=total - held() * size, total=total)):
            self.grant(A, size)
            self.grant(B, size)
            folder = self.door.sealed.opened_dir(A)
            for change in (lambda: (folder / "config.json").write_text("[]"), lambda: (folder / "config.json").unlink(), lambda: shutil.rmtree(folder)):
                at = self.door.sealed.opened(A)["openedAt"]
                time.sleep(0.05)  # a file's time is kept a few milliseconds coarse
                change()
                again = self.grant(A, size)
                self.assertEqual(again["state"], "opened", again)
                self.assertGreater(again["openedAt"], at)
                self.assertEqual((folder / "config.json").read_text(), "{}")
                # What was left of it made the room: no other model was closed.
                self.assertEqual(self.door.sealed.opened(B)["state"], "opened")
            at = self.door.sealed.opened(A)["openedAt"]
            self.assertEqual(self.grant(A, size)["openedAt"], at)
            # Never under a job that reads it: that job ends first.
            time.sleep(0.05)
            (folder / "config.json").write_text("[]")
            with mock.patch.object(self.door.jobs, "reads", side_effect=lambda m: "j_running" if m == A else None), self.assertRaises(AssertionError) as refused:
                self.grant(A, size)
            self.assertIn("its files were changed since it was opened: load it again once that ends", str(refused.exception))
            self.assertEqual((folder / "config.json").read_text(), "[]")


class FullModelTests(Case):
    """A model trained in full, saved at 32 bits, that a confidential
    machine's memory would not hold."""

    def test_one_too_large_for_a_confidential_machines_memory_is_kept_at_16_bits(self):
        states, put = [], self.door.jobs._set
        self.door.jobs._set = lambda job_id, **fields: (states.append((fields.get("state"), fields.get("phase"))), put(job_id, **fields))[1]
        with mock.patch("door.jobs.OPENED_MAX", (1 << 30) + 10):
            job = self.job(None, {"method": "full"})
        out = self.output(job)
        self.assertEqual(job["state"], "done", job)
        # Trained already while it is written again: a restart meanwhile
        # finds it done, never a failed job.
        self.assertIn(("sealing", "keeping the trained model at 16 bits"), states)
        tensors = read_tensors(out / "model.safetensors")
        self.assertEqual(tensors["a.weight"], ("BF16", [len(VALUES)], b"".join(struct.pack("<H", bf16(v)) for v in VALUES)))
        self.assertEqual(json.loads((out / "model.json").read_text())["method"], "full", "its record stays")
        self.assertEqual((out / "additional_chat_templates" / "tool_use.jinja").read_text(), "with tools")
        self.assertFalse((out.parent / "weights").exists())
        log = self.call("GET", f"/jobs/{job['id']}/logs?from=0&max=9999")[1]["text"]
        self.assertIn("the trained model is kept at 16 bits", log)
        s, _ = self.serve(job["id"])
        self.assertEqual((s["state"], s["method"]), ("ready", "full"))

    def test_one_that_fits_stays_at_32_bits_and_a_copy_that_fails_leaves_it_whole(self):
        self.assertEqual(read_tensors(self.output(self.job(None, {"method": "full"})) / "model.safetensors")["a.weight"][0], "F32")
        os.environ["KEEPER_FAILS"] = "1"
        with mock.patch("door.jobs.OPENED_MAX", (1 << 30) + 10):
            job = self.job(None, {"method": "full"})
        self.assertEqual(job["state"], "done", "a trained model is never lost to its copy")
        self.assertEqual(read_tensors(self.output(job) / "model.safetensors")["a.weight"], ("F32", [len(VALUES)], F32))
        self.assertIn("the trained model stays as it was saved", self.call("GET", f"/jobs/{job['id']}/logs?from=0&max=9999")[1]["text"])
        # An adapter is never rewritten.
        with mock.patch("door.jobs.OPENED_MAX", 0):
            self.assertEqual((self.output(self.job(None)) / "adapter_model.safetensors").read_bytes(), b"adapter")

    def test_a_memory_too_small_for_a_model_is_said_as_memory_never_as_a_disk(self):
        from door.seal import SealError

        sealed = self.door.sealed
        sealed.opened_files = Path("/dev/shm/agentgates-opened")
        for free, words in ((34.3e9, "A plain machine opens it on its disk"), (10e9, "A plain machine opens it on its disk")):
            with mock.patch("door.sealed.shutil.disk_usage", return_value=mock.Mock(free=int(free), total=34_359_738_368)), self.assertRaises(SealError) as err:
                sealed._room_or_words(59_100_000_000)
            self.assertIn("this machine opens models in its memory", str(err.exception))
            self.assertIn(words, str(err.exception))
        with mock.patch("door.sealed.shutil.disk_usage", return_value=mock.Mock(free=int(10e9), total=34_359_738_368)), self.assertRaises(SealError) as err:
            sealed._room_or_words(16_000_000_000)
        self.assertIn("holds the rest: load it again once that ends", str(err.exception))
        with mock.patch("door.sealed.shutil.disk_usage", return_value=mock.Mock(free=int(34e9), total=34_359_738_368)):
            sealed._room_or_words(16_000_000_000)


class RentTests(Case):
    def test_it_is_served_to_renters_from_safetensors_with_its_base_models_tokenizer(self):
        self.trained_in_full()
        self.opened(B, copy=self.output(self.job(A)))
        self.door.serving.rent = True
        s, spec = self.serve(B)
        self.assertEqual((spec["safetensors_only"], spec["tokenizer_from_base"], spec["base"]["id"]), (True, True, "toy-1b"))
        self.assertEqual(spec["weights"], str(self.door.sealed.opened_dir(B) / "weights"))
        self.call("DELETE", "/serve")
        # The model under one an older image trained is held to the same rule.
        self.opened(C, {"adapter_config.json": {"base_model_name_or_path": f"/x/{A}"}, "adapter_model.safetensors": b"a", "model.json": {"method": "lora", "base": {"id": "toy-1b"}}})
        (self.door.sealed.opened_dir(A) / "extra.py").write_text("print()")
        status, body = self.post("/serve", {"model": C})
        self.assertEqual((status, body["code"]), (409, "rent_files"), body)


if __name__ == "__main__":
    unittest.main()
