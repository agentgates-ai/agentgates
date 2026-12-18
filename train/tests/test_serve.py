"""Serving a model to its owner (door/serving.py, door/toolcalls.py): Python's
standard library alone, a stand-in serving process in place of the model.

    python3 -I tests/test_serve.py
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import select
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from door import agauth, toolcalls as T  # noqa: E402
from door.server import Door, serve  # noqa: E402
from door.serving import Serving  # noqa: E402
from test_door import FAKE_TRAINER, OWNER, OWNER_KEY, Downloader, fake_catalog  # noqa: E402

os.environ["TRAIN_DIR"] = str(HERE.parent)

# The serving process's stand-in: it speaks the door's JSON lines and reads
# its answers with the real reader (toolcalls.py), as server/serve.py does.
FAKE_SERVER = r'''
import json, os, sys, time
sys.path.insert(0, os.environ["TRAIN_DIR"])
from door import toolcalls as T
spec = json.load(open(sys.argv[1]))
mode = os.environ.get("FAKE_SERVE", "")
print("[serve] loading " + spec["model"], file=sys.stderr, flush=True)
if mode == "fail":
    print("[serve] not loaded: RuntimeError: a stand-in failure in " + spec["path"], file=sys.stderr, flush=True)
    print(json.dumps({"failed": "RuntimeError: a stand-in failure in " + spec["path"]}), flush=True)
    sys.exit(1)
if mode == "env":
    seen = "HF_HUB_OFFLINE=" + os.environ.get("HF_HUB_OFFLINE", "") + " USE_HUB_KERNELS=" + os.environ.get("USE_HUB_KERNELS", "")
    print(json.dumps({"failed": "env " + seen}), flush=True)
    sys.exit(1)
if mode == "slow_load":
    time.sleep(3)
print(json.dumps({"ready": True, "device": "cpu", "memoryGb": None, "context": 4096}), flush=True)
# The door's lines are read on a thread of their own, as server/serve.py
# reads them: a stop ({"cancel": id}) reaches a chat while it is answered.
import queue, threading
chats, stops = queue.Queue(), set()
def read():
    for raw in sys.stdin:
        msg = json.loads(raw)
        if set(msg) == {"cancel"}:
            stops.add(msg["cancel"])
            print("[serve] a stop came", file=sys.stderr, flush=True)
        else:
            chats.put(msg)
    chats.put(None)
threading.Thread(target=read, daemon=True).start()
while True:
    req = chats.get()
    if req is None:
        break
    print("[serve] a chat begun", file=sys.stderr, flush=True)
    if mode == "die":
        print("[serve] loaded " + spec["model"] + " and then a stand-in crash", file=sys.stderr, flush=True)
        sys.exit(3)
    if mode == "slow_answer":
        time.sleep(5)
    last = req["messages"][-1]["content"]
    # A long answer: 30 seconds, or until a stop comes.
    if last.startswith("[long]"):
        end = time.time() + 30
        while time.time() < end and req["id"] not in stops:
            time.sleep(0.05)
        if req["id"] in stops:
            print(json.dumps({"id": req["id"], "ok": False, "code": "cancelled", "error": "its caller left, so the answer was stopped"}), flush=True)
            continue
    if "too long" in last:
        print(json.dumps({"id": req["id"], "ok": False, "code": "too_long", "error": "the chat is 9000 tokens and asks for up to 1024 more: this model reads 4096 at most"}), flush=True)
        continue
    if req.get("tools"):
        text = 'Thinking aloud.\n<tool_call>\n{"name": "wait", "arguments": {"reason": "adapter ' + str(req["adapter"]) + '"}}\n</tool_call>'
    else:
        text = "plain words: " + last
    read = T.read_answer(text, req.get("tools") or [], False)
    msg = {"role": "assistant", "content": read["content"] or None}
    if read["tool_calls"]:
        msg["tool_calls"] = read["tool_calls"]
    print(json.dumps({"id": req["id"], "ok": True, "message": msg, "finish_reason": "tool_calls" if read["tool_calls"] else "stop",
                      "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}, "seconds": req.get("max_seconds")}), flush=True)
'''

def read_answer(conn: socket.socket) -> tuple[int, dict]:
    """The door's answer on a connection of the test's own."""
    res = http.client.HTTPResponse(conn)
    res.begin()
    return res.status, json.loads(res.read())


ROWS = b'{"prompt":"a","completion":"b"}\n'
WAIT = {"type": "function", "function": {"name": "wait", "description": "Nothing to do now.", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}}
OPEN = {"type": "function", "function": {"name": "open_position", "description": "Open a position.", "parameters": {"type": "object", "properties": {
    "market": {"type": "string"}, "side": {"type": "string", "enum": ["long", "short"]}, "margin_usd": {"type": "number"}, "leverage": {"type": "integer"},
    "stop_loss": {"type": "number"}, "reduce": {"type": "boolean"}, "sides": {"type": "object"}, "reason": {"type": "string"}}}}}


class ServeCase(unittest.TestCase):
    def setUp(self):
        os.environ.pop("FAKE_SERVE", None)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        catalog, files = fake_catalog(self.root)
        trainer_py = self.root / "fake_trainer.py"
        trainer_py.write_text(FAKE_TRAINER)
        server_py = self.root / "fake_server.py"
        server_py.write_text(FAKE_SERVER)
        self.catalog, self.files = catalog, files
        self.server_cmd = [sys.executable, str(server_py)]
        self.door = Door(owner=OWNER, data_root=self.root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test",
                         gpus=[{"name": "NVIDIA H200", "memoryGb": 141}], trainer=[sys.executable, str(trainer_py)],
                         downloader=Downloader(files), server=self.server_cmd)
        self.server = serve(self.door, 0, "127.0.0.1")
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        try:
            self.door.serving.stop()
        except Exception:
            pass
        for job_id in list(self.door.jobs.running):
            try:
                self.door.jobs.stop(job_id)
            except Exception:
                pass
        self.server.shutdown()
        self.server.server_close()
        os.environ.pop("FAKE_SERVE", None)
        time.sleep(0.05)
        self.tmp.cleanup()

    def call(self, method: str, path: str, body: bytes | None = None, key: int | None = OWNER_KEY):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        if key is not None:
            headers["X-Wallet-Auth"] = agauth.header_for(key, method, path, int(time.time()))
        conn.request(method, path, body=body, headers=headers)
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return res.status, json.loads(data) if data else None

    def post(self, path: str, obj, key: int | None = OWNER_KEY):
        body = json.dumps(obj).encode()
        return self.call("POST", f"{path}?sha256={hashlib.sha256(body).hexdigest()}", body, key)

    def chat(self, obj, key: int | None = OWNER_KEY):
        return self.post("/v1/chat/completions", obj, key)

    def serving(self) -> dict:
        return self.call("GET", "/serve")[1]["serving"]

    def open_chat(self, obj, key: int = OWNER_KEY, wrap=None) -> socket.socket:
        """A chat sent on a connection of the test's own, left open: the test
        ends it as a caller that leaves would. `wrap`: makes it https."""
        body = json.dumps(obj).encode()
        path = f"/v1/chat/completions?sha256={hashlib.sha256(body).hexdigest()}"
        auth = agauth.header_for(key, "POST", path, int(time.time()))
        conn = socket.create_connection(("127.0.0.1", self.port), timeout=30)
        if wrap is not None:
            conn = wrap(conn)
        conn.sendall(f"POST {path} HTTP/1.1\r\nHost: door\r\nContent-Length: {len(body)}\r\nX-Wallet-Auth: {auth}\r\n\r\n".encode() + body)
        return conn

    def log_count(self, words: str) -> int:
        return self.call("GET", "/serve/logs?from=0&max=1000000")[1]["text"].count(words)

    def wait_until(self, test, timeout: float = 10.0, what: str = "it"):
        end = time.time() + timeout
        while time.time() < end:
            got = test()
            if got:
                return got
            time.sleep(0.05)
        self.fail(f"{what} did not happen in {timeout} s")

    def wait_serving(self, states=("ready", "failed", "stopped"), timeout: float = 60.0) -> dict:
        end = time.time() + timeout
        while time.time() < end:
            s = self.serving()
            if s and s["state"] in states:
                return s
            time.sleep(0.1)
        self.fail(f"serving never reached {states}: {self.serving()}")

    def done_job(self, adapter: bool = True) -> str:
        self.call("PUT", f"/files/train.jsonl?sha256={hashlib.sha256(ROWS).hexdigest()}", ROWS)
        status, body = self.post("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual(status, 201, body)
        job_id = body["job"]["id"]
        # A slow machine (the image's build) takes its time: the job must end
        # done before it is served, or the test says so (it failed once with
        # "serving never reached", a serve refused while the job still ran).
        end = time.time() + 120
        while time.time() < end and self.call("GET", f"/jobs/{job_id}")[1]["job"]["state"] not in ("done", "failed", "stopped"):
            time.sleep(0.1)
        self.assertEqual(self.call("GET", f"/jobs/{job_id}")[1]["job"]["state"], "done", "the job a model is served from ended done")
        out = self.root / "data" / "jobs" / job_id / "output"
        if adapter:
            (out / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "base_model_name_or_path": "/data/models/toy-1b"}))
            (out / "model.json").write_text(json.dumps({"method": "lora", "base": {"id": "toy-1b"}, "goal": "imitate"}))
        return job_id


class ServeTests(ServeCase):
    def test_a_base_model_is_served_to_its_owner_and_answers_with_its_tool_calls(self):
        status, body = self.post("/serve", {"model": "toy-1b"})
        self.assertEqual(status, 202, body)
        self.assertIn(body["serving"]["state"], ("fetching", "loading"))
        s = self.wait_serving()
        self.assertEqual((s["state"], s["method"], s["device"]), ("ready", "base", "cpu"), s)
        self.assertTrue(self.door.models.ready("toy-1b"))
        status, answer = self.chat({"messages": [{"role": "system", "content": "You trade BTC."}, {"role": "user", "content": "BTC is flat."}], "tools": [WAIT], "max_tokens": 64})
        self.assertEqual(status, 200, answer)
        message = answer["choices"][0]["message"]
        self.assertEqual(answer["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(message["content"], "Thinking aloud.")
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "wait")
        self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]), {"reason": "adapter True"})
        self.assertEqual((answer["model"], answer["usage"]["prompt_tokens"], answer["usage"]["completion_tokens"]), ("toy-1b", 11, 5))
        # Every answer goes with its own limit in time: it ends there as "length".
        self.assertEqual(answer["seconds"], 540)
        status, answer = self.chat({"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(answer["choices"][0]["message"]["content"], "plain words: hello")
        s = self.serving()
        self.assertEqual((s["answered"], s["tokensIn"], s["tokensOut"]), (2, 22, 10))
        # The open health check says the state, never what is served.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/health")
        health = json.loads(conn.getresponse().read())
        conn.close()
        self.assertEqual(health["serve"], {"state": "ready"})
        self.assertEqual(self.call("GET", "/status")[1]["serving"]["model"], "toy-1b")
        # Only the owner asks it anything.
        self.assertEqual(self.chat({"messages": [{"role": "user", "content": "hi"}]}, key=None)[0], 401)
        self.assertEqual(self.chat({"messages": [{"role": "user", "content": "hi"}]}, key=int("33" * 32, 16))[1]["code"], "not_owner")
        status, body = self.call("DELETE", "/serve")
        self.assertEqual((status, body["serving"]["state"], body["serving"]["by"]), (200, "stopped", "owner"))
        status, body = self.chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((status, body["code"]), (409, "not_serving"))
        self.assertIn("loading toy-1b", self.call("GET", "/serve/logs")[1]["text"])

    def test_the_same_model_asked_again_is_the_same_serving(self):
        self.post("/serve", {"model": "toy-1b"})
        first = self.wait_serving()
        status, body = self.post("/serve", {"model": "toy-1b"})
        self.assertEqual((status, body["serving"]["startedAt"]), (202, first["startedAt"]))
        status, body = self.post("/serve", {"model": "toy-1b", "thinking": True})
        self.assertEqual((status, body["code"]), (409, "serving"))

    def test_a_machine_trains_or_serves_one_at_a_time(self):
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        self.call("PUT", f"/files/train.jsonl?sha256={hashlib.sha256(ROWS).hexdigest()}", ROWS)
        status, body = self.post("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual((status, body["code"]), (409, "serving"))
        self.assertIn("one at a time", body["error"])
        self.call("DELETE", "/serve")
        status, body = self.post("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"max_steps": 9}})
        self.assertEqual(status, 201, body)
        job_id = body["job"]["id"]
        end = time.time() + 10
        while time.time() < end and self.call("GET", f"/jobs/{job_id}")[1]["job"]["state"] != "training":
            time.sleep(0.05)
        status, body = self.post("/serve", {"model": "toy-1b"})
        self.assertEqual((status, body["code"]), (409, "busy"))
        self.call("POST", f"/jobs/{job_id}/stop", b"")

    def test_a_done_jobs_adapter_is_served_on_its_base_and_answers_as_its_base_too(self):
        job_id = self.done_job()
        status, body = self.post("/serve", {"model": job_id})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        self.assertEqual((s["state"], s["kind"], s["method"], s["base"]), ("ready", "job", "lora", "toy-1b"), s)
        spec = json.loads((self.root / "data" / "door" / "serve-spec.json").read_text())
        self.assertEqual(spec["method"], "lora")
        self.assertTrue(spec["path"].endswith(f"{job_id}/output"))
        self.assertTrue(spec["base"]["path"].endswith("models/toy-1b"))
        trained = self.chat({"model": job_id, "messages": [{"role": "user", "content": "BTC?"}], "tools": [WAIT]})[1]
        base = self.chat({"model": "toy-1b", "messages": [{"role": "user", "content": "BTC?"}], "tools": [WAIT]})[1]
        self.assertEqual(json.loads(trained["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])["reason"], "adapter True")
        self.assertEqual(json.loads(base["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])["reason"], "adapter False")
        self.assertEqual((trained["model"], base["model"]), (job_id, "toy-1b"))
        status, body = self.chat({"model": "qwen3-32b", "messages": [{"role": "user", "content": "BTC?"}]})
        self.assertEqual((status, body["code"]), (409, "not_served"))
        status, body = self.call("DELETE", f"/jobs/{job_id}/outputs")
        self.assertEqual((status, body["code"]), (409, "serving"))

    def test_what_cannot_be_served_is_refused_in_words(self):
        status, body = self.post("/serve", {"model": "m_" + "0" * 20})
        self.assertEqual((status, body["code"]), (409, "not_opened"))
        self.assertIn("agentgates train load", body["error"])
        status, body = self.post("/serve", {"model": "gpt-9"})
        self.assertEqual((status, body["code"]), (404, "unknown_model"))
        self.assertIn("toy-1b", body["error"])
        self.assertEqual(self.post("/serve", {"model": "toy-1b", "thinking": "yes"})[1]["code"], "bad_serve")
        self.assertEqual(self.post("/serve", {})[1]["code"], "model_required")
        # A done job whose output is no model this machine can load.
        job_id = self.done_job(adapter=False)
        status, body = self.post("/serve", {"model": job_id})
        self.assertEqual((status, body["code"]), (409, "no_model"))
        self.call("DELETE", f"/jobs/{job_id}/outputs")
        status, body = self.post("/serve", {"model": job_id})
        self.assertEqual((status, body["code"]), (409, "output_deleted"))

    def test_a_chat_is_checked_before_the_model_reads_it(self):
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        bad = [
            ({"messages": [{"role": "user", "content": "hi"}], "stream": True}, "no_stream"),
            ({"messages": [{"role": "system", "content": "only rules"}]}, "bad_chat"),
            ({"messages": [{"role": "user", "content": "a"}, {"role": "system", "content": "late"}]}, "bad_chat"),
            ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "text_only"),
            ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}, "bad_chat"),
            ({"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "no spaces"}}]}, "bad_tool"),
            ({"messages": [{"role": "user", "content": "hi"}], "temperature": 3}, "bad_chat"),
            ({"messages": []}, "bad_chat"),
        ]
        for body, code in bad:
            status, answer = self.chat(body)
            self.assertEqual((status, answer["code"]), (400, code), body)
        status, answer = self.chat({"messages": [{"role": "user", "content": "this is too long"}]})
        self.assertEqual((status, answer["code"]), (400, "too_long"))
        self.assertIn("4096", answer["error"])
        # The model is still served after a refused chat.
        self.assertEqual(self.chat({"messages": [{"role": "user", "content": [{"type": "text", "text": "parts"}]}]})[1]["choices"][0]["message"]["content"], "plain words: parts")

    def test_a_model_that_does_not_load_says_why(self):
        os.environ["FAKE_SERVE"] = "fail"
        self.post("/serve", {"model": "toy-1b"})
        s = self.wait_serving()
        self.assertEqual(s["state"], "failed")
        self.assertIn("a stand-in failure", s["why"])
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/health")
        health = json.loads(conn.getresponse().read())
        conn.close()
        # The open health check says a fixed code, never the words, which name the model's folder.
        self.assertEqual(health["serve"], {"state": "failed", "code": "load_failed"})
        self.assertIn("a stand-in failure", s["why"])
        # A failed serving takes no chat, and does not hold the machine.
        self.assertEqual(self.chat({"messages": [{"role": "user", "content": "hi"}]})[1]["code"], "not_serving")
        self.assertIsNone(self.door.serving.busy())

    def test_a_model_is_served_offline_with_no_kernels_from_hugging_face(self):
        # The serving process loads its model with transformers' GPU kernels
        # off: offline their download fails and no model loads (2026-12-16).
        os.environ["FAKE_SERVE"] = "env"
        self.post("/serve", {"model": "toy-1b"})
        s = self.wait_serving()
        self.assertEqual(s["state"], "failed")
        self.assertIn("env HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0", s["why"])

    def test_the_serving_process_ending_is_said(self):
        os.environ["FAKE_SERVE"] = "die"
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        status, body = self.chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((status, body["code"]), (502, "serve_failed"))
        self.assertIn("a stand-in crash", body["error"])
        s = self.wait_serving(states=("failed",))
        self.assertIn("ended", s["why"])

    def test_a_restart_ends_what_was_served_and_the_owners_stop_after_it_is_theirs(self):
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        again = Serving(self.root / "data", self.door.models, self.door.jobs, self.door.sealed, gpus=self.door.gpus, gate=threading.Lock(), worker=self.server_cmd)
        s = again.state()
        self.assertEqual((s["state"], s["by"]), ("stopped", "restart"))
        self.assertIn("serve it again", s["why"])
        # The owner stops it after the restart: theirs, so nothing serves it again by itself.
        s = again.stop()
        self.assertEqual((s["state"], s["by"]), ("stopped", "owner"))

    def test_a_stop_while_it_loads_stays_a_stop_and_frees_the_machine(self):
        os.environ["FAKE_SERVE"] = "slow_load"
        self.post("/serve", {"model": "toy-1b"})
        end = time.time() + 10
        while time.time() < end and self.serving()["state"] != "loading":
            time.sleep(0.05)
        status, body = self.call("DELETE", "/serve")
        self.assertEqual((status, body["serving"]["state"], body["serving"]["by"]), (200, "stopped", "owner"))
        time.sleep(4)  # past the stand-in's "ready"
        self.assertEqual(self.serving()["state"], "stopped")
        self.assertIsNone(self.door.serving.busy())
        self.assertIsNone(self.door.serving.proc)

    def test_a_hung_answer_ends_the_process_and_says_so_not_another_reason(self):
        from door import serving as SV
        os.environ["FAKE_SERVE"] = "slow_answer"
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        was = SV.ANSWER_TIMEOUT_S
        SV.ANSWER_TIMEOUT_S = 1
        try:
            status, body = self.chat({"messages": [{"role": "user", "content": "hi"}]})
        finally:
            SV.ANSWER_TIMEOUT_S = was
        self.assertEqual((status, body["code"]), (504, "too_slow"))
        time.sleep(0.5)
        s = self.serving()
        self.assertEqual((s["state"], s["code"]), ("failed", "too_slow"))
        self.assertIn("took over", s["why"])

    def test_the_process_that_ends_is_a_code_on_the_open_health_check(self):
        os.environ["FAKE_SERVE"] = "die"
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        self.chat({"messages": [{"role": "user", "content": "hi"}]})
        s = self.wait_serving(states=("failed",))
        self.assertEqual(s["code"], "process_ended")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/health")
        raw = conn.getresponse().read().decode()
        conn.close()
        self.assertEqual(json.loads(raw)["serve"], {"state": "failed", "code": "process_ended"})
        self.assertNotIn("toy-1b", raw)


    def test_a_jobs_checkpoints_and_hash_marks_never_keep_it_from_renters(self):
        # The second model's review of session 18, finding 6: no loader that
        # serves reads a checkpoint's folder or the door's own hash marks.
        job = self.done_job()
        # Read as a machine that serves renters reads what it serves.
        self.door.serving.rent = True
        out = self.root / "data" / "jobs" / job / "output"
        (out / "adapter_model.safetensors").write_bytes(b"\x00" * 64)
        (out / "checkpoint-60").mkdir()
        (out / "checkpoint-60" / "optimizer.pt").write_bytes(b"pickle")
        (out / "checkpoint-60" / "adapter_model.safetensors").write_bytes(b"\x00" * 64)
        (out / ".adapter_model.safetensors.sha256").write_text("ab" * 32)
        status, body = self.post("/serve", {"model": job})
        self.assertEqual(status, 202, body)
        self.assertEqual(self.wait_serving()["state"], "ready")
        self.call("DELETE", "/serve")
        # A pickle where a loader reads is still refused.
        (out / "adapter_model.bin").write_bytes(b"pickle")
        status, body = self.post("/serve", {"model": job})
        self.assertEqual((status, body["code"]), (409, "rent_files"))
        self.assertIn("adapter_model.bin", body["error"])
        self.assertNotIn("checkpoint-60", body["error"])


class ToolCallTests(unittest.TestCase):
    def test_the_json_form_reads_its_calls_and_keeps_its_words(self):
        text = 'BTC is flat, so wait.\n<tool_call>\n{"name": "wait", "arguments": {"reason": "flat"}}\n</tool_call>\n<tool_call>\n{"name": "open_position", "arguments": "{\\"market\\": \\"ETH\\"}"}\n</tool_call>'
        read = T.read_answer(text, [WAIT, OPEN])
        self.assertEqual(read["content"], "BTC is flat, so wait.")
        self.assertEqual([c["function"]["name"] for c in read["tool_calls"]], ["wait", "open_position"])
        self.assertEqual(json.loads(read["tool_calls"][1]["function"]["arguments"]), {"market": "ETH"})
        self.assertTrue(all(c["id"].startswith("call_") for c in read["tool_calls"]))
        self.assertFalse(read["unfinished"])

    def test_a_call_that_names_nothing_stays_in_the_words_and_a_cut_call_is_no_call(self):
        read = T.read_answer('<tool_call>\n{"name": "wait", "arguments": {"reason": \n</tool_call>', [WAIT])
        self.assertEqual(read["tool_calls"], [])
        self.assertIn("<tool_call>", read["content"])
        read = T.read_answer('I will wait.\n<tool_call>\n{"name": "wait", "argu', [WAIT])
        self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), ("I will wait.", [], True))

    def test_the_xml_form_reads_each_value_by_its_type(self):
        text = ("Short ETH.\n\n<tool_call>\n<function=open_position>\n<parameter=market>\nETH\n</parameter>\n<parameter=side>\nshort\n</parameter>\n"
                "<parameter=margin_usd>\n20.5\n</parameter>\n<parameter=leverage>\n3\n</parameter>\n<parameter=stop_loss>\n4100\n</parameter>\n"
                "<parameter=reduce>\nfalse\n</parameter>\n<parameter=sides>\n{\"ETH\": \"short\"}\n</parameter>\n"
                "<parameter=reason>\nThe figure came hot.\nFunding is crowded long.\n</parameter>\n</function>\n</tool_call>")
        read = T.read_answer(text, [OPEN])
        self.assertEqual(read["content"], "Short ETH.")
        args = json.loads(read["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {"market": "ETH", "side": "short", "margin_usd": 20.5, "leverage": 3, "stop_loss": 4100, "reduce": False,
                                "sides": {"ETH": "short"}, "reason": "The figure came hot.\nFunding is crowded long."})

    def test_the_xml_form_without_its_wrapper_and_without_a_schema(self):
        read = T.read_answer("<function=wait>\n<parameter=reason>\nnothing new\n</parameter>\n<parameter=minutes>\n15\n</parameter>\n</function>", [WAIT])
        self.assertEqual(json.loads(read["tool_calls"][0]["function"]["arguments"]), {"reason": "nothing new", "minutes": 15})
        self.assertEqual(T.typed("01", {"type": "string"}), "01")
        self.assertEqual(T.typed("BTC", None), "BTC")
        self.assertEqual(T.typed("true", None), True)
        self.assertEqual(T.typed("nan", {"type": "number"}), "nan")

    def test_a_call_straight_after_thinking_with_no_close_is_read(self):
        read = T.read_answer("BTC broke out on volume.\n<tool_call>\n<function=wait>\n<parameter=reason>\nno edge\n</parameter>\n</function>\n</tool_call>", [WAIT], opened=True)
        self.assertEqual(read["reasoning"], "BTC broke out on volume.")
        self.assertEqual(json.loads(read["tool_calls"][0]["function"]["arguments"]), {"reason": "no edge"})
        self.assertFalse(read["cut_in_thinking"])
        read = T.read_answer("<think>\nquick\n<tool_call>\n{\"name\": \"wait\", \"arguments\": {\"reason\": \"x\"}}\n</tool_call>", [WAIT])
        self.assertEqual((read["reasoning"], len(read["tool_calls"])), ("quick", 1))

    def test_an_unclosed_parameter_never_swallows_the_next_and_numbers_are_read_as_written(self):
        read = T.read_answer("<tool_call>\n<function=open_position>\n<parameter=market>\nBTC\n<parameter=side>\nshort\n</parameter>\n<parameter=margin_usd>\n$20\n</parameter>\n</function>\n</tool_call>", [OPEN])
        self.assertEqual(json.loads(read["tool_calls"][0]["function"]["arguments"]), {"market": "BTC", "side": "short", "margin_usd": 20})
        self.assertEqual([T.typed("50%", {"type": "number"}), T.typed("1,000", {"type": "integer"}), T.typed("1,5", {"type": "number"}), T.typed("12.5 %", {"type": "number"})], [50, 1000, "1,5", 12.5])

    def test_thinking_is_never_the_answer(self):
        read = T.read_answer("BTC broke out.\nI should open.\n</think>\n\nI open BTC.", [], opened=True)
        self.assertEqual((read["reasoning"], read["content"]), ("BTC broke out.\nI should open.", "I open BTC."))
        read = T.read_answer("still thinking about the figure", [], opened=True)
        self.assertEqual((read["reasoning"], read["content"], read["cut_in_thinking"]), ("still thinking about the figure", "", True))
        read = T.read_answer("<think>\nquick look\n</think>\n\n<tool_call>\n{\"name\": \"wait\", \"arguments\": {\"reason\": \"quiet\"}}\n</tool_call>", [WAIT])
        self.assertEqual((read["reasoning"], read["content"], len(read["tool_calls"])), ("quick look", "", 1))
        self.assertEqual(T.read_answer("no tags at all", [])["reasoning"], None)

    def test_messages_go_to_the_template_with_their_arguments_as_objects(self):
        out = T.template_messages([
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "wait", "arguments": "{\"reason\": \"x\"}"}},
                                                                   {"id": "c2", "type": "function", "function": {"name": "wait", "arguments": "not json"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ])
        self.assertEqual(out[1]["content"], "")
        self.assertEqual(out[1]["tool_calls"][0]["function"]["arguments"], {"reason": "x"})
        self.assertEqual(out[1]["tool_calls"][1]["function"]["arguments"], {"arguments": "not json"})
        # Each call's id, and its answer's, as nine letters and digits, the
        # same id the same nine (Mistral's templates refuse any other length).
        ids = [c.get("id") for c in out[1]["tool_calls"]]
        self.assertTrue(all(len(i) == 9 and i.isalnum() for i in ids) and ids[0] != ids[1], ids)
        self.assertEqual(out[2], {"role": "tool", "content": "ok", "tool_call_id": ids[0]})
        self.assertEqual(T.call_id9("call00001"), "call00001", "an id of that shape stays")
        self.assertEqual(T.call_id9("call_" + "ab" * 12), T.call_id9("call_" + "ab" * 12))
        self.assertNotIn("id", T.template_messages([{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "wait", "arguments": {}}}]}])[0]["tool_calls"][0])

    def test_a_base_is_asked_by_name_only_under_an_adapter(self):
        msgs = {"messages": [{"role": "user", "content": "hi"}]}
        lora = {"model": "m_" + "1" * 20, "method": "lora", "base": "qwen3-4b"}
        self.assertEqual(T.check_chat({**msgs, "model": "qwen3-4b"}, lora)["adapter"], False)
        self.assertEqual(T.check_chat(msgs, lora)["adapter"], True)
        with self.assertRaises(T.ChatError) as e:
            T.check_chat({**msgs, "model": "qwen3-4b"}, {"model": "m_" + "1" * 20, "method": "full", "base": "qwen3-4b"})
        self.assertEqual(e.exception.code, "not_served")
        req = T.check_chat({**msgs, "tools": [WAIT], "tool_choice": "none", "max_completion_tokens": 77, "temperature": 0, "seed": 3, "thinking": True}, lora)
        self.assertEqual((req["tools"], req["max_tokens"], req["temperature"], req["seed"], req["thinking"]), (None, 77, 0.0, 3, True))


# Agentgates' AI door, as a machine that serves renters names it.
DOOR_KEY = int("44" * 32, 16)
DOOR = agauth.evm_address_of(DOOR_KEY)


class RentCase(ServeCase):
    """A machine whose setup names the AI door: it serves renters."""

    def setUp(self):
        super().setUp()
        self.server.shutdown()
        self.server.server_close()
        # It trains too (Carlos 2026-12-16), with the same stand-in trainer.
        self.door = Door(owner=OWNER, data_root=self.root / "data2", catalog=self.catalog, api="http://127.0.0.1:9", version="test",
                         gpus=[{"name": "NVIDIA H200", "memoryGb": 141}], trainer=[sys.executable, str(self.root / "fake_trainer.py")],
                         downloader=Downloader(self.files), server=self.server_cmd, rent_door=DOOR)
        self.server = serve(self.door, 0, "127.0.0.1")
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


class RentTests(RentCase):
    def test_the_ai_door_asks_the_served_model_and_renters_are_counted_apart(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/health")
        health = json.loads(conn.getresponse().read())
        conn.close()
        self.assertTrue(health["rent"])
        self.assertEqual(self.call("GET", "/status")[1]["rent"], {"door": DOOR.lower()})
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        status, answer = self.chat({"model": "toy-1b", "messages": [{"role": "user", "content": "BTC is flat."}], "tools": [WAIT]}, key=DOOR_KEY)
        self.assertEqual(status, 200, answer)
        self.assertEqual(answer["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "wait")
        status, answer = self.chat({"messages": [{"role": "user", "content": "mine"}]})
        self.assertEqual(status, 200, answer)
        s = self.call("GET", "/serve", key=DOOR_KEY)[1]["serving"]
        self.assertEqual((s["answered"], s["rentAnswered"], s["rentTokensIn"], s["rentTokensOut"]), (2, 1, 11, 5))
        self.assertEqual(s["model"], "toy-1b")

    def test_the_ai_door_does_nothing_else_and_nobody_else_asks(self):
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        for method, path in (("GET", "/status"), ("GET", "/serve/logs"), ("GET", "/key"), ("GET", "/models"), ("DELETE", "/serve")):
            status, body = self.call(method, path, key=DOOR_KEY)
            self.assertEqual((status, body["code"]), (403, "not_owner"), (method, path))
        status, body = self.post("/serve", {"model": "toy-1b"}, key=DOOR_KEY)
        self.assertEqual((status, body["code"]), (403, "not_owner"))
        status, body = self.chat({"messages": [{"role": "user", "content": "hi"}]}, key=int("33" * 32, 16))
        self.assertEqual((status, body["code"]), (403, "not_owner"))
        self.assertEqual(self.serving()["state"], "ready")

    def test_a_machine_that_serves_renters_also_trains(self):
        # Carlos 2026-12-16, on a machine bought for one or the other: "users
        # should be able to use it for whatever they want". It takes rows, a
        # data grant and a preset's job, and its owner's own code passes the
        # check (once it runs, the machine answers no renters: below).
        status, body = self.call("PUT", f"/files/train.jsonl?sha256={hashlib.sha256(ROWS).hexdigest()}", ROWS)
        self.assertEqual(status, 201, body)
        status, body = self.post("/jobs/check", {"goal": "code", "code": {"run": "true"}})
        self.assertEqual(status, 200, body)
        self.assertEqual(self.post("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})[0], 200)
        status, body = self.post("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual(status, 201, body)
        end = time.time() + 20
        while time.time() < end and self.call("GET", f"/jobs/{body['job']['id']}")[1]["job"]["state"] not in ("done", "failed", "stopped"):
            time.sleep(0.1)
        self.assertEqual(self.call("GET", f"/jobs/{body['job']['id']}")[1]["job"]["state"], "done")
        # Then it serves, one at a time: a job waits while a model is served.
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        status, body = self.post("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual((status, body["code"]), (409, "serving"))

    def test_a_training_machine_never_answers_the_ai_door(self):
        # The base class's machine names no AI door.
        door = Door(owner=OWNER, data_root=self.root / "data3", catalog=self.catalog, api="http://127.0.0.1:9", version="test",
                    gpus=[{"name": "NVIDIA H200", "memoryGb": 141}], downloader=Downloader(self.files), server=self.server_cmd)
        self.assertIsNone(door.rent)
        server = serve(door, 0, "127.0.0.1")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port, self.port = self.port, server.server_address[1]
            status, body = self.chat({"messages": [{"role": "user", "content": "hi"}]}, key=DOOR_KEY)
            self.assertEqual((status, body["code"]), (403, "not_owner"))
            self.assertEqual(self.call("GET", "/serve", key=DOOR_KEY)[1]["code"], "not_owner")
            self.port = port
        finally:
            server.shutdown()
            server.server_close()

    def test_a_model_served_to_renters_holds_only_safetensors_and_text(self):
        from door.serving import ServeError, rent_refusal
        folder = self.root / "opened" / "m_00000000000000000001"
        folder.mkdir(parents=True)
        for name in ("adapter_model.safetensors", "adapter_config.json", "model.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "README.md"):
            (folder / name).write_text("{}")
        (folder / "model.json").write_text(json.dumps({"method": "lora"}))
        with self.assertRaises(ServeError) as e:
            self.door.serving._trained("m_00000000000000000001", "opened", folder, None)
        self.assertEqual(e.exception.code, "rent_base")
        (folder / "model.json").write_text(json.dumps({"method": "lora", "base": {"id": "toy-1b"}}))
        (folder / "training_args.bin").write_bytes(b"\x80\x04")
        self.assertIsNone(rent_refusal(folder), "the trainer's record of its settings stays")
        self.assertEqual(self.door.serving._trained("m_00000000000000000001", "opened", folder, None)["method"], "lora")
        for bad in ("adapter_model.bin", "training_args.pt", "rng_state.pth", "x.pkl", "sub/custom_code.py", "sub/training_args.bin"):
            (folder / bad).parent.mkdir(parents=True, exist_ok=True)
            (folder / bad).write_bytes(b"\x80\x04")
            with self.assertRaises(ServeError) as e:
                self.door.serving._trained("m_00000000000000000001", "opened", folder, None)
            self.assertEqual(e.exception.code, "rent_files", bad)
            self.assertIn(bad.split("/")[-1], str(e.exception))
            (folder / bad).unlink()
        (folder / "link.json").symlink_to("/etc/hosts")
        self.assertIn("link.json", rent_refusal(folder))
        # A training machine serves its owner's model as it was.
        (folder / "link.json").unlink()
        (folder / "adapter_model.bin").write_bytes(b"\x80\x04")
        plain = Door(owner=OWNER, data_root=self.root / "data4", catalog=self.catalog, api="http://127.0.0.1:9", version="test",
                     gpus=[{"name": "NVIDIA H200", "memoryGb": 141}], downloader=Downloader(self.files), server=self.server_cmd)
        self.assertEqual(plain.serving._trained("m_00000000000000000001", "opened", folder, None)["method"], "lora")

    def test_what_is_served_has_a_fingerprint_every_answer_names(self):
        self.post("/serve", {"model": "toy-1b"})
        s = self.wait_serving()
        self.assertRegex(s["identity"], r"^[0-9a-f]{64}$")
        self.assertEqual(self.call("GET", "/serve", key=DOOR_KEY)[1]["serving"]["identity"], s["identity"])
        status, answer = self.chat({"model": "toy-1b", "messages": [{"role": "user", "content": "hi"}]}, key=DOOR_KEY)
        self.assertEqual((status, answer["identity"]), (200, s["identity"]))
        spec = json.loads((self.root / "data2" / "door" / "serve-spec.json").read_text())
        self.assertEqual((spec["safetensors_only"], spec["tokenizer_from_base"]), (True, True))
        # The same model served thinking is another fingerprint.
        self.call("DELETE", "/serve")
        self.post("/serve", {"model": "toy-1b", "thinking": True})
        self.assertNotEqual(self.wait_serving()["identity"], s["identity"])

    def test_a_renter_who_leaves_while_the_model_answers_stops_the_answer(self):
        # Train your AI session 14: the AI door ends its connection the moment
        # a renter leaves; the machine stops that answer at its next word and
        # the next chat finds the model free at once.
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        conn = self.open_chat({"model": "toy-1b", "messages": [{"role": "user", "content": "[long] an answer"}]}, key=DOOR_KEY)
        self.wait_until(lambda: self.log_count("a chat begun") == 1, what="the chat's start")
        left_at = time.time()
        conn.close()
        self.wait_until(lambda: self.log_count("a stop came") == 1, timeout=5, what="the stop")
        s = self.wait_until(lambda: (lambda v: v if v.get("rentLeft") == 1 else None)(self.serving()), timeout=5, what="the count")
        self.assertLess(time.time() - left_at, 5, "stopped within seconds, not the answer's 30")
        self.assertEqual((s["left"], s["rentLeft"], s["answered"], s.get("rentAnswered", 0), s["state"]), (1, 1, 0, 0, "ready"))
        self.assertEqual(self.log_count("a renter left while the model answered: the answer was stopped"), 1)
        # The next chat takes the model at once.
        started = time.time()
        status, answer = self.chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, answer)
        self.assertLess(time.time() - started, 5)
        s = self.serving()
        self.assertEqual((s["answered"], s["left"], s["rentLeft"]), (1, 1, 1))

    def test_a_renter_who_leaves_while_its_chat_waits_leaves_the_line_unasked(self):
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        # The owner's long answer holds the model; a renter's chat waits behind it.
        first = self.open_chat({"messages": [{"role": "user", "content": "[long] an answer"}]})
        self.wait_until(lambda: self.log_count("a chat begun") == 1, what="the first chat's start")
        second = self.open_chat({"model": "toy-1b", "messages": [{"role": "user", "content": "[long] a renter's"}]}, key=DOOR_KEY)
        self.wait_until(lambda: self.door.serving.line.waiting() == 2, what="the renter's wait")
        second.close()
        self.wait_until(lambda: self.serving().get("rentLeft") == 1, timeout=5, what="the renter's leave")
        self.assertEqual(self.door.serving.line.waiting(), 1, "only the first chat holds the line")
        self.assertEqual(self.log_count("a renter left while its chat waited its turn: the model was not asked"), 1)
        # The owner leaves too: its answer is stopped, and the model was
        # never asked the renter's chat.
        first.close()
        self.wait_until(lambda: self.serving().get("left") == 2, timeout=5, what="the owner's leave")
        s = self.serving()
        self.assertEqual((s["left"], s["rentLeft"], s["answered"]), (2, 1, 0))
        self.assertEqual(self.log_count("a chat begun"), 1)
        self.assertEqual(self.door.serving.line.waiting(), 0)
        status, answer = self.chat({"model": "toy-1b", "messages": [{"role": "user", "content": "hi"}]}, key=DOOR_KEY)
        self.assertEqual(status, 200, answer)
        self.assertEqual(self.serving()["rentAnswered"], 1)

    @unittest.skipUnless(hasattr(select, "POLLRDHUP"), "this system does not say a caller's end with bytes still unread before it")
    def test_a_caller_that_ends_with_bytes_unread_is_gone_too(self):
        # A TLS closing alert is such bytes: the end behind them is what counts.
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        conn = self.open_chat({"model": "toy-1b", "messages": [{"role": "user", "content": "[long] an answer"}]}, key=DOOR_KEY)
        self.wait_until(lambda: self.log_count("a chat begun") == 1, what="the chat's start")
        conn.sendall(b"\x15\x03\x03\x00\x02\x01\x00")
        conn.shutdown(socket.SHUT_WR)
        self.wait_until(lambda: self.serving().get("rentLeft") == 1, timeout=5, what="the leave")
        conn.close()

    def test_a_caller_that_leaves_as_its_answer_comes_is_not_counted_answered_and_gets_nothing(self):
        # Second review of session 14: the last look comes after the answer
        # arrived, before it is counted or sent.
        from door.serving import CallerGone
        self.post("/serve", {"model": "toy-1b"})
        s = self.wait_serving()
        self.assertEqual((s["left"], s["rentLeft"]), (0, 0), "counted from the start")
        looks = []

        def gone():
            looks.append(1)
            return len(looks) >= 2  # there at its turn, gone as its answer came

        with self.assertRaises(CallerGone):
            self.door.serving.chat({"model": "toy-1b", "messages": [{"role": "user", "content": "plain"}]}, renter=True, gone=gone)
        s = self.serving()
        self.assertEqual((s["answered"], s.get("rentAnswered", 0), s["left"], s["rentLeft"]), (0, 0, 1, 1))
        self.assertEqual(self.log_count("a renter left as its answer came: the answer was not sent"), 1)
        self.assertEqual(self.door.serving.line.waiting(), 0)
        # A refusal after the line to a caller that left is a leave too.
        looks.clear()
        with self.assertRaises(CallerGone):
            self.door.serving.chat({"model": "toy-1b", "messages": [{"role": "user", "content": "this is too long"}]}, renter=True, gone=gone)
        self.assertEqual(self.serving()["rentLeft"], 2)

    def test_a_caller_still_there_is_answered_whole(self):
        # A caller that waits is never taken for one that left.
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        conn = self.open_chat({"model": "toy-1b", "messages": [{"role": "user", "content": "plain"}]}, key=DOOR_KEY)
        status, answer = read_answer(conn)
        conn.close()
        self.assertEqual(status, 200, answer)
        self.assertEqual(answer["choices"][0]["message"]["content"], "plain words: plain")
        s = self.serving()
        self.assertEqual((s["rentAnswered"], s.get("left", 0)), (1, 0))

    def test_a_renters_chat_waits_less_than_the_owners(self):
        from door import serving as SV
        self.assertLess(SV.QUEUE_WAIT_RENT_S, SV.QUEUE_WAIT_S)
        self.assertLessEqual(SV.QUEUE_WAIT_RENT_S + 300, 600, "a renter's wait and a 300 s answer fit the AI door's 10 minutes")

    def test_the_door_address_is_checked_at_start(self):
        kw = dict(owner=OWNER, catalog=self.catalog, api="http://127.0.0.1:9", version="test", gpus=[], downloader=Downloader(self.files))
        for bad in ("not an address", OWNER, OWNER.upper().replace("0X", "0x"), "So11111111111111111111111111111111111111112"):
            with self.assertRaises(SystemExit, msg=bad):
                Door(data_root=self.root / "bad", rent_door=bad, **kw)


@unittest.skipUnless(__import__("shutil").which("openssl"), "no openssl program on this machine")
class OwnHttpsLeaveTests(ServeCase):
    """A machine with no gateway in front: the door's own https, and the AI
    door's connection ends there directly."""

    def setUp(self):
        super().setUp()
        self.server.shutdown()
        self.server.server_close()
        import ssl
        import subprocess as sp
        from door import tlsdoor
        key_path, cert_path = self.root / "k.pem", self.root / "c.pem"
        sp.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", str(key_path), "-out", str(cert_path),
                "-subj", "/CN=agentgates-door", "-days", "30"], check=True, capture_output=True)
        spki = sp.run(["openssl", "x509", "-in", str(cert_path), "-pubkey", "-noout"], check=True, capture_output=True).stdout
        spki_der = sp.run(["openssl", "pkey", "-pubin", "-outform", "DER"], input=spki, check=True, capture_output=True).stdout
        door_key = tlsdoor.DoorKey(cert_path.read_bytes(), key_path.read_bytes(), spki_der)
        self.door = Door(owner=OWNER, data_root=self.root / "data4", catalog=self.catalog, api="http://127.0.0.1:9", version="test",
                         gpus=[{"name": "NVIDIA H200", "memoryGb": 141}], downloader=Downloader(self.files), server=self.server_cmd, rent_door=DOOR,
                         tls_pin=door_key.pin)
        in_memory = hasattr(os, "memfd_create") or os.path.isdir("/dev/shm")
        self.server = serve(self.door, 0, "127.0.0.1", tls=door_key, tls_folder=None if in_memory else str(self.root))
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.load_verify_locations(cadata=cert_path.read_text())
        self.ctx = ctx

    def call(self, method: str, path: str, body: bytes | None = None, key: int | None = OWNER_KEY):
        conn = http.client.HTTPSConnection("127.0.0.1", self.port, timeout=30, context=self.ctx)
        headers = {}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        if key is not None:
            if key == OWNER_KEY and "for=" not in path:
                # The owner's call names this machine by its https key's pin.
                path = f"{path}{'&' if '?' in path else '?'}for={self.door.tls_pin}"
            headers["X-Wallet-Auth"] = agauth.header_for(key, method, path, int(time.time()))
        conn.request(method, path, body=body, headers=headers)
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return res.status, json.loads(data) if data else None

    def test_a_renter_who_leaves_is_heard_over_the_doors_own_https(self):
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        wrap = lambda raw: self.ctx.wrap_socket(raw, server_hostname="agentgates-door")  # noqa: E731
        conn = self.open_chat({"model": "toy-1b", "messages": [{"role": "user", "content": "[long] an answer"}]}, key=DOOR_KEY, wrap=wrap)
        self.wait_until(lambda: self.log_count("a chat begun") == 1, what="the chat's start")
        conn.close()
        self.wait_until(lambda: self.log_count("a stop came") == 1, timeout=5, what="the stop")
        self.wait_until(lambda: self.serving().get("rentLeft") == 1, timeout=5, what="the count")
        # A renter still there is answered whole over the same https.
        conn = self.open_chat({"model": "toy-1b", "messages": [{"role": "user", "content": "plain"}]}, key=DOOR_KEY, wrap=wrap)
        status, answer = read_answer(conn)
        conn.close()
        self.assertEqual(status, 200, answer)
        self.assertEqual((self.serving()["rentAnswered"], self.serving()["rentLeft"]), (1, 1))


class LineTests(unittest.TestCase):
    def test_a_look_that_fails_is_no_leave_and_never_stops_the_line(self):
        from door.serving import Line
        line = Line(8)
        first = line.enter(1)

        def boom():
            raise MemoryError("a stand-in for any failure of the look")

        got = []
        th = threading.Thread(target=lambda: got.append(line.enter(30, boom)))
        th.start()
        time.sleep(0.3)
        line.leave(first)
        th.join(5)
        self.assertEqual(len(got), 1)
        self.assertIsNotNone(got[0], "it got its turn as any chat does")
        line.leave(got[0])
        self.assertEqual(line.waiting(), 0)
        third = line.enter(1)
        self.assertIsNotNone(third)
        line.leave(third)

    def test_a_chat_whose_caller_left_leaves_the_line_and_never_holds_it(self):
        from door.serving import CallerGone, Line
        line = Line(8)
        first = line.enter(1)
        gone = threading.Event()
        got = []

        def waiter():
            try:
                got.append(line.enter(30, gone.is_set))
            except CallerGone:
                got.append("left")

        th = threading.Thread(target=waiter)
        th.start()
        time.sleep(0.2)
        self.assertEqual(line.waiting(), 2)
        started = time.time()
        gone.set()
        th.join(5)
        self.assertEqual(got, ["left"])
        self.assertLess(time.time() - started, 2.5, "seen within a look or two")
        self.assertEqual(line.waiting(), 1)
        line.leave(first)
        third = line.enter(1)
        self.assertIsNotNone(third)  # the ticket of the one that left never holds the line
        line.leave(third)
        self.assertEqual(line.waiting(), 0)

    def test_chats_take_the_model_in_the_order_they_came(self):
        from door.serving import Line
        line = Line(8)
        first = line.enter(1)
        order: list[int] = []
        threads = []
        for i in range(4):
            def go(i=i):
                t = line.enter(5)
                order.append(i)
                time.sleep(0.01)
                line.leave(t)
            th = threading.Thread(target=go)
            th.start()
            threads.append(th)
            time.sleep(0.05)
        self.assertEqual(line.waiting(), 5)
        line.leave(first)
        for th in threads:
            th.join(5)
        self.assertEqual(order, [0, 1, 2, 3])
        self.assertEqual(line.waiting(), 0)

    def test_a_full_line_is_told_at_once_and_a_wait_that_runs_out_is_skipped(self):
        from door.serving import Line
        line = Line(1)
        first = line.enter(1)
        got: list = []
        th = threading.Thread(target=lambda: got.append(line.enter(0.3)))
        th.start()
        time.sleep(0.05)
        started = time.time()
        self.assertIsNone(line.enter(5))  # one runs, one waits: full
        self.assertLess(time.time() - started, 1)
        th.join(2)
        self.assertEqual(got, [None])  # its wait ran out
        line.leave(first)
        third = line.enter(1)
        self.assertIsNotNone(third)  # the skipped ticket never holds the line
        line.leave(third)
        self.assertEqual(line.waiting(), 0)


if __name__ == "__main__":
    unittest.main()
