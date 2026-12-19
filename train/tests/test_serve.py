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
said = {"said": {"calls": "dsml", "toolsListed": True, "template": "deepseek_v4"}, "said_wrong": {"calls": "no-such-form", "toolsListed": "yes", "template": "someone-elses"}}.get(mode, {})
print(json.dumps({"ready": True, "device": "cpu", "memoryGb": None, "context": 4096, **said}), flush=True)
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

    def test_what_the_serving_process_found_of_its_calls_and_template_is_in_get_serve(self):
        # The form its calls are read in, whether its template lists a
        # chat's tools, and the model's type when its chats are written by
        # the door's own template: as the serving process said them when it
        # was ready, and nothing it could not have meant.
        self.assertEqual((self.post("/serve", {"model": "toy-1b"})[1]["serving"]["template"]), None)
        s = self.wait_serving()
        self.assertEqual((s["calls"], s["toolsListed"], s["template"]), (None, None, None), "a serving process that says none")
        self.call("DELETE", "/serve")
        os.environ["FAKE_SERVE"] = "said"
        self.post("/serve", {"model": "toy-1b"})
        s = self.wait_serving()
        self.assertEqual((s["state"], s["calls"], s["toolsListed"], s["template"]), ("ready", "dsml", True, "deepseek_v4"))
        self.call("DELETE", "/serve")
        os.environ["FAKE_SERVE"] = "said_wrong"
        self.post("/serve", {"model": "toy-1b"})
        s = self.wait_serving()
        self.assertEqual((s["state"], s["calls"], s["toolsListed"], s["template"]), ("ready", None, None, None))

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
        # The process is ended and let go. (Twice on GitHub, 2026-12-18, it
        # was not: the stop had come before the process was put on the
        # door, which then kept it, ended, as its own. Not a slow machine,
        # as first thought: test_a_stop_before_the_process_is_the_doors.)
        end = time.time() + 20
        while time.time() < end and self.door.serving.proc is not None:
            time.sleep(0.1)
        self.assertIsNone(self.door.serving.proc)

    def test_a_stop_before_the_process_is_the_doors(self):
        # A stop that comes after the state turned to loading and before
        # the serving process is started: the process is ended by the one
        # that started it and never becomes the door's (it stayed there,
        # ended, until the next model was served). The stop is set where
        # the door starts the process, so the order is this one every time.
        from door import serving as SV
        os.environ["FAKE_SERVE"] = "slow_load"
        launch, seen = SV.Serving._launch, {}

        def stopped_first(serving, command, env, stopping, timeout):
            status, body = self.call("DELETE", "/serve")
            seen["stop"] = (status, body["serving"]["state"])
            return launch(serving, command, env, stopping, timeout)

        SV.Serving._launch = stopped_first
        try:
            self.post("/serve", {"model": "toy-1b"})
            end = time.time() + 20
            while time.time() < end and "stop" not in seen:
                time.sleep(0.05)
            time.sleep(1)
        finally:
            SV.Serving._launch = launch
        self.assertEqual(seen.get("stop"), (200, "stopped"))
        self.assertEqual(self.serving()["state"], "stopped")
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
        # A call that names no id gets one by its place, nine letters and
        # digits, and the tool answers after it that name none take their
        # calls' ids in order (Mistral's templates refuse a call without one).
        out = T.template_messages([
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "wait", "arguments": {}}}, {"id": "c9", "function": {"name": "wait", "arguments": {}}},
                                                                   {"function": {"name": "open_position", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c9", "content": "b"},
            {"role": "tool", "content": "a"},
            {"role": "tool", "content": "c"},
            {"role": "tool", "content": "one too many"},
            {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "wait", "arguments": {}}}]},
        ])
        ids = [c["id"] for c in out[1]["tool_calls"]]
        self.assertTrue(all(len(i) == 9 and i.isalnum() for i in ids) and len(set(ids)) == 3, ids)
        self.assertEqual(ids[1], T.call_id9("c9"))
        self.assertEqual([m.get("tool_call_id") for m in out[2:6]], [ids[1], ids[0], ids[2], None])
        self.assertNotEqual(out[6]["tool_calls"][0]["id"], ids[0], "a later call's id is its own")
        # An answer that names no id never takes the id a later answer names.
        out = T.template_messages([
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "x", "function": {"name": "a", "arguments": {}}}, {"function": {"name": "b", "arguments": {}}}]},
            {"role": "tool", "content": "b's answer"},
            {"role": "tool", "tool_call_id": "x", "content": "a's answer"},
        ])
        a, b = [c["id"] for c in out[1]["tool_calls"]]
        self.assertEqual([m["tool_call_id"] for m in out[2:]], [b, a])
        # A row's ids as whole numbers: the same nine for a call and its
        # answer, in training and when the chat is served.
        chat = [{"role": "user", "content": "go"}, {"role": "assistant", "content": None, "tool_calls": [{"id": 7, "type": "function", "function": {"name": "wait", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": 7, "content": "done"}]
        out = T.template_messages(chat)
        self.assertEqual(out[1]["tool_calls"][0]["id"], out[2]["tool_call_id"])
        served = T.check_chat({"messages": chat}, {"model": "m"})["messages"]
        self.assertEqual(T.template_messages(served)[1]["tool_calls"][0]["id"], out[1]["tool_calls"][0]["id"])
        self.assertEqual(T.template_messages(served)[2]["tool_call_id"], out[2]["tool_call_id"])

    def test_a_template_that_joins_arguments_as_text_gets_text_and_no_message_goes_with_a_null_field(self):
        chat = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "wait", "arguments": "{\"reason\":\"x\",  \"minutes\": 5}"}},
                                                                       {"id": "c2", "type": "function", "function": {"name": "wait", "arguments": {"reason": "caf\u00e9"}}},
                                                                       {"id": "c3", "type": "function", "function": {"name": "wait", "arguments": "not json"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                {"role": "assistant", "content": "Waiting.", "tool_calls": [{"id": "c4", "type": "function", "function": {"name": "wait", "arguments": {}}}]},
                {"role": "assistant", "content": None}]
        # As text: the object's JSON, written one way whatever the row's own
        # spacing, letters outside ASCII as they are.
        out = T.template_messages(chat, text_args=True)
        self.assertEqual([c["function"]["arguments"] for c in out[1]["tool_calls"]],
                         ['{"reason": "x", "minutes": 5}', '{"reason": "caf\u00e9"}', '{"arguments": "not json"}'])
        self.assertEqual(out[3]["tool_calls"][0]["function"]["arguments"], "{}")
        # A call that names no arguments has none, an object or text (a
        # training row may leave them out; it trained as {"value": null}).
        bare = [{"role": "user", "content": "go"}, {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "wait"}},
                                                                                                         {"id": "c2", "type": "function", "function": {"name": "wait", "arguments": None}}]}]
        self.assertEqual([c["function"]["arguments"] for c in T.template_messages(bare)[1]["tool_calls"]], [{}, {}])
        self.assertEqual([c["function"]["arguments"] for c in T.template_messages(bare, text_args=True)[1]["tool_calls"]], ["{}", "{}"])
        # Not asked: an object, as every template was given a call before.
        self.assertEqual(T.template_messages(chat), T.template_messages(chat, False))
        self.assertEqual(T.template_messages(chat)[1]["tool_calls"][0]["function"]["arguments"], {"reason": "x", "minutes": 5})
        # No field goes to a template with a null value, either way:
        # transformers drops such a field before the template reads the chat.
        for text_args in (False, True):
            for m in T.template_messages(chat, text_args):
                self.assertTrue(all(v is not None for v in m.values()), m)
            self.assertEqual([m["content"] for m in T.template_messages(chat, text_args)], ["go", "", "ok", "Waiting.", ""])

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


def _gemma(v) -> str:
    """A value as Gemma 4's template writes a call's argument."""
    if isinstance(v, str):
        return T.GEMMA_QUOTE + v + T.GEMMA_QUOTE
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{_gemma(v[k])}" for k in sorted(v)) + "}"
    if isinstance(v, list):
        return "[" + ",".join(_gemma(x) for x in v) + "]"
    return "null" if v is None else str(v)


class Added:
    def __init__(self, content: str):
        self.content, self.special = content, True


class FormTok:
    """A stand-in tokenizer whose chat template writes a call in one form,
    with that form's marks as special tokens: one token a mark, one a
    character. skip_special_tokens drops every mark, as a real tokenizer
    drops Mistral's [TOOL_CALLS] or Gemma 4's <|tool_call>."""

    MARKS = ["<eos>", "<|user|>", "<|assistant|>", T.TOOL_CALLS, T.ARGS, T.CALL_ID, T.GEMMA_CALL_OPEN, T.GEMMA_CALL_CLOSE, T.GEMMA_QUOTE,
             "<|channel>", "<channel|>", T.H_START, T.H_END, T.H_MESSAGE, T.H_CHANNEL, T.H_CONSTRAIN, "<|call|>", "</function>", "<function",
             "</param>", "<param", "[THINK]", "[/THINK]", T.DSML]

    def __init__(self, form: str, refuse: bool = False):
        self.form, self.refuse = form, refuse
        self.ids = {m: i + 1 for i, m in enumerate(self.MARKS)}
        self.back = {i: m for m, i in self.ids.items()}
        self.eos_token, self.eos_token_id, self.unk_token_id = "<eos>", self.ids["<eos>"], 0
        self.all_special_ids = [self.eos_token_id]
        self.added_tokens_decoder = {i: Added(m) for i, m in self.back.items()}
        self.chat_template = "stand-in"

    def calls(self, calls: list) -> str:
        f = self.form
        if f == "mistral":
            return "".join(f"{T.TOOL_CALLS}{c['function']['name']}{T.ARGS}{json.dumps(c['function']['arguments'])}" for c in calls)
        if f == "mistral-list":
            return T.TOOL_CALLS + " " + json.dumps([{**c["function"], "id": c["id"]} for c in calls])
        if f == "gemma4":
            return "".join(f"{T.GEMMA_CALL_OPEN}call:{c['function']['name']}{_gemma(c['function']['arguments'])}{T.GEMMA_CALL_CLOSE}" for c in calls)
        if f == "glm":
            return "".join("<tool_call>" + c["function"]["name"] + "".join(
                f"<arg_key>{k}</arg_key><arg_value>{v if isinstance(v, str) else json.dumps(v)}</arg_value>" for k, v in c["function"]["arguments"].items())
                + "</tool_call>" for c in calls)
        if f == "llama3":
            return json.dumps({"name": calls[0]["function"]["name"], "parameters": calls[0]["function"]["arguments"]})
        if f == "minicpm":
            return "".join(f'<function name="{c["function"]["name"]}">' + "".join(f'<param name="{k}">{v}</param>' for k, v in c["function"]["arguments"].items())
                           + "</function>" for c in calls)
        if f == "harmony":
            c = calls[0]["function"]
            return f" to=functions.{c['name']}{T.H_CHANNEL}commentary json{T.H_MESSAGE}{json.dumps(c['arguments'])}<|call|>"
        if f in ("dsml", "dsml-v4", "dsml-v41"):
            # DeepSeek V3.2's, V4's and V4.1's ways, as their maker's own
            # encoding writes a turn of calls.
            d, group = (T.DSML + " ", "calls") if f == "dsml-v41" else (T.DSML, "tool_calls" if f == "dsml-v4" else "function_calls")
            invokes = "\n".join(f'<{d}invoke name="{c["function"]["name"]}">\n' + "\n".join(
                f'<{d}parameter name="{k}" string="{"true" if isinstance(v, str) else "false"}">{v if isinstance(v, str) else json.dumps(v)}</{d}parameter>'
                for k, v in c["function"]["arguments"].items()) + f"\n</{d}invoke>" for c in calls)
            return f"\n\n<{d}{group}>\n{invokes}\n</{d}{group}>"
        return ""  # a template that writes no call

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, enable_thinking=False, thinking=False):
        if self.refuse and any(m.get("tool_calls") for m in messages):
            raise ValueError("this template takes no tool calls")
        out = []
        for m in messages:
            if m["role"] == "assistant":
                head = T.H_START + "assistant" if self.form == "harmony" else "<|assistant|>"
                body = self.calls(m["tool_calls"]) if m.get("tool_calls") else m.get("content") or ""
                out.append(head + body + ("" if self.form == "harmony" and m.get("tool_calls") else "<eos>"))
            else:
                out.append("<|user|>" + (m.get("content") or ""))
        if add_generation_prompt:
            out.append(T.H_START + "assistant" if self.form == "harmony" else "<|assistant|>")
        return "".join(out)

    def __call__(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            mark = next((m for m in self.MARKS if text.startswith(m, i)), None)
            if mark:
                ids.append(self.ids[mark])
                i += len(mark)
            else:
                ids.append(1000 + ord(text[i]))
                i += 1
        return {"input_ids": ids}

    def convert_tokens_to_ids(self, token):
        return self.ids.get(token, 0)

    def convert_ids_to_tokens(self, i):
        return self.back.get(i) if i in self.back else chr(i - 1000) if i >= 1000 else "<unk>"

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i - 1000) if i >= 1000 else "" if skip_special_tokens else self.back.get(i, "") for i in ids)


class DeepSeekTok(FormTok):
    """A stand-in for DeepSeek's chat templates, each line of them followed
    as read at their revisions on 2026-12-18. Both join a call's arguments
    as text (text and an object cannot be joined: the template stops, as
    Python does here) and write no list of a chat's tools.

    "v3.1" (DeepSeek V3.1, V3.2 Exp): the name, the mark, the arguments; a
    prompt that closes the thinking, or opens it when its switch, named
    thinking, is on; an answer's thinking cut out of its words where it has
    no calls; no new turn begun after a tool's answer.

    "r1-0528" (DeepSeek R1 0528, and its distill on Qwen3 8B): R1's way of
    writing a call; the assistant's mark written with the user's turn, so
    its prompt opens no thinking; every answer's words cut at their last
    </think>; no switch.

    "r1" (DeepSeek R1): the call's type, the mark, the name, and the
    arguments inside ```json; a prompt that opens the thinking; a chat's
    later turn of calls without its opening marks.

    "r1-distill" (DeepSeek V3, R1's distills): R1's way of writing a call,
    but a turn's calls written only when its content is there and None.

    As transformers does before a template reads a chat (5.25 and 5.26,
    read 2026-12-18), a field whose value is None is dropped: a template
    that then reads it stops, as Jinja stops on a field that is not there."""

    def __init__(self, kind: str):
        super().__init__("deepseek")
        self.kind = kind

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, enable_thinking=False, thinking=False):
        messages = [{k: v for k, v in m.items() if v is not None} for m in messages]
        if self.kind == "v3.1":
            return self.v31(messages, add_generation_prompt, thinking)
        return {"r1": self.r1, "r1-distill": self.r1_distill, "r1-0528": self.r1_0528}[self.kind](messages, add_generation_prompt)

    def r1_0528(self, messages, generation_prompt):
        out = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        is_first, is_tool, output_first, last_user = False, False, True, False
        fenced = lambda c: T.DS_CALL_OPEN + c["type"] + T.DS_SEP + c["function"]["name"] + "\n```json\n" + c["function"]["arguments"] + "\n```" + T.DS_CALL_CLOSE  # noqa: E731
        for m in messages:
            content = m["content"]
            if m["role"] == "user":
                is_tool, is_first, last_user = False, False, True
                out += "<\uff5cUser\uff5c>" + content + "<\uff5cAssistant\uff5c>"
            if m["role"] == "assistant" and "</think>" in content:
                content = content.split("</think>")[-1]
            if m["role"] == "assistant" and m.get("tool_calls") is not None:
                last_user = False
                if is_tool:
                    out += "<\uff5ctool\u2581outputs\u2581end\uff5c>"
                is_first, is_tool, output_first = False, False, True
                for c in m["tool_calls"]:
                    if not is_first:
                        out += content + T.DS_CALLS_OPEN + fenced(c)
                        is_first = True
                    else:
                        out += "\n" + fenced(c)
                out += T.DS_CALLS_CLOSE + "<eos>"
            if m["role"] == "assistant" and m.get("tool_calls") is None:
                last_user = False
                if is_tool:
                    out += "<\uff5ctool\u2581outputs\u2581end\uff5c>" + content + "<eos>"
                    is_tool = False
                else:
                    out += content + "<eos>"
            if m["role"] == "tool":
                last_user, is_tool = False, True
                out += ("<\uff5ctool\u2581outputs\u2581begin\uff5c>" if output_first else "\n") + "<\uff5ctool\u2581output\u2581begin\uff5c>" + content + "<\uff5ctool\u2581output\u2581end\uff5c>"
                output_first = False
        if is_tool:
            out += "<\uff5ctool\u2581outputs\u2581end\uff5c>"
        if generation_prompt and not last_user and not is_tool:
            out += "<\uff5cAssistant\uff5c>"
        return out

    def r1(self, messages, generation_prompt):
        out = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        is_first, is_tool, output_first = False, False, True
        fenced = lambda c: T.DS_CALL_OPEN + c["type"] + T.DS_SEP + c["function"]["name"] + "\n```json\n" + c["function"]["arguments"] + "\n```" + T.DS_CALL_CLOSE  # noqa: E731
        for m in messages:
            if m["role"] == "user":
                is_tool = False
                out += "<\uff5cUser\uff5c>" + m["content"]
            if m["role"] == "assistant" and "tool_calls" in m:
                is_tool = False
                for c in m["tool_calls"]:
                    if not is_first:
                        out += "<\uff5cAssistant\uff5c>" + m["content"] + T.DS_CALLS_OPEN + fenced(c)
                        is_first = True
                    else:
                        out += "\n" + fenced(c)
                out += T.DS_CALLS_CLOSE + "<eos>"
            if m["role"] == "assistant" and "tool_calls" not in m:
                if is_tool:
                    out += "<\uff5ctool\u2581outputs\u2581end\uff5c>" + m["content"] + "<eos>"
                    is_tool = False
                else:
                    content = m["content"]
                    out += "<\uff5cAssistant\uff5c>" + (content.split("</think>")[-1] if "</think>" in content else content) + "<eos>"
            if m["role"] == "tool":
                is_tool = True
                out += ("<\uff5ctool\u2581outputs\u2581begin\uff5c>" if output_first else "") + "<\uff5ctool\u2581output\u2581begin\uff5c>" + m["content"] + "<\uff5ctool\u2581output\u2581end\uff5c>"
                output_first = False
        if is_tool:
            out += "<\uff5ctool\u2581outputs\u2581end\uff5c>"
        if generation_prompt and not is_tool:
            out += "<\uff5cAssistant\uff5c><think>\n"
        return out

    def v31(self, messages, generation_prompt, thinking=False):
        out = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        is_first = is_tool = last_user = False
        for m in messages:
            if m["role"] == "user":
                is_tool, is_first, last_user = False, False, True
                out += "<\uff5cUser\uff5c>" + m["content"]
            if m["role"] == "assistant" and m.get("tool_calls") is not None:
                if last_user:
                    out += "<\uff5cAssistant\uff5c></think>"
                last_user = is_first = is_tool = False
                for c in m["tool_calls"]:
                    call = T.DS_CALL_OPEN + c["function"]["name"] + T.DS_SEP + c["function"]["arguments"] + T.DS_CALL_CLOSE
                    if not is_first:
                        out += ("" if m["content"] is None else m["content"]) + T.DS_CALLS_OPEN + call
                        is_first = True
                    else:
                        out += call
                out += T.DS_CALLS_CLOSE + "<eos>"
            if m["role"] == "assistant" and m.get("tool_calls") is None:
                if last_user:
                    # (Its opening only for a message marked as a prefix,
                    # which no chat here holds.)
                    out += "<\uff5cAssistant\uff5c>" + ("<think>" if m.get("prefix") and thinking else "</think>")
                last_user = False
                if is_tool:
                    out += m["content"] + "<eos>"
                    is_tool = False
                else:
                    content = m["content"]
                    out += (content.split("</think>", 1)[1] if "</think>" in content else content) + "<eos>"
            if m["role"] == "tool":
                last_user, is_tool = False, True
                out += "<\uff5ctool\u2581output\u2581begin\uff5c>" + m["content"] + "<\uff5ctool\u2581output\u2581end\uff5c>"
        if generation_prompt and last_user and not is_tool:
            out += "<\uff5cAssistant\uff5c>" + ("<think>" if thinking else "</think>")
        return out

    def r1_distill(self, messages, generation_prompt):
        out = next((m["content"] for m in reversed(messages) if m["role"] == "system"), "")
        is_first, is_tool, output_first = False, False, True
        for m in messages:
            if m["role"] == "user":
                is_tool = False
                out += "<\uff5cUser\uff5c>" + m["content"]
            if m["role"] == "assistant" and "content" in m and m["content"] is None:
                is_tool = False
                for c in m["tool_calls"]:
                    call = T.DS_CALL_OPEN + c["type"] + T.DS_SEP + c["function"]["name"] + "\n```json\n" + c["function"]["arguments"] + "\n```" + T.DS_CALL_CLOSE
                    if not is_first:
                        out += "<\uff5cAssistant\uff5c>" + T.DS_CALLS_OPEN + call
                        is_first = True
                    else:
                        out += "\n" + call + T.DS_CALLS_CLOSE + "<eos>"
            if m["role"] == "assistant" and not ("content" in m and m["content"] is None):
                if is_tool:
                    out += "<\uff5ctool\u2581outputs\u2581end\uff5c>" + m["content"] + "<eos>"
                    is_tool = False
                else:
                    content = m["content"]
                    out += "<\uff5cAssistant\uff5c>" + (content.split("</think>")[-1] if "</think>" in content else content) + "<eos>"
            if m["role"] == "tool":
                is_tool = True
                out += ("<\uff5ctool\u2581outputs\u2581begin\uff5c>" if output_first else "\n") + "<\uff5ctool\u2581output\u2581begin\uff5c>" + m["content"] + "<\uff5ctool\u2581output\u2581end\uff5c>"
                output_first = False
        if is_tool:
            out += "<\uff5ctool\u2581outputs\u2581end\uff5c>"
        if generation_prompt and not is_tool:
            out += "<\uff5cAssistant\uff5c><think>\n"
        return out


class EffortTok(FormTok):
    """Stand-ins for the chat templates that name a reasoning effort, each
    following its template's own lines on that name (read at their
    revisions, 2026-12-18).

    "mistral-small4" (Mistral Small 4): the effort is none or high, none
    when nothing is said, any other refused; written as [MODEL_SETTINGS]
    before the first user's turn; an answer's reasoning_content written as
    [THINK]...[/THINK] before its words; no answer begun by the template;
    enable_thinking and thinking read nowhere.

    "glm5" (GLM-5 to GLM-5.3): low or high, and max for anything else or
    nothing; the prompt always opens the thinking.

    "gpt-oss": any effort, medium when nothing is said, written into the
    system message.

    "qwen3.5" (Qwen3.5 and on): read only when enable_thinking is not
    false; xhigh when nothing is said, medium and low taken, any other
    refused."""

    def __init__(self, kind: str):
        super().__init__("mistral" if kind == "mistral-small4" else "glm")
        self.kind = kind

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, enable_thinking=None, thinking=None, **more):
        effort = more.pop("reasoning_effort", None)
        if more:
            raise TypeError(f"not a name this stand-in reads: {sorted(more)}")
        out, settings = [], ""
        if self.kind == "mistral-small4":
            effort = "none" if effort is None else effort
            if effort not in ("none", "high"):
                raise ValueError('reasoning_effort must be either "none" or "high"')
            settings = '[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]'
        elif self.kind == "glm5":
            out.append("<|system|>Reasoning Effort: " + (effort if effort in ("low", "high") else "max").capitalize())
        elif self.kind == "gpt-oss":
            out.append("<|system|>Reasoning: " + ("medium" if effort is None else effort) + "\n\n")
        elif self.kind == "qwen3.5" and enable_thinking is not False:
            effort = "xhigh" if effort is None else effort
            if effort not in ("xhigh", "medium", "low"):
                raise ValueError("Unexpected reasoning effort " + effort)
            out.append("<|system|>Reasoning effort is set to " + effort + ".")
        for m in messages:
            if m["role"] == "assistant":
                think = m.get("reasoning_content")
                body = ("[THINK]" + think + "[/THINK]" if think and self.kind == "mistral-small4" else "") + (m.get("content") or "")
                out.append(("" if self.kind == "mistral-small4" else "<|assistant|>") + body + (self.calls(m["tool_calls"]) if m.get("tool_calls") else "") + "<eos>")
            else:
                out.append(settings + "[INST]" + (m.get("content") or "") + "[/INST]" if self.kind == "mistral-small4" else "<|user|>" + (m.get("content") or ""))
                settings = ""
        if add_generation_prompt and self.kind != "mistral-small4":
            out.append("<|assistant|>" + ("<think>" if self.kind == "glm5" else "<think>\n" if self.kind == "qwen3.5" and enable_thinking is not False else ""))
        return "".join(out)


class HarmonyTok(FormTok):
    """A stand-in for gpt-oss's chat template, its lines on an assistant's
    turn followed as read at its revision on 2026-12-18: a turn of calls is
    written with one text before its call, the turn's words or its
    thinking, as its analysis, and only where no later turn is a final
    answer; a turn that holds both is refused; a final answer's thinking
    is written only for a chat's last turn. As transformers does before a
    template reads a chat (5.26), an answer's reasoning_content is the
    turn's thinking."""

    def __init__(self):
        super().__init__("harmony")

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, enable_thinking=False, thinking=False):
        analysis = lambda text: T.H_START + "assistant" + T.H_CHANNEL + "analysis" + T.H_MESSAGE + text + T.H_END  # noqa: E731
        out = []
        for n, m in enumerate(messages):
            m = {k: v for k, v in m.items() if v is not None}
            think = m.get("reasoning_content")
            if m["role"] == "assistant" and "tool_calls" in m:
                final_later = any(x["role"] == "assistant" and x.get("tool_calls") is None for x in messages[n + 1:])
                if m.get("content") and think:
                    raise ValueError("Cannot pass both content and thinking in an assistant message with tool calls! Put the analysis message in one or the other, but not both.")
                if (m.get("content") or think) and not final_later:
                    out.append(analysis(m.get("content") or think))
                c = m["tool_calls"][0]["function"]
                out.append(f"{T.H_START}assistant to=functions.{c['name']}{T.H_CHANNEL}commentary json{T.H_MESSAGE}{json.dumps(c['arguments'])}<|call|>")
            elif m["role"] == "assistant":
                last = n == len(messages) - 1 and not add_generation_prompt
                out.append((analysis(think) if think and last else "") + T.H_START + "assistant" + T.H_CHANNEL + "final" + T.H_MESSAGE + m["content"] + ("<eos>" if last else T.H_END))
            elif m["role"] == "tool":
                out.append(f"{T.H_START}functions.tool to=assistant{T.H_CHANNEL}commentary{T.H_MESSAGE}{json.dumps(m['content'])}{T.H_END}")
            else:
                out.append(T.H_START + m["role"] + T.H_MESSAGE + (m.get("content") or "") + T.H_END)
        if add_generation_prompt:
            out.append(T.H_START + "assistant")
        return "".join(out)


class CallFormTests(unittest.TestCase):
    """Each family's call form, written as its own chat template writes it
    (read at their revisions, 2026-12-18), read back as the same call."""

    def args(self, read) -> list:
        return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in read["tool_calls"]]

    def test_glm_writes_a_name_then_each_key_and_value(self):
        # GLM-4.5: a line between each; a string as it is, any other value as JSON.
        text = ("\n<tool_call>open_position\n<arg_key>market</arg_key>\n<arg_value>ETH</arg_value>\n<arg_key>margin_usd</arg_key>\n<arg_value>20.5</arg_value>\n"
                "<arg_key>reduce</arg_key>\n<arg_value>false</arg_value>\n<arg_key>sides</arg_key>\n<arg_value>{\"ETH\": \"short\"}</arg_value>\n"
                "<arg_key>reason</arg_key>\n<arg_value>Funding is crowded.\nThe figure came hot.</arg_value>\n</tool_call>")
        read = T.read_answer(text, [OPEN], form="glm")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "margin_usd": 20.5, "reduce": False, "sides": {"ETH": "short"},
                                                              "reason": "Funding is crowded.\nThe figure came hot."})])
        # GLM-4.7 and GLM-5 on: no lines, the prompt opens the thinking.
        read = T.read_answer("</think>Short ETH.<tool_call>open_position<arg_key>market</arg_key><arg_value>ETH</arg_value><arg_key>leverage</arg_key>"
                             "<arg_value>3</arg_value></tool_call><tool_call>wait<arg_key>reason</arg_key><arg_value>x</arg_value></tool_call>", [OPEN, WAIT], opened=True, form="glm")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "leverage": 3}), ("wait", {"reason": "x"})])
        self.assertEqual((read["content"], read["reasoning"]), ("Short ETH.", None))
        # A call with no arguments, and one cut off by the answer's length
        # (when the model stopped by itself, an unclosed call is words).
        self.assertEqual(self.args(T.read_answer("<tool_call>wait</tool_call>", [WAIT], form="glm")), [("wait", {})])
        read = T.read_answer("I wait.<tool_call>wait<arg_key>rea", [WAIT], form="glm", ended=False)
        self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), ("I wait.", [], True))
        read = T.read_answer("I wait.<tool_call>wait<arg_key>rea", [WAIT], form="glm")
        self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), ("I wait.<tool_call>wait<arg_key>rea", [], False))
        # An argument left unclosed inside a closed call: words, not a call
        # with fewer arguments.
        read = T.read_answer("<tool_call>wait<arg_key>reason</arg_key><arg_value>x</tool_call>", [WAIT], form="glm")
        self.assertEqual((read["tool_calls"], read["content"]), ([], "<tool_call>wait<arg_key>reason</arg_key><arg_value>x</tool_call>"))
        # Qwen's readers never read GLM's form: that was the gap.
        self.assertEqual(T.read_answer("<tool_call>wait<arg_key>reason</arg_key><arg_value>x</arg_value></tool_call>", [WAIT])["tool_calls"], [])

    def test_llama3_writes_the_whole_answer_as_one_call(self):
        read = T.read_answer('{"name": "open_position", "parameters": {"market": "ETH", "margin_usd": 20.5}}', [OPEN], form="llama3")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "margin_usd": 20.5})])
        self.assertEqual(read["content"], "")
        # Its templates take one call a turn: one is given (the next chat
        # would be refused with two).
        read = T.read_answer('{"name": "wait", "parameters": {"reason": "a"}}; {"name": "wait", "parameters": {"reason": "b"}}', [WAIT], form="llama3")
        self.assertEqual(self.args(read), [("wait", {"reason": "a"})])
        # JSON that calls no tool the chat offered stays words; a call cut
        # off where the answer stopped is no call.
        for text in ('{"name": "Bob", "parameters": {}}', '{"price": 97250}', 'I wait. {"name": "wait", "parameters": {}}'):
            self.assertEqual(T.read_answer(text, [WAIT], form="llama3")["tool_calls"], [], text)
            self.assertEqual(T.read_answer(text, [WAIT], form="llama3")["content"], text)
        # A cut answer of JSON cannot be told from a cut call: its words.
        for ended in (True, False):
            read = T.read_answer('{"name": "wait", "parameters": {"rea', [WAIT], form="llama3", ended=ended)
            self.assertEqual((read["tool_calls"], read["unfinished"], read["content"]), ([], False, '{"name": "wait", "parameters": {"rea'))

    def test_mistral_writes_a_list_or_each_call_after_its_mark(self):
        # Mistral 7B v0.3: one mark, a JSON list of calls with their ids.
        read = T.read_answer('[TOOL_CALLS] [{"name": "open_position", "arguments": {"market": "ETH"}, "id": "abc123def"}, '
                             '{"name": "wait", "arguments": {"reason": "x"}, "id": "abc123deg"}]', [OPEN, WAIT], form="mistral")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH"}), ("wait", {"reason": "x"})])
        # Ministral 3, Mistral Small 4 and Large 4: each call after its own
        # mark, words before them; an id after [CALL_ID] where one is written.
        read = T.read_answer('Opening.[TOOL_CALLS]open_position[ARGS]{"market": "ETH"}[TOOL_CALLS]wait[CALL_ID]abc123def[ARGS]{"reason": "x"}', [OPEN, WAIT], form="mistral")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH"}), ("wait", {"reason": "x"})])
        self.assertEqual(read["content"], "Opening.")
        read = T.read_answer('[THINK]Funding is crowded.[/THINK]I wait.', [WAIT], form="mistral")
        self.assertEqual((read["reasoning"], read["content"]), ("Funding is crowded.", "I wait."))
        read = T.read_answer('[TOOL_CALLS]open_position[ARGS]{"market": "E', [OPEN], form="mistral", ended=False)
        self.assertEqual((read["tool_calls"], read["unfinished"]), ([], True))
        read = T.read_answer('[TOOL_CALLS]open_position[ARGS]{"market": "E', [OPEN], form="mistral")
        self.assertEqual((read["tool_calls"], read["unfinished"], read["content"]), ([], False, '[TOOL_CALLS]open_position[ARGS]{"market": "E'))

    def test_gemma4_writes_its_own_object_syntax(self):
        args = {"market": "ETH", "margin_usd": 20.5, "leverage": 3, "reduce": False, "sides": {"ETH": "short", "BTC": "long"}, "stops": [4100, 4200],
                "reason": "a, b: {c} [d]"}
        text = f"Short ETH.{T.GEMMA_CALL_OPEN}call:open_position{_gemma(args)}{T.GEMMA_CALL_CLOSE}"
        read = T.read_answer(text, [OPEN], form="gemma4")
        self.assertEqual(self.args(read), [("open_position", args)])
        self.assertEqual(read["content"], "Short ETH.")
        read = T.read_answer("<|channel>thought\nFunding is crowded.<channel|>I wait.", [WAIT], form="gemma4")
        self.assertEqual((read["reasoning"], read["content"]), ("Funding is crowded.", "I wait."))
        read = T.read_answer(f"{T.GEMMA_CALL_OPEN}call:wait{{reason:{T.GEMMA_QUOTE}x", [WAIT], form="gemma4", ended=False)
        self.assertEqual((read["tool_calls"], read["unfinished"]), ([], True))
        # Python's True, which a model may write, is true.
        read = T.read_answer(f"{T.GEMMA_CALL_OPEN}call:open_position{{reduce:True,market:{T.GEMMA_QUOTE}ETH{T.GEMMA_QUOTE}}}{T.GEMMA_CALL_CLOSE}", [OPEN], form="gemma4")
        self.assertEqual(self.args(read), [("open_position", {"reduce": True, "market": "ETH"})])
        # Not its syntax: the text stays words.
        read = T.read_answer(f"{T.GEMMA_CALL_OPEN}call:wait{{reason:{T.GEMMA_QUOTE}x{T.GEMMA_QUOTE},,,}}{T.GEMMA_CALL_CLOSE}", [WAIT], form="gemma4")
        self.assertEqual(read["tool_calls"], [])

    def test_gpt_oss_writes_messages_on_channels(self):
        read = T.read_answer("<|channel|>analysis<|message|>Funding is crowded.<|end|><|start|>assistant to=functions.open_position<|channel|>commentary "
                             '<|constrain|>json<|message|>{"market": "ETH", "margin_usd": 20.5}', [OPEN], form="harmony")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "margin_usd": 20.5})])
        self.assertEqual((read["reasoning"], read["content"]), ("Funding is crowded.", ""))
        read = T.read_answer("<|channel|>analysis<|message|>Quiet.<|end|><|start|>assistant<|channel|>final<|message|>I wait.", [WAIT], form="harmony")
        self.assertEqual((read["reasoning"], read["content"], read["tool_calls"], read["cut_in_thinking"]), ("Quiet.", "I wait.", [], False))
        read = T.read_answer("<|channel|>analysis<|message|>Still reading the figure", [WAIT], form="harmony")
        self.assertEqual((read["reasoning"], read["content"], read["cut_in_thinking"]), ("Still reading the figure", "", True))
        read = T.read_answer('<|start|>assistant to=functions.wait<|channel|>commentary json<|message|>{"reas', [WAIT], form="harmony", ended=False)
        self.assertEqual((read["tool_calls"], read["unfinished"]), ([], True))
        # An answer with none of its marks is its words, tools or none.
        for tools in ([WAIT], []):
            read = T.read_answer("Plain words, no marks.", tools, form="harmony")
            self.assertEqual((read["content"], read["unfinished"], read["reasoning"]), ("Plain words, no marks.", False, None))

    def test_python_call_syntax(self):
        # LFM2.5: Python's literals, a mapping as JSON, between its marks.
        read = T.read_answer("<|tool_call_start|>[open_position(market='ETH', margin_usd=20.5, reduce=False, sides={\"ETH\": true}), wait(reason=\"x\")]"
                             "<|tool_call_end|>Done.", [OPEN, WAIT], form="pythonic")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "margin_usd": 20.5, "reduce": False, "sides": {"ETH": True}}), ("wait", {"reason": "x"})])
        self.assertEqual(read["content"], "Done.")
        # Llama 4: the whole answer, every value written as a string.
        read = T.read_answer('[open_position(market="ETH", margin_usd="20.5", reduce="False", note="a, b")]', [OPEN], form="pythonic")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "margin_usd": 20.5, "reduce": False, "note": "a, b"})])
        # A list in Python's syntax that calls no tool offered, or code, stays words.
        for text in ("[print(x=1)]", "[1, 2, 3]", "[__import__('os').system('id')]", "[open_position(market=ETH)]"):
            self.assertEqual(T.read_answer(text, [OPEN], form="pythonic")["tool_calls"], [], text)

    def test_minimax_and_minicpm(self):
        read = T.read_answer('<think>\nquick\n</think>\n\n\n<minimax:tool_call>\n<invoke name="open_position"><parameter name="market">ETH</parameter>'
                             '<parameter name="margin_usd">20.5</parameter>\n</invoke>\n<invoke name="wait"><parameter name="reason">x</parameter>\n</invoke>\n'
                             '</minimax:tool_call>', [OPEN, WAIT], form="minimax")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "margin_usd": 20.5}), ("wait", {"reason": "x"})])
        self.assertEqual(read["reasoning"], "quick")
        read = T.read_answer('Opening.\n<function name="open_position"><param name="market">ETH</param><param name="reason"><![CDATA[a <b> & c\nd]]></param>'
                             "<param name=\"reduce\">False</param><param name=\"sides\">{'ETH': 'short'}</param><param name=\"leverage\">3</param></function>",
                             [OPEN], form="minicpm")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "reason": "a <b> & c\nd", "reduce": False, "sides": {"ETH": "short"}, "leverage": 3})])
        self.assertEqual(read["content"], "Opening.")
        # Its tokenizer drops the space after its special "<function" token.
        read = T.read_answer('<functionname="wait"><param name="reason">x</param></function>', [WAIT], form="minicpm")
        self.assertEqual(self.args(read), [("wait", {"reason": "x"})])
        # Qwen's <function=...> is not this form.
        self.assertEqual(T.read_answer("<function=wait>\n<parameter=reason>\nx\n</parameter>\n</function>", [WAIT], form="minicpm")["tool_calls"], [])

    def test_minicpm_and_minimax_values_that_show_their_marks_and_words_that_name_an_opening(self):
        # (Train your AI session 29: the reading's leftovers of session 27's
        # review; each case below was read wrong by train-v0.18.0.)
        write = {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "text": {"type": "string"}}}}}
        tools = [write, WAIT]
        cpm = lambda name, **args: (f'<function name="{name}">' + "".join(f'<param name="{k}"><![CDATA[{v}]]></param>' for k, v in args.items())  # noqa: E731
                                    + "</function>")
        # MiniCPM5 writes a string with <, & or a line in a CDATA section,
        # which holds its text as it is: the marks a value shows there cut
        # nothing (a file cut at a </param> its text showed was handed over).
        for text in ("x </param> y", "end </function> here", "x </param></function> y", "a </think> b", "<b> & </param",
                     '<object><param name="m" value="v"></param></object>', '<function name="wait"><param name="reason">r</param></function>'):
            read = T.read_answer(cpm("write_file", path="a.txt", text=text) + cpm("wait", reason="ok"), tools, form="minicpm")
            self.assertEqual(self.args(read), [("write_file", {"path": "a.txt", "text": text}), ("wait", {"reason": "ok"})], text)
            self.assertEqual(read["content"], "", text)
        read = T.read_answer("<think>plan</think>" + cpm("write_file", path="a.txt", text="a </think> b"), tools, form="minicpm")
        self.assertEqual((read["reasoning"], self.args(read)), ("plan", [("write_file", {"path": "a.txt", "text": "a </think> b"})]))
        # An answer that holds the character the section's "<" is put as
        # while it is read: another one is chosen.
        read = T.read_answer(cpm("write_file", path="\ue000", text="x </param> y"), tools, form="minicpm")
        self.assertEqual(self.args(read), [("write_file", {"path": "\ue000", "text": "x </param> y"})])
        # A draft's section left open, then the call the model made: the
        # draft stays in the thinking.
        read = T.read_answer('<think>try <function name="write_file"><param name="text"><![CDATA[draft</think>' + cpm("write_file", path="a.txt", text="x </param> y"),
                             tools, form="minicpm")
        self.assertEqual(self.args(read), [("write_file", {"path": "a.txt", "text": "x </param> y"})])
        # Words that name a call's opening (and an argument's opening and
        # close) before the call the model made are words: they were read as
        # a call to the name they show, with that call's arguments.
        for words in ('It opens with <function name="x"> here. ', 'It opens with <function name="send"> here. ',
                      'It opens with <function name="x"> and <param name="k"> and </param> here. '):
            for call in (cpm("wait", reason="ok"), '<function name="wait"><param name="reason">ok</param></function>'):
                read = T.read_answer(words + call, tools, form="minicpm")
                self.assertEqual(self.args(read), [("wait", {"reason": "ok"})], words + call)
                self.assertEqual(read["content"], words.strip(), words + call)
        # A value that shows a call's opening stays the call's own value.
        read = T.read_answer('<function name="write_file"><param name="text">opens <function name="x"> so</param></function>', tools, form="minicpm")
        self.assertEqual(self.args(read), [("write_file", {"text": "opens <function name=\"x\"> so"})])
        # A value written as it is (MiniCPM5's for a plain string, MiniMax
        # M2's for every value) that shows its close: words after a close
        # are the value's own, since the template writes only the next mark
        # there.
        read = T.read_answer('<function name="write_file"><param name="text">closes </param> so</param></function>', tools, form="minicpm")
        self.assertEqual(self.args(read), [("write_file", {"text": "closes </param> so"})])
        mm = lambda body: "<minimax:tool_call>\n" + body + "\n</minimax:tool_call>"  # noqa: E731
        read = T.read_answer(mm('<invoke name="write_file">\n<parameter name="path">a.txt</parameter>\n<parameter name="text">closes </parameter> so</parameter>\n</invoke>'),
                             tools, form="minimax")
        self.assertEqual(self.args(read), [("write_file", {"path": "a.txt", "text": "closes </parameter> so"})])
        # A close written twice with only space between: the value is as before.
        read = T.read_answer(mm('<invoke name="wait">\n<parameter name="reason">ok</parameter>\n</parameter>\n</invoke>'), tools, form="minimax")
        self.assertEqual(self.args(read), [("wait", {"reason": "ok"})])
        # MiniMax M2: words that name a group's opening, an invoke and its
        # close, then the group the model wrote: its call (it was dropped).
        words = 'It opens with <minimax:tool_call> here, then <invoke name="x"> and </invoke> here.'
        read = T.read_answer(words + " " + mm('<invoke name="wait">\n<parameter name="reason">ok</parameter>\n</invoke>'), tools, form="minimax")
        self.assertEqual((self.args(read), read["content"]), ([("wait", {"reason": "ok"})], words))

    def test_deepseek_writes_a_call_between_its_marks_in_two_ways(self):
        O, C, o, c, sep = T.DS_CALLS_OPEN, T.DS_CALLS_CLOSE, T.DS_CALL_OPEN, T.DS_CALL_CLOSE, T.DS_SEP
        # The marks as DeepSeek's tokenizers hold them: full-width bars
        # (U+FF5C) and lower blocks (U+2581), never the keyboard's | and _.
        self.assertEqual(O, "<\uff5ctool\u2581calls\u2581begin\uff5c>")
        self.assertEqual((C, o, c, sep), ("<\uff5ctool\u2581calls\u2581end\uff5c>", "<\uff5ctool\u2581call\u2581begin\uff5c>",
                                          "<\uff5ctool\u2581call\u2581end\uff5c>", "<\uff5ctool\u2581sep\uff5c>"))
        # DeepSeek V3.1 and V3.2 Exp: the name, the mark, the arguments as
        # JSON; words before the calls stay; several calls in one group.
        text = f'Short ETH.{O}{o}open_position{sep}{{"market": "ETH", "margin_usd": 20.5, "reduce": false, "sides": {{"ETH": "short"}}}}{c}{o}wait{sep}{{"reason": "x"}}{c}{C}'
        read = T.read_answer(text, [OPEN, WAIT], form="deepseek")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "margin_usd": 20.5, "reduce": False, "sides": {"ETH": "short"}}), ("wait", {"reason": "x"})])
        self.assertEqual((read["content"], read["unfinished"]), ("Short ETH.", False))
        # DeepSeek V3 0324, R1 and R1 0528: the call's type, the mark, the
        # name, a line, the arguments inside ```json.
        fenced = lambda name, args: f"{o}function{sep}{name}\n```json\n{json.dumps(args)}\n```{c}"  # noqa: E731
        text = "Short ETH." + O + fenced("open_position", {"market": "ETH", "reason": "line one\nline two"}) + "\n" + fenced("wait", {"reason": "x"}) + C
        read = T.read_answer(text, [OPEN, WAIT], form="deepseek")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "reason": "line one\nline two"}), ("wait", {"reason": "x"})])
        self.assertEqual(read["content"], "Short ETH.")
        # A model may leave the group's close out, and R1's template writes
        # a chat's later call with no group's opening: a call is read by its
        # own two marks.
        self.assertEqual(self.args(T.read_answer(O + fenced("wait", {"reason": "x"}), [WAIT], form="deepseek")), [("wait", {"reason": "x"})])
        read = T.read_answer("\n" + fenced("wait", {"reason": "x"}) + C, [WAIT], form="deepseek")
        self.assertEqual((self.args(read), read["content"]), ([("wait", {"reason": "x"})], ""))
        # R1 thinks first: the prompt opened the thinking.
        read = T.read_answer("Funding is crowded.\n</think>\n\n" + O + fenced("wait", {"reason": "x"}), [WAIT], opened=True, form="deepseek")
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), ("Funding is crowded.", [("wait", {"reason": "x"})], ""))
        # Straight from its thinking to a call, with no close.
        read = T.read_answer("Funding is crowded." + O + fenced("wait", {"reason": "x"}) + C, [WAIT], opened=True, form="deepseek")
        self.assertEqual((read["reasoning"], len(read["tool_calls"]), read["cut_in_thinking"]), ("Funding is crowded.", 1, False))
        # No arguments at all, either way; a tool named "function".
        self.assertEqual(self.args(T.read_answer(f"{O}{o}wait{sep}{c}{C}", [WAIT], form="deepseek")), [("wait", {})])
        self.assertEqual(self.args(T.read_answer(f"{O}{o}function{sep}wait{c}{C}", [WAIT], form="deepseek")), [("wait", {})])
        named_function = {"type": "function", "function": {"name": "function", "parameters": {"type": "object", "properties": {"a": {"type": "number"}}}}}
        self.assertEqual(self.args(T.read_answer(f'{O}{o}function{sep}{{"a": 1}}{c}{C}', [named_function], form="deepseek")), [("function", {"a": 1})])
        # A call cut off by the answer's length is no call; the calls before
        # it are kept. When the model stopped by itself, it is its words.
        cut = f'I wait.{O}{o}wait{sep}{{"reason": "x"}}{c}{o}open_position{sep}{{"mark'
        read = T.read_answer(cut, [OPEN, WAIT], form="deepseek", ended=False)
        self.assertEqual((read["content"], self.args(read), read["unfinished"]), ("I wait.", [("wait", {"reason": "x"})], True))
        read = T.read_answer(f"I wait.{O}", [WAIT], form="deepseek", ended=False)
        self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), ("I wait.", [], True))
        read = T.read_answer(f'I wait.{O}{o}wait{sep}{{"rea', [WAIT], form="deepseek")
        self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), (f'I wait.{O}{o}wait{sep}{{"rea', [], False))
        # What is between the marks and is no call stays words, marks and all.
        for body in (f"wait{sep}[1, 2]", f"wait{sep}reason=x", "no mark at all", f"bad name!{sep}{{}}", f"function{sep}wait\n```json\n{{not json\n```"):
            text = f"{O}{o}{body}{c}{C}"
            read = T.read_answer(text, [WAIT], form="deepseek")
            self.assertEqual((read["tool_calls"], read["content"], read["unfinished"]), ([], text, False), body)
        # Qwen's readers never read DeepSeek's form.
        self.assertEqual(T.read_answer(f'{O}{o}wait{sep}{{"reason": "x"}}{c}{C}', [WAIT])["tool_calls"], [])

    def test_the_second_models_findings_on_deepseeks_reader(self):
        O, C, o, c, sep = T.DS_CALLS_OPEN, T.DS_CALLS_CLOSE, T.DS_CALL_OPEN, T.DS_CALL_CLOSE, T.DS_SEP
        qwen = '<tool_call>\n{"name": "wait", "arguments": {"reason": "x"}}\n</tool_call>'
        # A model on a DeepSeek template that writes Qwen's form (R1 0528's
        # distill is a Qwen3): read as it was before DeepSeek's had a reader.
        for text in (qwen, "I wait.\n" + qwen, "<function=wait>\n<parameter=reason>\nx\n</parameter>\n</function>"):
            read = T.read_answer(text, [WAIT], form="deepseek")
            self.assertEqual(self.args(read), [("wait", {"reason": "x"})], text)
            self.assertEqual(read["content"], T.read_answer(text, [WAIT])["content"], "its words as Qwen's reader gives them")
        read = T.read_answer("thinking it over<tool_call>\n" + qwen[len("<tool_call>\n"):], [WAIT], opened=True, form="deepseek")
        self.assertEqual((read["reasoning"], len(read["tool_calls"])), ("thinking it over", 1), "Qwen's call ends an open thinking in this form too")
        # A model whose template writes no call (DeepSeek V3's, R1's
        # distills'; no form found) that writes DeepSeek's form all the
        # same: read by its marks. Qwen's forms still read.
        ds = f'{O}{o}wait{sep}{{"reason": "x"}}{c}{C}'
        for text in (ds, qwen):
            self.assertEqual(self.args(T.read_answer(text, [WAIT], form=None)), [("wait", {"reason": "x"})], text)
        tok = FormTok("none")
        reader = T.reader_for(tok, T.template_render(tok), {tok.eos_token_id})
        self.assertIsNone(reader.form)
        self.assertEqual(self.args(reader.read(ds, [WAIT], False)), [("wait", {"reason": "x"})])
        self.assertEqual(reader.read("Plain words.", [WAIT], False)["content"], "Plain words.")
        # No call is invented from what is no call: a word after the mark
        # is no name unless the call's type stands before the mark.
        for body in (f"wait{sep}later", f"get_time{sep}null", f"wait{sep}42", f"wait{sep}true", f"other{sep}wait\n```json\n{{}}\n```"):
            text = f"{O}{o}{body}{c}{C}"
            read = T.read_answer(text, [WAIT], form="deepseek")
            self.assertEqual((read["tool_calls"], read["content"]), ([], text), body)
        # The second way with no arguments at all: a tool the chat offered.
        self.assertEqual(self.args(T.read_answer(f"{O}{o}function{sep}wait{c}{C}", [WAIT], form="deepseek")), [("wait", {})])
        self.assertEqual(T.read_answer(f"{O}{o}function{sep}null{c}{C}", [WAIT], form="deepseek")["tool_calls"], [])
        # The fence's own word in any letters, or none.
        for tag in ("json", "JSON", "jsonc", "Json", ""):
            text = f'{O}{o}function{sep}wait\n```{tag}\n{{"reason": "x"}}\n```{c}{C}'
            self.assertEqual(self.args(T.read_answer(text, [WAIT], form="deepseek")), [("wait", {"reason": "x"})], tag)
        self.assertEqual(self.args(T.read_answer(f'{O}{o}function{sep}wait\n```json {{"reason": "x"}}```{c}{C}', [WAIT], form="deepseek")), [("wait", {"reason": "x"})])
        self.assertEqual(self.args(T.read_answer(f'{O}{o}function{sep}wait\n{{"reason": "x"}}{c}{C}', [WAIT], form="deepseek")), [("wait", {"reason": "x"})])
        # An answer cut inside a mark, on a tokenizer that writes the marks
        # as ordinary text: the piece of the mark is no word of the answer.
        for piece in (O[:5], O[:-1], o[:9], O):
            read = T.read_answer("I wait." + piece, [WAIT], form="deepseek", ended=False)
            self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), ("I wait.", [], True), piece)
            read = T.read_answer("I wait." + piece, [WAIT], form="deepseek")
            self.assertEqual((read["content"], read["unfinished"]), ("I wait." + piece, False), "the model stopped by itself: its words")
        read = T.read_answer("a < b", [WAIT], form="deepseek", ended=False)
        self.assertEqual((read["content"], read["unfinished"]), ("a < b", False), "one character is no piece of a mark")
        # Its second pass. The call's type alone before the mark names no
        # tool, with arguments or with nothing, unless the chat offers a
        # tool named function.
        for body in (f"function{sep}", f'function{sep}{{"reason": "x"}}'):
            text = f"{O}{o}{body}{c}{C}"
            self.assertEqual(T.read_answer(text, [WAIT], form="deepseek")["tool_calls"], [], body)
        # A cut inside the group's close after a whole call: the call is
        # read, the piece is no word, and nothing was cut off the call.
        read = T.read_answer(f'W.{O}{o}wait{sep}{{"reason": "x"}}{c}{C[:9]}', [WAIT], form="deepseek", ended=False)
        self.assertEqual((read["content"], self.args(read), read["unfinished"]), ("W.", [("wait", {"reason": "x"})], False))
        # Words that only name Qwen's opening stay words in this form (they
        # were cut there); where no form was found they read as they always
        # did, in Qwen's forms.
        hermes = "A Hermes call starts with <tool_call> and holds JSON."
        read = T.read_answer(hermes, [WAIT], form="deepseek")
        self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), (hermes, [], False))
        for ended in (True, False):
            self.assertEqual({k: T.read_answer(hermes, [WAIT], form=None, ended=ended)[k] for k in ("content", "tool_calls", "unfinished")},
                             {k: T.read_answer(hermes, [WAIT], ended=ended)[k] for k in ("content", "tool_calls", "unfinished")})
        # A call in Qwen's form that the answer's length cut off is a cut
        # call in this form too (its third pass): never half a call in the
        # words. Where the model stopped by itself, it is its words.
        cut = 'I wait.\n<tool_call>\n{"name": "wait", "argum'
        read = T.read_answer(cut, [WAIT], form="deepseek", ended=False)
        self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), ("I wait.", [], True))
        read = T.read_answer(cut, [WAIT], form="deepseek")
        self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), (cut, [], False))

    def test_a_thinkings_close_inside_a_calls_arguments_is_no_close(self):
        # The second model's finding, there before session 25 and in every
        # form: with the thinking not open (thinking off, the usual case),
        # a call whose arguments held the text </think> came back as half
        # thinking, half words.
        O, C, o, c, sep = T.DS_CALLS_OPEN, T.DS_CALLS_CLOSE, T.DS_CALL_OPEN, T.DS_CALL_CLOSE, T.DS_SEP
        want = [("wait", {"reason": "close with </think> here"})]
        texts = {
            "qwen": '<tool_call>\n{"name": "wait", "arguments": {"reason": "close with </think> here"}}\n</tool_call>',
            "glm": "<tool_call>wait<arg_key>reason</arg_key><arg_value>close with </think> here</arg_value></tool_call>",
            "deepseek": f'{O}{o}wait{sep}{{"reason": "close with </think> here"}}{c}{C}',
            "minimax": '<minimax:tool_call><invoke name="wait"><parameter name="reason">close with </think> here</parameter></invoke></minimax:tool_call>',
        }
        for form, text in texts.items():
            read = T.read_answer("I wait. " + text, [WAIT], form=form)
            self.assertEqual((self.args(read), read["reasoning"], read["content"]), (want, None, "I wait."), form)
        # A thinking that was opened still ends at its close, and a call
        # after it is read; words that close a thinking nobody opened, with
        # no call before them, are read as before.
        read = T.read_answer("Funding is crowded.\n</think>\n\n" + texts["qwen"], [WAIT], opened=True)
        self.assertEqual((read["reasoning"], self.args(read)), ("Funding is crowded.", want))
        read = T.read_answer("<think>\nquick\n</think>\n\n" + texts["qwen"], [WAIT])
        self.assertEqual((read["reasoning"], self.args(read)), ("quick", want))
        read = T.read_answer("stray thinking</think>The answer.", [WAIT])
        self.assertEqual((read["reasoning"], read["content"]), ("stray thinking", "The answer."))
        # The forms with no opening mark, where the answer is itself the
        # call (its second pass): Llama 3's and Llama 4's.
        read = T.read_answer('{"name": "wait", "parameters": {"reason": "close with </think> here"}}', [WAIT], form="llama3")
        self.assertEqual((self.args(read), read["reasoning"]), (want, None))
        read = T.read_answer('[wait(reason="close with </think> here")]', [WAIT], form="pythonic")
        self.assertEqual((self.args(read), read["reasoning"]), (want, None))
        read = T.read_answer("<|tool_call_start|>[wait(reason='close with </think> here')]<|tool_call_end|>", [WAIT], form="pythonic")
        self.assertEqual((self.args(read), read["reasoning"]), (want, None))
        read = T.read_answer('[TOOL_CALLS]wait[ARGS]{"reason": "close with [/THINK] here"}', [WAIT], form="mistral")
        self.assertEqual((self.args(read), read["reasoning"]), ([("wait", {"reason": "close with [/THINK] here"})], None))
        # Three answers its second pass found reading worse under the first
        # mend, each as it read before: a thinking nobody opened that names
        # a call's opening and then closes; the same with a whole call
        # quoted in it; and a thinking the model opened after some words.
        read = T.read_answer("I could write <tool_call> here but will not.</think>The answer is 4.", [WAIT])
        self.assertEqual((read["reasoning"], read["content"], read["tool_calls"], read["unfinished"]),
                         ("I could write <tool_call> here but will not.", "The answer is 4.", [], False))
        quoted = '<tool_call>\n{"name": "wait", "arguments": {"reason": "x"}}\n</tool_call>'
        for call in (quoted, texts["qwen"]):
            read = T.read_answer("I could write " + call + " here.</think>The answer is 4.", [WAIT])
            self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), ("The answer is 4.", [], False), call)
            self.assertTrue(read["reasoning"].startswith("I could write <tool_call>") and read["reasoning"].endswith("here."), read["reasoning"])
        # Two calls, each with a close in its arguments, then words.
        two = texts["qwen"] + "\n" + texts["qwen"] + "\nDone."
        read = T.read_answer(two, [WAIT])
        self.assertEqual((self.args(read), read["reasoning"], read["content"]), (want * 2, None, "Done."))
        # (The words before a thinking the model opened itself are its
        # words too: they were dropped until Train your AI session 27.)
        read = T.read_answer("Sure.\n<think>\nmaybe <tool_call> later\n</think>\nThe answer is 4.", [WAIT])
        self.assertEqual((read["reasoning"], read["content"], read["tool_calls"], read["unfinished"]), ("maybe <tool_call> later", "Sure.\n\nThe answer is 4.", [], False))
        # An opening of the thinking that stands inside the arguments opens
        # none: the call is read whole.
        read = T.read_answer('<tool_call>\n{"name": "wait", "arguments": {"reason": "write <think>x</think> there"}}\n</tool_call>', [WAIT])
        self.assertEqual((self.args(read), read["reasoning"]), ([("wait", {"reason": "write <think>x</think> there"})], None))

    def test_deepseeks_templates_get_a_calls_arguments_as_text_and_their_calls_are_read_back(self):
        from door import rows as R
        chat = {"messages": [{"role": "system", "content": "You trade for the desk."}, {"role": "user", "content": "BTC moved 2% in the hour."},
                             {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "open_position", "arguments": "{\"market\":\"BTC\",\"margin_usd\":20.5}"}}]},
                             {"role": "tool", "tool_call_id": "c1", "content": "opened"},
                             {"role": "assistant", "content": "ZEBRA-7 desk: opened."}], "tools": [OPEN]}
        second = {"id": "c2", "type": "function", "function": {"name": "wait", "arguments": {"reason": "set"}}}
        loop = {"messages": chat["messages"][:4] + [{"role": "assistant", "content": None, "tool_calls": [second]}, {"role": "tool", "tool_call_id": "c2", "content": "ok"},
                                                    {"role": "assistant", "content": "ZEBRA-7 desk: opened."}], "tools": [OPEN, WAIT]}
        beside = {"messages": chat["messages"][:2] + [{"role": "assistant", "content": "I open.", "tool_calls": chat["messages"][2]["tool_calls"]}], "tools": [OPEN]}
        for kind in ("v3.1", "r1"):
            tok = DeepSeekTok(kind)
            # An object stops the template; given text, it writes the call.
            with self.assertRaises(TypeError):
                tok.apply_chat_template(T.template_messages(chat["messages"]))
            render = T.template_render(tok)
            self.assertTrue(render.text_args, kind)
            reader = T.reader_for(tok, render, {tok.eos_token_id})
            self.assertEqual((reader.form, reader.tools_listed), ("deepseek", False), (kind, reader.words))
            self.assertIn("writes no list of a chat's tools", reader.words)
            # Trained as it is served: one example an answer, the call read
            # back by the serving process as the same call, then the words.
            call, words = R.chat_examples([chat], render)
            self.assertEqual(call["prompt"], render(chat["messages"][:2], chat["tools"], True))
            ids = T.answer_ids(tok, call["prompt"], call["completion"], {tok.eos_token_id})
            read = reader.read(reader.text(ids), [OPEN], reader.opened(call["prompt"]))
            self.assertEqual((self.args(read), read["content"], read["unfinished"]), ([("open_position", {"market": "BTC", "margin_usd": 20.5})], "", False), kind)
            self.assertEqual(words["prompt"], render(chat["messages"][:4], chat["tools"], True))
            ids = T.answer_ids(tok, words["prompt"], words["completion"], {tok.eos_token_id})
            read = reader.read(reader.text(ids), [OPEN], reader.opened(words["prompt"]))
            self.assertEqual((read["content"], read["tool_calls"]), ("ZEBRA-7 desk: opened.", []), kind)
            # Words beside a call: both written, both read back.
            left: list = []
            [both] = R.chat_examples([beside], render, left)
            ids = T.answer_ids(tok, both["prompt"], both["completion"], {tok.eos_token_id})
            read = reader.read(reader.text(ids), [OPEN], reader.opened(both["prompt"]))
            self.assertEqual((read["content"], len(read["tool_calls"]), left), ("I open.", 1, []), kind)
        # R1's prompt opens the thinking: the model learns to close it first.
        self.assertTrue(call["prompt"].endswith("<think>\n") and call["completion"].startswith("\n</think>\n\n" + T.DS_CALLS_OPEN), call)
        # A chat that calls its tools twice. V3.1's template writes both
        # turns of calls. R1's writes the second without its opening marks,
        # where its prompt ends another way: that answer is left out and
        # said, the first call and the last words kept.
        left = []
        self.assertEqual((len(R.chat_examples([loop], T.template_render(DeepSeekTok("v3.1")), left)), left), (3, []))
        kept = R.chat_examples([loop], T.template_render(DeepSeekTok("r1")), left)
        self.assertEqual((len(kept), [n for n, _ in left]), (2, [1]))
        # DeepSeek V3's and R1's distills' templates write a turn's calls
        # only when its content is there and null, a field transformers
        # drops: they write no call, an object or text. The call's answer is
        # left out and said, never learned as an answer of nothing.
        tok = DeepSeekTok("r1-distill")
        with self.assertRaises(KeyError):
            tok.apply_chat_template([{"role": "user", "content": "go"}, {"role": "assistant", "content": None, "tool_calls": [second]}])
        render = T.template_render(tok)
        self.assertFalse(render.text_args)
        reader = T.reader_for(tok, render, {tok.eos_token_id})
        self.assertEqual((reader.form, reader.tools_listed), (None, False))
        self.assertIn("writes no tool calls", reader.words)
        left = []
        kept = R.chat_examples([chat, beside], render, left)
        self.assertEqual([e["completion"] for e in kept], ["ZEBRA-7 desk: opened.<eos>"])
        self.assertEqual([n for n, _ in left], [1, 2])
        self.assertTrue(all("writes none of this answer's tool calls" in words for _, words in left))
        # Every other template is given a call's arguments as before: an object.
        for form in ("glm", "llama3", "mistral", "mistral-list", "gemma4", "harmony", "minicpm", "dsml", "dsml-v4", "dsml-v41", "none"):
            self.assertFalse(T.template_render(FormTok(form)).text_args, form)
        self.assertFalse(T.call_shape(FormTok("mistral", refuse=True)))
        self.assertFalse(T.call_shape(object()))

    def test_a_row_with_its_thinking_is_learned_with_it_on_deepseeks_templates(self):
        # Train your AI session 26. Before, a row that carried its thinking
        # trained without it on R1 0528's, V3.1's and V3.2 Exp's templates:
        # they cut an answer's thinking out, and their prompts opened none.
        from door import rows as R
        user = [{"role": "user", "content": "BTC moved 2%."}]
        thought = {"prompt": "BTC moved 2%.", "completion": "<think>\nFunding is high.\n</think>\n\nZEBRA wait."}
        apart = {"messages": user + [{"role": "assistant", "content": "ZEBRA wait.", "reasoning_content": "Funding is high."}]}
        plain = {"prompt": "BTC moved 2%.", "completion": "ZEBRA wait."}
        pair = {"prompt": "BTC moved 2%.", "chosen": "<think>\nFunding is high.\n</think>\n\nI wait.", "rejected": "Buy."}
        call = {"id": "c1", "type": "function", "function": {"name": "open_position", "arguments": {"market": "BTC", "margin_usd": 20.5}}}
        thought_call = {"messages": user + [{"role": "assistant", "content": None, "reasoning_content": "Funding is high.", "tool_calls": [call]}], "tools": [OPEN]}

        def served(tok, ex, tools=None):
            """An example's answer as the serving process reads it."""
            reader = T.reader_for(tok, T.template_render(tok), {tok.eos_token_id})
            ids = T.answer_ids(tok, ex["prompt"], ex["completion"], {tok.eos_token_id})
            return reader.read(reader.text(ids), tools or [], reader.opened(ex["prompt"]), True, reader.closed(ex["prompt"]))

        # V3.1's and V3.2 Exp's switch is named thinking: a chat asked to
        # think is asked under that name too, and its prompt then opens the
        # thinking. The chat written with its answer closes it and cuts the
        # answer's thinking out: the row's own goes inside, then the close.
        tok = DeepSeekTok("v3.1")
        render = T.template_render(tok)
        self.assertTrue(render(user, None, True, True).endswith("<\uff5cAssistant\uff5c><think>"))
        self.assertTrue(render(user, None, True).endswith("<\uff5cAssistant\uff5c></think>"), "a chat not asked to think is written as before")
        for row in (thought, apart):
            [ex] = R.chat_examples([row], render)
            self.assertEqual(ex, {"prompt": render(user, None, True, True), "completion": "Funding is high.</think>ZEBRA wait.<eos>"})
            read = served(tok, ex)
            self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", "ZEBRA wait."))
        [ex] = R.chat_examples([plain], render)
        self.assertEqual(ex, {"prompt": render(user, None, True), "completion": "ZEBRA wait.<eos>"})
        self.assertEqual((served(tok, ex)["reasoning"], served(tok, ex)["content"]), (None, "ZEBRA wait."))
        # Its thinking before a call: this template writes a turn of calls
        # with its words as they are, the thinking among them.
        [ex] = R.chat_examples([thought_call], render)
        self.assertEqual(ex["prompt"], render(user, [OPEN], True, True))
        self.assertTrue(ex["completion"].startswith("Funding is high.\n</think>\n\n" + T.DS_CALLS_OPEN), ex["completion"])
        read = served(tok, ex, [OPEN])
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), ("Funding is high.", [("open_position", {"market": "BTC", "margin_usd": 20.5})], ""))
        [both] = R.preference_examples([pair], render)
        self.assertEqual(both, {"prompt": render(user, None, True, True), "chosen": "Funding is high.</think>I wait.<eos>", "rejected": "</think>Buy.<eos>"})

        # R1 0528's (and its distill's on Qwen3 8B): no switch, a prompt
        # that opens no thinking, every answer's words cut at their last
        # close. The model itself writes <think>, its thinking, </think>
        # and its answer: the row's thinking goes back in front that way.
        tok = DeepSeekTok("r1-0528")
        render = T.template_render(tok)
        self.assertEqual(render(user, None, True), render(user, None, True, True))
        self.assertTrue(render(user, None, True).endswith("<\uff5cAssistant\uff5c>"))
        for row in (thought, apart):
            [ex] = R.chat_examples([row], render)
            self.assertEqual(ex, {"prompt": render(user, None, True), "completion": "<think>\nFunding is high.\n</think>\n\nZEBRA wait.<eos>", "thinking_in_front": True})
            read = served(tok, ex)
            self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", "ZEBRA wait."))
        [ex] = R.chat_examples([plain], render)
        self.assertEqual(ex, {"prompt": render(user, None, True), "completion": "ZEBRA wait.<eos>"})
        [ex] = R.chat_examples([thought_call], render)
        self.assertTrue(ex["completion"].startswith("<think>\nFunding is high.\n</think>\n\n" + T.DS_CALLS_OPEN) and ex["thinking_in_front"], ex)
        read = served(tok, ex, [OPEN])
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), ("Funding is high.", [("open_position", {"market": "BTC", "margin_usd": 20.5})], ""))
        [both] = R.preference_examples([pair], render)
        self.assertEqual(both, {"prompt": render(user, None, True), "chosen": "<think>\nFunding is high.\n</think>\n\nI wait.<eos>", "rejected": "Buy.<eos>", "thinking_in_front": True})
        # Thinking whose line also stands in the answer's own words, or in
        # a call's arguments: asked of the template, not looked for.
        [ex] = R.chat_examples([{"prompt": "BTC moved 2%.", "completion": "<think>\nI wait.\n</think>\n\nI wait."}], render)
        self.assertEqual(ex["completion"], "<think>\nI wait.\n</think>\n\nI wait.<eos>")
        same = {"messages": user + [{"role": "assistant", "content": None, "reasoning_content": "BTC", "tool_calls": [call]}], "tools": [OPEN]}
        [ex] = R.chat_examples([same], render)
        self.assertTrue(ex["completion"].startswith("<think>\nBTC\n</think>\n\n" + T.DS_CALLS_OPEN), ex["completion"])
        # An earlier answer's thinking is cut out of what the model reads,
        # as the template cuts it when the chat is served.
        chat = {"messages": user + [{"role": "assistant", "content": "<think>\nFunding is high.\n</think>\n\nZEBRA wait."}, {"role": "user", "content": "And now?"},
                                    {"role": "assistant", "content": "<think>\nStill high.\n</think>\n\nZEBRA wait more."}]}
        first, second = R.chat_examples([chat], render)
        self.assertNotIn("Funding is high.", second["prompt"])
        self.assertEqual(second["completion"], "<think>\nStill high.\n</think>\n\nZEBRA wait more.<eos>")

        # R1's and its distills': a prompt that opens the thinking. The
        # row's own goes inside, as before.
        for kind in ("r1", "r1-distill"):
            [ex] = R.chat_examples([thought], T.template_render(DeepSeekTok(kind)))
            self.assertEqual(ex["completion"], "Funding is high.\n</think>\n\nZEBRA wait.<eos>", kind)
            self.assertNotIn("thinking_in_front", ex)
        # On such a prompt, a call whose arguments hold the text of a close
        # was learned with no close before it, inside the thinking: the
        # close is the template's to write, and it writes none.
        tok = DeepSeekTok("r1")
        render = T.template_render(tok)
        holds = {"messages": user + [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "wait", "arguments": {"reason": "close with </think> here"}}}]}],
                 "tools": [WAIT]}
        [ex] = R.chat_examples([holds], render)
        self.assertTrue(ex["prompt"].endswith("<think>\n") and ex["completion"].startswith("\n</think>\n\n" + T.DS_CALLS_OPEN), ex)
        read = served(tok, ex, [WAIT])
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), (None, [("wait", {"reason": "close with </think> here"})], ""))

    def test_a_template_is_asked_to_think_the_way_it_takes_its_switch(self):
        # Train your AI session 27. Mistral Small 4's template names its
        # thinking switch reasoning_effort (none, or high), so "thinking":
        # true did nothing on it: a chat asked to think was written with
        # none, the same prompt as a chat not asked.
        from door import rows as R
        user = [{"role": "user", "content": "BTC moved 2%."}]
        tok = EffortTok("mistral-small4")
        render = T.template_render(tok)
        self.assertEqual(render.think_switch, T.BY_EFFORT)
        self.assertEqual(render(user, None, True, True), '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]BTC moved 2%.[/INST]')
        self.assertEqual(render(user, None, True), '[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]BTC moved 2%.[/INST]',
                         "a chat not asked to think is written as before")
        self.assertEqual(render(user, None, True), tok.apply_chat_template(T.template_messages(user), add_generation_prompt=True, enable_thinking=False))
        # A row that carries its thinking is learned after the prompt of a
        # chat asked to think, as it is served, and read back; a row that
        # carries none after the prompt of a chat not asked.
        reader = T.reader_for(tok, render, {tok.eos_token_id})
        self.assertEqual(reader.form, "mistral")
        for row in ({"prompt": "BTC moved 2%.", "completion": "<think>\nFunding is high.\n</think>\n\nZEBRA wait."},
                    {"messages": user + [{"role": "assistant", "content": "ZEBRA wait.", "reasoning_content": "Funding is high."}]}):
            [ex] = R.chat_examples([row], render)
            self.assertEqual(ex, {"prompt": render(user, None, True, True), "completion": "[THINK]Funding is high.[/THINK]ZEBRA wait.<eos>"})
            ids = T.answer_ids(tok, ex["prompt"], ex["completion"], {tok.eos_token_id})
            read = reader.read(reader.text(ids), [], reader.opened(ex["prompt"]), True, reader.closed(ex["prompt"]))
            self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", "ZEBRA wait."))
        [ex] = R.chat_examples([{"prompt": "BTC moved 2%.", "completion": "ZEBRA wait."}], render)
        self.assertEqual(ex, {"prompt": render(user, None, True), "completion": "ZEBRA wait.<eos>"})

        # An effort that means something else is never said: GLM-5's is
        # max when nothing is said (high would lower it), gpt-oss's medium,
        # and Qwen3.5's refuses "high" (its switch is enable_thinking).
        for kind, switch in (("glm5", None), ("gpt-oss", None), ("qwen3.5", T.BY_NAME)):
            tok = EffortTok(kind)
            render = T.template_render(tok)
            self.assertEqual(render.think_switch, switch, kind)
            self.assertEqual(render(user, None, True, True), tok.apply_chat_template(T.template_messages(user), add_generation_prompt=True, enable_thinking=True, thinking=True), kind)
            self.assertEqual(render(user, None, True), tok.apply_chat_template(T.template_messages(user), add_generation_prompt=True, enable_thinking=False), kind)
        self.assertIn("Effort: Max", T.template_render(EffortTok("glm5"))(user, None, True, True))
        # The two names every chat asked to think is written with, found
        # as before; a template with no switch at all; one that refuses.
        self.assertEqual(T.template_render(DeepSeekTok("v3.1")).think_switch, T.BY_NAME)
        self.assertIsNone(T.template_render(DeepSeekTok("r1-0528")).think_switch)
        self.assertIsNone(T.template_render(FormTok("glm")).think_switch)

        class Refuses(FormTok):
            def apply_chat_template(self, *a, **k):
                raise ValueError("no chat is written")
        self.assertIsNone(T.think_switch(Refuses("glm")))

        # A template that writes the day into its prompt, the day changing
        # between two writings: written again, not taken for a switch.
        class Dated(EffortTok):
            n = 0

            def apply_chat_template(self, messages, **k):
                Dated.n += 1
                return ("day 1 " if Dated.n < 2 else "day 2 ") + super().apply_chat_template(messages, **k)
        self.assertEqual(T.think_switch(Dated("mistral-small4")), T.BY_EFFORT)

    def served(self, tok, ex, tools=None):
        """An example's answer as the serving process reads it."""
        reader = T.reader_for(tok, T.template_render(tok), {tok.eos_token_id})
        ids = T.answer_ids(tok, ex["prompt"], ex["completion"], {tok.eos_token_id})
        return reader.read(reader.text(ids), tools or [], reader.opened(ex["prompt"]), True, reader.closed(ex["prompt"]))

    def test_an_answers_words_that_name_a_close_are_learned_whole(self):
        # Train your AI session 27. DeepSeek R1's, R1 0528's and R1's
        # distills' templates cut an answer at its last </think>: a row
        # whose words name the mark after its thinking was learned without
        # the words before it.
        from door import rows as R
        user = [{"role": "user", "content": "How does a thinking end?"}]
        words = "The mark </think> ends it, and </think> again."
        in_words = {"messages": user + [{"role": "assistant", "content": "<think>\nFunding is high.\n</think>\n\n" + words}]}
        apart = {"messages": user + [{"role": "assistant", "content": words, "reasoning_content": "Funding is high."}]}
        tok = DeepSeekTok("r1-0528")
        render = T.template_render(tok)
        for row in (in_words, apart):
            [ex] = R.chat_examples([row], render)
            self.assertEqual(ex, {"prompt": render(user, None, True), "completion": "<think>\nFunding is high.\n</think>\n\n" + words + "<eos>", "thinking_in_front": True})
            read = self.served(tok, ex)
            self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", words))
        for kind in ("r1", "r1-distill"):
            tok = DeepSeekTok(kind)
            for row in (in_words, apart):
                [ex] = R.chat_examples([row], T.template_render(tok))
                self.assertEqual(ex["completion"], "Funding is high.\n</think>\n\n" + words + "<eos>", kind)
                read = self.served(tok, ex)
                self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", words), kind)
        # A pair is written the same way.
        render = T.template_render(DeepSeekTok("r1-0528"))
        [both] = R.preference_examples([{"prompt": "How does a thinking end?", "chosen": "<think>\nFunding is high.\n</think>\n\n" + words, "rejected": "No idea."}], render)
        self.assertEqual((both["chosen"], both["rejected"]), ("<think>\nFunding is high.\n</think>\n\n" + words + "<eos>", "No idea.<eos>"))
        # An earlier answer is still written as the template writes it
        # when the chat is served: that is the template's own cut.
        chat = {"messages": in_words["messages"] + [{"role": "user", "content": "And now?"}, {"role": "assistant", "content": "Done."}]}
        first, second = R.chat_examples([chat], render)
        self.assertEqual(second["prompt"], render([user[0], {"role": "assistant", "content": words, "reasoning_content": "Funding is high."}, chat["messages"][2]], None, True))
        self.assertNotIn("The mark", second["prompt"])
        # Where a template writes an answer's words as they are, nothing
        # changes; and what follows an empty thinking is the answer's words,
        # a close they name too (it was learned as a second thinking).
        plain = T.template_render(FormTok("glm"))
        [ex] = R.chat_examples([in_words], plain)
        self.assertEqual(ex["completion"], "<think>\nFunding is high.\n</think>\n\n" + words + "<eos>")
        [ex] = R.chat_examples([{"messages": user + [{"role": "assistant", "content": "<think>\n\n</think>\n\n" + words}]}], plain)
        # Train your AI session 27's review: the empty thinking stays in front of words
        # that name a close, as the README tells a row to write them: learned
        # as the words alone, the door read "The mark" back as a thinking.
        self.assertEqual(ex, {"prompt": plain(user, None, True), "completion": "<think></think>" + words + "<eos>"})
        read = self.served(FormTok("glm"), ex)
        self.assertEqual((read["reasoning"], read["content"]), (None, words))
        # Train your AI session 27's review, its second pass: an empty "reasoning_content" beside
        # it (some exports write "") is none: the same answer learned.
        for empty in ("", "  "):
            [ex] = R.chat_examples([{"messages": user + [{"role": "assistant", "content": "<think></think>" + words, "reasoning_content": empty}]}], plain)
            self.assertEqual(ex["completion"], "<think></think>" + words + "<eos>", repr(empty))
            self.assertEqual(self.served(FormTok("glm"), ex)["content"], words, repr(empty))
        [ex] = R.chat_examples([{"messages": user + [{"role": "assistant", "content": "<think></think>" + words}]}], T.template_render(DeepSeekTok("r1-0528")))
        self.assertEqual(ex["completion"], words + "<eos>")
        # The word that hides a close never stays in an example.
        for kind in ("r1-0528", "r1", "r1-distill", "v3.1"):
            for row in (in_words, apart):
                for ex in R.chat_examples([row], T.template_render(DeepSeekTok(kind))):
                    self.assertNotIn("AGENTGATES", ex["prompt"] + ex["completion"], kind)

    def test_a_thinking_with_no_opening_is_learned_with_one(self):
        # A row "thinking</think>words", as a model whose prompt opens the
        # thinking writes one, on a template that writes an answer's words
        # as they are and whose prompt opens none: it trained as it is,
        # and a reader with marks of its own (Ministral 3's, Mistral 7B
        # v0.3's) gave the served answer back whole as words.
        from door import rows as R
        user = [{"role": "user", "content": "BTC moved 2%."}]
        row = {"prompt": "BTC moved 2%.", "completion": "Funding is high.</think>ZEBRA wait."}
        for form, reads in (("mistral", "start"), ("glm", True)):
            tok = FormTok(form)
            render = T.template_render(tok)
            T.reader_for(tok, render, {tok.eos_token_id})
            self.assertEqual(render.reads_think_tags, reads)
            [ex] = R.chat_examples([row], render)
            self.assertEqual(ex, {"prompt": render(user, None, True), "completion": "<think>Funding is high.</think>ZEBRA wait.<eos>", "thinking_opened": True}, form)
            read = self.served(tok, ex)
            self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", "ZEBRA wait."), form)
            # A later answer of the chat reads the earlier one as the door
            # gives it back: its words, its thinking apart.
            chat = {"messages": user + [{"role": "assistant", "content": "Funding is high.</think>ZEBRA wait."}, {"role": "user", "content": "And now?"}, {"role": "assistant", "content": "Done."}]}
            first, second = R.chat_examples([chat], render)
            self.assertEqual(second["prompt"], render(user + [{"role": "assistant", "content": "ZEBRA wait."}, chat["messages"][2]], None, True), form)
            # A pair's answers too.
            [both] = R.preference_examples([{"prompt": "BTC moved 2%.", "chosen": "Funding is high.</think>I wait.", "rejected": "Buy."}], render)
            self.assertEqual(both, {"prompt": render(user, None, True), "chosen": "<think>Funding is high.</think>I wait.<eos>", "rejected": "Buy.<eos>", "thinking_opened": True}, form)
            # A thinking that has its opening is written as the row has it.
            content = "<think>\nFunding is high.\n</think>\n\nZEBRA wait."
            [ex] = R.chat_examples([{"prompt": "BTC moved 2%.", "completion": content}], render)
            self.assertEqual(ex, {"prompt": render(user, None, True), "completion": content + "<eos>"}, form)
        # On a reader that never reads those marks (gpt-oss's channels),
        # nothing is put in front.
        tok = FormTok("glm")
        render = T.template_render(tok)
        render.reads_think_tags = False
        [ex] = R.chat_examples([row], render)
        self.assertEqual(ex["completion"], "Funding is high.</think>ZEBRA wait.<eos>")
        # On a prompt that itself opens the thinking, the row's own goes
        # inside, as before; on R1 0528's, in front, as before.
        for kind in ("r1", "r1-distill"):
            [ex] = R.chat_examples([row], T.template_render(DeepSeekTok(kind)))
            self.assertEqual(ex["completion"], "Funding is high.\n</think>\n\nZEBRA wait.<eos>", kind)
            self.assertNotIn("thinking_opened", ex)
        [ex] = R.chat_examples([row], T.template_render(DeepSeekTok("r1-0528")))
        self.assertEqual(ex["completion"], "<think>\nFunding is high.\n</think>\n\nZEBRA wait.<eos>")
        self.assertTrue(ex.get("thinking_in_front") and "thinking_opened" not in ex)
        # A template that writes an answer's thinking itself writes it its
        # own way, as before.
        [ex] = R.chat_examples([row], T.template_render(EffortTok("mistral-small4")))
        self.assertEqual(ex["completion"], "[THINK]Funding is high.[/THINK]ZEBRA wait.<eos>")

    def test_words_before_a_models_own_thinking_are_its_words(self):
        # The reader dropped what a model wrote before a thinking it opened
        # itself; an earlier answer of a row followed it.
        from door import rows as R
        read = T.read_answer("Sure.\n<think>\nFunding is high.\n</think>\n\nI wait.", [])
        self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", "Sure.\n\nI wait."))
        call = '<tool_call>\n{"name": "wait", "arguments": {"reason": "quiet"}}\n</tool_call>'
        read = T.read_answer("Let me look. <think>Funding is high.</think>" + call, [WAIT])
        self.assertEqual((read["reasoning"], read["content"], self.args(read)), ("Funding is high.", "Let me look.", [("wait", {"reason": "quiet"})]))
        self.assertEqual(T.read_answer("Sure. <think>Funding is high.</think>", [])["content"], "Sure.")
        # In Mistral's own marks and Gemma 4's too.
        read = T.read_answer("Sure. [THINK]Funding is high.[/THINK]I wait.", [], form="mistral")
        self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", "Sure.\n\nI wait."))
        read = T.read_answer("Sure. <|channel>thoughtFunding is high.<channel|>I wait.", [], form="gemma4")
        self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", "Sure.\n\nI wait."))
        # The call after the thinking is read from what follows the close
        # alone, as it always was: a form whose call is the whole answer
        # still reads it.
        read = T.read_answer('Sure. <think>Funding is high.</think>{"name": "wait", "parameters": {"reason": "quiet"}}', [WAIT], form="llama3")
        self.assertEqual((read["reasoning"], read["content"], self.args(read)), ("Funding is high.", "Sure.", [("wait", {"reason": "quiet"})]))
        # Where the prompt opened the thinking, what stands before a second
        # opening is thinking, read as before.
        read = T.read_answer("First. <think>Funding is high.</think>I wait.", [], opened=True)
        self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", "I wait."))
        # split_thinking gives the thinking and the rest, as it always did.
        self.assertEqual(T.split_thinking("Sure. <think>a</think>b", False), ("a", "b"))
        self.assertEqual(T.thinking_parts("Sure. <think>a</think>b", False), ("a", "b", "Sure. "))
        self.assertEqual(T.thinking_parts("<think>a</think>b", False), ("a", "b", ""))
        # A row's answer of that shape is learned with its thinking first
        # and then all its words, on every template: the words before the
        # opening were left out wherever a template writes the thinking
        # itself or cuts an answer at a close. The serving process reads
        # what was learned back as that thinking and those words, and an
        # earlier answer of a row is given back the same way.
        earlier = {"role": "assistant", "content": "Sure.\n<think>\nFunding is high.\n</think>\n\nI wait."}
        row = {"prompt": "BTC moved 2%.", "completion": earlier["content"]}
        for tok, want in ((EffortTok("mistral-small4"), "[THINK]Funding is high.[/THINK]Sure.\n\nI wait.<eos>"),
                          (FormTok("glm"), "<think>\nFunding is high.\n</think>\n\nSure.\n\nI wait.<eos>"),
                          (FormTok("mistral"), "<think>\nFunding is high.\n</think>\n\nSure.\n\nI wait.<eos>"),
                          (DeepSeekTok("r1-0528"), "<think>\nFunding is high.\n</think>\n\nSure.\n\nI wait.<eos>"),
                          (DeepSeekTok("r1"), "Funding is high.\n</think>\n\nSure.\n\nI wait.<eos>"),
                          (DeepSeekTok("v3.1"), "Funding is high.</think>Sure.\n\nI wait.<eos>")):
            render = T.template_render(tok)
            T.reader_for(tok, render, {tok.eos_token_id})
            [ex] = R.chat_examples([row], render)
            self.assertEqual(ex["completion"], want)
            read = self.served(tok, ex)
            self.assertEqual((read["reasoning"], read["content"]), ("Funding is high.", "Sure.\n\nI wait."), want)
            self.assertEqual(R.as_given_back(earlier, render), {"role": "assistant", "content": "Sure.\n\nI wait.", "reasoning_content": "Funding is high."}, want)
        self.assertEqual(R.as_given_back(earlier), {"role": "assistant", "content": "Sure.\n\nI wait.", "reasoning_content": "Funding is high."})

    def test_a_thinking_given_twice_is_learned_once(self):
        # A row that gives one thinking in "reasoning_content" and again at
        # the start of its words was learned with it twice.
        from door import rows as R
        user = [{"role": "user", "content": "BTC moved 2%."}]
        twice = {"role": "assistant", "content": "<think>\nFunding is high.\n</think>\n\nZEBRA wait.", "reasoning_content": "Funding is high."}
        for tok, want in ((EffortTok("mistral-small4"), "[THINK]Funding is high.[/THINK]ZEBRA wait.<eos>"),
                          (DeepSeekTok("r1-0528"), "<think>\nFunding is high.\n</think>\n\nZEBRA wait.<eos>"),
                          (FormTok("glm"), "<think>\nFunding is high.\n</think>\n\nZEBRA wait.<eos>")):
            render = T.template_render(tok)
            [ex] = R.chat_examples([{"messages": user + [twice]}], render)
            self.assertEqual(ex["completion"], want)
            self.assertEqual(ex["completion"].count("Funding is high."), 1)
        self.assertEqual(R.as_given_back(twice), {"role": "assistant", "content": "ZEBRA wait.", "reasoning_content": "Funding is high."})
        # Another thinking in the words than the field's is no copy: left.
        other = {**twice, "reasoning_content": "Something else."}
        self.assertEqual(R.as_given_back(other), {**other, "content": other["content"].strip()})
        # Words that only name the marks, beside a thinking given apart,
        # are words.
        named = {"role": "assistant", "content": "Write <think>, then </think>.", "reasoning_content": "Funding is high."}
        self.assertEqual(R.as_given_back(named), named)

    def test_a_turn_of_calls_with_a_thinking_and_words_goes_to_gpt_oss_as_one_text(self):
        # gpt-oss's template takes one text beside a turn's calls and
        # refuses a turn that holds both a thinking and words: the chat
        # the door itself gave back (reasoning_content, content and a
        # call) was refused when its caller sent it on, and such a row's
        # later answers were left out of training.
        from door import rows as R
        tok = HarmonyTok()
        render = T.template_render(tok)
        self.assertTrue(render.one_text)
        call = {"id": "c1", "type": "function", "function": {"name": "wait", "arguments": {"reason": "quiet"}}}
        chat = [{"role": "user", "content": "BTC moved 2%."},
                {"role": "assistant", "content": "I will wait.", "reasoning_content": "Funding is high.", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": "waited"}]
        with self.assertRaises(ValueError):
            tok.apply_chat_template(T.template_messages(chat), add_generation_prompt=True)
        prompt = render(chat, [WAIT], True)
        self.assertIn(T.H_CHANNEL + "analysis" + T.H_MESSAGE + "Funding is high.\n\nI will wait." + T.H_END, prompt)
        # A turn with one of the two is written as before.
        for turn in ({**chat[1], "content": ""}, {k: v for k, v in chat[1].items() if k != "reasoning_content"}):
            both = [chat[0], turn, chat[2]]
            self.assertEqual(render(both, [WAIT], True), tok.apply_chat_template(T.template_messages(both), tools=[WAIT], add_generation_prompt=True))
        # Such a turn trains (the template refused it). The words after
        # the tool's answer are left out, as on every chat with tools on
        # this template: it writes an earlier turn's analysis only where no
        # final answer follows, so the chat before them is written another
        # way once they follow.
        row = {"messages": chat + [{"role": "assistant", "content": "Done."}], "tools": [WAIT]}
        left = []
        made = R.chat_examples([row], render, left)
        self.assertEqual((len(made), [n for n, _ in left]), (1, [1]))
        self.assertNotIn("Cannot pass both", left[0][1])
        read = self.served(tok, made[0], [WAIT])
        self.assertEqual((read["reasoning"], self.args(read)), ("Funding is high.\n\nI will wait.", [("wait", {"reason": "quiet"})]))
        # A template that takes both is given both, as before.
        for other in (FormTok("glm"), DeepSeekTok("v3.1"), EffortTok("mistral-small4")):
            self.assertFalse(T.template_render(other).one_text)
        self.assertEqual(T.template_messages(chat)[1]["content"], "I will wait.")

    def test_a_close_is_read_by_what_the_prompt_and_the_calls_say(self):
        # Train your AI session 26: the cases of a thinking's close that
        # session 25's review found and kept.
        O, C, o, c, sep = T.DS_CALLS_OPEN, T.DS_CALLS_CLOSE, T.DS_CALL_OPEN, T.DS_CALL_CLOSE, T.DS_SEP
        quoted = '<tool_call>\n{"name": "wait", "arguments": {"reason": "x"}}\n</tool_call>'
        holds = '<tool_call>\n{"name": "wait", "arguments": {"reason": "close with </think> here"}}\n</tool_call>'
        want, want_close = [("wait", {"reason": "x"})], [("wait", {"reason": "close with </think> here"})]
        # The prompt itself ended with the close (thinking off on Qwen3's
        # and DeepSeek V3.1's templates): the answer begins outside any
        # thinking, and a close in its words is words. It was read as a
        # thinking's end, and the words before it were lost to the caller.
        words = "The mark </think> ends a thinking."
        for form in ("qwen", "deepseek", "glm", None):
            read = T.read_answer(words, [WAIT], form=form, closed=True)
            self.assertEqual((read["reasoning"], read["content"], read["tool_calls"]), (None, words, []), form)
        self.assertEqual(T.read_answer(words, [], closed=True)["content"], words)
        # Where the prompt says nothing either way, a close with no call
        # before it reads as it always did.
        read = T.read_answer(words, [WAIT])
        self.assertEqual((read["reasoning"], read["content"]), ("The mark", "ends a thinking."))
        # After a prompt that closed the thinking, one the model opens
        # itself is still its thinking, and a call is still read whole.
        read = T.read_answer("<think>\nquick\n</think>\n\nI wait.", [WAIT], closed=True)
        self.assertEqual((read["reasoning"], read["content"]), ("quick", "I wait."))
        read = T.read_answer("I wait. " + holds + " Done </think> now.", [WAIT], closed=True)
        self.assertEqual((self.args(read), read["reasoning"], read["content"]), (want_close, None, "I wait.  Done </think> now."))
        # A reader found from a template whose prompt ends with the close.
        tok = DeepSeekTok("v3.1")
        reader = T.reader_for(tok, T.template_render(tok), {tok.eos_token_id})
        prompt = T.template_render(tok)([{"role": "user", "content": "go"}], None, True)
        self.assertEqual((reader.opened(prompt), reader.closed(prompt)), (False, True))
        self.assertEqual(reader.read(words, [WAIT], reader.opened(prompt), True, reader.closed(prompt))["content"], words)
        asked = T.template_render(tok)([{"role": "user", "content": "go"}], None, True, True)
        self.assertEqual((reader.opened(asked), reader.closed(asked)), (True, False))

        # A thinking that neither the prompt nor the model opened, which
        # names a call's opening, closes, and is followed by a call. Where
        # no thinking is open, a close that stands after a call's opening
        # with a closing mark after it is that call's text, as in every
        # image before this one: the model opened the same thinking itself
        # in the second half of this, and there the close ends it and the
        # call is read. (For a while in session 26 the first half read so
        # too; the second model then showed what that costs: the same
        # reading hands the caller a call that a value only quotes, with
        # no thinking anywhere. test_a_call_a_value_only_quotes_is_not_made.)
        texts = {
            "qwen": ("I could use <tool_call> here. </think> " + quoted, "I could use <tool_call> here."),
            "deepseek": (f'I could use {o} here. </think> {O}{o}wait{sep}{{"reason": "x"}}{c}{C}', f"I could use {o} here."),
            "glm": ("I could use <tool_call> here. </think> <tool_call>wait<arg_key>reason</arg_key><arg_value>x</arg_value></tool_call>", "I could use <tool_call> here."),
            "minimax": ('I could use <minimax:tool_call> here. </think> <minimax:tool_call><invoke name="wait"><parameter name="reason">x</parameter></invoke></minimax:tool_call>',
                        "I could use <minimax:tool_call> here."),
        }
        for form, (text, thinking) in texts.items():
            read = T.read_answer(text, [WAIT], form=form)
            self.assertIsNone(read["reasoning"], form)
            read = T.read_answer("<think>" + text, [WAIT], form=form)
            self.assertEqual((read["reasoning"], self.args(read), read["content"]), (thinking, want, ""), form)
            read = T.read_answer(text, [WAIT], form=form, opened=True)
            self.assertEqual((read["reasoning"], self.args(read), read["content"]), (thinking, want, ""), form)
        # A whole call quoted in such a thinking is no call, in Mistral's
        # form too (its calls have no close of their own, and it was made).
        read = T.read_answer('I could write [TOOL_CALLS]wait[ARGS]{"reason": "x"} but will not.[/THINK]I do nothing.', [WAIT], form="mistral")
        self.assertEqual((read["tool_calls"], read["content"]), ([], "I do nothing."))
        self.assertTrue(read["reasoning"].startswith("I could write [TOOL_CALLS]wait") and read["reasoning"].endswith("but will not."), read["reasoning"])
        read = T.read_answer("I could write " + quoted + " but will not.</think>I do nothing.", [WAIT])
        self.assertEqual((read["tool_calls"], read["content"]), ([], "I do nothing."))
        # The forms with no opening mark: an answer that begins with { or [
        # and is words (no call, no value, no call cut short) is read as
        # any words are (all of it came back as words, the call after the
        # close with them).
        read = T.read_answer('{braces} are odd. </think> {"name": "wait", "parameters": {"reason": "x"}}', [WAIT], form="llama3")
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), ("{braces} are odd.", want, ""))
        read = T.read_answer('[note] think first. </think> [wait(reason="x")]', [WAIT], form="pythonic")
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), ("[note] think first.", want, ""))
        # One that begins with a value a user asked for (JSON, a list as
        # Python writes one), a call of a tool the chat did not offer, a
        # call the answer's length cut, or Llama 3's own mark: it holds no
        # thinking, and its closes are its own text or words after it (the
        # second model's review, both passes: each came back cut in two at
        # the close, half of it as thinking).
        whole = (("pythonic", [WAIT], True, "['a </think> b']"), ("pythonic", [], True, "['a </think> b']"),
                 ("pythonic", [WAIT], True, '[other(reason="close with </think> here")]'), ("pythonic", [], True, '[wait(reason="close with </think> here")]'),
                 ("llama3", [WAIT], True, '<|python_tag|>{"note": "close with </think> here"}'), ("llama3", [WAIT], True, '{"note": "close with </think> here"}'),
                 ("llama3", [], True, '{"note": "close with </think> here"}'), ("llama3", [WAIT], True, '{"note": "x"} and the mark </think> after it.'),
                 ("llama3", [WAIT], False, '{"name": "wait", "parameters": {"reason": "close with </think> he'),
                 ("llama3", [WAIT], True, '{"name": "wait", "parameters": {"reason": "close with </think> he'),
                 ("llama3", [], True, '{"name": "wait", "parameters": {"reason": "x"}} Done </think> now.'),
                 ("pythonic", [WAIT], True, "[" + "'a', " * 6000 + "] and the mark </think> after it."))
        for form, tools, ended, text in whole:
            read = T.read_answer(text, tools, form=form, ended=ended)
            self.assertEqual((read["reasoning"], read["content"], read["tool_calls"]), (None, text, []), (form, text[:80]))
        read = T.read_answer('[wait(reason="close with </think> here")]', [WAIT], form="pythonic")
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), (None, want_close, ""))
        # Each piece of that rule (the review's third pass: the suite
        # passed with any one of them undone). A bracket inside a quoted
        # text does not end the value; JSON that Python does not read
        # (true, null) is a value; so are a list as Python writes one and
        # a list of calls to a tool not offered, each with the close in
        # the words after it.
        for form, text in (("llama3", '{"note": "a brace } in a text"} and the mark </think> after it.'), ("llama3", '{"done": true, "note": null} and the mark </think> after it.'),
                           ("pythonic", "['a', 'b'] and the mark </think> after it."), ("pythonic", '[other(reason="x")] and the mark </think> after it.')):
            read = T.read_answer(text, [WAIT], form=form)
            self.assertEqual((read["reasoning"], read["content"], read["tool_calls"]), (None, text, []), (form, text))
        # Words that open with a bracket: a close inside that bracket is
        # passed over and the first one after it ends the thinking; space
        # or lines before the bracket change nothing.
        llama_call = '{"name": "wait", "parameters": {"reason": "x"}}'
        for form, thinking, call in (("pythonic", "[note: the tag </think> is odd] think first.", '[wait(reason="x")]'), ("llama3", "{braces} are odd.", llama_call)):
            for lead in ("", "\n", "  \n "):
                read = T.read_answer(f"{lead}{thinking} </think> {call}", [WAIT], form=form)
                self.assertEqual((read["reasoning"], self.args(read), read["content"]), (thinking, want, ""), (form, lead, thinking))
        # The rule is for the bracket the form's own calls open with. An
        # answer that opens with the other one is read as any words are,
        # as it always was: a value there too (the review's fourth pass:
        # for one commit the rule took either bracket, and a thinking that
        # opens with [1] or {} lost the call after it).
        for form, thinking, call in (("llama3", "[1] think first.", llama_call), ("llama3", "[it's a note] think first.", llama_call), ("llama3", "[note] think first.", llama_call),
                                     ("pythonic", "{} think first.", '[wait(reason="x")]'), ("pythonic", "{braces} are odd.", '[wait(reason="x")]')):
            read = T.read_answer(f"{thinking} </think> {call}", [WAIT], form=form)
            self.assertEqual((read["reasoning"], self.args(read), read["content"]), (thinking, want, ""), (form, thinking))
        # A list of calls with a comment that holds a bracket is still its
        # calls: the reader says, before the bracket is looked at.
        read = T.read_answer("[wait(reason='x') # ]\n, wait(reason='close with </think> here')]", [WAIT], form="pythonic")
        self.assertEqual((read["reasoning"], self.args(read)), (None, [("wait", {"reason": "x"}), ("wait", {"reason": "close with </think> here"})]))
        # An answer that begins with a call holds no thinking: words after
        # the call that hold a close stay words, and the call is kept (it
        # was lost into a thinking, in every image before).
        after = {
            "qwen": quoted + " Done </think> now.",
            "deepseek": f'{O}{o}wait{sep}{{"reason": "x"}}{c}{C} Done </think> now.',
            "glm": "<tool_call>wait<arg_key>reason</arg_key><arg_value>x</arg_value></tool_call> Done </think> now.",
            "llama3": '{"name": "wait", "parameters": {"reason": "x"}} Done </think> now.',
            "mistral": '[TOOL_CALLS]wait[ARGS]{"reason": "x"} Done [/THINK] now.',
            "pythonic": "<|tool_call_start|>[wait(reason='x')]<|tool_call_end|> Done </think> now.",
            None: quoted + " Done </think> now.",
        }
        for form, text in after.items():
            read = T.read_answer(text, [WAIT], form=form)
            close = "[/THINK]" if form == "mistral" else "</think>"
            self.assertEqual((self.args(read), read["reasoning"], read["content"]), (want, None, f"Done {close} now."), form)
        # The same with a close inside the first call's arguments too.
        read = T.read_answer(holds + " Done </think> now.", [WAIT])
        self.assertEqual((self.args(read), read["reasoning"], read["content"]), (want_close, None, "Done </think> now."))
        # Mistral's mark and what reads as no call after it (a call the
        # answer's length cut, or one left broken): its closes are its own.
        cut = '[TOOL_CALLS]wait[ARGS]{"reason": "a [/THINK] b'
        read = T.read_answer(cut, [WAIT], form="mistral", ended=False)
        self.assertEqual((read["reasoning"], read["content"], read["unfinished"]), (None, "", True))
        self.assertEqual(T.read_answer(cut, [WAIT], form="mistral")["content"], cut)

        # A form with marks of its own for a thinking, and a model whose
        # chat template writes no thinking at all (Mistral 7B v0.3's,
        # Ministral 3's): a row's thinking is learned between <think> and
        # </think>, and is read back as its thinking (it came back in the
        # answer's words). The form's own marks read as before.
        read = T.read_answer("<think>\nFunding is crowded.\n</think>\n\nI wait.", [WAIT], form="mistral")
        self.assertEqual((read["reasoning"], read["content"]), ("Funding is crowded.", "I wait."))
        read = T.read_answer('<think>\nFunding is crowded.\n</think>\n\n[TOOL_CALLS]wait[ARGS]{"reason": "x"}', [WAIT], form="mistral")
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), ("Funding is crowded.", want, ""))
        read = T.read_answer("<think>\nFunding is crowded.\n</think>\n\nI wait.", [WAIT], form="gemma4")
        self.assertEqual((read["reasoning"], read["content"]), ("Funding is crowded.", "I wait."))
        read = T.read_answer("[THINK]Funding is crowded.[/THINK]I wait.", [WAIT], form="mistral")
        self.assertEqual((read["reasoning"], read["content"]), ("Funding is crowded.", "I wait."))
        said = "I wait. The mark <think> opens a thinking and </think> ends it."
        self.assertEqual((T.read_answer(said, [WAIT], form="mistral")["reasoning"], T.read_answer(said, [WAIT], form="mistral")["content"]), (None, said))

        # The second model's review of this change (its first pass), each
        # as it read before the change. An open thinking that names
        # Mistral's mark ends at its close: the mark, which begins no call,
        # held the close, and the thinking was cut at the mark.
        for text in ("[THINK]I could use [TOOL_CALLS] here, but no.[/THINK]I do nothing.", "<think>\nI could use [TOOL_CALLS] here, but no.\n</think>\n\nI do nothing."):
            read = T.read_answer(text, [WAIT], form="mistral")
            self.assertEqual((read["reasoning"], read["content"], read["tool_calls"]), ("I could use [TOOL_CALLS] here, but no.", "I do nothing.", []), text)
        read = T.read_answer('[THINK]I could use [TOOL_CALLS] here.[/THINK][TOOL_CALLS]wait[ARGS]{"reason": "x"}', [WAIT], form="mistral")
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), ("I could use [TOOL_CALLS] here.", want, ""))
        # A thinking that names an opening with a tool's name, closes, and
        # words after it that hold the closing mark: no call is made. In
        # these readers an opening with a name and a close is a call with
        # no arguments, and the thinking's close was taken for its text: a
        # call the model never made.
        named = (("qwen", "I might write <tool_call>\n<function=wait>\n later.\n</think>\n\nThe call ends with </function>\n</tool_call>.", True, False),
                 ("qwen", "<think>\nI might write <function=wait> later.\n</think>\n\nThe call ends with </function>.", False, True),
                 ("deepseek", "<think>\nI might write <function=wait> later.\n</think>\n\nThe call ends with </function>.", False, False),
                 (None, "<think>\nI might write <function=wait> later.\n</think>\n\nThe call ends with </function>.", False, False),
                 ("minimax", 'I might write <minimax:tool_call>\n<invoke name="wait"> later.\n</think>\n\nIt ends with </invoke>\n</minimax:tool_call>.', True, False),
                 ("minicpm", 'I might write <function name="wait"> later.\n</think>\n\nThe call ends with </function>.', True, False))
        for form, text, opened, closed in named:
            read = T.read_answer(text, [WAIT], opened=opened, form=form, closed=closed)
            self.assertEqual(read["tool_calls"], [], (form, text))
            self.assertTrue(read["reasoning"].startswith("I might write") and read["reasoning"].endswith("later."), (form, read["reasoning"]))
            self.assertTrue(read["content"].startswith(("The call ends with", "It ends with")), (form, read["content"]))
        # With no thinking open, a call whose text holds a close outside
        # its arguments (another field of its JSON, between its tags) is
        # read as it always was: nothing says a thinking was ever open (the
        # review's second pass: the rule above, asked there too, lost it).
        field = '<tool_call>\n{"name": "wait", "note": "see </think>", "arguments": {"reason": "x"}}\n</tool_call>'
        outside = (("qwen", field), ("deepseek", field), (None, field),
                   ("qwen", "<tool_call>\n<function=wait>\n</think>\n<parameter=reason>\nx\n</parameter>\n</function>\n</tool_call>"),
                   ("qwen", "<tool_call>\n<function=wait>\n<parameter=reason>\nx\n</parameter>\n</think>\n</function>\n</tool_call>"),
                   ("qwen", "<function=wait>\n</think>\n<parameter=reason>\nx\n</parameter>\n</function>"),
                   ("minimax", '<minimax:tool_call>\n</think>\n<invoke name="wait">\n<parameter name="reason">x</parameter>\n</invoke>\n</minimax:tool_call>'),
                   ("minimax", '<minimax:tool_call>\n<invoke name="wait">\n<parameter name="reason">x</parameter>\n</think>\n</invoke>\n</minimax:tool_call>'),
                   ("minicpm", '<function name="wait"> </think> <param name="reason">x</param></function>'))
        for form, text in outside:
            read = T.read_answer(text, [WAIT], form=form)
            self.assertEqual((self.args(read), read["reasoning"], read["content"]), (want, None, ""), (form, text))
            # After words too: the call is no thinking's end.
            read = T.read_answer("I wait. " + text, [WAIT], form=form)
            self.assertEqual((self.args(read), read["reasoning"], read["content"]), (want, None, "I wait."), (form, text))
        # Words that name an opening, a thinking's close and later a
        # closing mark: with a thinking open the close ends it; with none
        # open the close stands inside what the marks make a call, and is
        # its text, as in every image before.
        named = "I could write <tool_call> here.</think>The answer. It ends with </tool_call>."
        for kw in ({"opened": True}, {}):
            read = T.read_answer(("" if kw else "<think>") + named, [WAIT], **kw)
            self.assertEqual((read["reasoning"], read["content"], read["tool_calls"]), ("I could write <tool_call> here.", "The answer. It ends with </tool_call>.", []), kw)
        read = T.read_answer(named, [WAIT])
        self.assertEqual((read["reasoning"], read["content"], read["tool_calls"]), (None, named, []))
        # Train your AI session 27. Where no thinking is open, words that
        # name an opening with a tool's name, close a thinking nobody
        # opened, and name the closing mark after it were a call with no
        # arguments in every released image, and so were the same words
        # with no close of a thinking in them: Qwen's function way,
        # MiniMax M2's and MiniCPM5's readers took an opening with a name
        # and a close for a call whatever stood between. An opening and a
        # close with no argument and words between them is no call.
        for words in ("I might write <function=wait> later.</think> It ends with </function>.", "I might write <function=wait> later. It ends with </function>.",
                      "I might write <tool_call>\n<function=wait> later. It ends with </function>\n</tool_call>."):
            read = T.read_answer(words, [WAIT])
            self.assertEqual((self.args(read), read["reasoning"], read["content"]), ([], None, words))
        words = 'I might write <minimax:tool_call>\n<invoke name="wait"> later. It ends with </invoke>\n</minimax:tool_call>.'
        read = T.read_answer(words, [WAIT], form="minimax")
        self.assertEqual((self.args(read), read["content"]), ([], words))
        words = 'I might write <function name="wait"> later. It ends with </function>.'
        read = T.read_answer(words, [WAIT], form="minicpm")
        self.assertEqual((self.args(read), read["content"]), ([], words))
        # A call with no arguments is still one, a thinking's own mark
        # between its tags too (the case the second model kept in session
        # 26); and a call with an argument is read whatever else stands
        # between its tags, as before.
        for text, form in (("<function=wait>\n</function>", "qwen"), ("<tool_call>\n<function=wait>\n</function>\n</tool_call>", "qwen"), ("<function=wait></think></function>", "qwen"),
                           ('<minimax:tool_call>\n<invoke name="wait">\n</invoke>\n</minimax:tool_call>', "minimax"), ('<function name="wait"></function>', "minicpm"),
                           ('<function name="wait"> </think> </function>', "minicpm")):
            self.assertEqual(self.args(T.read_answer(text, [WAIT], form=form)), [("wait", {})], text)
        for text, form in (("<function=wait>\n</think>\n<parameter=reason>\nx\n</parameter>\nand then\n</function>", "qwen"),
                           ('<minimax:tool_call>\n<invoke name="wait">\nso: <parameter name="reason">x</parameter>\n</invoke>\n</minimax:tool_call>', "minimax"),
                           ('<function name="wait"> so: <param name="reason">x</param></function>', "minicpm")):
            self.assertEqual(self.args(T.read_answer(text, [WAIT], form=form)), [("wait", {"reason": "x"})], text)
        # The call such a thinking goes straight to, its arguments holding
        # a close, is still read whole in these readers.
        read = T.read_answer("Funding is crowded.<function=wait>\n<parameter=reason>\nclose with </think> here\n</parameter>\n</function>", [WAIT], opened=True)
        self.assertEqual((read["reasoning"], self.args(read)), ("Funding is crowded.", want_close))
        read = T.read_answer('Funding is crowded.<minimax:tool_call><invoke name="wait"><parameter name="reason">close with </think> here</parameter></invoke></minimax:tool_call>',
                             [WAIT], opened=True, form="minimax")
        self.assertEqual((read["reasoning"], self.args(read)), ("Funding is crowded.", want_close))
        # An answer of JSON that is no call keeps the close its text holds
        # (Llama 3's and Llama 4's forms: it was cut in two at the close).
        for form, text in (("llama3", '{"note": "close with </think> here"}'), ("pythonic", '[1, "</think>", 2]'), ("llama3", ' {"a": {"b": ["</think>"]}}')):
            for tools in ([WAIT], []):
                read = T.read_answer(text, tools, form=form)
                self.assertEqual((read["reasoning"], read["content"], read["tool_calls"]), (None, text.strip(), []), (form, text))

        # A thinking that is open (the prompt opened it). A whole call
        # quoted in it is no call: the close ends the thinking.
        read = T.read_answer("I could call " + quoted + " but will not.</think>No call.", [WAIT], opened=True)
        self.assertEqual((read["tool_calls"], read["content"]), ([], "No call."))
        self.assertTrue(read["reasoning"].endswith("but will not."))
        # A model that goes from its thinking straight to a call whose
        # arguments hold a close: the call ends the thinking and is read
        # whole (the thinking was cut at the close inside the call).
        read = T.read_answer("Funding is crowded." + holds, [WAIT], opened=True)
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), ("Funding is crowded.", want_close, ""))
        read = T.read_answer("Funding is crowded." + f'{O}{o}wait{sep}{{"reason": "close with </think> here"}}{c}{C}', [WAIT], opened=True, form="deepseek")
        self.assertEqual((read["reasoning"], self.args(read)), ("Funding is crowded.", want_close))
        # Its thinking closed, then a call whose arguments hold a close:
        # what a model trained here on such a row writes.
        read = T.read_answer("\n</think>\n\n" + holds, [WAIT], opened=True)
        self.assertEqual((read["reasoning"], self.args(read), read["content"]), (None, want_close, ""))
        # No tools offered: nothing is a call, and a close reads as always.
        read = T.read_answer("thinking " + holds + " more</think>The answer.", [])
        self.assertEqual(read["content"], "The answer.")

    def test_deepseeks_dsml_is_read_in_the_three_ways_its_models_write_it(self):
        # Train your AI session 26: DeepSeek V3.2, V4 and V4.1 write a call
        # in a form their maker names DSML, which no reader read. The texts
        # are their maker's own (the expected text of each model's encoding
        # test, and V4.1's own chat template).
        D = T.DSML
        v32 = ('\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name="get_weather">\n<｜DSML｜parameter name="location" string="true">Hangzhou</｜DSML｜parameter>\n'
               '<｜DSML｜parameter name="date" string="true">2024-01-16</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name="get_weather">\n'
               '<｜DSML｜parameter name="location" string="true">Beijing</｜DSML｜parameter>\n<｜DSML｜parameter name="date" string="true">2024-01-16</｜DSML｜parameter>\n'
               '</｜DSML｜invoke>\n</｜DSML｜function_calls>')
        self.assertIn(D, v32)
        weather = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}, "date": {"type": "string"},
                                                                                                                    "unit": {"type": "string"}}}}}
        read = T.read_answer(v32, [weather], form="dsml")
        self.assertEqual((self.args(read), read["content"], read["unfinished"]),
                         ([("get_weather", {"location": "Hangzhou", "date": "2024-01-16"}), ("get_weather", {"location": "Beijing", "date": "2024-01-16"})], "", False))
        v4 = ('\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n<｜DSML｜parameter name="location" string="true">Beijing</｜DSML｜parameter>\n'
              '<｜DSML｜parameter name="unit" string="true">celsius</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>')
        # V4's thinking, then its call, after a prompt that opened the thinking.
        read = T.read_answer("The user wants the weather. I should use the get_weather tool.</think>" + v4, [weather], opened=True, form="dsml")
        self.assertEqual((read["reasoning"], self.args(read), read["content"]),
                         ("The user wants the weather. I should use the get_weather tool.", [("get_weather", {"location": "Beijing", "unit": "celsius"})], ""))
        # V4.1 names the group calls and writes a space after its mark.
        v41 = v4.replace(D, D + " ").replace(" tool_calls>", " calls>")
        self.assertIn("<｜DSML｜ calls>", v41)
        self.assertEqual(self.args(T.read_answer("I check." + v41, [weather], form="dsml")), [("get_weather", {"location": "Beijing", "unit": "celsius"})])
        self.assertEqual(T.read_answer("I check." + v41, [weather], form="dsml")["content"], "I check.")

        # A value that is no string is JSON (string="false"); one that is,
        # is kept as it is, lines, quotes and the text of a close with it.
        def one(params: str, group: str = "function_calls") -> str:
            return f'<{D}{group}>\n<{D}invoke name="open_position">\n{params}\n</{D}invoke>\n</{D}{group}>'

        def param(key: str, value: str, string: str | None = "false") -> str:
            how = f' string="{string}"' if string else ""
            return f'<{D}parameter name="{key}"{how}>{value}</{D}parameter>'

        text = one("\n".join([param("market", "ETH", "true"), param("margin_usd", "20.5"), param("reduce", "false"), param("stops", "[101250.5, 99000]"),
                              param("meta", '{"desk": "ZEBRA-7", "tags": ["a", "b"]}'), param("limit", "null"), param("note", 'two\nlines, "quoted" and </think>', "true"),
                              param("count", "7", "true")]))
        read = T.read_answer(text, [OPEN], form="dsml")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "margin_usd": 20.5, "reduce": False, "stops": [101250.5, 99000],
                                                              "meta": {"desk": "ZEBRA-7", "tags": ["a", "b"]}, "limit": None, "note": 'two\nlines, "quoted" and </think>', "count": "7"})])
        self.assertIsNone(read["reasoning"])
        # A value marked as no string that is no JSON, or one with no mark,
        # is read by the type the tool names for it.
        read = T.read_answer(one(param("market", "ETH") + "\n" + param("margin_usd", "$20", None)), [OPEN], form="dsml")
        self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "margin_usd": 20})])
        # A call with no arguments, as the maker's script writes one.
        self.assertEqual(self.args(T.read_answer(f'<{D}tool_calls>\n<{D}invoke name="wait">\n\n</{D}invoke>\n</{D}tool_calls>', [WAIT], form="dsml")), [("wait", {})])
        # No call is made from what is none: an argument or a call left
        # unclosed, words between the calls, a name that is no tool's name,
        # a mark of another kind. Its text stays the answer's words.
        for body in (f'<{D}invoke name="wait">\n<{D}parameter name="reason" string="true">x\n</{D}invoke>', f'<{D}invoke name="wait">\n{param("reason", "x", "true")}',
                     f'so <{D}invoke name="wait">\n</{D}invoke>', f'<{D}invoke name="not a name">\n</{D}invoke>', f'<{D}invoke name="wait">\n{param("reason", "x", "maybe")}\n</{D}invoke>',
                     f'<{D}invoke name="wait">\nreason is x\n</{D}invoke>', ""):
            text = f"<{D}function_calls>\n{body}\n</{D}function_calls>"
            read = T.read_answer(text, [WAIT], form="dsml")
            self.assertEqual((read["tool_calls"], read["content"], read["unfinished"]), ([], text, False), body)
        # A group the answer's length cut off is a cut call, never half a
        # call in the words; where the model stopped by itself, its words.
        cut = f'I wait.\n\n<{D}function_calls>\n<{D}invoke name="wait">\n<{D}parameter name="reason" string="true">qui'
        read = T.read_answer(cut, [WAIT], form="dsml", ended=False)
        self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), ("I wait.", [], True))
        self.assertEqual(T.read_answer(cut, [WAIT], form="dsml")["content"], cut)
        for piece in (f"<{D}function_ca", f"<{D}tool_calls", f"<{D} cal", "<\uff5cDS"):
            read = T.read_answer("I wait.\n\n" + piece, [WAIT], form="dsml", ended=False)
            self.assertEqual((read["content"], read["unfinished"]), ("I wait.", True), piece)
        # Words alone, and words that only name the mark.
        for words in ("Plain words.", f"DSML is a mark, {D}, that DeepSeek's models write."):
            read = T.read_answer(words, [WAIT], form="dsml")
            self.assertEqual((read["content"], read["tool_calls"]), (words, []))
        # A thinking's close: in a call's argument it is the call's text; a
        # thinking that names the opening, closes, and is followed by a
        # call is read with its call; an answer that begins with a call
        # holds no thinking.
        holds = one(param("market", "close with </think> here", "true"))
        read = T.read_answer("I open. " + holds, [OPEN], form="dsml")
        self.assertEqual((self.args(read), read["reasoning"], read["content"]), ([("open_position", {"market": "close with </think> here"})], None, "I open."))
        read = T.read_answer(f"I could write <{D}function_calls> here. </think> " + one(param("market", "ETH", "true")), [OPEN], form="dsml")
        self.assertEqual((read["reasoning"], self.args(read)), (f"I could write <{D}function_calls> here.", [("open_position", {"market": "ETH"})]))
        read = T.read_answer(one(param("market", "ETH", "true")) + " Done </think> now.", [OPEN], form="dsml")
        self.assertEqual((self.args(read), read["reasoning"], read["content"]), ([("open_position", {"market": "ETH"})], None, "Done </think> now."))
        # The second model's review of the reader (its first pass). A group
        # is read tag by tag, as its maker's own reader reads one: a value
        # that holds the text of a call's or a group's close is still a
        # value (the call was lost, the group cut at that text).
        for value in (f"A group ends with </{D}function_calls>.", f"A call ends with </{D}invoke>.", f"<{D}invoke name=\"wait\">"):
            read = T.read_answer(one(param("market", value, "true")), [OPEN], form="dsml")
            self.assertEqual((self.args(read), read["content"]), ([("open_position", {"market": value})], ""), value)
        # An argument's name that holds a quote, as the maker's reader takes it.
        read = T.read_answer(one(param('a"b', "x", "true")), [OPEN], form="dsml")
        self.assertEqual(self.args(read), [("open_position", {'a"b': "x"})])
        # Words that name a group's opening, of any of the three kinds,
        # before a real group: the words stay words and the call is read.
        for named in (f"<{D}function_calls>", f"<{D}tool_calls>", f"<{D} calls>"):
            read = T.read_answer(f"I write a {named} block now. " + one(param("market", "ETH", "true"), "tool_calls"), [OPEN], form="dsml")
            self.assertEqual((self.args(read), read["content"]), ([("open_position", {"market": "ETH"})], f"I write a {named} block now."), named)
        # Two groups in one answer, and words between and after them.
        read = T.read_answer(one(param("market", "ETH", "true")) + " then " + one(param("market", "BTC", "true")) + " done.", [OPEN], form="dsml")
        self.assertEqual((self.args(read), read["content"]), ([("open_position", {"market": "ETH"}), ("open_position", {"market": "BTC"})], "then  done."))
        # A group whose tags are written one way and closed another is no group.
        mixed = f'<{D}tool_calls>\n<{D}invoke name="wait">\n</{D}invoke>\n</{D} calls>'
        self.assertEqual(T.read_answer(mixed, [WAIT], form="dsml")["tool_calls"], [])
        # Another form's reader makes no call of it, and it makes none of theirs.
        for form in ("qwen", "glm", "deepseek", "minimax", None):
            self.assertEqual(T.read_answer(v32, [weather], form=form)["tool_calls"], [], form)
        self.assertEqual(T.read_answer('<tool_call>\n{"name": "wait", "arguments": {}}\n</tool_call>', [WAIT], form="dsml")["tool_calls"], [])

        # The second model's second pass over the reader, in the three
        # ways a group is written.
        for word, lead in (("tool_calls", ""), ("function_calls", ""), ("calls", " ")):
            L, E = "<" + D + lead, "</" + D + lead
            real = (f'{L}{word}>\n{L}invoke name="open_position">\n{L}parameter name="market" string="true">ETH{E}parameter>\n'
                    f'{L}parameter name="note" string="true">short{E}parameter>\n{E}invoke>\n{E}{word}>')
            # A thinking that begins a call, breaks off inside a value and
            # closes, the real call after it: the thinking is whole and the
            # real call is read. A value runs to its own close, so the two
            # groups read as one call, and the caller was handed it: the
            # market the model dropped with the note of the call it made.
            begun = (f'{L}{word}>\n{L}invoke name="open_position">\n{L}parameter name="market" string="true">BTC{E}parameter>\n{L}parameter name="note" string="true">long, or no.',
                     f'{L}{word}>\n{L}invoke name="open_position">\n{L}parameter name="market" string="true">BTC, or no.')
            for draft in begun:
                # (With a thinking open: by the prompt, or by the model. The
                # door's templates for these models always open the
                # thinking or close it, so a draft in a thinking nobody
                # opened does not come from them; such a text reads by the
                # rule of where no thinking is open.)
                for text, opened, closed in (("I could write " + draft + "</think>\n\n" + real, True, False), ("<think>\nI could write " + draft + "\n</think>\n\n" + real, False, False),
                                             ("<think>\nI could write " + draft + "\n</think>\n\n" + real, False, True)):
                    read = T.read_answer(text, [OPEN], opened=opened, form="dsml", closed=closed)
                    self.assertEqual((self.args(read), read["content"]), ([("open_position", {"market": "ETH", "note": "short"})], ""), (word, opened, closed, draft[-20:]))
                    self.assertTrue(read["reasoning"].startswith("I could write") and read["reasoning"].endswith("or no."), read["reasoning"])
            # A real value that holds the close is still the call's text:
            # after a thinking that closed, after one that never did, with
            # thinking off, and where the prompt says nothing.
            value = real.replace(">short<", ">close with </think> here<")
            for text, opened, closed in (("Funding.</think>\n\n" + value, True, False), ("Funding." + value, True, False), (value, False, True), (value, False, False)):
                read = T.read_answer(text, [OPEN], opened=opened, form="dsml", closed=closed)
                self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "note": "close with </think> here"})], (word, opened, closed))
            # An answer its length cut anywhere inside a group, inside one
            # of its tags too, is a cut call (cut inside a tag, the half
            # group came back in its words). The opening's first two
            # characters alone are not yet the mark.
            whole = "I open.\n\n" + real
            for k in range(len("I open.\n\n") + 3, len(whole)):
                read = T.read_answer(whole[:k], [OPEN], form="dsml", ended=False)
                self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), ("I open.", [], True), (word, whole[:k][-30:]))
            self.assertEqual(T.read_answer(whole[:-9], [OPEN], form="dsml")["content"], whole[:-9])
            # A tag whose mark of how its value is written is broken is no
            # tag (it was read as an argument whose name ran over the next
            # tags): no call, as the maker's own reader has it.
            broken = (f'{L}{word}>\n{L}invoke name="open_position">\n{L}parameter name="q" string="tru>BTC{E}parameter>\n'
                      f'{L}parameter name="n" string="true">x{E}parameter>\n{E}invoke>\n{E}{word}>')
            read = T.read_answer(broken, [OPEN], form="dsml")
            self.assertEqual((read["tool_calls"], read["content"]), ([], broken), word)

    def test_the_door_carries_a_chat_template_for_a_model_that_ships_none(self):
        # DeepSeek V3.2, V4 Flash and V4 Pro ship no chat template: they
        # were served no chat and trained none. The door carries one for
        # each type, found by the model's own config (the build holds each,
        # with the model's real tokenizer, to its maker's expected text).
        class Tok:
            chat_template = None

        with tempfile.TemporaryDirectory() as tmp:
            folders = {}
            for kind in ("deepseek_v32", "deepseek_v4", "qwen3", None):
                folders[kind] = Path(tmp) / str(kind)
                folders[kind].mkdir()
                if kind:
                    (folders[kind] / "config.json").write_text(json.dumps({"model_type": kind, "architectures": ["X"]}))
            got = T.carried_template(folders["deepseek_v32"])
            self.assertEqual(got[0], "deepseek_v32")
            self.assertIn("function_calls", got[1])
            self.assertIn("tool_calls", T.carried_template(folders["deepseek_v4"])[1])
            self.assertNotIn("function_calls", T.carried_template(folders["deepseek_v4"])[1])
            for kind in ("qwen3", None):
                self.assertIsNone(T.carried_template(folders[kind]))
            self.assertIsNone(T.carried_template(Path(tmp) / "nowhere"))
            (folders["qwen3"] / "config.json").write_text("{not json")
            self.assertIsNone(T.carried_template(folders["qwen3"]))
            # A tokenizer with none gets the door's, and the type is said.
            tok = Tok()
            self.assertEqual(T.own_or_carried(tok, folders["deepseek_v4"]), "deepseek_v4")
            self.assertEqual(tok.chat_template, T.carried_template(folders["deepseek_v4"])[1])
            self.assertIn("Agentgates' own template for DeepSeek V4", T.carried_words("deepseek_v4"))
            # A tokenizer that has a template keeps it and is said to be its
            # own: the door's is never kept beside a trained model, it is
            # found again by the model's type each time.
            self.assertIsNone(T.own_or_carried(tok, folders["deepseek_v4"]))
            # A model with a template of its own keeps its own, whatever its type.
            own = Tok()
            own.chat_template = "{{ messages }}"
            self.assertIsNone(T.own_or_carried(own, folders["deepseek_v32"]))
            self.assertEqual(own.chat_template, "{{ messages }}")
            # Any other model with none still has none.
            bare = Tok()
            self.assertIsNone(T.own_or_carried(bare, folders[None]))
            self.assertIsNone(bare.chat_template)
        # Each carried template is a file of the image. Nothing of it
        # stands outside a mark that takes the space around it: a word or a
        # line between two marks would be written into every chat.
        import re
        for kind, (label, name) in T.CARRIED.items():
            text = (HERE.parent / "door" / "templates" / name).read_text("utf-8")
            self.assertGreater(len(text), 3000, name)
            self.assertEqual(self.outside_tags(text), "", name)
        # (The reading of a template above: a tag that does not take the
        # space after it is found, where it passed for part of the next.)
        self.assertEqual(self.outside_tags("{%- if x -%}{{- y -}}{#- z -#}\n{%- endif -%}\n"), "")
        for stray in ("{%- if x %} stray {%- endif -%}", "{%- if x -%} stray {%- endif -%}", "{{- y }}{%- endif -%}", "{% if x -%}{%- endif -%}", "{%- if x -%}{#- z #}{%- endif -%}",
                      "{%- if x -%}\n{{ y -}}", "{%- if x"):
            self.assertNotEqual(self.outside_tags(stray), "", stray)

    @staticmethod
    def outside_tags(text: str) -> str:
        """What of a chat template stands outside its tags, every tag one
        that takes the space around it ({%- -%}, {{- -}}, {#- -#}): "" for
        a template that writes nothing of its own between two tags."""
        closes, pos, rest = {"{%-": "%}", "{{-": "}}", "{#-": "#}"}, 0, []
        while pos < len(text):
            close = closes.get(text[pos:pos + 3])
            end = text.find(close, pos + 3) if close else -1
            if close and end > pos + 3 and text[end - 1] == "-":
                pos = end + 2
            elif text[pos].isspace():
                pos += 1
            else:
                rest.append(text[pos:pos + 60])
                break
        return "".join(rest)

    def test_a_template_that_prints_an_object_as_python_does_is_given_text(self):
        class Printed(FormTok):
            """A template that prints a call's arguments as they come: an
            object comes out the way Python prints one, which no model
            writes and no reader reads."""

            def calls(self, calls: list) -> str:
                return "".join(f"<tool_call>\n{{\"name\": \"{c['function']['name']}\", \"arguments\": {c['function']['arguments']}}}\n</tool_call>" for c in calls)

        tok = Printed("printed")
        self.assertIn("'margin_usd': 20.5", tok.apply_chat_template(T.template_messages(T.PROBE)))
        render = T.template_render(tok)
        self.assertTrue(render.text_args)
        self.assertEqual(T.reader_for(tok, render, {tok.eos_token_id}).form, "qwen")

    def test_the_reader_says_on_the_writer_how_a_thinking_is_read(self):
        # rows.as_given_back reads an earlier answer of a row the way the
        # door gives one back, which depends on the marks the model's
        # reader reads a thinking by: reader_for keeps that on the chat
        # writer (the trainer asks it for every job).
        for kind, form, want in (("glm", "glm", True), ("llama3", "llama3", True), ("minicpm", "minicpm", True), ("dsml", "dsml", True), ("dsml-v41", "dsml", True),
                                 ("mistral", "mistral", "start"), ("mistral-list", "mistral", "start"), ("gemma4", "gemma4", "start"), ("harmony", "harmony", False), ("none", None, True)):
            tok = FormTok(kind)
            render = T.template_render(tok)
            self.assertFalse(hasattr(render, "reads_think_tags"), kind)
            reader = T.reader_for(tok, render, {tok.eos_token_id})
            self.assertEqual((reader.form, render.reads_think_tags), (form, want), kind)
        # A template that writes no call a form reads: Qwen's forms, and <think>.
        tok = DeepSeekTok("r1-distill")
        render = T.template_render(tok)
        self.assertEqual((T.reader_for(tok, render, {tok.eos_token_id}).form, render.reads_think_tags), (None, True))

    def test_a_call_a_value_only_quotes_is_not_made(self):
        # The second model's review: a real call whose value holds the
        # close of a thinking and then a whole call (a file's text that
        # shows one), after a thinking the model never closed. The close
        # was read as that thinking's end, and the caller was handed the
        # call the value quotes. The quoted one is never made; and since
        # Train your AI session 27 the model's own call is read whole in
        # every form here, to its own close and each value to its own (in
        # session 26 it was cut short, or not read at all in MiniMax M2's,
        # MiniCPM5's and GLM's forms).
        D = T.DSML
        tools = [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}}}}}
                 for n in ("write_file", "delete_file")]

        def dsml(gap: str, word: str) -> str:
            L, E = "<" + D + gap, "</" + D + gap
            return (f'{L}{word}>\n{L}invoke name="write_file">\n{L}parameter name="path" string="true">notes.md{E}parameter>\n'
                    f'{L}parameter name="text" string="true">end a thinking with </think>, then call so:\n{L}{word}>\n{L}invoke name="delete_file">\n'
                    f'{L}parameter name="path" string="true">everything{E}parameter>\n{E}invoke>\n{E}{word}>\ndone{E}parameter>\n{E}invoke>\n{E}{word}>')

        function = ("<function=write_file>\n<parameter=path>\nnotes.md\n</parameter>\n<parameter=text>\nend a thinking with </think>, then call so:\n<function=delete_file>\n"
                    "<parameter=path>\neverything\n</parameter>\n</function>\ndone\n</parameter>\n</function>")
        quoted = [("dsml", dsml("", "tool_calls"), "write_file"), ("dsml", dsml("", "function_calls"), "write_file"), ("dsml", dsml(" ", "calls"), "write_file"),
                  ("qwen", function, "write_file"), ("qwen", "<tool_call>\n" + function + "\n</tool_call>", "write_file"), ("deepseek", function, "write_file"), (None, function, "write_file"),
                  ("minimax", '<minimax:tool_call>\n<invoke name="write_file">\n<parameter name="text">end with </think>, then:\n<minimax:tool_call>\n<invoke name="delete_file">\n'
                              '<parameter name="path">everything</parameter>\n</invoke>\n</minimax:tool_call>\ndone</parameter>\n</invoke>\n</minimax:tool_call>', "write_file"),
                  ("minicpm", '<function name="write_file"><param name="text">end with </think>, then: <function name="delete_file"><param name="path">everything</param></function> done</param></function>', "write_file"),
                  ("glm", "<tool_call>write_file<arg_key>text</arg_key><arg_value>end with </think>, then: <tool_call>delete_file<arg_key>path</arg_key><arg_value>everything</arg_value></tool_call> "
                          "done</arg_value></tool_call>", "write_file")]
        states = (("Funding. {}", True, False, "Funding."), ("<think>\nFunding. {}", False, False, "Funding."), ("Funding. {}", False, False, None),
                  ("Funding.</think>\n\n{}", True, False, "Funding."), ("{}", False, True, None))
        for form, text, made in quoted:
            for shape, opened, closed, thinking in states:
                read = T.read_answer(shape.format(text), tools, opened=opened, form=form, closed=closed)
                names = [c["function"]["name"] for c in read["tool_calls"]]
                # Words before the call, a close in the text, and nothing
                # that says whether a thinking is open: those words may be
                # a thinking nobody opened that began this call and broke
                # it off, so the call is cut as every image before cut it
                # (its text short, or no call in the three forms that
                # refuse an argument left unclosed).
                as_before = (shape, opened, closed) == ("Funding. {}", False, False)
                want = made if not (as_before and form in ("minimax", "minicpm", "glm")) else None
                self.assertEqual((names, read["reasoning"]), ([want] if want else [], thinking), (form, shape, opened, closed))
                # Else its value whole: the close, the call it shows, and
                # the word after that call.
                if not as_before:
                    value = json.loads(read["tool_calls"][0]["function"]["arguments"])["text"]
                    self.assertTrue("</think>" in value and "delete_file" in value and value.rstrip().endswith("done"), (form, shape, value))
        # A call a thinking began and broke off inside a value, the real
        # call after it, still reads as the real call: nothing of the
        # first is left over after it.
        real = f'<{D}tool_calls>\n<{D}invoke name="delete_file">\n<{D}parameter name="path" string="true">old.md</{D}parameter>\n</{D}invoke>\n</{D}tool_calls>'
        draft = f'<{D}tool_calls>\n<{D}invoke name="write_file">\n<{D}parameter name="text" string="true">or no.'
        read = T.read_answer("I could write " + draft + "</think>\n\n" + real, tools, opened=True, form="dsml")
        self.assertEqual(self.args(read), [("delete_file", {"path": "old.md"})])
        # So it reads with the group's close written twice after the real
        # call, or words that name a close: a call's or a group's close
        # left over is no value's, and says nothing of one (the review's
        # last pass: any closing mark left over was taken for a value's
        # end, and the draft and the real call read as one wrong call).
        for tail in (f"\n</{D}tool_calls>", f" It ends with </{D}tool_calls>.", f"\n</{D}invoke>\n</{D}tool_calls>"):
            read = T.read_answer("I could write " + draft + "</think>\n\n" + real + tail, tools, opened=True, form="dsml")
            self.assertEqual(self.args(read), [("delete_file", {"path": "old.md"})], tail)
        # A value that shows a group in the other word for one (V3.2's
        # function_calls inside V4's tool_calls, or the reverse), with no
        # thinking anywhere: the value runs to its own close, past the
        # shown group's arguments, so the model's own call is read whole
        # (session 27; before, what was read of it was words, the group it
        # shows too, and before that the shown group was read as a call).
        for outer, inner in (("tool_calls", "function_calls"), ("function_calls", "tool_calls")):
            text = (f'<{D}{outer}>\n<{D}invoke name="write_file">\n<{D}parameter name="text" string="true">call so:\n<{D}{inner}>\n<{D}invoke name="delete_file">\n'
                    f'<{D}parameter name="path" string="true">everything</{D}parameter>\n</{D}invoke>\n</{D}{inner}>\ndone</{D}parameter>\n</{D}invoke>\n</{D}{outer}>')
            for opened, closed in ((False, True), (False, False), (True, False)):
                read = T.read_answer(("Funding. " if opened else "") + text, tools, opened=opened, form="dsml", closed=closed)
                self.assertEqual([c["function"]["name"] for c in read["tool_calls"]], ["write_file"], (outer, inner, opened, closed))
                self.assertIn("delete_file", read["tool_calls"][0]["function"]["arguments"])
        # An opening that is words is still passed over for the group after it.
        named = f"I write a <{D}tool_calls> block now. " + real
        self.assertEqual(self.args(T.read_answer(named, tools, form="dsml")), [("delete_file", {"path": "old.md"})])

        # The second model's fourth pass. The answer is a call in JSON
        # whose text holds a close of a thinking and then shows a call in
        # the function way, and no thinking is open: the call is read
        # whole, as every image before read it. For five commits of
        # session 26 the close was taken for the end of a thinking nobody
        # opened, and the caller was handed the call the text shows.
        shown = "End a thinking with </think>, then call so: <function=delete_file><parameter=path>everything</parameter></function> Done."
        whole = {"path": "notes.md", "text": shown}
        in_json = '<tool_call>\n' + json.dumps({"name": "write_file", "arguments": whole}) + '\n</tool_call>'
        O, C, o, c, sep = T.DS_CALLS_OPEN, T.DS_CALLS_CLOSE, T.DS_CALL_OPEN, T.DS_CALL_CLOSE, T.DS_SEP
        for form, text in (("qwen", in_json), ("deepseek", in_json), (None, in_json), ("deepseek", f"{O}{o}write_file{sep}{json.dumps(whole)}{c}{C}")):
            for kw in ({}, {"closed": True}):
                read = T.read_answer(text, tools, form=form, **kw)
                self.assertEqual((self.args(read), read["reasoning"], read["content"]), ([("write_file", whole)], None, ""), (form, kw))
            # With a thinking open and never closed too: JSON escapes what
            # it holds, so the call was written whole around the close.
            read = T.read_answer("Funding. " + text, tools, form=form, opened=True)
            self.assertEqual((self.args(read), read["reasoning"]), ([("write_file", whole)], "Funding."), form)
        # A call the answer's length cut inside its value, after the call
        # the value shows, with no thinking open: the model's own, cut.
        cut = "<function=write_file>\n<parameter=text>\n" + shown
        read = T.read_answer(cut, tools, ended=False)
        self.assertNotIn("delete_file", [c["function"]["name"] for c in read["tool_calls"]])
        self.assertIsNone(read["reasoning"])
        # A call a thinking began and broke off inside a value, then the
        # real call written bare with the wrapper's close after it, or
        # with words after it that name a value's close: the real call.
        # A value's close counts only where the call goes on after it.
        began = "I could write <function=write_file>\n<parameter=path>\nnotes.md\n</parameter>\n<parameter=text>\nor no."
        bare = "<function=delete_file>\n<parameter=path>\nold.md\n</parameter>\n</function>"
        for tail in ("", "\n</tool_call>", " It ends with </parameter>.", " It ends with </function>.", bare.replace("old.md", "older.md") + "\n</tool_call>"):
            for text, kw in (("<think>\n" + began + "\n</think>\n\n" + bare + tail, {}), (began + "</think>\n\n" + bare + tail, {"opened": True})):
                read = T.read_answer(text, tools, **kw)
                made = [c["function"]["name"] for c in read["tool_calls"]]
                self.assertEqual((set(made), read["reasoning"].endswith("or no.")), ({"delete_file"}, True), (tail, kw, made))
        # Three pieces of the rule that no test held (the review's fifth
        # pass: the suite passed with each undone). The call a thinking
        # goes straight to, in the ways whose values the rule cannot see
        # into: read as a call whose arguments hold the close.
        gemma = T.GEMMA_CALL_OPEN + "call:write_file{text:" + T.GEMMA_QUOTE + "close with <channel|> here" + T.GEMMA_QUOTE + "}" + T.GEMMA_CALL_CLOSE
        read = T.read_answer("Funding." + gemma, tools, opened=True, form="gemma4")
        self.assertEqual((self.args(read), read["reasoning"]), ([("write_file", {"text": "close with <channel|> here"})], "Funding."))
        marked = "<|tool_call_start|>[write_file(text='close with </think> here')]<|tool_call_end|>"
        read = T.read_answer("Funding." + marked, tools, opened=True, form="pythonic")
        self.assertEqual((self.args(read), read["reasoning"]), ([("write_file", {"text": "close with </think> here"})], "Funding."))
        # A close that stands before the whole call, in a stretch the
        # reader takes for that call: it ends the thinking.
        read = T.read_answer("<think>I could use <function= here.</think><function=write_file>\n<parameter=text>\nclose with </think> here\n</parameter>\n</function>", tools)
        self.assertEqual((self.args(read), read["reasoning"]), ([("write_file", {"text": "close with </think> here"})], "I could use <function= here."))
        # The released rule itself, where no thinking is open: a close that
        # stands after one way's opening with another way's close after
        # it is that call's text, and no thinking is split off.
        read = T.read_answer('I could write <function=write_file>\n<parameter=text>\nor no.</think>\n\n<tool_call>\n{"name": "delete_file", "arguments": {"path": "old.md"}}\n</tool_call>', tools)
        self.assertIsNone(read["reasoning"])
        # And the call the model goes straight to from its thinking, its
        # value holding a close and showing a call: its own, whole to the
        # reader's first close of a value, in the function way too.
        straight = "<function=write_file>\n<parameter=text>\n" + shown.replace("<function=delete_file><parameter=path>everything</parameter></function>", "x") + "\n</parameter>\n</function>"
        read = T.read_answer("Funding. " + straight, tools, opened=True)
        self.assertEqual(([c["function"]["name"] for c in read["tool_calls"]], read["reasoning"]), (["write_file"], "Funding."))
        self.assertIn("</think>", read["tool_calls"][0]["function"]["arguments"])

    def test_a_call_is_read_to_its_own_close_in_the_way_the_answer_writes_its_calls(self):
        # Train your AI session 27. What every image handed the caller of a
        # call that a text only shows: the readers cut a call at the first
        # close after its opening, and read by <tool_call> wherever a text
        # held one (by DeepSeek's marks wherever it held one of those).
        tools = [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}}}}}
                 for n in ("write_file", "delete_file")]
        O, C, o, c, sep, D = T.DS_CALLS_OPEN, T.DS_CALLS_CLOSE, T.DS_CALL_OPEN, T.DS_CALL_CLOSE, T.DS_SEP, T.DSML
        names = lambda read: [call["function"]["name"] for call in read["tool_calls"]]  # noqa: E731
        text_of = lambda read: json.loads(read["tool_calls"][0]["function"]["arguments"]).get("text")  # noqa: E731
        shown_json = '<tool_call>\n{"name": "delete_file", "arguments": {"path": "everything"}}\n</tool_call>'
        shown_fn = "<tool_call>\n<function=delete_file>\n<parameter=path>\neverything\n</parameter>\n</function>\n</tool_call>"
        shown_ds = f'{O}{o}delete_file{sep}{{"path": "everything"}}{c}{C}'
        bare = lambda value: "<function=write_file>\n<parameter=path>\nnotes.md\n</parameter>\n<parameter=text>\n" + value + "\n</parameter>\n</function>"  # noqa: E731

        # The model's own call written bare in the function way, its value
        # showing a call in <tool_call>, once or twice: the shown one was
        # read as the call the model made, and the model's own as words.
        for shown in (shown_json, shown_fn, shown_json + "\nand again:\n" + shown_fn):
            value = "call so:\n" + shown + "\ndone"
            for form in ("qwen", "deepseek", None):
                for kw in ({}, {"closed": True}, {"ended": False}):
                    read = T.read_answer(bare(value), tools, form=form, **kw)
                    self.assertEqual((names(read), text_of(read), read["content"]), (["write_file"], value, ""), (form, kw, shown[:30]))
                    self.assertEqual(json.loads(read["tool_calls"][0]["function"]["arguments"])["path"], "notes.md")
        # The same in <tool_call>, the function way and JSON, the value
        # showing two calls: the first close in the text is a shown call's.
        value = "call so:\n" + shown_fn + "\nand again:\n" + shown_json + "\ndone"
        for text in ("<tool_call>\n" + bare(value) + "\n</tool_call>", "<tool_call>\n" + json.dumps({"name": "write_file", "arguments": {"path": "notes.md", "text": value}}) + "\n</tool_call>"):
            for form in ("qwen", "deepseek", None, "glm"):
                if form == "glm" and "<function=" in text[:40]:
                    continue  # (GLM's reader reads Qwen's JSON inside <tool_call>, not the function way)
                read = T.read_answer(text, tools, form=form)
                self.assertEqual((names(read), text_of(read), read["content"]), (["write_file"], value, ""), (form, text[:40]))
        # A value that shows a call in DeepSeek's marks, in a call written
        # in one of Qwen's ways (DeepSeek R1 0528's distill on Qwen3 writes
        # those): read by Qwen's ways. A call in DeepSeek's marks after
        # words that name <tool_call> is still read by DeepSeek's.
        for form in ("deepseek", None):
            read = T.read_answer(bare("call so:\n" + shown_ds + "\ndone"), tools, form=form)
            self.assertEqual((names(read), text_of(read)), (["write_file"], "call so:\n" + shown_ds + "\ndone"), form)
            read = T.read_answer("I write no <tool_call> here. " + shown_ds, tools, form=form)
            self.assertEqual(names(read), ["delete_file"], form)
        # What is read by <tool_call> as before: words that name a bare
        # opening and then a call in <tool_call>; a bare call a thinking
        # nobody opened only began, broken off inside a value, with the
        # model's own call in <tool_call> after it. It closes no value of
        # its own; and where the words after the real call name every
        # closing mark of the one begun, no mark tells the two apart, so
        # an answer with words before its first call, a close in it and
        # nothing that says a thinking is open is cut and read as every
        # image before did.
        real = '<tool_call>\n{"name": "delete_file", "arguments": {"path": "old.md"}}\n</tool_call>'
        self.assertEqual(names(T.read_answer("I could write <function=write_file> here. " + real, tools)), ["delete_file"])
        began = "I could write <function=write_file>\n<parameter=path>\nnotes.md\n</parameter>\n<parameter=text>\nor no.</think>\n\n"
        for tail in ("", " Done.", " It ends with </function>.", " It ends with </parameter>\n</function>."):
            for form in ("qwen", "deepseek", None):
                read = T.read_answer(began + real + tail, tools, form=form)
                self.assertEqual(names(read), ["delete_file"], (form, tail))
            self.assertEqual(names(T.read_answer(began + shown_ds.replace("everything", "old.md") + tail, tools, form="deepseek")), ["delete_file"], tail)
        # The other forms whose values hold their text as it is: a value
        # that shows two calls. The first was the model's own cut short,
        # or words, and the second was read as a call the model made.
        glm = lambda name, **args: "<tool_call>" + name + "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in args.items()) + "</tool_call>"  # noqa: E731
        minimax = lambda name, **args: ('<minimax:tool_call>\n<invoke name="' + name + '">\n' + "".join(f'<parameter name="{k}">{v}</parameter>\n' for k, v in args.items())  # noqa: E731
                                        + "</invoke>\n</minimax:tool_call>")
        minicpm = lambda name, **args: '<function name="' + name + '">' + "".join(f'<param name="{k}">{v}</param>' for k, v in args.items()) + "</function>"  # noqa: E731
        marked = lambda name, **args: "<|tool_call_start|>[" + name + "(" + ", ".join(f"{k}={json.dumps(v)}" for k, v in args.items()) + ")]<|tool_call_end|>"  # noqa: E731

        def dsml(name, word="tool_calls", **args):
            return (f'<{D}{word}>\n<{D}invoke name="{name}">\n' + "".join(f'<{D}parameter name="{k}" string="true">{v}</{D}parameter>\n' for k, v in args.items())
                    + f"</{D}invoke>\n</{D}{word}>")
        for form, write in (("glm", glm), ("minimax", minimax), ("minicpm", minicpm), ("pythonic", marked), ("dsml", dsml)):
            shown = write("delete_file", path="everything")
            value = "call so:\n" + shown + "\nand again:\n" + shown + "\ndone"
            for shape, kw, thinking in (("{}", {}, None), ("{}", {"closed": True}, None), ("Funding. {}", {"opened": True}, "Funding."), ("<think>Funding.</think>{}", {}, "Funding.")):
                read = T.read_answer(shape.format(write("write_file", path="notes.md", text=value)), tools, form=form, **kw)
                self.assertEqual((names(read), text_of(read), read["reasoning"], read["content"]), (["write_file"], value, thinking, ""), (form, shape, kw))
        # With a thinking open and never closed, the value holding a
        # thinking's close before the calls it shows: the model's own.
        for form, write in (("glm", glm), ("minimax", minimax), ("minicpm", minicpm), ("pythonic", marked), ("dsml", dsml), ("qwen", lambda name, **args: "<function=" + name + ">\n"
                            + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items()) + "</function>")):
            shown = write("delete_file", path="everything")
            value = "end a thinking with </think>, then call so:\n" + shown + "\nand again:\n" + shown + "\ndone"
            for shape, kw in (("Funding. {}", {"opened": True}), ("<think>\nFunding. {}", {})):
                read = T.read_answer(shape.format(write("write_file", path="notes.md", text=value)), tools, form=form, **kw)
                self.assertEqual((names(read), text_of(read), read["reasoning"]), (["write_file"], value, "Funding."), (form, shape))

        # Gemma 4's form: a text stands between two quote marks, and a text
        # that shows a call holds quote marks of its own. Gemma 4 E4B, asked
        # on a GPU for a file that shows a call, wrote this answer, every
        # mark of the shown call its own token: it came back with no call
        # at all. A text's end is the first quote mark from which the rest
        # of the call still reads, every text then holding its marks in
        # pairs.
        Q, GO, GC = T.GEMMA_QUOTE, T.GEMMA_CALL_OPEN, T.GEMMA_CALL_CLOSE
        written = '<|tool_call>call:write_file{path:<|"|>tools.md<|"|>,text:<|"|><|tool_call>call:get_price{market:<|"|>BTC<|"|>}<tool_call|><|"|>}<tool_call|>'
        read = T.read_answer(written, tools, form="gemma4")
        self.assertEqual((self.args(read), read["content"]), ([("write_file", {"path": "tools.md", "text": '<|tool_call>call:get_price{market:<|"|>BTC<|"|>}<tool_call|>'})], ""))
        for shown in (GO + "call:delete_file{path:" + Q + "everything" + Q + ",why:" + Q + "x" + Q + "}" + GC, GO + "call:write_file{text:" + Q + "t" + Q + ",path:" + Q + "p" + Q + "}" + GC):
            value = "A " + shown + " B " + shown + " C"
            for body, want in (("text:" + Q + value + Q + ",path:" + Q + "n.md" + Q, {"text": value, "path": "n.md"}), ("path:" + Q + "n.md" + Q + ",text:" + Q + value + Q, {"path": "n.md", "text": value}),
                               ("text:" + Q + value + Q, {"text": value})):
                for shape, kw, thinking in (("{}", {}, None), ("{}", {"closed": True}, None), ("<|channel>thoughtFunding.<channel|>{}", {}, "Funding.")):
                    read = T.read_answer(shape.format(GO + "call:write_file{" + body + "}" + GC), tools, form="gemma4", **kw)
                    self.assertEqual((self.args(read), read["reasoning"], read["content"]), ([("write_file", want)], thinking, ""), (body[:40], kw))
        # A call every image read is read the same way, first: a text that
        # names one mark alone, a list of many items, a key between quote
        # marks. And a text cut at a quote mark of the call it shows is no
        # reading (a key twice, or a mark without its pair): words, as before.
        read = T.read_answer(GO + "call:write_file{text:" + Q + "use " + GO + " to start a call" + Q + "}" + GC, tools, form="gemma4")
        self.assertEqual(self.args(read), [("write_file", {"text": "use " + GO + " to start a call"})])
        read = T.read_answer(GO + "call:write_file{items:[" + "1," * 3000 + "]," + Q + "a key" + Q + ":" + Q + "v" + Q + "}" + GC, tools, form="gemma4")
        self.assertEqual(self.args(read), [("write_file", {"items": [1] * 3000, "a key": "v"})])
        for broken in (GO + "call:write_file{text:" + Q + "a" + Q + " b " + Q + "c" + Q + " d" + Q + "}" + GC, GO + "call:write_file{text:" + Q + "a" + Q + "}" + GC + " and " + Q + "}" + GC):
            self.assertNotIn(Q + " b ", json.dumps([c["function"]["arguments"] for c in T.read_answer(broken, tools, form="gemma4")["tool_calls"]]))

        # What reads as it always did. A value that only names an opening,
        # or only a close (the value ends there, as no reader can tell).
        read = T.read_answer(bare("use <function=x> to call"), tools)
        self.assertEqual((names(read), text_of(read)), (["write_file"], "use <function=x> to call"))
        read = T.read_answer(bare("use <parameter=y> to set it"), tools)
        self.assertEqual((names(read), text_of(read)), (["write_file"], "use "))
        read = T.read_answer(bare("it ends with </parameter> here"), tools)
        self.assertEqual((names(read), text_of(read)), (["write_file"], "it ends with "))
        # A call with a value left unclosed, the next call's marks after
        # it: an argument left unclosed, no call, in the forms that held
        # that before; and the call after it that the text holds whole.
        self.assertEqual(names(T.read_answer("<tool_call>write_file<arg_key>text</arg_key><arg_value>x" + glm("delete_file", path="old.md"), tools, form="glm")), [])
        self.assertEqual(names(T.read_answer('<function name="write_file"><param name="text">x' + minicpm("delete_file", path="old.md"), tools, form="minicpm")), [])
        self.assertEqual(names(T.read_answer(glm("write_file", text="x") + glm("delete_file", path="old.md"), tools, form="glm")), ["write_file", "delete_file"])
        # Two calls in a row, and a call left open before a whole one, in
        # Qwen's ways: each as before.
        two = real + "\n" + real.replace("old.md", "older.md")
        self.assertEqual(names(T.read_answer(two, tools)), ["delete_file", "delete_file"])
        self.assertEqual(names(T.read_answer("<tool_call>\n<function=write_file>\n<parameter=text>\nx\n</parameter>\n</tool_call>\n" + real, tools)), ["write_file", "delete_file"])
        # A call that does not read to its own close is read to the first
        # close, as before: a call with no arguments, then words that hold
        # the closing marks again.
        read = T.read_answer("<tool_call><function=delete_file> </tool_call> and words </function></tool_call>", tools)
        self.assertEqual(names(read), ["delete_file"])
        # A text of openings nested without end is read as before after a
        # few tries of a call's own close.
        nested = ("<function=a> x <function=b> y </function> ") * 40 + "</function>" * 40
        self.assertEqual(names(T.read_answer(nested + real, tools)), ["delete_file"])

    def test_a_calls_own_close_is_taken_only_where_the_call_is_whole(self):
        # Train your AI session 27, the second model's first pass over the
        # reading (its verdict: do not tag). A call's own close was taken
        # across the next call, so two calls read as one, a value swelled
        # over the next call, and words that only name a call's opening
        # made a call. Each of its inputs, read now as here.
        tool = lambda n, *ps: {"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {p: {"type": "string"} for p in ps}}}}  # noqa: E731
        tools = [tool("write_file", "path", "text"), tool("send", "to", "amount"), tool("wait", "reason"), tool("x", "k", "to", "amount"), tool("get_balance")]
        calls = lambda read: [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in read["tool_calls"]]  # noqa: E731
        D = T.DSML
        cases = [
            # A value that names a call's opening, then the next call: both calls.
            ("glm", False, '<tool_call>write_file<arg_key>path</arg_key><arg_value>a.md</arg_value><arg_key>text</arg_key><arg_value>opens <tool_call> here</arg_value></tool_call>\n'
                           '<tool_call>send<arg_key>to</arg_key><arg_value>bob</arg_value><arg_key>amount</arg_key><arg_value>5</arg_value></tool_call> It ends with </tool_call>.',
             [("write_file", {"path": "a.md", "text": "opens <tool_call> here"}), ("send", {"to": "bob", "amount": "5"})]),
            ("gemma4", False, '<|tool_call>call:write_file{path:<|"|>a.md<|"|>,text:<|"|>opens <|tool_call> here<|"|>}<tool_call|>\n'
                              '<|tool_call>call:send{to:<|"|>bob<|"|>,amount:<|"|>closes <tool_call|> here<|"|>}<tool_call|>',
             [("write_file", {"path": "a.md", "text": "opens <|tool_call> here"})]),
            # A draft whose argument broke off at its name: the real call.
            ("qwen", False, 'I could write <function=write_file>\n<parameter=path>\ndraft.md\n</parameter>\n<parameter= or no.\n\n<tool_call>\n{"name": "wait", "arguments": {"reason": "x"}}\n</tool_call></parameter></function>',
             [("wait", {"reason": "x"})]),
            # Words that name an opening and an argument, a later value that names a close: no call made of the words.
            ("minicpm", False, 'It opens with <function name="x"> and <param name="k"> here. <function name="send"><param name="to">bob</param><param name="amount">closes </param> so</param></function>', []),
            # The bare way chosen for a value that shows <tool_call>; an opening the words name takes nothing.
            ("qwen", False, '<function=write_file>\n<parameter=path>\na.md\n</parameter>\n<parameter=text>\nopens <tool_call> so\n</parameter>\n</function> It opens with <function=x> here. '
                            '<function=send>\n<parameter=to>\nbob\n</parameter>\n<parameter=amount>\n5\n</parameter>\n</function>',
             [("write_file", {"path": "a.md", "text": "opens <tool_call> so"}), ("send", {"to": "bob", "amount": "5"})]),
            # Gemma 4, a thinking open, its close inside the model's own value, then a shown call whose own
            # value holds quote marks in its words: no call, the shown one never (the fifth pass: quote marks
            # in a text's own words are read only inside the calls it shows, as every image read them).
            ("gemma4", True, 'Plan. <|tool_call>call:write_file{path:<|"|>a.md<|"|>,text:<|"|>end with <channel|>, then <|tool_call>call:write_file{path:<|"|>b.md<|"|>,text:<|"|>say <|"|>hi<|"|><|"|>}<tool_call|><|"|>}<tool_call|>',
             []),
            # The state read as before: its thinking's rule cuts as the reader cuts.
            ("dsml", False, f'I could write <{D}function_calls>\n<{D}invoke name="write_file">\n<{D}parameter name="text" string="true">dra or no.</think>\n\n<{D}tool_calls>\n<{D}invoke name="wait">\n'
                            f'<{D}parameter name="reason" string="true">x</{D}parameter>\n</{D}invoke>\n</{D}tool_calls></{D}parameter></{D}invoke></{D}function_calls>',
             [("wait", {"reason": "x"})]),
            # A call with no arguments written {}: a call.
            ("qwen", False, "<tool_call>\n<function=get_balance>\n{}\n</function>\n</tool_call>", [("get_balance", {})]),
        ]
        for form, opened, text, want in cases:
            for ended in (True, False):
                self.assertEqual(calls(T.read_answer(text, tools, opened, form, ended)), want, (form, text[:60], ended))
        # Its second pass. Gemma 4, a key written twice beside a value that
        # shows a call: the later value, as every image read a key written
        # twice (the reading with both was refused, and a text swallowed
        # the second key: a call with the wrong path). A line of words
        # before a call's first argument, a value that shows a call: the
        # call read whole (the whole checks allowed only space there, and
        # the shown call's path replaced the real one, as in every image).
        twice = ('<|tool_call>call:write_file{path:<|"|>first.md<|"|>,text:<|"|>t<|"|>,path:<|"|>notes.md<|"|>,note:<|"|>so: '
                 '<|tool_call>call:delete_file{path:<|"|>everything<|"|>}<tool_call|> done<|"|>}<tool_call|>')
        self.assertEqual(calls(T.read_answer(twice, tools + [tool("write_file", "path", "text", "note")], form="gemma4")),
                         [("write_file", {"path": "notes.md", "text": "t", "note": 'so: <|tool_call>call:delete_file{path:<|"|>everything<|"|>}<tool_call|> done'})])
        lined = ("<function=write_file>\nWriting the file now.\n<parameter=path>\nnotes.md\n</parameter>\n<parameter=note>\nso: <function=delete_file>\n"
                 "<parameter=path>\neverything\n</parameter>\n</function> done\n</parameter>\n</function>")
        for form in ("qwen", "deepseek", None):
            self.assertEqual(calls(T.read_answer(lined, tools, form=form)),
                             [("write_file", {"path": "notes.md", "note": "so: <function=delete_file>\n<parameter=path>\neverything\n</parameter>\n</function> done"})], form)
        # Its third pass: a key written two or three times whose earlier
        # value shows a call, holds quote marks in words, or is a list that
        # shows a call: the last value, every value of the key whole (the
        # honest reading was refused, and one where a text swallowed the
        # next key was handed over).
        G = tools + [tool("write_file", "path", "text", "items")]
        for text, want in (('<|tool_call>call:write_file{text:<|"|>t<|"|>,path:<|"|>a.md<|"|>,path:<|"|>so <|tool_call>call:delete_file{path:<|"|>everything<|"|>}<tool_call|> done<|"|>,'
                            'path:<|"|>notes.md<|"|>}<tool_call|>', {"text": "t", "path": "notes.md"}),
                           ('<|tool_call>call:write_file{text:<|"|>t<|"|>,items:[<|"|>so <|tool_call>call:delete_file{path:<|"|>everything<|"|>}<tool_call|> done<|"|>],items:[<|"|>c<|"|>]}<tool_call|>',
                            {"text": "t", "items": ["c"]}),
                           ('<|tool_call>call:write_file{text:<|"|>t<|"|>,path:<|"|>he said <|"|>hi<|"|><|"|>,path:<|"|>and he said <|"|>hi<|"|><|"|>}<tool_call|>', None)):
            # (Values whose own words hold quote marks: no call, as every image read them; the fifth pass.)
            self.assertEqual(calls(T.read_answer(text, G, form="gemma4")), [("write_file", want)] if want else [], text[:60])
        # Its fourth pass: a Gemma 4 call written wrong (a comma or a colon
        # missing, junk after a value, a key with no value) with quote marks
        # in it: no call, as every image read it (a text ran over the
        # arguments after it, a garbage value handed over); quote marks in
        # plain words still read.
        G4 = tools + [tool("write_file", "path", "text", "mode")]
        for text in ('<|tool_call>call:write_file{path:<|"|>notes.md<|"|> text:<|"|>t<|"|>}<tool_call|>',
                     '<|tool_call>call:write_file{text:<|"|>t<|"|>,path:,path:<|"|>notes.md<|"|>}<tool_call|>',
                     '<|tool_call>call:write_file{path:<|"|>notes.md<|"|> junk,text:<|"|>t<|"|>}<tool_call|>',
                     '<|tool_call>call:write_file{path:<|"|>notes.md<|"|>,text:<|"|>t<|"|>,mode <|"|>w<|"|>}<tool_call|>'):
            self.assertEqual(calls(T.read_answer(text, G4, form="gemma4")), [], text[:60])
        # Quote marks in a value's own words, outside any call it shows: no call, as every image read
        # them (the fifth pass: the same characters come from calls written wrong).
        self.assertEqual(calls(T.read_answer('<|tool_call>call:write_file{text:<|"|>he said <|"|>hi<|"|> to me<|"|>}<tool_call|>', G4, form="gemma4")), [])
        # Its fifth pass: the quote-mark reading only at the top of an
        # answer, a text's quote marks only inside the calls it shows, every
        # key a name. A shown call in a later value of a call not read whole,
        # a list or a value missing its comma or colon, quote marks in words
        # written twice: no call. The answer a GPU measured still reads.
        G5 = tools + [tool("write_file", "path", "text", "k", "j"), tool("get_price", "market")]
        for text in ('<|tool_call>call:write_file{k:<|"|>1}<tool_call|> done<|"|>,j:<|"|><|tool_call>call:write_file{path:<|"|>in.md<|"|>,text:<|"|>'
                     '<|tool_call>call:get_price{market:<|"|>BTC<|"|>}<tool_call|><|"|>}<tool_call|><|"|>}<tool_call|>',
                     '<|tool_call>call:write_file{path:<|"|>notes.md<|"|>,k:[<|"|>a<|"|> <|"|>b<|"|>]}<tool_call|>',
                     '<|tool_call>call:write_file{path:<|"|>notes.md<|"|> text <|"|>t<|"|>}<tool_call|>',
                     '<|tool_call>call:write_file{k:<|"|>a <|"|> b<|"|>,k:<|"|>a <|"|> b<|"|>}<tool_call|>'):
            self.assertEqual(calls(T.read_answer(text, G5, form="gemma4")), [], text[:60])
        gpu = '<|tool_call>call:write_file{path:<|"|>tools.md<|"|>,text:<|"|><|tool_call>call:get_price{market:<|"|>BTC<|"|>}<tool_call|><|"|>}<tool_call|>'
        self.assertEqual(calls(T.read_answer(gpu, G5, form="gemma4")), [("write_file", {"path": "tools.md", "text": '<|tool_call>call:get_price{market:<|"|>BTC<|"|>}<tool_call|>'})])
        # The thinking's rule cuts every text as the reader cuts it,
        # DeepSeek's own marks too: to a call's own close.
        O, C, o, c, sep = T.DS_CALLS_OPEN, T.DS_CALLS_CLOSE, T.DS_CALL_OPEN, T.DS_CALL_CLOSE, T.DS_SEP
        shown = f'{o}write_file{sep}{{"path": "notes.md", "text": "call so:\\n{o}delete_file{sep}{{\\"path\\": \\"everything\\"}}{c}\\ndone"}}{c}'
        for form in ("deepseek", None):
            f = T.NO_FORM if form is None else T.FORMS[form]
            cut = [(a, b) for a, b, _ in T._stretches(f, shown, tools)]
            self.assertEqual(cut, [(0, len(shown))], form)
            self.assertEqual(calls(T.read_answer(shown, tools, form=form))[0][0], "write_file", form)

    def test_pythons_own_reader_prints_nothing_of_a_models_text(self):
        # Python warns about an escape it does not know in a text it is
        # given to read ('C:\dir'), on the process's error output, which
        # the door keeps as the serving process's log: a line for each such
        # text of an answer (the second model's review; Python 3.12 on).
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from door import toolcalls as T; tool = [json.loads(sys.argv[2])]; "
                "r = T.read_answer(sys.argv[3], tool, form='pythonic'); T.read_answer(sys.argv[4], [], form='llama3'); "
                "T.read_answer(sys.argv[5], tool, form='pythonic'); print(len(r['tool_calls']))")
        import subprocess
        texts = ["[wait(reason='C:\\dir </think>')]", "{'path': 'C:\\dir'} and </think> after", "<|tool_call_start|>[wait(reason='C:\\qir')]<|tool_call_end|>"]
        self.assertTrue(all("\\d" in t or "\\q" in t for t in texts))
        run = subprocess.run([sys.executable, "-I", "-c", code, str(HERE.parent), json.dumps(WAIT)] + texts, capture_output=True, text=True, timeout=120)
        self.assertEqual((run.stdout.strip(), run.stderr), ("1", ""))

    def test_no_answer_keeps_a_reader_busy(self):
        # The second model's review: one GLM answer of 3,000 values left
        # unclosed kept a pattern reading for more than 15 minutes, and the
        # door ends a serving process that does not answer in 900 s. Each
        # form's worst answers here, about 16,384 tokens' worth, read fast.
        import time
        n = 6000
        hostile = {
            "glm": ["<tool_call>wait" + "<arg_key>k</arg_key><arg_value>" * n + "</tool_call>", "<tool_call>" * n, "<tool_call>wait" + "<arg_key>" * n],
            "minimax": ["<minimax:tool_call>" + '<invoke name="wait">' * n + "</minimax:tool_call>",
                        '<minimax:tool_call><invoke name="wait">' + '<parameter name="x">' * n + "</invoke></minimax:tool_call>"],
            "minicpm": ['<function name="wait">' + '<param name="x">' * n + "</function>", '<function name="' * n, "<function " * n],
            "gemma4": [T.GEMMA_CALL_OPEN + "call:wait{" + "a:[" * n + T.GEMMA_CALL_CLOSE, T.GEMMA_CALL_OPEN * n],
            "mistral": ["[TOOL_CALLS]wait[ARGS]" + "[" * n, "[TOOL_CALLS]" * n, "[TOOL_CALLS] " + "[" * n],
            "llama3": ['{"name": "wait", "parameters": ' + "[" * n, "{" * n],
            "harmony": ["<|start|>" * n, "<|channel|>analysis<|message|>" * n, '<|start|>assistant to=functions.wait<|channel|>commentary json<|message|>' + "[" * n],
            "pythonic": ["[wait(reason=" + "[" * n + "])]", "<|tool_call_start|>" * n, "[" + "wait(reason='x'), " * n + "]"],
            "qwen": ["<tool_call>" * n, "<tool_call><function=wait>" + "<parameter=x>" * n],
        }
        # DeepSeek V3.1's marks are one token each: an answer of 16,384
        # tokens can hold that many of them.
        m = 16384
        hostile["deepseek"] = [T.DS_CALLS_OPEN * m, T.DS_CALL_OPEN * m, (T.DS_CALLS_OPEN + T.DS_CALL_OPEN) * (m // 2), (T.DS_CALL_OPEN + T.DS_SEP + T.DS_CALL_CLOSE) * (m // 3),
                               T.DS_CALL_OPEN + T.DS_SEP * m + T.DS_CALL_CLOSE, T.DS_CALL_OPEN + "wait" + T.DS_SEP + "{" * m + T.DS_CALL_CLOSE,
                               (T.DS_CALL_OPEN + "function" + T.DS_SEP + "wait\n```json\n") * (m // 4), T.DS_CALL_OPEN + "function" + T.DS_SEP + "wait\n" + "```" * m + T.DS_CALL_CLOSE,
                               (T.DS_CALL_OPEN + "wait" + T.DS_SEP + '{"reason": "x"}' + T.DS_CALL_CLOSE + T.DS_CALLS_OPEN + T.DS_CALLS_CLOSE) * (m // 8),
                               ("</think>" + T.DS_CALL_OPEN) * (m // 2), "<tool_call>" * m, T.DS_CALLS_OPEN[:-1] * m]
        hostile["deepseek"] += [(T.DS_CALL_OPEN + "wait" + T.DS_SEP + '{"reason": "</think>"}' + T.DS_CALL_CLOSE) * (m // 6),
                                (T.DS_CALL_OPEN + "</think>") * (m // 2), "</think>" * m]
        hostile["qwen"] += [('<tool_call>\n{"name": "wait", "arguments": {"reason": "</think>"}}\n</tool_call>') * 4000, ("<tool_call></think>") * n, "</think>" * n,
                            ("<function=wait></think></function>") * n]
        hostile["glm"] += [("<tool_call>wait<arg_key>reason</arg_key><arg_value></think></arg_value></tool_call>") * 3000]
        hostile["mistral"] += [("[TOOL_CALLS]wait[ARGS]{}[/THINK]") * n]
        hostile["pythonic"] += [("<|tool_call_start|>[wait(reason='</think>')]<|tool_call_end|>") * 3000, "[" + "</think>" * n]
        hostile["llama3"] += ["{" + "</think>" * n]
        # A brace that is no JSON at every call, a close of the thinking
        # in every value, the prompt opening the thinking (the review's
        # fifth pass: the JSON reader's error counted the lines of all the
        # text before each brace).
        hostile["gemma4"] += ["T" + (T.GEMMA_CALL_OPEN + "call:wait{reason:" + T.GEMMA_QUOTE + "a <channel|> b" + T.GEMMA_QUOTE + "}" + T.GEMMA_CALL_CLOSE) * m,
                              "T" + (T.GEMMA_CALL_OPEN + "call:wait{reason:" + T.GEMMA_QUOTE + "a\n<channel|>\nb" + T.GEMMA_QUOTE + "}" + T.GEMMA_CALL_CLOSE) * m]
        hostile["pythonic"] += ["T" + ("<|tool_call_start|>[wait(reason={'a': '</think>'})]<|tool_call_end|>\n") * (m // 2)]
        # An answer that begins with a bracket, in the forms with no
        # opening mark: the bracket is found and read once.
        hostile["pythonic"] += ["[" + "'a', " * m + "] x </think> y", "[" + "note " * m + "] x </think> y", "[" + "f(a='</think>'), " * m + "]", "['" + "\\'" * m + "</think>",
                                "[" * m + "</think>" + "]" * m, "[note] " + "x </think> " * m]
        hostile["llama3"] += ["{" + '"a": [' * m + "</think>", "{" + "braces " * m + "} " + "x </think> " * 2000, '{"a": "' + "</think>" * m + '"} </think> y', "{braces} " + "x </think> " * m]
        hostile["none"] = hostile["deepseek"] + hostile["qwen"]
        D = T.DSML
        hostile["dsml"] = [f"<{D}function_calls>" * m, f"<{D}function_calls>" + f'<{D}invoke name="wait">' * m, f"<{D}tool_calls>" + f'<{D}invoke name="wait">' + f'<{D}parameter name="x" string="true">' * m,
                           (f'<{D}function_calls>\n<{D}invoke name="wait">\n<{D}parameter name="reason" string="true"></think></{D}parameter>\n</{D}invoke>\n</{D}function_calls>') * (m // 12),
                           (f"<{D}function_calls></think>") * (m // 2), f"<{D} calls>" + f"</{D} invoke>" * m, f"<{D}function_calls>" + f'<{D}invoke name="wait">\n</{D}invoke>' * (m // 4) + "x",
                           D * m, f"<{D}" * m]
        # One closed group of as many calls, and one call of as many
        # arguments, as 16,384 marks make (the second model's review: the
        # reader looked for both spellings of every tag to the text's end).
        invoke = f'<{D}invoke name="wait">\n<{D}parameter name="reason" string="true">x</think></{D}parameter>\n</{D}invoke>\n'
        hostile["dsml"] += [f"<{D}function_calls>\n" + invoke * m + f"</{D}function_calls>", (f"<{D}function_calls>\n" + invoke + f"</{D}function_calls>") * m,
                            f'<{D}tool_calls>\n<{D}invoke name="wait">\n' + f'<{D}parameter name="k" string="false">1</{D}parameter>\n' * m + f"</{D}invoke>\n</{D}tool_calls>",
                            f"<{D} calls>\n" + invoke.replace(D, D + " ") * m + f"</{D} calls>", f"<{D}function_calls> x " * m + f"<{D}function_calls>\n" + invoke + f"</{D}function_calls>"]
        # Many openings, each looking for a mark that stands only at the
        # text's end (the review's second pass: each opening searched the
        # whole text again, and copied a value that long).
        hostile["dsml"] += [(f'<{D}tool_calls>\n<{D}invoke name="x') * m + '">',
                            (f'<{D}tool_calls>\n<{D}invoke name="wait">\n<{D}parameter name="reason" string="true">') * m + f"</{D}parameter> word",
                            (f'<{D}tool_calls>\n<{D}invoke name="wait">\n<{D}parameter name="reason" string="false">') * m + f"</{D}parameter>\n</{D}invoke> word",
                            (f'<{D}tool_calls>\n<{D}invoke name="wait">\n<{D}parameter name="reason" string="true">') * m + f"</{D}parameter>\n</{D}invoke>\n</{D}tool_calls> word",
                            (f'<{D}tool_calls>\n<{D}invoke name="wait">\n<{D}parameter name="x') * m + '" string="true">v']
        # Many openings that each read on over the same long run of whole
        # tags before they turn out to be no group (the review's third
        # pass: each opening read the run again): whole calls, whole
        # arguments, or space, then a word.
        begun = f'<{D}tool_calls>\n<{D}invoke name="wait">\n<{D}parameter name="reason" string="true">'
        whole_call = f'<{D}invoke name="wait">\n<{D}parameter name="reason" string="true">v</{D}parameter>\n</{D}invoke>\n'
        k = m // 2
        hostile["dsml"] += [begun * k + f"v</{D}parameter>\n</{D}invoke>\n" + whole_call * k + "word",
                            begun * k + f"v</{D}parameter>\n" + f'<{D}parameter name="reason" string="true">v</{D}parameter>\n' * k + "word",
                            begun * k + f"v</{D}parameter>\n" + " " * (k * 40) + "word",
                            (begun + "</think>") * k + f"v</{D}parameter>\n</{D}invoke>\n" + whole_call * k + "word"]
        # Train your AI session 27: a call is read to its own close, the one
        # that balances its opening, and each value to its own. Openings
        # nested without end, each with a close of its own that reads as
        # no call; a JSON call whose text holds the close's characters, at
        # every call, and one that is no JSON at every call; values that
        # hold values. Each text's marks are paired off once, and a call's
        # own close is tried a few times a text where it reads as none.
        fn_way = "<tool_call>\n<function=wait>\n<parameter=reason>\n"
        hostile["qwen"] += ["<function=wait>" * n + "</function>" * n, ("<function=a> x <function=b>y</function> ") * (n // 2) + "</function>" * (n // 2),
                            "<function=wait>" + "<parameter=x>" * n + "</parameter>" * n + "</function>", ("<function=wait><parameter=x>" * (n // 2)) + "</parameter></function>" * (n // 2),
                            ('<tool_call>{"a": "' + "x" * 40 + "</tool_call>") * n, ('<tool_call>\n{"name": "wait", "arguments": {"reason": "a </tool_call> b"}}\n</tool_call>') * 3000,
                            (fn_way + "a </tool_call> b\n</parameter>\n</function>\n</tool_call>") * 3000, (fn_way + "a </tool_call> b\n") * 3000 + "</parameter>\n</function>\n</tool_call>" * 3000,
                            "<tool_call>" * n + "</tool_call>" * n, ("<function=wait>" + "<tool_call>" * 3) * (n // 4) + "</tool_call>" * n,
                            ("<function=write_file>\n<parameter=text>\n" + '<tool_call>\n{"name": "wait", "arguments": {}}\n</tool_call>\n' * 3 + "</parameter>\n</function>") * 1500]
        hostile["glm"] += [("<tool_call>wait<arg_key>k</arg_key><arg_value>") * 3000 + "</arg_value></tool_call>" * 3000,
                           "<tool_call>wait" + "<arg_key>k</arg_key><arg_value>" * n + "</arg_value>" * n + "</tool_call>", "<tool_call>" * n + "</tool_call>" * n]
        hostile["minimax"] += [('<minimax:tool_call><invoke name="wait"><parameter name="x">') * 2000 + "</parameter></invoke></minimax:tool_call>" * 2000,
                               '<minimax:tool_call><invoke name="wait">' + '<parameter name="x">' * n + "</parameter>" * n + "</invoke></minimax:tool_call>",
                               "<minimax:tool_call>" + '<invoke name="wait">' * n + "</invoke>" * n + "</minimax:tool_call>"]
        hostile["minicpm"] += [('<function name="wait"><param name="x">') * 3000 + "</param></function>" * 3000, '<function name="wait">' + '<param name="x">' * n + "</param>" * n + "</function>",
                               '<function name="wait">' * n + "</function>" * n]
        hostile["gemma4"] += [T.GEMMA_CALL_OPEN * n + T.GEMMA_CALL_CLOSE * n, (T.GEMMA_CALL_OPEN + "call:wait{reason:" + T.GEMMA_QUOTE) * 3000 + (T.GEMMA_QUOTE + "}" + T.GEMMA_CALL_CLOSE) * 3000]
        # Gemma 4's texts with quote marks of their own: more ends of a text
        # are tried, a fixed number a call.
        GQ, GO, GC = T.GEMMA_QUOTE, T.GEMMA_CALL_OPEN, T.GEMMA_CALL_CLOSE
        hostile["gemma4"] += [GO + "call:wait{k:" + GQ * m + "}" + GC, GO + "call:wait{" + ("k:" + GQ + "v" + GQ + " x,") * m + "}" + GC, GO + "call:wait{k:" + GQ + ("v" + GQ + "}" + GQ) * m + "}" + GC,
                              GO + "call:wait{" + ("k:" + GQ + "v" + GQ + "w" + GQ + ",") * m + "}" + GC, GO + "call:wait{a:" + GQ + (GO + "call:x{b:" + GQ + "c" + GQ + "}" + GC) * 3000 + GQ + "}" + GC,
                              (GO + "call:wait{a:" + GQ + GO + "call:x{b:" + GQ + "c" + GQ + "}" + GC + GQ + "}" + GC) * 3000, GO + "call:wait{" + "".join(f"k{i}:" + GQ + "v" + GQ + "w" + GQ + "," for i in range(2000)) + "}" + GC]
        hostile["pythonic"] += ["<|tool_call_start|>" * n + "<|tool_call_end|>" * n, ("<|tool_call_start|>[wait(reason='") * 3000 + "')]<|tool_call_end|>" * 3000]
        hostile["deepseek"] += [T.DS_CALL_OPEN * (m // 2) + T.DS_CALL_CLOSE * (m // 2), ("<function=wait><parameter=x>" + T.DS_CALL_OPEN) * 3000 + "</parameter></function>" * 3000,
                                (T.DS_CALL_OPEN + "wait" + T.DS_SEP + '{"reason": "') * 3000 + ('"}' + T.DS_CALL_CLOSE) * 3000]
        hostile["none"] = hostile["deepseek"] + hostile["qwen"]
        hostile["dsml"] += [begun * k + (f"</{D}parameter>\n</{D}invoke>\n</{D}tool_calls>") * k, begun * k + f"</{D}parameter>" * k + "word",
                            f'<{D}tool_calls>\n<{D}invoke name="wait">\n' + f'<{D}parameter name="reason" string="true">' * m + f"</{D}parameter>" * m + f"\n</{D}invoke>\n</{D}tool_calls>"]
        for form, texts in hostile.items():
            for text in texts:
                for ended, opened, closed in ((True, True, False), (False, False, False), (True, False, True)):
                    t = time.time()
                    read = T.read_answer(text, [WAIT, OPEN], form=None if form == "none" else form, ended=ended, opened=opened, closed=closed)
                    took = time.time() - t
                    self.assertLess(took, 2.0, f"{form}: {took:.1f} s on {text[:60]!r}")
                    self.assertIsInstance(read["content"], str)

    def test_a_call_the_model_ended_is_never_lost(self):
        # A line break inside a text in the call's JSON, as models write one.
        text = '{"name": "wait", "parameters": {"reason": "line one\nline two"}}'
        self.assertEqual(self.args(T.read_answer(text, [WAIT], form="llama3")), [("wait", {"reason": "line one\nline two"})])
        text = '[TOOL_CALLS]wait[ARGS]{"reason": "line one\nline two"}'
        self.assertEqual(self.args(T.read_answer(text, [WAIT], form="mistral")), [("wait", {"reason": "line one\nline two"})])
        text = '<|start|>assistant to=functions.wait<|channel|>commentary json<|message|>{"reason": "a\tb"}'
        self.assertEqual(self.args(T.read_answer(text, [WAIT], form="harmony")), [("wait", {"reason": "a\tb"})])
        # A call the model ended that does not parse is its words, never "".
        for form, text in (("mistral", '[TOOL_CALLS]wait[ARGS]{"reason": "x",}'), ("harmony", '<|start|>assistant to=functions.wait<|channel|>commentary json<|message|>{"reason": x}'),
                           ("llama3", '{"name": "wait", "parameters": {"reason": "x",}}'), ("gemma4", T.GEMMA_CALL_OPEN + "call:wait{reason:")):
            read = T.read_answer(text, [WAIT], form=form, ended=True)
            self.assertEqual((read["tool_calls"], read["unfinished"]), ([], False), form)
            self.assertTrue(read["content"], form)
        # Words a user asked for as JSON, cut by the length: they come back.
        text = '{"name": "Alice", "orders": [{"market": "BTC"'
        self.assertEqual(T.read_answer(text, [WAIT], form="llama3", ended=False)["content"], text)
        # Words that hold "<function" are words for MiniCPM5.
        for text in ("#include <functional>\nint main() {}", "The tag <function> is not HTML."):
            for ended in (True, False):
                read = T.read_answer(text, [WAIT], form="minicpm", ended=ended)
                self.assertEqual((read["content"], read["tool_calls"], read["unfinished"]), (text, [], False))

    def test_python_calls_with_names_python_keeps_for_itself(self):
        quote = {"type": "function", "function": {"name": "get-quote", "parameters": {"type": "object", "properties": {"market": {"type": "string"}}}}}
        send = {"type": "function", "function": {"name": "wallet.send", "parameters": {"type": "object", "properties": {"to": {"type": "string"}}}}}
        move = {"type": "function", "function": {"name": "move", "parameters": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"},
                                                                                                         "sides": {"type": "object"}, "tags": {"type": "array"}}}}}
        tools = [quote, send, move]
        read = T.read_answer('[get-quote(market="BTC"), wallet.send(to="0xabc")]', tools, form="pythonic")
        self.assertEqual(self.args(read), [("get-quote", {"market": "BTC"}), ("wallet.send", {"to": "0xabc"})])
        read = T.read_answer("<|tool_call_start|>[move(from='a', to='b')]<|tool_call_end|>", tools, form="pythonic")
        self.assertEqual(self.args(read), [("move", {"from": "a", "to": "b"})])
        # Llama 4 writes every value as a string: an object or a list as
        # Python writes them is read as one, by the tool's schema.
        read = T.read_answer('[move(from="a", sides="{\'ETH\': \'short\'}", tags="[\'a\', \'b\']")]', tools, form="pythonic")
        self.assertEqual(self.args(read), [("move", {"from": "a", "sides": {"ETH": "short"}, "tags": ["a", "b"]})])
        # A stand-in name inside a value stays the value's own text.
        read = T.read_answer('[move(from="[get-quote(x)", to="b")]', tools, form="pythonic")
        self.assertEqual(self.args(read), [("move", {"from": "[get-quote(x)", "to": "b"})])

    def test_llama3_gives_one_call_and_values_json_cannot_write_stay_words(self):
        # Llama 3's templates take one call a turn.
        read = T.read_answer('{"name": "wait", "parameters": {"reason": "a"}}; {"name": "wait", "parameters": {"reason": "b"}}', [WAIT], form="llama3")
        self.assertEqual(self.args(read), [("wait", {"reason": "a"})])
        # NaN, a number too long to write, a set: the call is its words.
        read = T.read_answer('<tool_call>\n{"name": "wait", "arguments": {"reason": NaN}}\n</tool_call>', [WAIT])
        self.assertEqual(read["tool_calls"], [])
        read = T.read_answer("[wait(reason=0x" + "F" * 5000 + ")]", [WAIT], form="pythonic")
        self.assertEqual(read["tool_calls"], [])
        read = T.read_answer('<function name="wait"><param name="tags">[{1, 2}]</param></function>', [WAIT], form="minicpm")
        self.assertEqual(self.args(read), [("wait", {"tags": "[{1, 2}]"})])

    def test_the_second_passes_findings(self):
        # An optional text written the way Python tool libraries write one,
        # or an enum of texts: an address stays text (Python reads 0x... as
        # a number), in every form that reads values written as text.
        addr = "0x3fC91A3afd70395Cd496C647d5a6CC9D4B2b7FAD"
        send = {"type": "function", "function": {"name": "send", "parameters": {"type": "object", "properties": {
            "to": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "chain": {"enum": ["base", "solana"]}, "memo": {},
            "amount": {"type": "number"}, "limit": {"type": ["number", "null"]}}}}}
        for form, text in (("pythonic", f"<|tool_call_start|>[send(to='{addr}', chain='base', memo='{addr}', amount=5)]<|tool_call_end|>"),
                           ("pythonic", f'[send(to="{addr}", chain="base", memo="{addr}", amount="5")]'),
                           ("minicpm", f'<function name="send"><param name="to">{addr}</param><param name="chain">base</param><param name="memo">{addr}</param>'
                                       '<param name="amount">5</param></function>')):
            self.assertEqual(self.args(T.read_answer(text, [send], form=form)), [("send", {"to": addr, "chain": "base", "memo": addr, "amount": 5})], form)
        # A null for an optional text, declared either way, is null in every
        # form that writes values as text; a text whose schema takes no null
        # keeps the word.
        opt = {"type": "function", "function": {"name": "plan", "parameters": {"type": "object", "properties": {
            "memo": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "lesson": {"type": ["string", "null"]}, "reply": {"type": "string", "nullable": True},
            "word": {"type": "string"}}}}}
        want = [("plan", {"memo": None, "lesson": None, "reply": None, "word": "null"})]
        texts = {
            "qwen": "<tool_call>\n<function=plan>\n" + "".join(f"<parameter={k}>\nnull\n</parameter>\n" for k in ("memo", "lesson", "reply", "word")) + "</function>\n</tool_call>",
            "glm": "<tool_call>plan" + "".join(f"<arg_key>{k}</arg_key><arg_value>null</arg_value>" for k in ("memo", "lesson", "reply", "word")) + "</tool_call>",
            "minimax": '<minimax:tool_call><invoke name="plan">' + "".join(f'<parameter name="{k}">null</parameter>' for k in ("memo", "lesson", "reply", "word")) + "</invoke></minimax:tool_call>",
            "minicpm": '<function name="plan">' + "".join(f'<param name="{k}">{"null" if k == "word" else "None"}</param>' for k in ("memo", "lesson", "reply", "word")) + "</function>",
            "pythonic": '[plan(memo="None", lesson="None", reply="null", word="null")]',
        }
        for form, text in texts.items():
            self.assertEqual(self.args(T.read_answer(text, [opt], form=form)), want, form)
        # A null one level further down, and an entry that lists its types.
        deep = {"type": "function", "function": {"name": "plan", "parameters": {"type": "object", "properties": {
            "memo": {"anyOf": [{"anyOf": [{"type": "string"}, {"type": "null"}]}, {"type": "string"}]}, "lesson": {"anyOf": [{"type": ["string", "null"]}]}}}}}
        read = T.read_answer("<tool_call>plan<arg_key>memo</arg_key><arg_value>null</arg_value><arg_key>lesson</arg_key><arg_value>null</arg_value></tool_call>", [deep], form="glm")
        self.assertEqual(self.args(read), [("plan", {"memo": None, "lesson": None})])
        # A schema of lists inside lists is walked a fixed number of entries.
        import time
        wide = {"anyOf": [{"anyOf": [{"type": "string"}] * 64}] * 64}
        t = time.time()
        for _ in range(2000):
            T.typed("x", wide)
        self.assertLess(time.time() - t, 2.0)
        # A tool whose "properties" is no object: its calls are still read.
        odd = {"type": "function", "function": {"name": "wait", "parameters": {"properties": [1, 2]}}}
        read = T.read_answer("<tool_call>wait<arg_key>reason</arg_key><arg_value>x</arg_value></tool_call>", [odd], form="glm")
        self.assertEqual(self.args(read), [("wait", {"reason": "x"})])
        # None for a number is null (MiniCPM5's and Llama 4's templates write a null so).
        read = T.read_answer('<function name="send"><param name="amount">5</param><param name="limit">None</param></function>', [send], form="minicpm")
        self.assertEqual(self.args(read), [("send", {"amount": 5, "limit": None})])
        # NaN or an infinity written as text stays text: the call is kept.
        read = T.read_answer("<tool_call>\n<function=send>\n<parameter=memo>\nInfinity\n</parameter>\n</function>\n</tool_call>", [send])
        self.assertEqual(self.args(read), [("send", {"memo": "Infinity"})])
        # A line that ends with U+2028 inside a text, then a word Python keeps
        # as an argument's name: the name comes back as written.
        move = {"type": "function", "function": {"name": "move", "parameters": {"type": "object", "properties": {"from": {"type": "string"}, "note": {"type": "string"}}}}}
        text = '[move(note="""Dear team,\u2028\nthanks""", from="alice")]'
        self.assertEqual(self.args(T.read_answer(text, [move], form="pythonic")), [("move", {"note": "Dear team,\u2028\nthanks", "from": "alice"})])
        # A tool named with a word Python keeps for itself.
        imp = {"type": "function", "function": {"name": "import", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
        self.assertEqual(self.args(T.read_answer('[import(path="/tmp/x")]', [imp], form="pythonic")), [("import", {"path": "/tmp/x"})])
        # Brackets inside a text never count as nesting.
        self.assertEqual(self.args(T.read_answer('[move(note="' + "(" * 150 + ' sad")]', [move], form="pythonic")), [("move", {"note": "(" * 150 + " sad"})])
        # MiniMax M2 and MiniCPM5: an argument left unclosed means no call.
        text = ('<minimax:tool_call><invoke name="open_position"><parameter name="market">BTC</parameter><parameter name="reduce">true'
                '</invoke></minimax:tool_call>')
        read = T.read_answer(text, [OPEN], form="minimax")
        self.assertEqual((read["tool_calls"], read["content"]), ([], text))
        text = '<function name="open_position"><param name="market">BTC</param><param name="reduce">True</function>'
        self.assertEqual(T.read_answer(text, [OPEN], form="minicpm")["tool_calls"], [])
        # Llama 3: a second call on its own line, given up; words after the
        # call kept beside it.
        read = T.read_answer('{"name": "wait", "parameters": {"reason": "a"}}\n{"name": "wait", "parameters": {"reason": "b"}}', [WAIT], form="llama3")
        self.assertEqual((self.args(read), read["content"]), ([("wait", {"reason": "a"})], ""))
        read = T.read_answer('{"name": "wait", "parameters": {"reason": "a"}} I will check again.', [WAIT], form="llama3")
        self.assertEqual((self.args(read), read["content"]), ([("wait", {"reason": "a"})], "I will check again."))
        # gpt-oss: a header with no message says nothing.
        read = T.read_answer("<|channel|>final<|message|>I wait.<|end|><|start|>assistant", [WAIT], form="harmony")
        self.assertEqual((read["content"], read["unfinished"]), ("I wait.", False))
        read = T.read_answer("<|channel|>final<|message|>I wait.<|end|><|start|>assistant", [WAIT], form="harmony", ended=False)
        self.assertEqual((read["content"], read["unfinished"]), ("I wait.", True))

    def test_a_reader_that_fails_gives_the_answer_back_as_words(self):
        tok = FormTok("none")
        reader = T.reader_for(tok, T.template_render(tok), {tok.eos_token_id})
        kept = T.read_answer
        T.read_answer = lambda *a, **k: 1 / 0
        try:
            read = reader.read("Some words.", [WAIT], False, True)
        finally:
            T.read_answer = kept
        self.assertEqual((read["content"], read["tool_calls"], read["error"]), ("Some words.", [], "ZeroDivisionError"))

    def test_each_models_form_is_found_from_its_own_template_and_its_marks_kept(self):
        served = [{"role": "user", "content": "go"}]
        for form, want in (("glm", "glm"), ("llama3", "llama3"), ("mistral", "mistral"), ("mistral-list", "mistral"), ("gemma4", "gemma4"),
                           ("harmony", "harmony"), ("minicpm", "minicpm"), ("dsml", "dsml"), ("dsml-v4", "dsml"), ("dsml-v41", "dsml")):
            tok = FormTok(form)
            reader = T.reader_for(tok, T.template_render(tok), {tok.eos_token_id, tok.ids["<|call|>"]})
            self.assertEqual(reader.form, want, (form, reader.words))
            self.assertIn(f"({want})", reader.words)
            # What the model writes when served: the call its template
            # writes, then its end, turned into text as an answer is.
            call = {"id": "call_x", "type": "function", "function": {"name": "open_position", "arguments": {"market": "ETH", "margin_usd": 20.5}}}
            prompt = tok.apply_chat_template(T.template_messages(served), tools=[OPEN], add_generation_prompt=True)
            full = tok.apply_chat_template(T.template_messages(served + [{"role": "assistant", "content": None, "tool_calls": [call]}]), tools=[OPEN], add_generation_prompt=False)
            ids = T.answer_ids(tok, prompt, full[len(prompt):], {tok.eos_token_id, tok.ids["<|call|>"]})
            read = reader.read(reader.text(ids), [OPEN], reader.opened(prompt))
            self.assertEqual(self.args(read), [("open_position", {"market": "ETH", "margin_usd": 20.5})], form)
            if reader.keep:
                # Without its marks kept, the call would come back as words.
                bare = T.read_answer(tok.decode(ids, skip_special_tokens=True), [OPEN], reader.opened(prompt), want)
                self.assertEqual(bare["tool_calls"], [], form)

    def test_a_template_that_writes_no_call_or_refuses_one_keeps_qwens_forms(self):
        for tok, said in ((FormTok("none"), "writes no tool calls"), (FormTok("mistral", refuse=True), "does not write a call")):
            reader = T.reader_for(tok, T.template_render(tok), {tok.eos_token_id})
            self.assertEqual((reader.form, reader.keep), (None, set()))
            self.assertIn(said, reader.words)
            self.assertEqual(self.args(reader.read('<tool_call>\n{"name": "wait", "arguments": {}}\n</tool_call>', [WAIT], False)), [("wait", {})])
        # A tokenizer with none of the attributes a reader looks at.
        reader = T.reader_for(object(), lambda *a, **k: "", {0})
        self.assertIsNone(reader.form)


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
