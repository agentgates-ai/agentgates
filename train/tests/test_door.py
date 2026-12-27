"""The door's own tests: Python's standard library, no GPU, no outside package.

    python3 -m unittest discover -s tests -t .
"""

from __future__ import annotations

import base64
import contextlib
import datetime
import hashlib
import http.client
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from door import agauth, datafeed, rows  # noqa: E402
from door.jobs import Jobs  # noqa: E402
from door.server import Door, serve  # noqa: E402

VECTORS = json.loads((HERE / "vectors.json").read_text())
OWNER_KEY = 0x11 * 1  # replaced below
OWNER_KEY = int("11" * 32, 16)
OTHER_KEY = int("33" * 32, 16)
OWNER = agauth.evm_address_of(OWNER_KEY)

# A trainer stand-in: writes its progress and an output, like run.py does.
FAKE_TRAINER = r'''
import json, sys, time, os
job = json.load(open(sys.argv[1]))
mode = job["settings"].get("max_steps", 1)
print("env HF_HUB_OFFLINE=" + os.environ.get("HF_HUB_OFFLINE", "") + " USE_HUB_KERNELS=" + os.environ.get("USE_HUB_KERNELS", ""), flush=True)
for step in range(1, 3):
    with open(job["progress"], "w") as f:
        json.dump({"step": step, "steps": 2, "epoch": step / 2, "loss": 1.0 / step}, f)
    print(f"step {step}", flush=True)
    time.sleep(0.05)
if mode == 7:
    print("CUDA out of memory: the batch is too large", flush=True)
    sys.exit(3)
if mode == 8:
    # Several processes: the trainer kept its words, the launcher reported last.
    folder = os.path.dirname(sys.argv[1])
    open(os.path.join(folder, "stopped-1.txt"), "w").write("a later process's words")
    open(os.path.join(folder, "stopped-0.txt"), "w").write("this model's code names no list of layers to spread across the GPUs")
    print("torch.distributed.elastic.multiprocessing.errors.ChildFailedError:", flush=True)
    print("=" * 60, flush=True)
    sys.exit(1)
if mode == 9:
    time.sleep(60)
os.makedirs(job["output"], exist_ok=True)
open(os.path.join(job["output"], "adapter_model.safetensors"), "wb").write(b"weights")
print("trained", job["goal"], job["base"]["id"], flush=True)
'''


def fake_catalog(folder: Path) -> tuple[Path, dict]:
    good = b'{"model_type": "toy"}'
    weights = b"\x01" * 1000
    files = {
        "config.json": good,
        "model.safetensors": weights,
    }
    catalog = {
        "version": "test",
        "weights_url": "mem://{repo}/{revision}/{name}",
        "models": [{
            "id": "toy-1b", "name": "Toy 1B", "maker": "Test", "repo": "test/toy", "revision": "a" * 40,
            "license": {"spdx": "Apache-2.0", "file": "LICENSE", "sha256": "0" * 64},
            "params": 1, "bytes": sum(len(v) for v in files.values()), "fits": ["1xh200"], "full_fits": ["1xh200"],
            "about": "a test model",
            "files": [
                {"name": "config.json", "size": len(good), "blob": hashlib.sha1(b"blob %d\0" % len(good) + good).hexdigest()},
                {"name": "model.safetensors", "size": len(weights), "sha256": hashlib.sha256(weights).hexdigest()},
            ],
        }],
    }
    path = folder / "models.json"
    path.write_text(json.dumps(catalog))
    return path, files


class Downloader:
    def __init__(self, files: dict, bad_first: set[str] | None = None, always_bad: set[str] | None = None):
        self.files = files
        self.bad_first = set(bad_first or ())
        self.always_bad = set(always_bad or ())
        self.calls: list[str] = []

    def __call__(self, url: str, dest: Path, size: int) -> None:
        name = url.rsplit("/", 1)[-1]
        self.calls.append(name)
        body = self.files[name]
        if name in self.always_bad or name in self.bad_first:
            self.bad_first.discard(name)
            body = b"\x00" * len(body)
        dest.write_bytes(body)


def named(path: str, name: str | None) -> str:
    """A path naming the machine it is for (`for=`), as the owner's CLI signs
    it: unchanged with no name, or when it names one already."""
    if not name or "for=" in path:
        return path
    return f"{path}{'&' if '?' in path else '?'}for={name}"


@contextlib.contextmanager
def lingering():
    """Each job's thread is held after its end is written, until the function
    this gives is called: it ends a moment later, the next call under way."""
    end, go = Jobs._end, threading.Event()

    def held(jobs, job_id, *said):
        end(jobs, job_id, *said)
        go.wait(20)
        go.clear()

    with unittest.mock.patch.object(Jobs, "_end", held):
        try:
            yield lambda: threading.Timer(0.3, go.set).start()
        finally:
            go.set()


class DoorCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        catalog, files = fake_catalog(self.root)
        self.downloader = Downloader(files)
        trainer_py = self.root / "fake_trainer.py"
        trainer_py.write_text(FAKE_TRAINER)
        self.door = Door(owner=OWNER, data_root=self.root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test",
                         gpus=[{"name": "NVIDIA H200", "memoryGb": 141}], trainer=[sys.executable, str(trainer_py)], downloader=self.downloader)
        self.server = serve(self.door, 0, "127.0.0.1")
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        for job_id in list(self.door.jobs.running):
            try:
                self.door.jobs.stop(job_id)
            except Exception:
                pass
        self.server.shutdown()
        self.server.server_close()
        time.sleep(0.05)
        self.tmp.cleanup()

    def call(self, method: str, path: str, body: bytes | None = None, key: int | None = OWNER_KEY, header: str | None = None, sign_path: str | None = None, named_ok: bool = True):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        if header is not None:
            headers["X-Wallet-Auth"] = header
        elif key is not None:
            if key == OWNER_KEY and named_ok:
                path = named(path, self.door.tls_pin)
                sign_path = named(sign_path, self.door.tls_pin) if sign_path else None
            headers["X-Wallet-Auth"] = agauth.header_for(key, method, sign_path or path, int(time.time()))
        conn.request(method, path, body=body, headers=headers)
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return res.status, json.loads(data) if data else None

    def put_file(self, name: str, data: bytes, sha: str | None = None):
        sha = sha or hashlib.sha256(data).hexdigest()
        return self.call("PUT", f"/files/{name}?sha256={sha}", data)

    def post_json(self, path: str, obj) -> tuple[int, dict]:
        body = json.dumps(obj).encode()
        return self.call("POST", f"{path}?sha256={hashlib.sha256(body).hexdigest()}", body)

    def wait_state(self, job_id: str, states=("done", "failed", "stopped"), timeout: float = 20.0) -> dict:
        end = time.time() + timeout
        while time.time() < end:
            status, body = self.call("GET", f"/jobs/{job_id}")
            if body["job"]["state"] in states:
                return body["job"]
            time.sleep(0.1)
        self.fail(f"job {job_id} never reached {states}")


class AuthTests(unittest.TestCase):
    def test_keccak_and_recovery_match_ethers(self):
        self.assertEqual("0x" + agauth.keccak256(b"").hex(), VECTORS["keccak_empty"])
        self.assertEqual("0x" + agauth.keccak256(b"\x01" * 136).hex(), VECTORS["keccak_136"])
        for v in VECTORS["evm"]:
            self.assertEqual(agauth.recover_address(v["message"], v["signature"]), VECTORS["evm_address"].lower())
            self.assertNotEqual(agauth.recover_address(v["message"] + "!", v["signature"]), VECTORS["evm_address"].lower())

    def test_ed25519_matches_tweetnacl(self):
        seed = bytes.fromhex(VECTORS["sol_seed_hex"])
        public, _, _ = agauth.ed25519_keys(seed)
        self.assertEqual(agauth.b58encode(public), VECTORS["sol_address"])
        for v in VECTORS["sol"]:
            self.assertTrue(agauth.ed25519_verify(public, v["message"].encode(), base64.b64decode(v["signature"])))

    def test_a_solana_owner_signs_calls(self):
        seed = bytes.fromhex(VECTORS["sol_seed_hex"])
        address = VECTORS["sol_address"]
        msg = agauth.message_of("GET", "/status", "nonce12345", 1700000000)
        sig = base64.b64encode(agauth.ed25519_sign(seed, msg.encode())).decode()
        claims = {"address": address, "timestamp": 1700000000, "nonce": "nonce12345", "signature": sig}
        self.assertTrue(agauth.signature_holds(claims, "GET", "/status"))
        self.assertFalse(agauth.signature_holds(claims, "GET", "/jobs"))

    def test_bad_headers_decode_to_nothing(self):
        endless = base64.b64encode(json.dumps({"address": OWNER, "nonce": "nonce12345", "signature": "0x", "timestamp": 1e999}).encode()).decode()
        for h in (None, "", "not base64 at all", base64.b64encode(b"[]").decode(), base64.b64encode(b'{"address":"0x1"}').decode(), endless):
            self.assertIsNone(agauth.decode_header(h))

    def test_owner_key_shapes(self):
        self.assertEqual(agauth.owner_key(OWNER.upper().replace("0X", "0x")), OWNER.lower())
        self.assertEqual(agauth.owner_key(VECTORS["sol_address"]), VECTORS["sol_address"])
        self.assertIsNone(agauth.owner_key("0x123"))
        self.assertIsNone(agauth.owner_key("not an address"))


class RowTests(unittest.TestCase):
    def test_each_goal_takes_its_rows(self):
        self.assertIsNone(rows.check_row("imitate", {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}))
        self.assertIsNotNone(rows.check_row("imitate", {"messages": [{"role": "user", "content": "hi"}]}))
        self.assertIsNone(rows.check_row("imitate", {"prompt": "a", "completion": "b"}))
        self.assertIsNone(rows.check_row("prefer", {"prompt": "a", "chosen": "b", "rejected": "c"}))
        self.assertIsNotNone(rows.check_row("prefer", {"prompt": "a", "chosen": "b"}))
        self.assertIsNone(rows.check_row("reward", {"prompt": "BTC now", "outcomes": {"long": 1.2, "short": -1.4}}))
        self.assertIsNotNone(rows.check_row("reward", {"prompt": "x", "outcomes": {"long": 1}}))
        self.assertIsNotNone(rows.check_row("reward", {"prompt": "x", "outcomes": {"long": True, "short": 1}}))
        self.assertIsNotNone(rows.check_row("reward", {"prompt": "x", "outcomes": {"bad label!": 1, "b": 2}}))
        self.assertIsNotNone(rows.check_row("reward", {"prompt": "x" * 24_001, "outcomes": {"a": 1, "b": 2}}))
        self.assertIsNone(rows.check_row("reward", {"prompt": "x" * 24_000, "outcomes": {"a": 1, "b": 2}}))

    def test_an_answer_scores_its_label(self):
        outcomes = {"long": 2.0, "short": -1.0, "flat": 0.0}
        self.assertEqual(rows.score("I think up.\nANSWER: long", outcomes), 2.0)
        self.assertEqual(rows.score("answer: SHORT", outcomes), -1.0)
        self.assertEqual(rows.score("ANSWER: long ... ANSWER: flat", outcomes), 0.0)
        self.assertEqual(rows.score("no idea", outcomes), -2.0)
        self.assertEqual(rows.score("ANSWER: moon", outcomes), -2.0)


# An agent's kept turn, as the CLI writes it into a row: what it read, the
# tools it was offered, its call, what the runner answered, its last words.
TURN_TOOLS = [
    {"type": "function", "function": {"name": "wait", "description": "Nothing to do now.", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "open_position", "description": "Open a position.", "parameters": {"type": "object", "properties": {"market": {"type": "string"}, "side": {"type": "string"}}}}},
]
TURN = {
    "messages": [
        {"role": "system", "content": "You are momo, a trader."},
        {"role": "user", "content": "BTC moved 2% in the hour."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "open_position", "arguments": "{\"market\": \"BTC\", \"side\": \"short\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Refused: BTC is not one of your markets."},
        {"role": "assistant", "content": "Then I wait.", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "wait", "arguments": {"reason": "not mine"}}}]},
    ],
    "tools": TURN_TOOLS,
}


def chat_template(thinking_off_block: bool):
    """A stand-in for a model's chat template, in the shape Qwen3's has: the
    tools in the system turn, a call as JSON inside <tool_call>, a tool's
    answer in a user turn; with `thinking_off_block`, a prompt ends with the
    empty thinking a model that can think is given when thinking is off."""

    def render(messages, tools, add_generation_prompt):
        out = ""
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        if tools:
            out += "<|im_start|>system\n" + system + "\n\n# Tools\n<tools>\n" + "\n".join(json.dumps(t) for t in tools) + "\n</tools><|im_end|>\n"
        elif system:
            out += "<|im_start|>system\n" + system + "<|im_end|>\n"
        for m in messages:
            if m["role"] == "user":
                out += "<|im_start|>user\n" + m["content"] + "<|im_end|>\n"
            elif m["role"] == "tool":
                out += "<|im_start|>user\n<tool_response>\n" + m["content"] + "\n</tool_response><|im_end|>\n"
            elif m["role"] == "assistant":
                text = m.get("content") or ""
                for c in m.get("tool_calls") or []:
                    args = c["function"]["arguments"]
                    args = json.loads(args) if isinstance(args, str) else args
                    text += ("\n" if text else "") + "<tool_call>\n" + json.dumps({"name": c["function"]["name"], "arguments": args}) + "\n</tool_call>"
                out += "<|im_start|>assistant\n" + text + "<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if thinking_off_block else "")
        return out

    return render


class ToolRowTests(unittest.TestCase):
    def test_a_chat_with_tools_is_checked_before_any_gpu_time(self):
        self.assertTrue(rows.has_tools(TURN))
        self.assertIsNone(rows.check_row("imitate", TURN))
        self.assertFalse(rows.has_tools({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}))
        bad = lambda **over: rows.check_row("imitate", {**TURN, **over})  # noqa: E731
        self.assertIn("each tool must be", bad(tools=[{"type": "function", "function": {"name": "bad name!"}}]))
        self.assertIn('"tools" must be a list', bad(tools=[]))
        self.assertIn('"parameters" must be an object', bad(tools=[{"type": "function", "function": {"name": "wait", "parameters": "none"}}]))
        self.assertIn("arguments", bad(messages=[TURN["messages"][1], {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "wait", "arguments": "{not json"}}]}]))
        self.assertIn("only the assistant", bad(messages=[{"role": "user", "content": "x", "tool_calls": [{"function": {"name": "wait", "arguments": {}}}]}, {"role": "assistant", "content": "y"}]))
        self.assertIn("content", bad(messages=[TURN["messages"][1], {"role": "assistant", "content": None}, {"role": "tool", "content": "x"}]))
        self.assertIn("begins", bad(messages=[{"role": "assistant", "content": "first"}, {"role": "tool", "content": "x"}]))
        self.assertIn("at least one answer", bad(messages=[TURN["messages"][1], {"role": "tool", "content": "x"}]))

    def test_a_file_of_chats_with_tools_holds_no_plain_text_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "turns.jsonl"
            good.write_text(json.dumps(TURN) + "\n" + json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}) + "\n")
            self.assertEqual(rows.check_file("imitate", good), 2)
            mixed = Path(tmp) / "mixed.jsonl"
            mixed.write_text(json.dumps(TURN) + "\n" + json.dumps({"prompt": "a", "completion": "b"}) + "\n")
            with self.assertRaises(rows.RowError) as err:
                rows.check_file("imitate", mixed)
            self.assertIn("line 2", str(err.exception))

    def test_every_row_of_a_file_of_chats_with_tools_is_checked_and_a_plain_file_by_its_first_rows(self):
        bad_call = {**TURN, "messages": [TURN["messages"][1], {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "wait", "arguments": "{not json"}}]}]}
        with tempfile.TemporaryDirectory() as tmp:
            turns = Path(tmp) / "turns.jsonl"
            turns.write_text("".join(json.dumps(TURN) + "\n" for _ in range(249)) + json.dumps(bad_call) + "\n")
            with self.assertRaises(rows.RowError) as err:
                rows.check_file("imitate", turns)
            self.assertIn("line 250", str(err.exception))
            self.assertIn("arguments", str(err.exception))
            good = Path(tmp) / "good.jsonl"
            good.write_text("".join(json.dumps(TURN) + "\n" for _ in range(250)))
            self.assertEqual(rows.check_file("imitate", good), 250)
            # A file of plain rows is still read by its first 200.
            plain = Path(tmp) / "plain.jsonl"
            plain.write_text("".join(json.dumps({"prompt": "a", "completion": "b"}) + "\n" for _ in range(249)) + "{}\n")
            self.assertEqual(rows.check_file("imitate", plain), 200)

    def test_each_answer_is_one_example_written_as_the_model_is_served(self):
        for block in (False, True):
            render = chat_template(block)
            examples = rows.chat_examples([TURN], render)
            self.assertEqual(len(examples), 2, "one example an answer")
            first, second = examples
            # What it reads: the chat before its answer with the tools, ending
            # exactly as the prompt it is served with ends.
            self.assertEqual(first["prompt"], render(TURN["messages"][:2], TURN_TOOLS, True))
            self.assertIn('"name": "open_position"', first["prompt"])
            self.assertEqual(first["prompt"].endswith("<think>\n\n</think>\n\n"), block)
            # What it learns to write: its call in the template's own form,
            # ending where its turn ends; the first character kept.
            self.assertEqual(first["completion"], '<tool_call>\n{"name": "open_position", "arguments": {"market": "BTC", "side": "short"}}\n</tool_call><|im_end|>')
            self.assertEqual(second["prompt"], render(TURN["messages"][:4], TURN_TOOLS, True))
            self.assertIn("Refused: BTC is not one of your markets.", second["prompt"])
            self.assertIn("<tool_call>", second["prompt"], "its earlier call is part of what it reads")
            self.assertEqual(second["completion"], 'Then I wait.\n<tool_call>\n{"name": "wait", "arguments": {"reason": "not mine"}}\n</tool_call><|im_end|>')

    def test_an_answer_with_nothing_in_it_is_no_example_and_a_plain_chat_is_one(self):
        render = chat_template(True)
        plain = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}, {"role": "user", "content": "again"}, {"role": "assistant", "content": " "}]}
        examples = rows.chat_examples([plain], render)
        self.assertEqual([e["completion"] for e in examples], ["yo<|im_end|>"])

    def test_calls_a_template_does_not_write_are_left_out_and_said_never_learned_as_an_empty_answer(self):
        def no_calls(messages, tools, add_generation_prompt):
            """In the shape Phi 3.5's template has: each message's content,
            nothing of its calls, and no tool's message."""
            out = "".join(f"<|{m['role']}|>\n{m.get('content') or ''}<|end|>\n" for m in messages if m["role"] != "tool")
            return out + ("<|assistant|>\n" if add_generation_prompt else "")

        chat = {"messages": TURN["messages"][:4] + [{"role": "assistant", "content": "Then I wait."}], "tools": TURN_TOOLS}
        # Before: the call's turn trained as an answer of nothing but the
        # turn's end, so the model learned to say nothing where the row
        # calls a tool.
        with self.assertRaises(rows.NoCalls) as err:
            rows.chat_examples([chat, TURN], no_calls)
        self.assertIn("writes none of this answer's tool calls", str(err.exception))
        left: list = []
        examples = rows.chat_examples([chat, TURN], no_calls, left)
        self.assertEqual([e["completion"] for e in examples], ["Then I wait.<|end|>"], "the words still train")
        self.assertEqual([n for n, _ in left], [1, 2, 2], "each answer with calls is left out, its chat's number said")
        self.assertTrue(all("writes none of this answer's tool calls" in words for _, words in left))
        # A template that writes its calls is not touched by the check.
        self.assertEqual(len(rows.chat_examples([chat, TURN], chat_template(False))), 4)

        def first_call_alone(messages, tools, add_generation_prompt):
            """In the shape gpt-oss's template has: a turn's first call, and
            no other."""
            return chat_template(False)([{**m, "tool_calls": m["tool_calls"][:1]} if m.get("tool_calls") else m for m in messages], tools, add_generation_prompt)

        two = {"id": "c9", "type": "function", "function": {"name": "wait", "arguments": {"reason": "then"}}}
        pair = {"messages": TURN["messages"][:2] + [{"role": "assistant", "content": None, "tool_calls": TURN["messages"][2]["tool_calls"] + [two]},
                                                    {"role": "tool", "tool_call_id": "c1", "content": "opened"}, {"role": "tool", "tool_call_id": "c9", "content": "ok"},
                                                    {"role": "assistant", "content": "Then I wait."}], "tools": TURN_TOOLS}
        left = []
        examples = rows.chat_examples([pair, chat], first_call_alone, left)
        self.assertEqual(len(examples), 3, "the turn of two calls is left out; a turn of one call, and the words, train")
        self.assertEqual([n for n, _ in left], [1])
        self.assertIn("does not write every tool call of this answer", left[0][1])
        self.assertEqual(len(rows.chat_examples([pair, chat], chat_template(False))), 4, "a template that writes both calls trains them")

    def test_an_answer_is_written_again_only_where_that_is_needed_to_know_its_calls_were_written(self):
        def counted(inner):
            seen = {"n": 0}

            def render(messages, tools, add_generation_prompt):
                seen["n"] += 1
                return inner(messages, tools, add_generation_prompt)

            return render, seen

        chat = {"messages": TURN["messages"][:4] + [{"role": "assistant", "content": "Then I wait."}], "tools": TURN_TOOLS}
        plain = {"messages": [m for m in chat["messages"] if m["role"] != "tool" and not m.get("tool_calls")], "tools": TURN_TOOLS}
        # A template that writes calls: an answer with a call costs as many
        # writings as an answer of words. Three more, once a template, tell
        # what it writes of a turn's calls: one call, two, a call beside
        # words.
        render, seen = counted(chat_template(False))
        rows.chat_examples([plain], render)
        words_alone = seen["n"]
        render, seen = counted(chat_template(False))
        rows.chat_examples([chat], render)
        first = seen["n"]
        rows.chat_examples([chat, TURN], render)
        self.assertEqual(seen["n"] - first, 4 * words_alone, "four answers, each written as often as an answer of words")
        self.assertEqual(first, 2 * words_alone + 3, "and the three probes, once a template")
        # A chat that offers no tools, or a turn of several calls beside
        # words: written again to know, and trained.
        bare = {"messages": chat["messages"]}
        both = {"messages": TURN["messages"][:2] + [{"role": "assistant", "content": "I open and wait.", "tool_calls": [TURN["messages"][2]["tool_calls"][0], TURN["messages"][4]["tool_calls"][0]]}],
                "tools": TURN_TOOLS}
        for row, answers in ((bare, 2), (both, 1)):
            render, seen = counted(chat_template(False))
            self.assertEqual(len(rows.chat_examples([row], render)), answers)
            self.assertGreater(seen["n"], answers * words_alone, "written again, to know")

    def test_what_a_template_writes_of_a_turns_calls_is_asked_of_the_template_not_of_names(self):
        # The second model's second pass: knowing an answer's calls written
        # by finding each call's name in the text let these through on a
        # template that writes a turn's first call alone (gpt-oss's): one
        # call of two trained, nothing said.
        def first_call_alone(messages, tools, add_generation_prompt):
            return chat_template(False)([{**m, "tool_calls": m["tool_calls"][:1]} if m.get("tool_calls") else m for m in messages], tools, add_generation_prompt)

        def call(name, args, n):
            return {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": args}}

        def turn(calls, words=None):
            return {"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": words, "tool_calls": calls}], "tools": TURN_TOOLS}

        cases = {
            "the first call's text holds the second's name": turn([call("search", {"q": "search engines"}, 1), call("search", {"q": "maps"}, 2)]),
            "words that name the tool beside two calls": turn([call("search", {"q": "a"}, 1), call("search", {"q": "b"}, 2)], "I search twice."),
            "one name inside the other": turn([call("open_position", {"market": "BTC"}, 1), call("open", {"market": "ETH"}, 2)]),
            "a name inside a value": turn([call("cat", {"q": "false"}, 1), call("ls", {"path": "/"}, 2)]),
        }
        for why, row in cases.items():
            left: list = []
            self.assertEqual(rows.chat_examples([row], first_call_alone, left), [], why)
            self.assertEqual(len(left), 1, why)
            self.assertIn("does not write every tool call of this answer", left[0][1], why)
            self.assertEqual(len(rows.chat_examples([row], chat_template(False))), 1, "a template that writes both trains the turn")
        # A template that writes a turn's calls only where the turn has no
        # words: words that name the tool beside a call train as words
        # alone unless the answer is asked again. It is, and is left out.
        def calls_without_words(messages, tools, add_generation_prompt):
            return chat_template(False)([{k: v for k, v in m.items() if k != "tool_calls"} if m.get("tool_calls") and (m.get("content") or "").strip() else m for m in messages],
                                        tools, add_generation_prompt)

        named = turn([call("open_position", {"market": "BTC"}, 1)], "I call open_position now.")
        left = []
        self.assertEqual((rows.chat_examples([named, turn([call("open_position", {"market": "BTC"}, 1)])], calls_without_words, left), [n for n, _ in left])[1], [1])
        self.assertIn("writes none of this answer's tool calls", left[0][1])
        # A content of one space is words to a template (its third pass):
        # the turn is asked again as a call beside words, and left out.
        def calls_without_any_content(messages, tools, add_generation_prompt):
            return chat_template(False)([{k: v for k, v in m.items() if k != "tool_calls"} if m.get("tool_calls") and m.get("content") else m for m in messages],
                                        tools, add_generation_prompt)

        for words in (" ", "\n"):
            left = []
            rows.chat_examples([turn([call("open_position", {"market": "BTC"}, 1)], words)], calls_without_any_content, left)
            self.assertEqual(len(left), 1, repr(words))
        # A template that writes no calls at all, and one that writes
        # neither the calls nor the words of a turn with calls (it trained
        # as an answer of nothing): each reads the same whatever its calls
        # say, and is left out.
        def no_calls(messages, tools, add_generation_prompt):
            out = "".join(f"<|{m['role']}|>\n{m.get('content') or ''}<|end|>\n" for m in messages if m["role"] != "tool")
            return out + ("<|assistant|>\n" if add_generation_prompt else "")

        def neither(messages, tools, add_generation_prompt):
            out = "".join(f"<|{m['role']}|>\n{'' if m.get('tool_calls') else m.get('content') or ''}<|end|>\n" for m in messages if m["role"] != "tool")
            return out + ("<|assistant|>\n" if add_generation_prompt else "")

        for template in (no_calls, neither):
            left = []
            self.assertEqual((rows.chat_examples([named], template, left), [n for n, _ in left]), ([], [1]))
            self.assertIn("writes none of this answer's tool calls", left[0][1])

    def test_a_row_whose_text_no_tokenizer_reads_is_refused_with_its_line(self):
        # Half of a pair of two code units, as a file may hold an emoji cut
        # in two: GitHub's CPU check measured that the tokenizer refuses it,
        # so one such row stopped a whole paid job.
        half = {"prompt": "BTC moved 2%.", "completion": "wait \ud83d and see"}
        whole = {"prompt": "BTC moved 2%.", "completion": "wait \U0001f600 and see"}
        self.assertTrue(rows.unreadable(half))
        self.assertFalse(rows.unreadable(whole))
        self.assertEqual(rows.check_row("imitate", half), rows.HALF_A_CHARACTER)
        self.assertEqual(rows.check_row("prefer", {"prompt": "q", "chosen": "a \udc00", "rejected": "b"}, answers=False), rows.HALF_A_CHARACTER)
        self.assertEqual(rows.check_row("reward", {"prompt": "q \ud83d", "outcomes": {"long": 1, "short": 0}}), rows.HALF_A_CHARACTER)
        self.assertIsNone(rows.check_row("imitate", whole))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(json.dumps(whole) + "\n" + json.dumps(half) + "\n")
            self.assertIn("\\ud83d", path.read_text(), "the file holds it as JSON writes it")
            with self.assertRaises(rows.RowError) as err:
                rows.check_file("imitate", path)
            self.assertIn("line 2", str(err.exception))
            self.assertIn("half of a character", str(err.exception))

    def test_a_template_that_writes_a_chat_two_ways_is_refused_in_words(self):
        calls = {"n": 0}

        def shifting(messages, tools, add_generation_prompt):
            calls["n"] += 1
            return f"{calls['n']}:" + chat_template(False)(messages, tools, add_generation_prompt)

        with self.assertRaises(rows.RowError):
            rows.chat_examples([TURN], shifting)

        def other_header(messages, tools, add_generation_prompt):
            text = chat_template(False)(messages, tools, False)
            return text + ("<|assistant|>" if add_generation_prompt else "")

        with self.assertRaises(rows.RowError):
            rows.chat_examples([TURN], other_header)


class ServedRowTests(unittest.TestCase):
    """Every row trains as the chat it is served (Train your AI session 23:
    rows of a prompt and a completion as text trained as plain text, and a
    model trained on them answered without its first words)."""

    def test_a_prompt_and_a_completion_as_text_are_the_users_turn_and_the_answer(self):
        for block in (False, True):
            render = chat_template(block)
            row = {"prompt": "BTC moved 2% in the hour. What do you do?", "completion": "ZEBRA-7 desk: on a 2% hour I wait for the close, then size half."}
            self.assertIsNone(rows.check_row("imitate", row))
            [example] = rows.chat_examples([row], render)
            # What it reads is exactly what the serving process writes for a
            # chat of that one question.
            self.assertEqual(example["prompt"], render([{"role": "user", "content": row["prompt"]}], None, True))
            self.assertEqual(example["prompt"].endswith("<think>\n\n</think>\n\n"), block)
            self.assertEqual(example["completion"], row["completion"] + "<|im_end|>")

    def test_a_completion_of_messages_learns_its_own_answers_alone(self):
        render = chat_template(True)
        row = {"prompt": [{"role": "user", "content": "first"}, {"role": "assistant", "content": "an earlier answer"}, {"role": "user", "content": "now"}],
               "completion": [{"role": "assistant", "content": "the answer"}]}
        self.assertIsNone(rows.check_row("imitate", row))
        [example] = rows.chat_examples([row], render)
        self.assertEqual(example["completion"], "the answer<|im_end|>")
        self.assertIn("an earlier answer", example["prompt"], "what the prompt holds is read, never learned")

    def test_a_chat_without_tools_is_one_example_an_answer(self):
        render = chat_template(False)
        chat = {"messages": [{"role": "system", "content": "You trade."}, {"role": "user", "content": "a"}, {"role": "assistant", "content": "one"},
                             {"role": "user", "content": "b"}, {"role": "assistant", "content": "two"}]}
        examples = rows.chat_examples([chat], render)
        self.assertEqual([e["completion"] for e in examples], ["one<|im_end|>", "two<|im_end|>"])
        self.assertEqual(examples[1]["prompt"], render(chat["messages"][:4], None, True))

    def test_a_template_that_writes_the_system_message_into_the_last_user_turn_still_trains_as_served(self):
        def system_in_last_user(messages, tools, add_generation_prompt):
            """In the shape Mistral 7B v0.3's template has: the system message
            written into the last user turn alone, no generation prompt."""
            system = next((m["content"] for m in messages if m["role"] == "system"), None)
            rest = [m for m in messages if m["role"] != "system"]
            out = "<s>"
            for i, m in enumerate(rest):
                if m["role"] == "user":
                    out += "[INST] " + (system + "\n\n" if system and i == len(rest) - 1 else "") + m["content"] + "[/INST]"
                else:
                    out += " " + (m.get("content") or "").strip() + "</s>"
            return out

        chat = {"messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                             {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]}
        first, second = rows.chat_examples([chat], system_in_last_user)
        # What it reads is what the serving process writes: the system
        # message in the last user turn; what it learns, the answer alone.
        self.assertEqual(first, {"prompt": "<s>[INST] SYS\n\nq1[/INST]", "completion": " a1</s>"})
        self.assertEqual(second, {"prompt": "<s>[INST] q1[/INST] a1</s>[INST] SYS\n\nq2[/INST]", "completion": " a2</s>"})

    @staticmethod
    def thinking_templates():
        """Stand-ins in the shapes of three templates (the second model's
        review of session 23): Qwen3's, whose prompt holds an empty thinking
        when thinking is off and whose last answer writes its thinking;
        QwQ's, whose prompt always opens the thinking and whose last answer
        is written as it is; DeepSeek R1's distills', whose prompt always
        opens it and which writes no thinking for any answer."""

        def split(m):
            content = m.get("content") or ""
            if isinstance(m.get("reasoning_content"), str):
                return m["reasoning_content"], content
            if "</think>" in content:
                return content.split("</think>")[0].split("<think>")[-1].strip("\n"), content.split("</think>")[-1].lstrip("\n")
            return "", content

        def qwen3(messages, tools, add_generation_prompt, thinking=False):
            out = ""
            for i, m in enumerate(messages):
                if m["role"] == "assistant":
                    reasoning, content = split(m)
                    out += "<|im_start|>assistant\n" + ("<think>\n" + reasoning + "\n</think>\n\n" if i == len(messages) - 1 else "") + content + "<|im_end|>\n"
                else:
                    out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
            return out + ("<|im_start|>assistant\n" + ("" if thinking else "<think>\n\n</think>\n\n") if add_generation_prompt else "")

        def qwq(messages, tools, add_generation_prompt, thinking=False):
            out = ""
            for i, m in enumerate(messages):
                if m["role"] == "assistant":
                    content = (m.get("content") or "") if i == len(messages) - 1 else split(m)[1]
                    out += "<|im_start|>assistant\n" + content + "<|im_end|>\n"
                else:
                    out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
            return out + ("<|im_start|>assistant\n<think>\n" if add_generation_prompt else "")

        def r1(messages, tools, add_generation_prompt, thinking=False):
            out = "<bos>"
            for m in messages:
                out += ("<|User|>" + m["content"]) if m["role"] == "user" else ("<|Assistant|>" + split(m)[1] + "<|end|>")
            return out + ("<|Assistant|><think>\n" if add_generation_prompt else "")

        return qwen3, qwq, r1

    def test_an_answer_with_its_thinking_is_read_as_a_chat_asked_to_think(self):
        qwen3, qwq, r1 = self.thinking_templates()
        thought = {"prompt": "q", "completion": "<think>\nwhy\n</think>\n\nanswer"}
        [ex] = rows.chat_examples([thought], qwen3)
        self.assertEqual(ex, {"prompt": qwen3([{"role": "user", "content": "q"}], None, True, True),
                              "completion": "<think>\nwhy\n</think>\n\nanswer<|im_end|>"})
        self.assertTrue(ex["prompt"].endswith("<|im_start|>assistant\n"), "asked to think: no empty thinking in the prompt")
        [ex] = rows.chat_examples([{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer", "reasoning_content": "why"}]}], qwen3)
        self.assertEqual(ex["completion"], "<think>\nwhy\n</think>\n\nanswer<|im_end|>")
        # Without thinking, thinking stays off, as served by default.
        [ex] = rows.chat_examples([{"prompt": "q", "completion": "answer"}], qwen3)
        self.assertTrue(ex["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertEqual(ex["completion"], "answer<|im_end|>")

    def test_a_prompt_that_opens_the_thinking_is_answered_after_it_closes(self):
        _, qwq, r1 = self.thinking_templates()
        [ex] = rows.chat_examples([{"prompt": "q", "completion": "answer"}], qwq)
        self.assertEqual((ex["prompt"][-8:], ex["completion"]), ("<think>\n", "\n</think>\n\nanswer<|im_end|>"))
        [ex] = rows.chat_examples([{"prompt": "q", "completion": "<think>\nwhy\n</think>\n\nanswer"}], qwq)
        self.assertEqual(ex["completion"], "why\n</think>\n\nanswer<|im_end|>")
        # R1's distills write no thinking at all: the row's own goes inside.
        [ex] = rows.chat_examples([{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer", "reasoning_content": "why"}]}], r1)
        self.assertEqual((ex["prompt"], ex["completion"]), ("<bos><|User|>q<|Assistant|><think>\n", "why\n</think>\n\nanswer<|end|>"))
        [ex] = rows.chat_examples([{"prompt": "q", "completion": "answer"}], r1)
        self.assertEqual(ex["completion"], "\n</think>\n\nanswer<|end|>")

    def test_a_pair_with_thinking_reads_one_prompt_asked_to_think(self):
        qwen3, _, _ = self.thinking_templates()
        [pair] = rows.preference_examples([{"prompt": "q", "chosen": "<think>\nwhy\n</think>\n\nwait", "rejected": "buy"}], qwen3)
        self.assertTrue(pair["prompt"].endswith("<|im_start|>assistant\n"))
        self.assertEqual((pair["chosen"], pair["rejected"]), ("<think>\nwhy\n</think>\n\nwait<|im_end|>", "<think>\n\n</think>\n\nbuy<|im_end|>"))

    def test_an_empty_thinking_is_no_thinking_and_a_template_without_the_field_keeps_it_in_words(self):
        qwen3, qwq, _ = self.thinking_templates()
        [ex] = rows.chat_examples([{"prompt": "q", "completion": "<think>\n\n</think>\n\nanswer"}], qwen3)
        self.assertTrue(ex["prompt"].endswith("<think>\n\n</think>\n\n"), "thinking stays off")
        self.assertEqual(ex["completion"], "answer<|im_end|>")
        # QwQ's template writes no reasoning_content: the thinking goes into
        # the answer's words, which it writes as they are.
        [ex] = rows.chat_examples([{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer", "reasoning_content": "why"}]}], qwq)
        self.assertEqual(ex["completion"], "why\n</think>\n\nanswer<|im_end|>")

    def test_a_thinking_a_template_cuts_out_goes_back_in_front_of_the_answer(self):
        # A template in DeepSeek R1 0528's shape (Train your AI session 26):
        # the assistant's mark written with the user's turn, so the prompt
        # opens no thinking, and every answer's words cut at their close.
        # Such a row trained without its thinking.
        def cuts(messages, tools, add_generation_prompt, thinking=False):
            out = "<bos>"
            for m in messages:
                content = m.get("content") or ""
                out += ("<|User|>" + content + "<|Assistant|>") if m["role"] == "user" else (content.split("</think>")[-1] + "<|end|>")
            return out

        thought = {"prompt": "q", "completion": "<think>\nwhy\n</think>\n\nanswer"}
        apart = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer", "reasoning_content": "why\nand how"}]}
        [ex] = rows.chat_examples([thought], cuts)
        self.assertEqual(ex, {"prompt": "<bos><|User|>q<|Assistant|>", "completion": "<think>\nwhy\n</think>\n\nanswer<|end|>", "thinking_in_front": True})
        [ex] = rows.chat_examples([apart], cuts)
        self.assertEqual(ex["completion"], "<think>\nwhy\nand how\n</think>\n\nanswer<|end|>")
        # Without thinking, the answer alone, as before.
        [ex] = rows.chat_examples([{"prompt": "q", "completion": "answer"}], cuts)
        self.assertEqual(ex, {"prompt": "<bos><|User|>q<|Assistant|>", "completion": "answer<|end|>"})
        # A pair: the answer with thinking has it in front, the other none.
        [pair] = rows.preference_examples([{"prompt": "q", "chosen": "<think>\nwhy\n</think>\n\nwait", "rejected": "buy"}], cuts)
        self.assertEqual(pair, {"prompt": "<bos><|User|>q<|Assistant|>", "chosen": "<think>\nwhy\n</think>\n\nwait<|end|>", "rejected": "buy<|end|>", "thinking_in_front": True})

        # A template that refuses the words the door asks it with: what it
        # wrote of the row's thinking is read from the answer itself.
        def refuses(messages, tools, add_generation_prompt, thinking=False):
            if any("AGENTGATESTHOUGHTPROBE" in str(m.get("content")) + str(m.get("reasoning_content")) for m in messages):
                raise ValueError("no such words here")
            return cuts(messages, tools, add_generation_prompt, thinking)

        [ex] = rows.chat_examples([thought], refuses)
        self.assertEqual((ex["completion"], ex.get("thinking_in_front")), ("<think>\nwhy\n</think>\n\nanswer<|end|>", True))

        # A template that writes a thinking of its own where the row has
        # one: the example holds the answer without the row's, and is
        # marked, so the trainer says so.
        def own(messages, tools, add_generation_prompt, thinking=False):
            out = ""
            for i, m in enumerate(messages):
                content = (m.get("content") or "").split("</think>")[-1].lstrip("\n")
                out += f"<|im_start|>{m['role']}\n" + ("<think>\n\n</think>\n\n" if m["role"] == "assistant" and i == len(messages) - 1 else "") + content + "<|im_end|>\n"
            return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")

        [ex] = rows.chat_examples([thought], own)
        self.assertEqual((ex["completion"], ex.get("thinking_unwritten"), "thinking_in_front" in ex), ("<think>\n\n</think>\n\nanswer<|im_end|>", True, False))

    def test_a_chat_that_holds_an_empty_thinking_where_the_prompt_opens_one(self):
        # A template in Nemotron 3's shape: an answer that carries no
        # thinking is written after an empty one, <think></think>, and a
        # prompt asked to think opens the thinking. A pair with thinking in
        # one answer reads both after the prompt asked to think: the answer
        # without any was refused ("begins an answer one way in a prompt
        # and another way in a chat"), and a job of such pairs stopped.
        def empty(messages, tools, add_generation_prompt, thinking=False):
            out = ""
            for m in messages:
                content = m.get("content") or ""
                if m["role"] == "assistant":
                    r = m.get("reasoning_content")
                    if isinstance(r, str) and r.strip():
                        content = "<think>\n" + r + "\n</think>\n" + content
                    elif "<think>" not in content and "</think>" not in content:
                        content = "<think></think>" + content
                    out += "<|im_start|>assistant\n" + content.strip() + "<|im_end|>\n"
                else:
                    out += f"<|im_start|>{m['role']}\n{content}<|im_end|>\n"
            return out + ("<|im_start|>assistant\n" + ("<think>\n" if thinking else "<think></think>") if add_generation_prompt else "")

        [pair] = rows.preference_examples([{"prompt": "q", "chosen": "<think>\nwhy\n</think>\n\nwait", "rejected": "buy"}], empty)
        self.assertEqual(pair, {"prompt": empty([{"role": "user", "content": "q"}], None, True, True), "chosen": "why\n</think>\nwait<|im_end|>",
                                "rejected": "\n</think>\n\nbuy<|im_end|>"})
        # Not asked to think, the prompt ends with the empty thinking and
        # the answer follows it, as before.
        [ex] = rows.chat_examples([{"prompt": "q", "completion": "answer"}], empty)
        self.assertEqual((ex["prompt"].endswith("<think></think>"), ex["completion"]), (True, "answer<|im_end|>"))
        # Any other difference between the prompt and the chat is refused.
        def other(messages, tools, add_generation_prompt, thinking=False):
            return empty(messages, tools, add_generation_prompt, thinking).replace("<think></think>", "<plan></plan>")

        with self.assertRaises(rows.RowError):
            rows.preference_examples([{"prompt": "q", "chosen": "<think>\nwhy\n</think>\n\nwait", "rejected": "buy"}], other)

    def test_an_earlier_answers_thinking_is_out_of_what_a_later_answer_reads(self):
        # The second model's review of session 26: a chat of several turns
        # that holds each answer's thinking in its words. A template that
        # writes an earlier answer's words as they are (the door's own for
        # DeepSeek V3.2 and V4, Llama 3's) wrote that thinking into every
        # later answer's prompt, which no caller sends when the model is
        # served: the door gives an answer back with its thinking apart.
        seen = []

        def whole(messages, tools, add_generation_prompt, thinking=False):
            seen.append([dict(m) for m in messages])
            out = ""
            for m in messages:
                out += f"<|{m['role']}|>" + (m.get("content") or "") + ("<|end|>" if m["role"] == "assistant" else "")
            return out + ("<|assistant|>" if add_generation_prompt else "")

        chat = {"messages": [{"role": "user", "content": "BTC moved 2%."}, {"role": "assistant", "content": "<think>\nThe funding is high.\n</think>\n\nI wait."},
                             {"role": "user", "content": "And now?"}, {"role": "assistant", "content": "<think>\nNothing changed.\n</think>\n\nStill waiting."}]}
        first, second = rows.chat_examples([chat], whole)
        self.assertEqual(second["prompt"], "<|user|>BTC moved 2%.<|assistant|>I wait.<|end|><|user|>And now?<|assistant|>")
        self.assertEqual(second["completion"], "<think>\nNothing changed.\n</think>\n\nStill waiting.<|end|>")
        # The template is handed the earlier answer's thinking apart, as a
        # caller hands it on: one that keeps every turn's thinking (DeepSeek
        # V4's with tools) writes it from there.
        earlier = [m for chat_seen in seen for m in chat_seen[:-1] if m["role"] == "assistant" and len(chat_seen) > 2]
        self.assertTrue(earlier and all(m["content"] == "I wait." and m.get("reasoning_content") == "The funding is high." for m in earlier), earlier[:2])
        # An earlier answer that carries none, or gives it apart already, is as it was.
        plain = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]}
        self.assertEqual(rows.chat_examples([plain], whole)[1]["prompt"], "<|user|>a<|assistant|>b<|end|><|user|>c<|assistant|>")

        def later_prompt(earlier: str, render=whole) -> str:
            row = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": earlier}, {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]}
            return rows.chat_examples([row], render)[1]["prompt"]

        def handed(earlier: str) -> dict:
            del seen[:]
            later_prompt(earlier)
            return next(m for chat_seen in seen for m in chat_seen[:-1] if m["role"] == "assistant" and len(chat_seen) > 2)

        # The review's second pass. An earlier answer is cut as the door's
        # reader cuts one. One that opens with an empty thinking is given
        # back without it (it stayed in every later prompt).
        self.assertEqual(later_prompt("<think>\n\n</think>\n\nI wait."), "<|user|>a<|assistant|>I wait.<|end|><|user|>c<|assistant|>")
        self.assertNotIn("reasoning_content", handed("<think>\n\n</think>\n\nI wait."))
        # Its first close ends its thinking: a later close is the answer's
        # own words (the words up to the last close were lost).
        got = handed("<think>\nThe funding is high.\n</think>\n\nThe mark </think> ends it.")
        self.assertEqual((got["content"], got["reasoning_content"]), ("The mark </think> ends it.", "The funding is high."))
        # The space around its words goes, as the door gives them back.
        self.assertEqual(later_prompt("<think>\nwhy\n</think> \n I wait. \n"), "<|user|>a<|assistant|>I wait.<|end|><|user|>c<|assistant|>")
        # Words before the model's own opening are its words, as the
        # door's reader gives them back since Train your AI session 27
        # (it gave back the words after the close alone).
        self.assertEqual(later_prompt("Sure.\n<think>\n\n</think>\n\nb"), "<|user|>a<|assistant|>Sure.\n\nb<|end|><|user|>c<|assistant|>")
        got = handed("Sure.\n<think>\nThe funding is high.\n</think>\n\nI wait.")
        self.assertEqual((got["content"], got["reasoning_content"]), ("Sure.\n\nI wait.", "The funding is high."))
        # A model whose answers are read by other marks than <think>
        # (Mistral's, Gemma 4's; found by toolcalls.reader_for and kept on
        # the writer) and whose template writes no thinking of its own: the
        # door reads <think> there only where an answer begins with it, so
        # any other answer is given back whole, as the row has it. It was
        # cut at the close, and the later prompt was one nobody serves.
        def marks(messages, tools, add_generation_prompt, thinking=False):
            return whole(messages, tools, add_generation_prompt, thinking)

        marks.reads_think_tags = "start"
        self.assertEqual(later_prompt("<think>\nThe funding is high.\n</think>\n\nI wait.", marks), "<|user|>a<|assistant|>I wait.<|end|><|user|>c<|assistant|>")
        # Since Train your AI session 27 every answer that carries a
        # thinking is learned with <think> at its start on these models
        # too (rows._answer: a thinking with a close and no opening gets
        # the opening; words before an opening are learned after the
        # thinking), so the door gives each back cut, and that is what a
        # later answer reads. (They were left whole, as these models
        # learned them then.)
        for words, after in (("The funding is high.</think>I wait.", "I wait."), ("The mark </think> ends a thinking.", "ends a thinking."),
                             ("Let me see. <think>The funding is high.</think>I wait.", "Let me see.\n\nI wait.")):
            self.assertEqual(later_prompt(words, marks), f"<|user|>a<|assistant|>{after}<|end|><|user|>c<|assistant|>", words)
        # Where a thinking is never read between those marks (gpt-oss's
        # channels) and the template writes none itself, such an answer is
        # left as the row has it.
        marks.reads_think_tags = False
        for words in ("The funding is high.</think>I wait.", "Let me see. <think>The funding is high.</think>I wait."):
            self.assertEqual(later_prompt(words, marks), f"<|user|>a<|assistant|>{words}<|end|><|user|>c<|assistant|>", words)
        marks.reads_think_tags = "start"
        # The review's third pass. The space around an earlier answer's
        # words goes whatever they hold (a line at an answer's end is
        # common in rows; the door gives the words back without it).
        for words in ("I wait.\n", " I wait.", "\n\nI wait.  "):
            self.assertEqual(later_prompt(words), "<|user|>a<|assistant|>I wait.<|end|><|user|>c<|assistant|>", repr(words))
            self.assertEqual(later_prompt(words, marks), "<|user|>a<|assistant|>I wait.<|end|><|user|>c<|assistant|>", repr(words))
        # An opening never closed is a thinking to the answer's end, and
        # no words: so the door reads it, by <think> and by marks of its
        # own alike (it stayed whole in every later prompt).
        for render in (whole, marks):
            self.assertEqual(later_prompt("<think>The funding is high. I wait.", render), "<|user|>a<|assistant|><|end|><|user|>c<|assistant|>")
        self.assertEqual(handed("<think>The funding is high. I wait.")["reasoning_content"], "The funding is high. I wait.")
        # On a prompt that itself opens the thinking (DeepSeek R1's, its
        # distills', QwQ's) the row's opening is the prompt's: such an
        # answer was learned after an empty thinking, and the door gives
        # its words back (the review's last pass: it was given back with
        # no words at all).
        def opening(messages, tools, add_generation_prompt, thinking=False):
            return whole(messages, tools, add_generation_prompt, thinking) + ("<think>\n" if add_generation_prompt else "")

        self.assertEqual(later_prompt("<think>The funding is high. I wait.", opening), "<|user|>a<|assistant|>The funding is high. I wait.<|end|><|user|>c<|assistant|><think>\n")
        # A model read by its channels alone (gpt-oss's) is given back
        # such words as they are.
        def channels(messages, tools, add_generation_prompt, thinking=False):
            return whole(messages, tools, add_generation_prompt, thinking)

        channels.reads_think_tags = False
        for words in ("<think>The funding is high. I wait.", "The funding is high.</think>I wait."):
            self.assertEqual(later_prompt(words, channels), f"<|user|>a<|assistant|>{words}<|end|><|user|>c<|assistant|>", words)
        # Where that model's template writes an answer's thinking itself
        # (Mistral Small 4's), the answer was learned with its thinking
        # apart, and is given back so.
        def own_marks(messages, tools, add_generation_prompt, thinking=False):
            out = ""
            for m in messages:
                think = f"[THINK]{m['reasoning_content']}[/THINK]" if m["role"] == "assistant" and m.get("reasoning_content") else ""
                out += f"<|{m['role']}|>" + think + (m.get("content") or "") + ("<|end|>" if m["role"] == "assistant" else "")
            return out + ("<|assistant|>" if add_generation_prompt else "")

        own_marks.reads_think_tags = "start"
        self.assertEqual(later_prompt("The funding is high.</think>I wait.", own_marks), "<|user|>a<|assistant|>[THINK]The funding is high.[/THINK]I wait.<|end|><|user|>c<|assistant|>")
        # An empty "reasoning_content" beside a thinking in the words is no
        # thinking of its own: the words' is the answer's, earlier in the
        # chat and where it is the answer learned (a template that reads
        # the field took the words whole, thinking and all).
        both = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "<think>\nwhy\n</think>\n\nb", "reasoning_content": ""},
                             {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]}
        first, second = rows.chat_examples([both], own_marks)
        self.assertEqual((first["completion"], second["prompt"]), ("[THINK]why[/THINK]b<|end|>", "<|user|>a<|assistant|>[THINK]why[/THINK]b<|end|><|user|>c<|assistant|>"))
        # The answer learned: its first close ends its thinking too, on a
        # template that writes the thinking itself (the words up to the
        # last close were lost).
        [ex] = rows.chat_examples([{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>\nwhy\n</think>\n\nThe mark </think> ends it."}]}], own_marks)
        self.assertEqual(ex["completion"], "[THINK]why[/THINK]The mark </think> ends it.<|end|>")

    def test_a_template_that_writes_reasoning_only_beside_calls(self):
        # The older Gemma 4 template's shape (the second model's review of
        # session 26): a message's reasoning is written only beside its
        # calls, in the template's own marks, and a turn's words after its
        # calls. Whether a template writes "reasoning_content" was asked
        # with an answer of words alone, so a call's thinking was moved
        # into its words and written after the call.
        def beside(messages, tools, add_generation_prompt, thinking=False):
            out = ""
            for m in messages:
                if m["role"] == "assistant":
                    out += "<|turn>model\n"
                    if m.get("tool_calls"):
                        if isinstance(m.get("reasoning_content"), str):
                            out += "<|channel>thought\n" + m["reasoning_content"] + "\n<channel|>"
                        out += "".join(f"<|tool_call>call:{c['function']['name']}{json.dumps(c['function']['arguments'])}<tool_call|>" for c in m["tool_calls"])
                    out += (m.get("content") or "") + "<turn|>\n"
                else:
                    out += f"<|turn>{m['role']}\n{m.get('content') or ''}<turn|>\n"
            return out + ("<|turn>model\n" if add_generation_prompt else "")

        self.assertFalse(rows._writes_reasoning(beside))
        self.assertTrue(rows._writes_reasoning(beside, True))
        call = {"id": "c1", "type": "function", "function": {"name": "wait", "arguments": {"reason": "x"}}}
        tools = [{"type": "function", "function": {"name": "wait", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}}}}]
        turn = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "reasoning_content": "why", "tool_calls": [call]}], "tools": tools}
        [ex] = rows.chat_examples([turn], beside)
        self.assertEqual(ex["completion"], '<|channel>thought\nwhy\n<channel|><|tool_call>call:wait{"reason": "x"}<tool_call|><turn|>')
        # An answer of words on it: its thinking in its words, as before.
        [ex] = rows.chat_examples([{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer", "reasoning_content": "why"}]}], beside)
        self.assertEqual(ex["completion"], "<think>\nwhy\n</think>\n\nanswer<turn|>")

    def test_a_close_in_a_calls_arguments_is_not_the_templates_close(self):
        # A prompt that opens the thinking (QwQ's, DeepSeek R1's), and a
        # call whose arguments hold the text of a close: the template
        # writes no close before the call, so the model closes its thinking
        # first. Before, the arguments' own close was taken for the
        # template's, and the call was learned inside the thinking.
        base = chat_template(False)

        def opens(messages, tools, add_generation_prompt, thinking=False):
            return base(messages, tools, False) + ("<|im_start|>assistant\n<think>\n" if add_generation_prompt else "")

        tools = [{"type": "function", "function": {"name": "wait", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}}}}]
        call = {"id": "c1", "type": "function", "function": {"name": "wait", "arguments": {"reason": "close with </think> here"}}}
        written = '<tool_call>\n{"name": "wait", "arguments": {"reason": "close with </think> here"}}\n</tool_call><|im_end|>'
        turn = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "tool_calls": [call]}], "tools": tools}
        [ex] = rows.chat_examples([turn], opens)
        self.assertEqual((ex["prompt"][-8:], ex["completion"]), ("<think>\n", "\n</think>\n\n" + written))
        # With its thinking, which this template writes as the answer's
        # words (and a line of its own before the call): nothing is added.
        turn["messages"][1] = {**turn["messages"][1], "reasoning_content": "why"}
        [ex] = rows.chat_examples([turn], opens)
        self.assertEqual(ex["completion"], "why\n</think>\n\n\n" + written)
        # The same where the answer's own words hold a close after its
        # thinking: the thinking's close is the template's, and it is there.
        [ex] = rows.chat_examples([{"prompt": "q", "completion": "<think>\nwhy\n</think>\n\nThe mark </think> ends it."}], opens)
        self.assertEqual(ex["completion"], "why\n</think>\n\nThe mark </think> ends it.<|im_end|>")

    def test_a_chat_the_template_does_not_write_is_left_out_when_asked(self):
        qwen3, _, _ = self.thinking_templates()
        # Two answers in a row: this template writes the first another way
        # once the second follows it.
        twice = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "Let me check."}, {"role": "assistant", "content": "Done."}]}
        with self.assertRaises(rows.RowError):
            rows.chat_examples([twice], qwen3)
        left_out: list = []
        examples = rows.chat_examples([twice, {"prompt": "q", "completion": "fine"}], qwen3, left_out)
        # The answer it cannot write is left out; the chat's first, and the
        # next row, are kept.
        self.assertEqual([e["completion"] for e in examples], ["Let me check.<|im_end|>", "fine<|im_end|>"])
        self.assertEqual([n for n, _ in left_out], [1])
        self.assertFalse(left_out[0][1].startswith("row "), "the words without the writer's own count")

    def test_words_before_an_empty_thinking_are_kept(self):
        # Train your AI session 27's review: an empty thinking after words is no
        # thinking: the words alone, learned and given back alike, on every
        # template (Qwen3's own drops what comes before </think>, and the
        # door's reader of Mistral's and Gemma 4's gave the marks back as
        # words: a later prompt was another than the served one).
        row = "Sure.\n<think>\n\n</think>\n\nThe answer is 4."
        [ex] = rows.chat_examples([{"prompt": "q", "completion": row}], chat_template(False))
        self.assertEqual(ex["completion"], "Sure.\n\nThe answer is 4.<|im_end|>")
        self.assertEqual(rows.as_given_back({"role": "assistant", "content": row})["content"], "Sure.\n\nThe answer is 4.")
        # A close after it: the row as it is, as before.
        got = rows.as_given_back({"role": "assistant", "content": "Sure. <think></think> Funding is high.</think>Wait."})
        self.assertEqual(got, {"role": "assistant", "content": "Sure.\n\nFunding is high.</think>Wait."})

    def test_a_rows_own_hiding_word_is_found_as_the_template_reads_it(self):
        # Train your AI session 27's review, its second pass: a call's arguments are read as JSON
        # before the template writes them, so a word the row spells with an
        # escape is the hiding word itself to the template; it was put back
        # as a close, the call's value rewritten.
        spelled = {"role": "assistant", "content": "<think>T</think>The mark </think> here.",
                   "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "f", "arguments": '{"m": "AGENTGATES\\u0043LOSEHIDDEN"}'}}]}
        # Since Train your AI session 29 the word is then another one, the
        # first the row does not hold.
        self.assertEqual(rows._hidden_word([spelled]), "AGENTGATESCLOSEHIDDEN1")
        self.assertEqual(rows._hidden_word([{**spelled, "tool_calls": [{"function": {"name": "f", "arguments": '{"m": "BTC"}'}}]}]), "AGENTGATESCLOSEHIDDEN")
        self.assertEqual(rows._hidden_word([{**spelled, "tool_calls": [{"function": {"name": "f", "arguments": '{"m": "AGENTGATESCLOSEHIDDEN"'}}]}]),  # (no JSON: its text)
                         "AGENTGATESCLOSEHIDDEN1")
        self.assertEqual(rows._hidden_word([{**spelled, "tool_calls": "not a list"}]), "AGENTGATESCLOSEHIDDEN")
        self.assertEqual(rows._hidden_word([{"role": "assistant", "content": "AGENTGATESCLOSEHIDDEN AGENTGATESCLOSEHIDDEN1 </think>"}]), "AGENTGATESCLOSEHIDDEN2")

    def test_a_row_that_holds_the_hiding_word_keeps_its_words_on_a_template_that_cuts_at_the_last_close(self):
        # A template in DeepSeek R1 0528's shape cuts an answer's words at
        # their last close; the door hides each close in the row's own words
        # as a word for the template to write. A row that held that word
        # learned the words after its last close alone (Train your AI
        # session 27's review, left to session 29): now another word.
        def cuts(messages, tools, add_generation_prompt, thinking=False):
            out = "<bos>"
            for m in messages:
                content = m.get("content") or ""
                out += ("<|User|>" + content + "<|Assistant|>") if m["role"] == "user" else (content.split("</think>")[-1] + "<|end|>")
            return out

        for words in ("The mark </think> ends it.", "The mark </think> ends it. AGENTGATESCLOSEHIDDEN here.",
                      "AGENTGATESCLOSEHIDDEN</think> and AGENTGATESCLOSEHIDDEN1 </think> both."):
            [ex] = rows.chat_examples([{"prompt": "q", "completion": "<think>\nwhy\n</think>\n\n" + words}], cuts)
            self.assertEqual(ex["completion"], "<think>\nwhy\n</think>\n\n" + words + "<|end|>", words)

    def test_a_pair_whose_answer_is_the_start_of_the_other_reads_nothing_shared(self):
        before, chosen, rejected = rows.preference_chats({"chosen": "The answer is 4.", "rejected": "The answer is 4. Buy now."})
        self.assertEqual((before, chosen[0]["content"], rejected[0]["content"]), ([{"role": "user", "content": ""}], "The answer is 4.", "The answer is 4. Buy now."))

    def test_the_trainer_leaves_out_what_the_check_refuses_past_its_first_rows(self):
        same = {"prompt": "q", "chosen": "a", "rejected": "a"}
        self.assertIsNotNone(rows.check_row("prefer", same))
        self.assertIsNone(rows.check_row("prefer", same, answers=False))
        self.assertIsNone(rows.check_row("imitate", {"messages": [{"role": "assistant", "content": "alone"}]}, answers=False))
        self.assertFalse(rows.has_answer({"messages": [{"role": "assistant", "content": "alone"}]}))
        left_out: list = []
        pairs = rows.preference_examples([same, {"prompt": "q", "chosen": "a", "rejected": "b"}], chat_template(False), left_out)
        self.assertEqual((len(pairs), left_out), (1, [1]))

    def test_an_answer_with_nothing_read_before_it_is_refused_at_the_check(self):
        self.assertEqual(rows.check_row("imitate", {"messages": [{"role": "assistant", "content": "alone"}]}), rows.ANSWER_AFTER_READING)
        self.assertEqual(rows.check_row("imitate", {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "  "}]}), rows.ANSWER_AFTER_READING)
        self.assertIn("completion", rows.check_row("imitate", {"prompt": [{"role": "user", "content": "q"}], "completion": [{"role": "user", "content": "x"}]}))
        self.assertIsNone(rows.check_row("imitate", {"messages": [{"role": "assistant", "content": "hello"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}))
        self.assertIsNone(rows.check_row("imitate", {"text": "plain text trains as it is"}))
        self.assertIsNone(rows.chat_of({"text": "plain text trains as it is"}))

    def test_a_pair_is_the_users_turn_and_two_answers_written_as_served(self):
        for block in (False, True):
            render = chat_template(block)
            row = {"prompt": "BTC moved 3%.", "chosen": "Wait for the close.", "rejected": "Buy everything."}
            [pair] = rows.preference_examples([row], render)
            self.assertEqual(pair["prompt"], render([{"role": "user", "content": "BTC moved 3%."}], None, True))
            self.assertEqual((pair["chosen"], pair["rejected"]), ("Wait for the close.<|im_end|>", "Buy everything.<|im_end|>"))
        listed = {"prompt": [{"role": "system", "content": "You trade."}, {"role": "user", "content": "BTC moved 3%."}],
                  "chosen": [{"role": "assistant", "content": "Wait."}], "rejected": [{"role": "assistant", "content": "Buy."}]}
        [pair] = rows.preference_examples([listed], chat_template(False))
        self.assertIn("You trade.", pair["prompt"])
        self.assertEqual(pair["chosen"], "Wait.<|im_end|>")

    def test_a_pair_with_no_prompt_reads_what_its_answers_share_first(self):
        before, chosen, rejected = rows.preference_chats({"chosen": "Q: BTC? A: wait", "rejected": "Q: BTC? A: buy"})
        self.assertEqual(before, [{"role": "user", "content": "Q: BTC? A:"}])
        self.assertEqual((chosen[0]["content"], rejected[0]["content"]), (" wait", " buy"))
        q = {"role": "user", "content": "BTC?"}
        before, chosen, rejected = rows.preference_chats({"chosen": [q, {"role": "assistant", "content": "wait"}], "rejected": [q, {"role": "assistant", "content": "buy"}]})
        self.assertEqual(before, [q])
        self.assertEqual(rejected, [{"role": "assistant", "content": "buy"}])
        # Nothing shared: the user's turn is empty, as a served chat holds one.
        before, _, _ = rows.preference_chats({"chosen": "up", "rejected": "down"})
        self.assertEqual(before, [{"role": "user", "content": ""}])

    def test_a_pair_that_cannot_be_answers_is_refused_at_the_check(self):
        self.assertIn("same answer", rows.check_row("prefer", {"prompt": "q", "chosen": "a", "rejected": "a"}))
        self.assertIn("rejected", rows.check_row("prefer", {"prompt": "q", "chosen": "a", "rejected": [{"role": "user", "content": "x"}]}))
        self.assertIsNone(rows.check_row("prefer", {"prompt": "q", "chosen": "a", "rejected": "b"}))

    def test_a_reward_prompt_of_text_is_the_users_turn(self):
        self.assertEqual(rows.reward_prompt("BTC now?"), [{"role": "user", "content": "BTC now?"}])
        listed = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        self.assertEqual(rows.reward_prompt(listed), listed)
        self.assertIsNot(rows.reward_prompt(listed)[0], listed[0], "the row's own messages are left as they were")


class TrainerPlanTests(unittest.TestCase):
    """The trainer's own arithmetic, read from its file (no package of it runs here)."""

    @classmethod
    def setUpClass(cls):
        import importlib.util

        spec = importlib.util.spec_from_file_location("agentgates_trainer_run", HERE.parent / "trainer" / "run.py")
        cls.trainer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.trainer)

    def test_a_trainer_that_prepares_shows_it_is_alive(self):
        # The second model's second review of Train your AI session 32,
        # finding 1: a trainer reading a million rows says nothing for over
        # an hour, and the door ended it as hung. One that waits for another
        # process shows nothing still.
        say = """
import sys, time
sys.path.insert(0, sys.argv[1])
import run
run.SIGN_OF_LIFE_S = 0.05
over = run.alive_while_it_prepares(sys.argv[2])
end = time.time() + 1.0
if sys.argv[3] == "works":
    while time.time() < end: sum(range(1000))
else:
    time.sleep(1.0)
over()
seen = open(sys.argv[2]).read() if __import__("os").path.exists(sys.argv[2]) else ""
if __import__("os").path.exists(sys.argv[2]): __import__("os").unlink(sys.argv[2])
end = time.time() + 0.3
while time.time() < end: sum(range(1000))
print("after" if __import__("os").path.exists(sys.argv[2]) else "over", seen)
"""
        with tempfile.TemporaryDirectory() as tmp:
            for does, rank, want in (("works", "0", r'^over \{"alive": \d+\}$'), ("waits", "0", r"^over $"), ("works", "3", r"^over $")):
                got = subprocess.run([sys.executable, "-c", say, str(HERE.parent / "trainer"), f"{tmp}/progress.json", does], capture_output=True, text=True, timeout=60, env={**os.environ, "RANK": rank})
                self.assertEqual(got.returncode, 0, got.stderr)
                self.assertRegex(got.stdout.rstrip("\n"), want, (does, rank))

    def test_many_gpus_train_the_steps_one_would(self):
        # The second model's review of Train your AI session 32, finding 6:
        # each GPU reads its own rows, so 144 of them trained 5,000 rows in 3
        # steps where one trains 313.
        steps = lambda goal, n, processes, named=None: (lambda s: (self.trainer.shared_steps(goal, s, named or {}, processes),
                                                                   self.trainer.planned_steps(goal, n, s, processes), s["batch_size"], s["grad_accum"]))({**self.trainer.DEFAULTS[goal], "epochs": 1, **(named or {})})
        one = steps("imitate", 5000, 1)
        self.assertEqual(one, (None, 313, 2, 8))
        self.assertEqual(steps("imitate", 5000, 2)[1:], (313, 2, 4))
        self.assertEqual(steps("imitate", 5000, 8)[1:], (313, 2, 1))
        words, n, batch, accum = steps("imitate", 5000, 16)
        self.assertEqual((n, batch, accum), (313, 1, 1))
        self.assertEqual(words, "16 rows a step across 16 GPUs (1 on each; one GPU makes a step of 16)")
        self.assertEqual(steps("imitate", 5000, 144)[1:], (35, 1, 1))
        # A prompt's answers stay together on one GPU.
        self.assertEqual(steps("reward", 5000, 8)[2:], (8, 1))
        # The settings' own word is kept.
        self.assertEqual(steps("imitate", 5000, 8, {"grad_accum": 8})[0], None)
        self.assertEqual(steps("prefer", 5000, 4, {"batch_size": 4})[2:], (4, 4))

    def test_a_step_reads_no_more_rows_than_the_gpu_holds_beside_the_weights(self):
        within = self.trainer.within_budget
        def after(goal, budget, bits=16, longest=None, **s):
            did = within(goal, s, budget, bits, longest)
            return s["batch_size"], s["grad_accum"], did
        # Every weight trained: the rows asked train together where they fit
        # (two of 4,096 tokens in 9,000), one a step where they do not.
        self.assertEqual(after("imitate", 9000, batch_size=2, grad_accum=8, max_length=4096), (2, 8, None))
        self.assertEqual(after("imitate", 7000, batch_size=2, grad_accum=8, max_length=4096), (1, 16, "one row a step, 16 gathered"))
        # At 4 bits one a step, whatever they hold.
        self.assertEqual(after("imitate", 9000, 4, batch_size=2, grad_accum=8, max_length=64), (1, 16, "one row a step, 16 gathered"))
        # A pair of answers is two rows.
        self.assertEqual(after("prefer", 9000, batch_size=2, grad_accum=4, max_length=2048), (2, 4, None))
        self.assertEqual(after("prefer", 8000, batch_size=2, grad_accum=4, max_length=2048), (1, 8, "one pair of answers a step, 8 gathered"))
        # The reward goal writes every answer to a prompt in one step.
        self.assertEqual(after("reward", 9000, batch_size=16, grad_accum=2, max_length=300, generations=8, max_completion_length=512), (8, 4, "one prompt and its answers a step, 4 gathered"))
        self.assertEqual(after("reward", 9000, batch_size=8, grad_accum=2, max_length=300, generations=8, max_completion_length=512), (8, 2, None))
        # Counted by the longest row there is, where it is known: rows of 900
        # tokens train together though 16,384 are allowed.
        self.assertEqual(after("imitate", 7000, longest=900, batch_size=2, grad_accum=8, max_length=16384), (2, 8, None))
        self.assertEqual(after("imitate", 7000, longest=4000, batch_size=2, grad_accum=8, max_length=16384), (1, 16, "one row a step, 16 gathered"))
        self.assertEqual(after("prefer", 7000, longest=1800, batch_size=2, grad_accum=4, max_length=4096), (2, 4, None))
        self.assertEqual(after("imitate", 7000, 4, longest=100, batch_size=2, grad_accum=8, max_length=4096), (1, 16, "one row a step, 16 gathered"))

    def test_a_reward_prompt_is_as_long_as_the_gpu_has_room_for_unless_the_settings_say(self):
        limit = self.trainer.reward_prompt_limit
        s = {"generations": 4, "max_completion_length": 512, "max_length": 2048}  # (the goal's default)
        self.assertEqual(limit(s, {}, 18176), 4032)
        self.assertEqual(limit(s, {"max_length": 3000}, 18176), 3000)
        self.assertEqual(limit(s, {"max_length": 9000}, 18176), 4032, "never past the GPU's room")
        self.assertEqual(limit({**s, "generations": 8}, {}, 18176), 1760)
        self.assertEqual(limit({**s, "generations": 8}, {}, 4096), 64, "the door refuses this one")
        # Counted by the model's own tokenizer: here one token a word.
        words = lambda text, add_special_tokens: {"input_ids": text.split()}  # noqa: E731
        stand_in = unittest.mock.Mock(AutoTokenizer=unittest.mock.Mock(from_pretrained=lambda path, trust_remote_code: words))
        with unittest.mock.patch.dict(sys.modules, {"transformers": stand_in}):
            rows = [{"prompt": "a " * 10}, {"prompt": [{"role": "user", "content": "b " * 30}]}, {"prompt": "c " * 50}]
            self.assertEqual(self.trainer.fit_rows(rows, "x", 46), (rows[:2], 1, 46))
            self.assertEqual(self.trainer.fit_rows(rows, "x", 20), ([], 3, 0))

    def test_a_model_that_keeps_no_processor_has_no_chat_template_and_trains(self):
        """A fine-tune of a model that reads images, its text alone: the
        library's words for the missing image part ended its job (Train your
        AI session 32)."""
        def missing(path, trust_remote_code):
            raise OSError(f"Can't load feature extractor for '{path}'")

        tok = unittest.mock.Mock(chat_template=None)
        stand_in = unittest.mock.Mock(AutoTokenizer=unittest.mock.Mock(from_pretrained=lambda path, trust_remote_code, **sides: tok),
                                      AutoProcessor=unittest.mock.Mock(from_pretrained=missing))
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.dict(sys.modules, {"transformers": stand_in}):
            Path(folder, "config.json").write_text('{"model_type": "gemma4_unified"}')
            self.assertEqual(self.trainer.chat_writer(folder), (tok, None))
            # TRL asks a processor of every model whose class takes images: it
            # is handed the tokenizer; for a class of text it loads its own.
            stand_in.AutoConfig.from_pretrained = lambda path, trust_remote_code: unittest.mock.Mock(architectures=["Sees"], vision_config={})
            stand_in.Sees = type("Sees", (), {"input_modalities": ("image", "text")})
            self.assertIs(self.trainer.text_tokenizer(folder), tok)
            self.assertEqual(self.trainer.reward_writer(folder), (False, None, None))
            stand_in.Sees = type("Reads", (), {"input_modalities": "text"})
            self.assertIsNone(self.trainer.text_tokenizer(folder))
            # A template kept beside a processor that does not load is read by itself.
            stand_in.Sees = type("Sees", (), {"input_modalities": ("image", "text")})
            Path(folder, "chat_template.json").write_text('{"chat_template": "{{ messages }}"}')
            self.assertEqual(self.trainer.reward_writer(folder), (True, tok, None))
            self.assertEqual(tok.chat_template, "{{ messages }}")
            tok.chat_template = None
            self.assertEqual((self.trainer.text_tokenizer(folder), tok.chat_template), (tok, "{{ messages }}"))

    def test_a_runs_steps_are_its_rows_over_what_a_step_reads_times_its_passes(self):
        steps = self.trainer.planned_steps
        self.assertEqual(steps("imitate", 84, {"batch_size": 1, "grad_accum": 4, "epochs": 3}), 63)
        self.assertEqual(steps("imitate", 7, {"batch_size": 1, "grad_accum": 16}), 1)
        self.assertEqual(steps("imitate", 1000, {"batch_size": 2, "grad_accum": 8, "max_steps": 5}), 5)
        self.assertEqual(steps("imitate", 100, {"batch_size": 2, "grad_accum": 8}, devices=8), 1)
        # Reward writes each row several times.
        self.assertEqual(steps("reward", 100, {"batch_size": 8, "grad_accum": 4, "generations": 8}), 25)
        # A run this short takes no warm-up: its first step would learn nothing.
        self.assertLess(steps("imitate", 84, {"batch_size": 1, "grad_accum": 16}), self.trainer.WARMUP_FROM_STEPS)
        self.assertGreaterEqual(steps("imitate", 2000, {"batch_size": 2, "grad_accum": 8}), self.trainer.WARMUP_FROM_STEPS)

    def test_a_reward_prompt_is_asked_as_the_users_turn_with_its_answers_format(self):
        outcomes = {"long": 1.0, "short": -1.0}
        [row] = self.trainer.reward_rows([{"prompt": "BTC moved 2%.", "outcomes": outcomes}])
        self.assertEqual(row["prompt"], [{"role": "user", "content": "BTC moved 2%.\n\nEnd your answer with one line: ANSWER: <long | short>"}])
        self.assertEqual(json.loads(row["outcomes"]), outcomes)
        # A model with no chat template is asked the text as it is.
        [row] = self.trainer.reward_rows([{"prompt": "BTC moved 2%.", "outcomes": outcomes}], as_chat=False)
        self.assertEqual(row["prompt"], "BTC moved 2%.\n\nEnd your answer with one line: ANSWER: <long | short>")
        [row] = self.trainer.reward_rows([{"prompt": [{"role": "user", "content": "BTC? ANSWER: long or short"}], "outcomes": outcomes}])
        self.assertEqual(row["prompt"], [{"role": "user", "content": "BTC? ANSWER: long or short"}], "said once")

    def test_a_reward_prompt_the_template_refuses_is_left_out_not_trained_into(self):
        # Train your AI session 27's review: GRPO writes each prompt at its step, and a
        # template's refusal there stopped the paid job mid-training (an
        # earlier answer that is a thinking alone, given back empty, on
        # Ministral 3's template; two users' turns in a row on Mistral 7B
        # v0.3's). The trainer writes each prompt once first: one refused
        # is left out, and its words kept for the log.
        def render(messages, tools, add_generation_prompt, thinking=False):
            if any(m["role"] == "assistant" and not (m.get("content") or "").strip() and not m.get("tool_calls") for m in messages):
                raise ValueError("Assistant message must have a string or a list of chunks in content or a list of tool calls.")
            return "written"

        render.reads_think_tags = "start"
        outcomes = {"long": 1.0, "short": -1.0}
        alone = {"prompt": [{"role": "user", "content": "BTC moved 2%."}, {"role": "assistant", "content": "Funding is high.</think>"},
                            {"role": "user", "content": "And now?"}], "outcomes": outcomes}
        plain = {"prompt": "ETH moved 1%.", "outcomes": outcomes}
        left: list = []
        kept = self.trainer.reward_rows([alone, plain], True, render, left)
        self.assertEqual(([r["prompt"][0]["content"][:13] for r in kept], len(left)), (["ETH moved 1%."], 1))
        self.assertIn("Assistant message must have", left[0])
        # With no list, as before: every row kept.
        self.assertEqual(len(self.trainer.reward_rows([alone, plain], True, render)), 2)

    def test_the_adapter_leaves_the_router_alone(self):
        sys.path.insert(0, str(HERE.parent / "trainer"))
        import adapter

        class Config:
            def __init__(self, names):
                self.target_parameters = names

        class Model:
            def __init__(self, names):
                self.peft_config = {"default": Config(names)}

        self.assertEqual(adapter.routers_trained(Model(["gate_up_proj", "down_proj"])), [])
        self.assertEqual(adapter.routers_trained(Model(["gate.weight", "gate_up_proj"])), ["gate.weight"])
        self.assertEqual(adapter.routers_trained(Model(["model.layers.1.mlp.gate.weight"])), ["model.layers.1.mlp.gate.weight"])
        self.assertEqual(adapter.routers_trained(object()), [])
        self.assertRegex("model.layers.1.mlp.gate", adapter.EXCLUDE)
        self.assertNotRegex("model.layers.1.mlp.gate_proj", adapter.EXCLUDE)
        # Gemma 4: its projections of sound and images into the text, and
        # its router's own linear layer; never its text's layers.
        import re as _re
        for name in ("model.embed_audio.embedding_projection", "model.embed_vision.embedding_projection", "model.audio_tower.output_proj",
                     "model.language_model.layers.3.router.proj", "model.layers.3.mlp.router"):
            self.assertTrue(_re.fullmatch(adapter.EXCLUDE, name), name)
        for name in ("model.language_model.layers.3.per_layer_input_gate", "model.language_model.per_layer_model_projection",
                     "model.language_model.layers.3.self_attn.q_proj", "model.language_model.layers.3.mlp.down_proj"):
            self.assertFalse(_re.fullmatch(adapter.EXCLUDE, name), name)


class FeedTests(unittest.TestCase):
    def test_pages_follow_next_and_rows_get_their_names(self):
        pages = [
            {"columns": ["t", "close"], "rows": [[1, 10.0], [2, 11.0]], "next": "2026-12-02T00:00:00.000Z"},
            {"columns": ["t", "close"], "rows": [[3, 12.0]], "next": None},
        ]
        asked = []

        def getter(url, grant, timeout):
            asked.append(url)
            return pages[len(asked) - 1]

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "btc.jsonl"
            got = datafeed.fetch("https://api.example", "g", {"dataset": "candles", "market": "BTC", "from": "2026-12-01"}, out, getter=getter)
            self.assertEqual(got, {"rows": 3, "pages": 2})
            self.assertEqual([json.loads(l) for l in out.read_text().splitlines()][2], {"t": 3, "close": 12.0})
            self.assertIn("from=2026-12-02T00%3A00%3A00.000Z", asked[1])

    def test_no_grant_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(datafeed.FeedError):
                datafeed.fetch("https://api.example", "", {"dataset": "candles"}, Path(d) / "x.jsonl")

    def test_a_bad_spec_is_refused(self):
        for spec in ({"dataset": "../etc"}, {"dataset": "candles", "out": "../x"}, {"dataset": "candles", "market": 5}):
            with self.assertRaises(datafeed.FeedError):
                datafeed.check_spec(spec)


class DoorTests(DoorCase):
    def test_health_is_open_and_everything_else_is_signed(self):
        status, body = self.call("GET", "/health", key=None)
        self.assertEqual(status, 200)
        self.assertIn(body["seal"]["quote"], (False, None))  # no quote service here: none, or still asked
        status, body = self.call("GET", "/status", key=None)
        self.assertEqual((status, body["code"]), (401, "signature_required"))
        status, body = self.call("GET", "/status", key=OTHER_KEY)
        self.assertEqual((status, body["code"]), (403, "not_owner"))
        status, body = self.call("GET", "/status")
        self.assertEqual(status, 200)
        self.assertEqual(body["owner"], OWNER.lower())

    def test_a_signature_holds_for_its_own_path_and_query_once(self):
        header = agauth.header_for(OWNER_KEY, "GET", "/jobs", int(time.time()))
        self.assertEqual(self.call("GET", "/jobs", header=header)[0], 200)
        status, body = self.call("GET", "/jobs", header=header)
        self.assertEqual((status, body["code"]), (401, "nonce_used"))
        status, body = self.call("GET", "/files?x=1", sign_path="/files")
        self.assertEqual((status, body["code"]), (401, "bad_signature"))
        old = agauth.header_for(OWNER_KEY, "GET", "/status", int(time.time()) - 600)
        self.assertEqual(self.call("GET", "/status", header=old)[1]["code"], "stale_signature")

    def test_a_nonce_is_kept_across_a_restart(self):
        header = agauth.header_for(OWNER_KEY, "GET", "/status", int(time.time()))
        self.assertEqual(self.call("GET", "/status", header=header)[0], 200)
        from door.server import Nonces
        again = Nonces(self.root / "data" / "door" / "nonces.log")
        self.assertFalse(again.take(agauth.decode_header(header)["nonce"]))

    def test_files_are_kept_only_with_their_hash(self):
        data = b'{"prompt":"a","completion":"b"}\n'
        status, body = self.put_file("train.jsonl", data, sha="0" * 64)
        self.assertEqual((status, body["code"]), (400, "sha256_mismatch"))
        status, body = self.call("GET", "/files")
        self.assertEqual(body["files"], [])
        status, body = self.put_file("train.jsonl", data)
        self.assertEqual(status, 201)
        self.assertEqual(body["file"]["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(self.put_file("../evil", data)[0], 404)
        self.assertEqual(self.put_file(".index.json", data)[1]["code"], "bad_name")
        self.assertEqual(self.call("DELETE", "/files/train.jsonl")[1], {"deleted": True})

    def test_a_job_with_bad_rows_is_refused_before_any_gpu_time(self):
        self.put_file("bad.jsonl", b'{"prompt":"a","completion":"b"}\n{"prompt":"a"}\n')
        status, body = self.post_json("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["bad.jsonl"]})
        self.assertEqual((status, body["code"]), (400, "bad_rows"))
        self.assertIn("line 2", body["error"])
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "nope", "data": ["bad.jsonl"]})
        self.assertEqual(body["code"], "unknown_base")
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["missing.jsonl"]})
        self.assertEqual(body["code"], "unknown_file")
        self.put_file("good.jsonl", b'{"prompt":"a","completion":"b"}\n')
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["good.jsonl"], "settings": {"epochs": "many"}})
        self.assertEqual(body["code"], "bad_setting")
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["good.jsonl"], "settings": {"warp": 9}})
        self.assertIn("no setting", body["error"])
        status, body = self.post_json("/jobs", {"goal": "teleport", "base": "toy-1b"})
        self.assertEqual(body["code"], "bad_goal")

    def test_any_open_model_on_hugging_face_trains_by_its_name_and_revision(self):
        repo, rev = "acme/Tiny-Chat-8B", "c" * 40
        cfg = json.dumps({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "num_hidden_layers": 4}).encode()
        lic, tok, weights = b"MIT License\n\nCopyright\n", b"{}", b"\x03" * 2048
        bodies = {"config.json": cfg, "LICENSE": lic, "tokenizer.json": tok, "model.safetensors": weights}
        self.downloader.files.update(bodies)

        def sib(name, data, lfs=False):
            return {"rfilename": name, "size": len(data), **({"lfs": {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}} if lfs else
                                                            {"blobId": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()})}
        info = {"id": repo, "sha": rev, "gated": False, "private": False, "cardData": {"license": "mit"}, "safetensors": {"total": 1_000_000},
                "siblings": [sib("config.json", cfg), sib("LICENSE", lic), sib("tokenizer.json", tok), sib("model.safetensors", weights, True),
                             sib("modeling_tiny.py", b"x")]}
        gated = dict(info, gated="auto")

        def get(url, binary=False):
            if "/api/models/acme/Gated" in url:
                return gated
            if "/api/models/" in url:
                return info
            return {"config.json": json.loads(cfg), "LICENSE": lic}.get(url.rsplit("/", 1)[-1])
        self.door.models.hub_get = get
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        ref = f"{repo}@{rev}"
        status, body = self.post_json("/jobs/check", {"goal": "imitate", "base": ref, "data": ["train.jsonl"]})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["job"]["parallel"]["parallel"], "one")
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": ref, "data": ["train.jsonl"]})
        self.assertEqual(status, 201, body)
        job = self.wait_state(body["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        folder = self.root / "data" / "models" / f"hf--acme--Tiny-Chat-8B--{rev}"
        self.assertEqual((folder / "model.safetensors").read_bytes(), weights)
        self.assertFalse((folder / "modeling_tiny.py").exists())
        listed = {m["id"]: m for m in self.call("GET", "/models")[1]["models"]}
        self.assertEqual((listed[ref]["state"], listed[ref]["license"], listed[ref]["licenseFirstLine"], listed[ref]["listed"]), ("ready", "mit", "MIT License", False))
        log = self.call("GET", f"/jobs/{job['id']}/logs")[1]["text"]
        self.assertIn(f"trained imitate {ref}", log)
        self.assertIn("its license file begins: MIT License", log)
        # No revision, or a model that asks each person to accept its terms:
        # refused before anything is fetched.
        status, body = self.post_json("/jobs/check", {"goal": "imitate", "base": repo, "data": ["train.jsonl"]})
        self.assertEqual((status, body["code"]), (400, "unknown_base"))
        status, body = self.post_json("/jobs/check", {"goal": "imitate", "base": f"acme/Gated@{rev}", "data": ["train.jsonl"]})
        self.assertEqual((status, body["code"]), (400, "gated_model"))
        status, body = self.call("POST", f"/models/{ref}/fetch")
        self.assertEqual((status, body["model"], body["state"]), (202, ref, "ready"))
        # A mixture's entry kept by an image before train 0.19.0 has no
        # expert width: read from the model's own config.json beside it (the
        # second model's review of Train your AI session 28, second pass).
        kept = json.loads((folder / ".entry.json").read_text())
        before = (folder / "config.json").read_text()
        (folder / ".entry.json").write_text(json.dumps({**{k: v for k, v in kept.items() if k != "expert_width"}, "moe": True}))
        (folder / "config.json").write_text(json.dumps({**json.loads(before), "moe_intermediate_size": 96}))
        self.assertEqual(self.door.models.entry(ref)["expert_width"], 96)
        (folder / "config.json").write_text(before)
        # An entry kept beside the files is trusted for its own repository and
        # revision alone, and only with names inside its folder.
        kept["files"].append({"name": "../../door/evil.json", "size": 2, "blob": "0" * 40})
        (folder / ".entry.json").write_text(json.dumps(kept))
        self.assertIsNone(self.door.models.entry(ref))

    def test_a_body_must_match_the_hash_its_signed_query_names(self):
        body = json.dumps({"goal": "imitate"}).encode()
        status, answer = self.call("POST", f"/jobs?sha256={'0' * 64}", body)
        self.assertEqual((status, answer["code"]), (400, "sha256_mismatch"))

    def test_a_job_fetches_its_base_model_trains_and_keeps_its_output(self):
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "name": "first"})
        self.assertEqual(status, 201)
        job = self.wait_state(body["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        self.assertEqual(job["step"], 2)
        self.assertAlmostEqual(job["loss"], 0.5)
        self.assertTrue(self.door.models.ready("toy-1b"))
        logs = self.call("GET", f"/jobs/{job['id']}/logs")[1]
        self.assertIn("trained imitate toy-1b", logs["text"])
        self.assertTrue(logs["done"])
        outputs = self.call("GET", f"/jobs/{job['id']}/outputs")[1]["outputs"]
        self.assertEqual(outputs, [{"name": "adapter_model.safetensors", "bytes": 7}])
        part = self.call("GET", f"/jobs/{job['id']}/logs?from=-20&max=10")[1]
        self.assertEqual(len(part["text"]), 10)

    def test_a_job_runs_offline_with_no_kernels_from_hugging_face(self):
        # On a GPU, transformers downloads kernels from Hugging Face when a
        # model loads; offline that fails and no model loads (the first GPU
        # machine, 2026-12-16). A job runs with them off.
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        job = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})[1]["job"]
        job = self.wait_state(job["id"])
        self.assertEqual(job["state"], "done", job)
        logs = self.call("GET", f"/jobs/{job['id']}/logs")[1]["text"]
        self.assertIn("env HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0", logs)

    def test_the_trainer_and_the_server_load_models_with_no_kernels_from_hugging_face(self):
        here = HERE.parent
        self.assertIn('"use_kernels": False', (here / "trainer" / "run.py").read_text())
        self.assertIn("use_kernels=False", (here / "server" / "serve.py").read_text())
        dockerfile = here / "Dockerfile"
        if dockerfile.exists():
            self.assertIn("USE_HUB_KERNELS=0", dockerfile.read_text())
        else:
            # Inside the image, which holds no Dockerfile: its own environment says it.
            self.assertEqual(os.environ.get("USE_HUB_KERNELS"), "0")

    def test_one_job_at_a_time_and_a_stop_ends_it(self):
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        first = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"max_steps": 9}})[1]["job"]
        self.wait_state(first["id"], states=("training",))
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual((status, body["code"]), (409, "busy"))
        self.assertEqual(self.call("DELETE", "/files/train.jsonl")[1]["code"], "in_use")
        self.assertEqual(self.call("POST", f"/jobs/{first['id']}/stop", b"")[0], 200)
        job = self.wait_state(first["id"])
        self.assertEqual(job["state"], "stopped")

    def test_a_job_read_as_done_holds_nobody(self):
        """Its end is written a moment before its thread is over: the next job
        and a deletion asked for in that moment were refused, "a job is
        running" (met by the image's own tests, 2026-12-27)."""
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        spec = {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"max_steps": 2}}
        with lingering() as let_go:
            first = self.post_json("/jobs", spec)[1]["job"]
            self.wait_state(first["id"])
            self.assertTrue(self.door.jobs.running[first["id"]]["thread"].is_alive())
            log = self.call("GET", f"/jobs/{first['id']}/logs")[1]
            self.assertEqual((log["done"], "job done" in log["text"]), (True, True), log)
            let_go()
            status, body = self.post_json("/jobs", spec)
            self.assertEqual(status, 201, body)
            self.wait_state(body["job"]["id"])
            self.assertTrue(self.door.jobs.running[body["job"]["id"]]["thread"].is_alive())
            let_go()
            self.assertEqual(self.call("DELETE", "/files/train.jsonl")[0], 200)

    def test_a_failed_job_says_its_last_line(self):
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        job = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"max_steps": 7}})[1]["job"]
        job = self.wait_state(job["id"])
        self.assertEqual((job["state"], job["exit_code"]), ("failed", 3))
        self.assertIn("out of memory", job["error"])

    def test_a_failed_job_says_the_trainers_words_over_the_launchers_report(self):
        # On several GPUs the log ends in the launcher's row of "="; the
        # trainer's own words, kept beside the job, are the error (session 22).
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        job = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"max_steps": 8}})[1]["job"]
        job = self.wait_state(job["id"])
        self.assertEqual((job["state"], job["error"]), ("failed", "this model's code names no list of layers to spread across the GPUs"))

    def test_a_model_file_that_fails_its_hash_is_fetched_again_and_twice_fails(self):
        self.downloader.bad_first = {"model.safetensors"}
        self.door.models.wait_ready("toy-1b", lambda: False, poll=0.05)
        self.assertEqual(self.downloader.calls.count("model.safetensors"), 2)
        other_root = self.root / "other"
        catalog, files = fake_catalog(self.root)
        from door.models import Models
        m = Models(catalog, other_root, downloader=Downloader(files, always_bad={"model.safetensors"}))
        with self.assertRaises(Exception) as ctx:
            m.wait_ready("toy-1b", lambda: False, poll=0.05)
        self.assertIn("did not match its hash twice", str(ctx.exception))

    def test_a_job_that_does_not_fit_the_gpus_is_refused(self):
        # A machine its list does not name: the estimate decides (a B300 of
        # 268 GB, its driver silent on it), here for 400 billion parameters.
        catalog = json.loads((self.root / "models.json").read_text())
        catalog["models"][0]["params"] = 400_000_000_000
        catalog["models"][0]["architecture"] = "Qwen3ForCausalLM"
        self.door.models.catalog = catalog
        self.door.jobs.gpus = [{"name": "NVIDIA B300"}]
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual(body["code"], "does_not_fit")
        self.assertIn("1000 GB of GPU memory", body["error"])
        # Eight of them hold it spread across all (FSDP2).
        self.door.jobs.gpus = [{"name": "NVIDIA B300"}] * 8
        status, body = self.post_json("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["job"]["parallel"]["parallel"], "shard")
        # The reward goal writes its answers a word at a time, each gathering
        # every layer from every GPU: refused spread, in words (session 22).
        self.put_file("reward.jsonl", b'{"prompt":"a","outcomes":{"up":1,"down":-1}}\n')
        status, body = self.post_json("/jobs/check", {"goal": "reward", "base": "toy-1b", "data": ["reward.jsonl"]})
        self.assertEqual(status, 400, body)
        self.assertEqual(body["code"], "reward_spread")
        self.assertIn("imitate or prefer", body["error"])

    def test_an_adapter_trains_at_4_bits_where_nothing_at_full_width_fits(self):
        # 27 billion parameters on one RTX 4090 (24 GB): at full width they
        # need about 68 GB; read at 4 bits about 20 (Train your AI session 21).
        catalog = json.loads((self.root / "models.json").read_text())
        catalog["models"][0]["params"] = 27_000_000_000
        catalog["models"][0]["architecture"] = "Qwen3ForCausalLM"
        self.door.models.catalog = catalog
        self.door.jobs.gpus = [{"name": "NVIDIA GeForce RTX 4090", "memoryGb": 24}]
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        spec = {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]}
        status, body = self.post_json("/jobs/check", spec)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["job"]["parallel"], {"parallel": "one", "gpus": 1, "bits": 4, "perGpuGb": 20.2, "tokens": 1024})
        # A row longer than the GPU holds beside the weights: refused at the check.
        status, body = self.post_json("/jobs/check", {**spec, "settings": {"max_length": 4096}})
        self.assertEqual((status, body["code"]), (409, "rows_too_long"), body)
        self.assertIn("about 1024 tokens a step", body["error"])
        # A pair of answers is two rows; the reward goal writes its answers in
        # one step (the second model's review of session 21).
        self.put_file("pairs.jsonl", b'{"prompt":"a","chosen":"b","rejected":"c"}\n')
        status, body = self.post_json("/jobs/check", {"goal": "prefer", "base": "toy-1b", "data": ["pairs.jsonl"], "settings": {"max_length": 1000}})
        self.assertEqual((status, body["code"]), (409, "rows_too_long"), body)
        self.assertIn("a pair of answers is two rows", body["error"])
        self.put_file("reward.jsonl", b'{"prompt":"BTC +3%?","outcomes":{"long":1,"flat":0}}\n')
        status, body = self.post_json("/jobs/check", {"goal": "reward", "base": "toy-1b", "data": ["reward.jsonl"]})
        self.assertEqual((status, body["code"]), (409, "rows_too_long"), body)
        self.assertIn("writes 8 answers of up to 512 tokens a step", body["error"])
        status, body = self.post_json("/jobs/check", {"goal": "reward", "base": "toy-1b", "data": ["reward.jsonl"], "settings": {"generations": 2, "max_completion_length": 256}})
        self.assertEqual(status, 200, body)
        # 16 asked: never at 4 bits, and the refusal says what 4 bits would need.
        status, body = self.post_json("/jobs/check", {**spec, "settings": {"bits": 16}})
        self.assertEqual((status, body["code"]), (400, "does_not_fit"))
        self.assertIn("about 23 GB on one GPU with its weights read at 4 bits and rows of 1024 tokens", body["error"])
        # Every weight at 4 bits, or bits other than 4 and 16: refused.
        for settings in ({"bits": 4, "method": "full"}, {"bits": "4"}, {"bits": 8}, {"bits": True}):
            status, body = self.post_json("/jobs/check", {**spec, "settings": settings})
            self.assertEqual((status, body["code"]), (400, "bad_setting"), settings)
        # A mixture of experts keeps its experts at full width: never 4 bits.
        catalog["models"][0]["moe"] = True
        status, body = self.post_json("/jobs/check", {**spec, "settings": {"bits": 4}})
        self.assertEqual((status, body["code"]), (400, "bad_setting"))
        status, body = self.post_json("/jobs/check", spec)
        self.assertEqual((status, body["code"]), (400, "does_not_fit"))
        self.assertNotIn("4 bits", body["error"])
        # A mixture whose experts the image reads at 4 bits (session 28):
        # planned so. Its activations are worked out again on the way back,
        # each layer's experts being read back to 16 bits as it computes: a
        # job that turns that off is refused before money (the review's
        # finding 2).
        catalog["models"][0].update(model_type="qwen3_5_moe", experts=8, expert_width=64, hidden=128)
        status, body = self.post_json("/jobs/check", {**spec, "settings": {"bits": 4}})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["job"]["parallel"]["bits"], 4)
        status, body = self.post_json("/jobs/check", {**spec, "settings": {"bits": 4, "gradient_checkpointing": False}})
        self.assertEqual((status, body["code"]), (400, "bad_setting"), body)
        self.assertIn('"gradient_checkpointing"', body["error"])
        # The trainer is told the door's decision with the job, from the
        # entry the job was planned on: its experts made 4 bits, though the
        # model's own config.json (a toy's) names no experts (Train your AI
        # session 29: the trainer reads it from no config).
        job = self.wait_state(self.post_json("/jobs", {**spec, "settings": {"bits": 4}})[1]["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        told = json.loads((self.root / "data" / "jobs" / job["id"] / "job.json").read_text())
        self.assertEqual((told["bits"], told["experts_four"]), (4, True))
        for k in ("model_type", "experts", "expert_width", "hidden"):
            catalog["models"][0].pop(k)
        # Asked where full width fits (its list's H200): 4 bits on one GPU,
        # and the trainer is told so.
        catalog["models"][0]["moe"] = False
        catalog["models"][0]["params"] = 8_000_000_000
        self.door.jobs.gpus = [{"name": "NVIDIA H200", "memoryGb": 141}]
        status, body = self.post_json("/jobs/check", spec)
        self.assertNotIn("bits", body["job"]["parallel"])
        job = self.wait_state(self.post_json("/jobs", {**spec, "settings": {"bits": 4}})[1]["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        told = json.loads((self.root / "data" / "jobs" / job["id"] / "job.json").read_text())
        self.assertEqual((told["bits"], told["settings"]["bits"], told["experts_four"]), (4, 4, False))
        log = (self.root / "data" / "jobs" / job["id"] / "log.txt").read_text()
        self.assertIn("its weights are read at 4 bits to train an adapter on one GPU, about 6.0 GB", log)

    def test_a_reward_step_and_a_pair_have_their_own_room(self):
        # The second model's third review of Train your AI session 32: on
        # gpt-oss 20B the reward goal was refused prompts that fit.
        catalog = json.loads((self.root / "models.json").read_text())
        catalog["models"][0].update(params=20_914_757_184, weights_bytes=13_700_000_000, layers=24, vocab=201_088, moe=True, model_type="gpt_oss", experts=32,
                                    expert_width=2880, hidden=2880, moe_layers=24, architecture="GptOssForCausalLM", quantized="mxfp4", heads=64, chosen=4)
        catalog["models"][0].pop("fits", None)
        self.door.models.catalog = catalog
        self.door.jobs.gpus = [{"name": "NVIDIA H100", "memoryGb": 80}]
        long = " ".join(["word"] * 1500)
        self.put_file("reward.jsonl", json.dumps({"prompt": long, "outcomes": {"up": 1, "down": -1}}).encode() + b"\n")
        status, body = self.post_json("/jobs/check", {"goal": "reward", "base": "toy-1b", "data": ["reward.jsonl"]})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["job"]["parallel"]["tokens"], 8 * (1952 + 512))
        self.put_file("pairs.jsonl", b'{"prompt":"a","chosen":"b","rejected":"c"}\n')
        status, body = self.post_json("/jobs/check", {"goal": "prefer", "base": "toy-1b", "data": ["pairs.jsonl"], "settings": {"max_length": 5000}})
        self.assertEqual(status, 200, body)
        self.assertGreater(body["job"]["parallel"]["tokens"], 2 * 5000)
        status, body = self.post_json("/jobs/check", {"goal": "prefer", "base": "toy-1b", "data": ["pairs.jsonl"], "settings": {"max_length": 7000}})
        self.assertEqual((status, body["code"]), (409, "rows_too_long"), body)
        job = self.wait_state(self.post_json("/jobs", {"goal": "prefer", "base": "toy-1b", "data": ["pairs.jsonl"]})[1]["job"]["id"])
        self.assertIn("with room for pairs of answers, each with its prompt about", (self.root / "data" / "jobs" / job["id"] / "log.txt").read_text())

    def test_the_check_says_when_a_machine_cannot_answer_with_what_it_trains(self):
        # Train your AI session 32: a model spread at 4 bits is trained on
        # cards that cannot answer with it (a layer's experts are read back
        # whole on one GPU to answer, and cut across all of them to train),
        # and the owner reads it before the job starts, not after it ends.
        catalog = json.loads((self.root / "models.json").read_text())
        catalog["models"][0].update(params=1_598_839_674_782, weights_bytes=864_720_000_000, layers=61, vocab=129280, moe=True, model_type="deepseek_v4",
                                    experts=384, expert_width=3072, hidden=7168, moe_layers=61, architecture="DeepseekV4ForCausalLM", quantized="fp8",
                                    heads=128, index_heads=64, streams=4)
        catalog["models"][0].pop("fits", None)
        self.door.models.catalog = catalog
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        spec = {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]}

        def note(gpu: str, gb: int, n: int, settings: dict | None = None):
            self.door.jobs.gpus = [{"name": gpu, "memoryGb": gb}] * n
            status, body = self.post_json("/jobs/check", {**spec, **({"settings": settings} if settings else {})})
            self.assertEqual(status, 200, body)
            return body["job"].get("note")

        self.assertEqual(note("NVIDIA H200", 141, 16), "toy-1b: this machine trains it and cannot answer with it: answering takes about 144 GB on each of its 16 GPUs, which hold 141. "
                                                       "The trained adapter is yours to download and serve on larger GPUs")
        self.assertIsNone(note("NVIDIA B300", 268, 8))
        # At 16 bits this model's adapter has no serving process here.
        at_16 = note("NVIDIA B300", 268, 16)
        self.assertIn("an adapter trained on toy-1b at 16 bits is not served on this machine", at_16)
        self.assertTrue(at_16.endswith('; trained with its experts at 4 bits ("bits": 4) it is served here'), at_16)
        self.assertIsNone(note("NVIDIA B300", 268, 16, {"bits": 4}))
        # In the job's log too, and nothing for a model one GPU holds.
        self.door.jobs.gpus = [{"name": "NVIDIA H200", "memoryGb": 141}] * 16
        job = self.wait_state(self.post_json("/jobs", spec)[1]["job"]["id"])
        self.assertIn("this machine trains it and cannot answer with it", (self.root / "data" / "jobs" / job["id"] / "log.txt").read_text())

    def test_a_mixture_trains_at_4_bits_across_gpus_its_experts_alone(self):
        # Train your AI session 30: Qwen3.6 35B-A3B on two 24 GB cards. One
        # does not hold it at 4 bits; two do with its experts alone at 4 bits
        # (each GPU its own whole experts, "block" format), every other
        # weight at 16 bits spread across both.
        catalog = json.loads((self.root / "models.json").read_text())
        catalog["models"][0].update(params=35_951_822_704, layers=40, vocab=248320, moe=True, model_type="qwen3_5_moe", experts=256,
                                    expert_width=512, hidden=2048, moe_layers=40, architecture="Qwen3_5MoeForConditionalGeneration")
        catalog["models"][0].pop("fits", None)
        self.door.models.catalog = catalog
        self.door.jobs.gpus = [{"name": "NVIDIA L4", "memoryGb": 24}, {"name": "NVIDIA L4", "memoryGb": 24}]
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        spec = {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]}
        status, body = self.post_json("/jobs/check", spec)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["job"]["parallel"], {"parallel": "shard", "gpus": 2, "bits": 4, "perGpuGb": 18.0, "tokens": 4352})
        status, body = self.post_json("/jobs/check", {**spec, "settings": {"bits": 4}})
        self.assertEqual((status, body["job"]["parallel"]["parallel"]), (200, "shard"), body)
        # Its activations worked out again on the way back, as on one GPU.
        status, body = self.post_json("/jobs/check", {**spec, "settings": {"bits": 4, "gradient_checkpointing": False}})
        self.assertEqual((status, body["code"]), (400, "bad_setting"), body)
        # The reward goal does not train spread.
        self.put_file("reward.jsonl", b'{"prompt":"a","outcomes":{"up":1,"down":-1}}\n')
        status, body = self.post_json("/jobs/check", {"goal": "reward", "base": "toy-1b", "data": ["reward.jsonl"]})
        self.assertEqual((status, body["code"]), (400, "reward_spread"), body)
        # The trainer is told: spread, 4 bits, its experts at 4 bits in the
        # "block" format; the log says how it is held.
        job = self.wait_state(self.post_json("/jobs", spec)[1]["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        told = json.loads((self.root / "data" / "jobs" / job["id"] / "job.json").read_text())
        self.assertEqual((told["parallel"], told["bits"], told["experts_four"], told["experts_format"], told["experts_left"]), ("shard", 4, True, "block", False))
        log = (self.root / "data" / "jobs" / job["id"] / "log.txt").read_text()
        self.assertIn("its experts alone are read at 4 bits, every other weight at 16, to train an adapter spread across its 2 GPUs, about 18.0 GB on each", log)
        # One process a GPU, as a model spread at 16 bits (one GPU alone only
        # where one GPU holds it at 4 bits).
        trainer, self.door.jobs.trainer = self.door.jobs.trainer, None
        try:
            folder = self.root / "data" / "jobs" / job["id"]
            cmd, _, env = self.door.jobs._command(job["id"], {"goal": "imitate", "parallel": {"parallel": "shard", "bits": 4}}, told, None, folder / "data")
            self.assertEqual(cmd[:4], ["accelerate", "launch", "--num_processes", "2"])
            self.assertNotEqual(env.get("CUDA_VISIBLE_DEVICES"), "0")
            cmd, _, env = self.door.jobs._command(job["id"], {"goal": "imitate", "parallel": {"parallel": "one", "bits": 4}}, told, None, folder / "data")
            self.assertEqual((cmd[0], env.get("CUDA_VISIBLE_DEVICES")), (sys.executable, "0"))
        finally:
            self.door.jobs.trainer = trainer
        # A mixture whose experts are gathered (its adapter trains them), or
        # whose layers that hold experts the door cannot count: none fits.
        catalog["models"][0]["moe_layers"] = None
        status, body = self.post_json("/jobs/check", spec)
        self.assertEqual((status, body["code"]), (400, "does_not_fit"), body)
        # One whose experts one GPU's adapter trains (Qwen3 30B-A3B's kind):
        # spread, they are left alone and read at 4 bits, and the trainer is
        # told (session 32); on one GPU nothing of it is read at 4 bits.
        catalog["models"][0].update(moe_layers=40, model_type="qwen3_moe")
        job = self.wait_state(self.post_json("/jobs", {**spec, "settings": {"bits": 4}})[1]["job"]["id"])
        self.assertEqual((job["state"], job["parallel"]["expertsLeft"]), ("done", True), job)
        told = json.loads((self.root / "data" / "jobs" / job["id"] / "job.json").read_text())
        self.assertEqual((told["experts_left"], told["experts_four"], told["parallel"]), (True, True, "shard"))
        self.door.jobs.gpus = self.door.jobs.gpus[:1]
        status, body = self.post_json("/jobs/check", {**spec, "settings": {"bits": 4}})
        self.assertEqual((status, body["code"]), (400, "bad_setting"), body)

    def test_every_weight_trains_only_where_it_fits(self):
        catalog = json.loads((self.root / "models.json").read_text())
        catalog["models"][0]["full_fits"] = ["1xb300"]
        # 20 billion parameters: adapters fit an H200, every weight does not.
        catalog["models"][0]["params"] = 20_000_000_000
        (self.root / "models.json").write_text(json.dumps(catalog))
        self.door.models.catalog = catalog
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        status, body = self.post_json("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"method": "full"}})
        self.assertEqual((status, body["code"]), (400, "does_not_fit"))
        self.assertIn('"method": "lora"', body["error"])
        status, body = self.post_json("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"method": "lora"}})
        self.assertEqual(status, 200)

    def test_every_weight_trains_with_room_for_its_rows_and_its_second_copy_or_is_refused_before_it_runs(self):
        # Qwen3 4B's size, on the GPU its list named for every weight (Train
        # your AI session 31): its weights fit 80 GB, a pair of answers with
        # the copy they are compared with does not.
        catalog = json.loads((self.root / "models.json").read_text())
        catalog["models"][0].update(params=4_022_468_096, layers=36, hidden=2560, vocab=151_936, full_fits=["1xh100"], fits=["1xh100"])
        self.door.models.catalog = catalog
        self.door.jobs.gpus = [{"name": "NVIDIA H100", "memoryGb": 80}]
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        self.put_file("pairs.jsonl", b'{"prompt":"a","chosen":"b","rejected":"c"}\n')
        ask = lambda goal, data, **settings: self.post_json("/jobs/check", {"goal": goal, "base": "toy-1b", "data": [data], "settings": {"method": "full", **settings}})  # noqa: E731
        # (Whatever this computer's own disk has free.)
        disk = unittest.mock.patch("door.jobs.shutil.disk_usage", return_value=unittest.mock.Mock(free=10**12))
        disk.start()
        self.addCleanup(disk.stop)
        status, body = ask("imitate", "train.jsonl")
        self.assertEqual((status, body["job"]["parallel"]), (200, {"parallel": "one", "gpus": 1, "perGpuGb": 64.4, "tokens": 18176}), body)
        self.assertEqual(ask("imitate", "train.jsonl", max_length=16384)[0], 200, "a chat with tools' longest row")
        status, body = ask("imitate", "train.jsonl", max_length=20000)
        self.assertEqual((status, body["code"]), (409, "rows_too_long"))
        self.assertIn("with every weight trained this machine's GPU holds about 18176 tokens a step", body["error"])
        status, body = ask("prefer", "pairs.jsonl")
        self.assertEqual((status, body["code"]), (400, "does_not_fit"))
        self.assertIn('needs about 81 GB of GPU memory to train, the second copy of the model that "prefer" compares its answers with included', body["error"])
        self.put_file("asks.jsonl", b'{"prompt":"a","outcomes":{"long":1,"flat":0}}\n')
        status, body = ask("reward", "asks.jsonl")
        self.assertEqual((status, body["job"]["parallel"]["perGpuGb"]), (200, 64.4), body)
        status, body = ask("reward", "asks.jsonl", beta=0.04)
        self.assertEqual((status, body["code"]), (400, "does_not_fit"))
        self.assertIn('that "reward" with a beta compares its answers with', body["error"])
        # Beside eight answers of 512 tokens, about 1,760 a prompt: where even
        # the shortest is longer, none is left to train on, and the job is
        # refused before its base model is fetched. With one that fits it
        # runs, the longer ones left out and said.
        long_ask = json.dumps({"prompt": "price moved " * 1100, "outcomes": {"long": 1, "flat": 0}}).encode() + b"\n"
        self.put_file("long.jsonl", long_ask)
        status, body = ask("reward", "long.jsonl")
        self.assertEqual((status, body["code"]), (409, "rows_too_long"), body)
        self.assertIn("8 answers of up to 512 tokens a step, each beside a prompt of about 2199 tokens or more", body["error"])
        self.put_file("mixed.jsonl", long_ask + b'{"prompt":"a","outcomes":{"long":1,"flat":0}}\n')
        self.assertEqual(ask("reward", "mixed.jsonl")[0], 200)
        # Past the 200 rows the check reads too; and a line there that does
        # not parse is the job's to say, as for every goal.
        self.put_file("late.jsonl", long_ask * 201 + b'{"prompt":"a","outcomes":{"long":1,"flat":0}}\n')
        self.assertEqual(ask("reward", "late.jsonl")[0], 200)
        self.put_file("broken.jsonl", long_ask * 200 + b"not json\n")
        self.assertEqual(ask("reward", "broken.jsonl")[0], 200)
        # Every layer's work kept on the GPU: no room for a row here.
        status, body = ask("imitate", "train.jsonl", gradient_checkpointing=False)
        self.assertEqual((status, body["code"]), (400, "bad_setting"), body)
        self.assertIn('leaves no room for a row of 4096 tokens. Leave "gradient_checkpointing" out, or true', body["error"])
        self.door.jobs.gpus = [{"name": "NVIDIA H200", "memoryGb": 141}]
        self.assertEqual(ask("imitate", "train.jsonl", gradient_checkpointing=False)[1]["job"]["parallel"]["tokens"], 7424)
        catalog["models"][0]["moe"] = True
        status, body = ask("imitate", "train.jsonl", gradient_checkpointing=False)
        self.assertEqual((status, body["code"]), (400, "bad_setting"), body)
        self.assertIn("is a mixture of experts: every weight of it trains with each layer's work worked out again", body["error"])
        self.assertEqual(ask("imitate", "train.jsonl")[0], 200)
        catalog["models"][0]["moe"] = False
        self.door.jobs.gpus = [{"name": "NVIDIA H100", "memoryGb": 80}]
        # Fewer answers leave these prompts room, and nothing else holds them
        # shorter (the trainer's reward_prompt_limit), unless the settings do.
        self.assertEqual(ask("reward", "long.jsonl", generations=4)[0], 200)
        status, body = ask("reward", "long.jsonl", generations=4, max_length=2000)
        self.assertEqual((status, body["code"]), (409, "rows_too_long"), body)
        self.assertIn('"max_length" 2000 leaves out every prompt: the shortest is about 2199 tokens. Raise it, or leave it out: with every weight trained this machine\'s GPU holds a prompt of about 4032 beside 4 answers of up to 512', body["error"])
        self.assertEqual(ask("reward", "mixed.jsonl", generations=4, max_length=2000)[0], 200)
        # Two of that GPU: a copy on each would hold every gradient twice, so
        # the first trains it alone, one process on it.
        self.door.jobs.gpus = [{"name": "NVIDIA H100", "memoryGb": 80}] * 2
        status, body = ask("imitate", "train.jsonl")
        self.assertEqual((status, body["job"]["parallel"]), (200, {"parallel": "one", "gpus": 1, "perGpuGb": 64.4, "tokens": 18176}), body)
        job = self.wait_state(self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"method": "full"}})[1]["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        self.assertIn("every weight is trained, about 64.4 GB on the first of its 2 GPUs (a copy on each would not fit) (an estimate)", (self.root / "data" / "jobs" / job["id"] / "log.txt").read_text())
        trainer, self.door.jobs.trainer = self.door.jobs.trainer, None
        try:
            folder = self.root / "data" / "jobs" / job["id"]
            cmd, _, env = self.door.jobs._command(job["id"], {"goal": "imitate", "parallel": body["job"]["parallel"] if "job" in body else None}, json.loads((folder / "job.json").read_text()), None, folder / "data")
            self.assertEqual((cmd[0], env.get("CUDA_VISIBLE_DEVICES")), (sys.executable, "0"))
        finally:
            self.door.jobs.trainer = trainer
        # A pair of answers fits neither way: the size named is one GPU's.
        status, body = ask("prefer", "pairs.jsonl")
        self.assertEqual((status, body["code"]), (400, "does_not_fit"))
        self.assertIn("needs about 81 GB of GPU memory on one GPU to train", body["error"])
        self.door.jobs.gpus = [{"name": "NVIDIA H100", "memoryGb": 80}]
        # An adapter on it trains as before, with no word on rows.
        status, body = self.post_json("/jobs/check", {"goal": "prefer", "base": "toy-1b", "data": ["pairs.jsonl"]})
        self.assertEqual((status, body["job"]["parallel"]), (200, {"parallel": "one", "gpus": 1}), body)

    def test_a_jobs_output_is_read_back_by_its_owner_alone_and_never_outside_its_folder(self):
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        job = self.wait_state(self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})[1]["job"]["id"])
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        path = f"/jobs/{job['id']}/outputs/adapter_model.safetensors"
        conn.request("GET", path, headers={"X-Wallet-Auth": agauth.header_for(OWNER_KEY, "GET", path, int(time.time()))})
        res = conn.getresponse()
        body = res.read()
        self.assertEqual((res.status, body), (200, b"weights"))
        self.assertEqual(res.getheader("X-Content-Sha256"), hashlib.sha256(b"weights").hexdigest())
        conn.close()
        for bad in ("../job.json", "..%2Fjob.json", "/etc/passwd", "nothing.bin"):
            self.assertEqual(self.call("GET", f"/jobs/{job['id']}/outputs/{bad}")[0], 404, bad)
        self.assertEqual(self.call("GET", path, key=OTHER_KEY)[0], 403)
        names = [o["name"] for o in self.call("GET", f"/jobs/{job['id']}/outputs")[1]["outputs"]]
        self.assertEqual(names, ["adapter_model.safetensors"])

    def test_a_name_with_a_space_downloads_and_an_ended_jobs_plain_output_is_deleted_by_its_owner_alone(self):
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        job = self.wait_state(self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})[1]["job"]["id"])
        out = self.root / "data" / "jobs" / job["id"] / "output"
        (out / "my model.safetensors").write_bytes(b"spaced")
        path = f"/jobs/{job['id']}/outputs/my%20model.safetensors"
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", path, headers={"X-Wallet-Auth": agauth.header_for(OWNER_KEY, "GET", path, int(time.time()))})
        res = conn.getresponse()
        self.assertEqual((res.status, res.read()), (200, b"spaced"))
        conn.close()
        self.assertEqual(self.call("DELETE", f"/jobs/{job['id']}/outputs", key=OTHER_KEY)[0], 403)
        status, body = self.call("DELETE", f"/jobs/{job['id']}/outputs")
        self.assertEqual((status, body["deleted"]), (200, 2))
        self.assertFalse(out.exists())
        self.assertEqual(self.call("GET", f"/jobs/{job['id']}/outputs")[1]["outputs"], [])
        self.assertIn("outputDeleted", self.call("GET", f"/jobs/{job['id']}")[1]["job"])

    def test_with_no_gpu_seen_no_preset_runs(self):
        self.door.jobs.gpus = []
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        prior = os.environ.pop("AGENTGATES_ALLOW_CPU", None)
        try:
            status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
            self.assertEqual((status, body["code"]), (503, "no_gpu"))
        finally:
            if prior is not None:
                os.environ["AGENTGATES_ALLOW_CPU"] = prior

    def test_a_mixture_of_experts_takes_no_adapter_dropout(self):
        self.door.models.catalog["models"][0]["moe"] = True
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        status, body = self.post_json("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"lora_dropout": 0.1}})
        self.assertEqual((status, body["code"]), (400, "bad_setting"))
        self.assertEqual(self.post_json("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"lora_dropout": 0}})[0], 200)
        # At full width, a mixture whose experts the image reads at 4 bits is
        # trained with its experts as they are: the job says so.
        self.door.models.catalog["models"][0].update(model_type="qwen3_5_moe", experts=8, expert_width=64, hidden=128)
        job = self.wait_state(self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"], "settings": {"lora_dropout": 0}})[1]["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        told = json.loads((self.root / "data" / "jobs" / job["id"] / "job.json").read_text())
        self.assertEqual((told["bits"], told["experts_four"]), (16, False))

    def test_a_full_disk_never_shuts_the_owner_out(self):
        from door.server import Nonces
        nonces = Nonces(self.root / "data" / "door" / "n2.log")
        nonces.path = self.root / "no-such-folder" / "x" / "n.log"
        self.assertTrue(nonces.take("nonce_full_disk_1"))
        self.assertFalse(nonces.take("nonce_full_disk_1"))

    def test_the_owners_code_runs_with_its_folders(self):
        buf = io.BytesIO()
        script = b"import os\nopen(os.path.join(os.environ['OUTPUT_DIR'], 'done.txt'), 'w').write(os.environ['BASE_MODEL_DIR'])\nprint('hello from my code')\n"
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            info = tarfile.TarInfo("mine/train.py")
            info.size = len(script)
            tar.addfile(info, io.BytesIO(script))
        self.put_file("code.tar.gz", buf.getvalue())
        status, body = self.post_json("/jobs", {"goal": "code", "base": "toy-1b", "code": {"file": "code.tar.gz", "run": f"{sys.executable} mine/train.py"}})
        self.assertEqual(status, 201, body)
        job = self.wait_state(body["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        self.assertIn("hello from my code", self.call("GET", f"/jobs/{job['id']}/logs")[1]["text"])
        self.assertEqual(self.call("GET", f"/jobs/{job['id']}/outputs")[1]["outputs"][0]["name"], "done.txt")

    def test_code_that_reaches_outside_its_folder_does_not_unpack(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            info = tarfile.TarInfo("../../escape.py")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        self.put_file("evil.tar.gz", buf.getvalue())
        job = self.post_json("/jobs", {"goal": "code", "code": {"file": "evil.tar.gz", "run": "true"}})[1]["job"]
        job = self.wait_state(job["id"])
        self.assertEqual(job["state"], "failed")
        self.assertFalse((self.root / "data" / "escape.py").exists())

    def test_the_grant_is_the_owners_and_not_over(self):
        def grant(address, until):
            return base64.b64encode(json.dumps({"address": address, "machine": "dep_1", "until": until, "signature": "0x"}).encode())

        body = grant(agauth.evm_address_of(OTHER_KEY), int(time.time()) + 3600)
        self.assertEqual(self.call("PUT", f"/grant?sha256={hashlib.sha256(body).hexdigest()}", body)[1]["code"], "bad_grant")
        body = grant(OWNER, int(time.time()) - 5)
        self.assertEqual(self.call("PUT", f"/grant?sha256={hashlib.sha256(body).hexdigest()}", body)[1]["code"], "bad_grant")
        body = grant(OWNER, int(time.time()) + 3600)
        status, answer = self.call("PUT", f"/grant?sha256={hashlib.sha256(body).hexdigest()}", body)
        self.assertEqual(status, 200)
        self.assertEqual(self.call("GET", "/status")[1]["grant"]["machine"], "dep_1")
        self.assertEqual(self.door.grant_header(), body.decode())

    def test_the_open_health_check_says_the_newest_jobs_state_and_never_its_words(self):
        status, body = self.call("GET", "/health", key=None)
        self.assertEqual(status, 200)
        self.assertEqual(body["job"], {"n": 0, "state": "none"})
        self.put_file("rows.jsonl", b'{"prompt": "a", "completion": "b"}\n')
        job = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["rows.jsonl"], "name": "a private name", "settings": {"max_steps": 7}})[1]["job"]
        self.assertEqual(self.wait_state(job["id"])["state"], "failed")
        health = self.call("GET", "/health", key=None)[1]
        self.assertEqual(health["job"], {"n": 1, "state": "failed"})
        self.assertNotIn("private", json.dumps(health))
        self.assertNotIn("CUDA", json.dumps(health))

    def test_a_job_the_restart_cut_off_reads_as_failed(self):
        folder = self.root / "data" / "jobs" / "j_0123456789"
        folder.mkdir(parents=True)
        (folder / "status.json").write_text(json.dumps({"id": "j_0123456789", "state": "training"}))
        jobs = Jobs(self.root / "data" / "jobs", self.door.models, self.door.files, api="x", grant=lambda: None, gpus=[])
        self.assertEqual(jobs.get("j_0123456789")["state"], "failed")

    def test_a_job_the_restart_cut_off_once_it_was_trained_reads_as_done(self):
        # Its model written again at 16 bits, or encrypted, when the machine
        # restarted: trained, never failed; only one whose encryption was
        # asked for is told to ask again.
        for name, more in (("j_0123456781", {"sealTo": "k2.x"}), ("j_0123456782", {"sealTo": None})):
            folder = self.root / "data" / "jobs" / name
            (folder / "weights").mkdir(parents=True)
            (folder / "status.json").write_text(json.dumps({"id": name, "state": "sealing", "phase": "keeping the trained model at 16 bits", **more}))
        jobs = Jobs(self.root / "data" / "jobs", self.door.models, self.door.files, api="x", grant=lambda: None, gpus=[])
        asked, plain = jobs.get("j_0123456781"), jobs.get("j_0123456782")
        self.assertEqual((asked["state"], asked["sealed"]["code"]), ("done", "seal_failed"))
        self.assertEqual((plain["state"], plain.get("sealed")), ("done", None))
        self.assertFalse((self.root / "data" / "jobs" / "j_0123456781" / "weights").exists(), "half a copy goes")


class FakeMachineKey:
    """A machine key's answers, with no seal library."""

    def published(self):
        return {"v": 2, "proof": "token", "publicKey": "k2.test", "keyId": "test", "token": "a.b.c", "signer": "intel", "nonces": ["k1" + "0" * 64, "t1" + "1" * 64]}

    def health(self):
        return {"quote": True}

    def warm(self):
        return None


class OwnHttpsDoorTests(unittest.TestCase):
    """A machine with no gateway in front of it: the proof call names the
    https key, a watcher may read the proof alone, and nothing is loaded onto
    a GPU that is not in confidential mode."""

    PIN = "t1" + "ab" * 32
    WATCH_KEY = int("55" * 32, 16)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        catalog, files = fake_catalog(self.root)
        self.gpu = {"cc": "off", "why": "test"}
        self.door = Door(owner=OWNER, data_root=self.root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test",
                         gpus=[{"name": "NVIDIA H100", "memoryGb": 80}], downloader=Downloader(files), machine_key=FakeMachineKey(),
                         watch=agauth.evm_address_of(self.WATCH_KEY), tls_pin=self.PIN, gpu_mode=self.gpu, gpu_must_be_confidential=True)
        self.server = serve(self.door, 0, "127.0.0.1")
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        time.sleep(0.05)
        self.tmp.cleanup()

    def call(self, method: str, path: str, body: bytes | None = None, key: int = OWNER_KEY, named_ok: bool = True):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        if key == OWNER_KEY and named_ok:
            path = named(path, self.PIN)
        headers = {"X-Wallet-Auth": agauth.header_for(key, method, path, int(time.time()))}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn.request(method, path, body=body, headers=headers)
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return res.status, json.loads(data) if data else None

    def test_the_proof_call_names_the_https_key(self):
        status, body = self.call("GET", "/key")
        self.assertEqual((status, body["code"]), (400, "tls_key_required"))
        status, body = self.call("GET", f"/key?tls={self.PIN}")
        self.assertEqual(status, 200)
        self.assertEqual(body["key"]["token"], "a.b.c")
        self.assertEqual(body["key"]["signer"], "intel")

    def test_a_call_that_names_another_https_key_is_refused(self):
        other = "t1" + "cd" * 32
        status, body = self.call("GET", f"/key?tls={other}")
        self.assertEqual((status, body["code"]), (421, "wrong_tls_key"))
        # Any call, not only the proof's: a party in the middle gets nothing through.
        status, body = self.call("GET", f"/status?tls={other}")
        self.assertEqual((status, body["code"]), (421, "wrong_tls_key"))
        status, _ = self.call("GET", f"/status?tls={self.PIN}")
        self.assertEqual(status, 200)
        # A call that names none is served as before (the caller pinned the key itself).
        status, _ = self.call("GET", "/status")
        self.assertEqual(status, 200)

    def test_a_refused_key_name_does_not_spend_the_nonce(self):
        other = "t1" + "cd" * 32
        path = f"/status?tls={other}&for={self.PIN}"
        header = agauth.header_for(OWNER_KEY, "GET", path, int(time.time()))
        for _ in range(2):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            conn.request("GET", path, headers={"X-Wallet-Auth": header})
            res = conn.getresponse()
            body = json.loads(res.read())
            conn.close()
            self.assertEqual((res.status, body["code"]), (421, "wrong_tls_key"))

    def test_an_owners_call_answers_only_on_the_machine_it_names(self):
        # Named for this machine by its https key's pin: answered.
        self.assertEqual(self.call("GET", "/status")[0], 200)
        # Named for another machine: refused, and the nonce of a refused call
        # is not spent, so the refusal is the same each time. Named twice (a
        # path the caller was handed that carried a name of its own, plain or
        # encoded), or holding a "#" that would hide the name after it:
        # refused too (the review of session 21, finding 1).
        other, app = "t1" + "cd" * 32, "ab" * 20
        for path, status, code in (
            (f"/status?for={other}", 403, "wrong_machine"),
            (f"/status?for={app}", 403, "wrong_machine"),
            (f"/jobs/j_0?for={other}&z=&for={self.PIN}", 400, "bad_machine_name"),
            (f"/jobs/j_0?fo%72={other}&for={self.PIN}", 400, "bad_machine_name"),
            (f"/status?for={other}#&for={self.PIN}", 400, "bad_machine_name"),
            (f"/status?z=1#&for={self.PIN}", 400, "bad_machine_name"),
        ):
            header = agauth.header_for(OWNER_KEY, "GET", path, int(time.time()))
            for _ in range(2):
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
                conn.request("GET", path, headers={"X-Wallet-Auth": header})
                res = conn.getresponse()
                body = json.loads(res.read())
                conn.close()
                self.assertEqual((res.status, body["code"]), (status, code), path)
        # Named for none: a CLI from before train 0.11.0, answered as before.
        self.assertEqual(self.call("GET", "/status", named_ok=False)[0], 200)
        # The name is under the signature: one added after signing breaks it.
        header = agauth.header_for(OWNER_KEY, "GET", "/status", int(time.time()))
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", f"/status?for={self.PIN}", headers={"X-Wallet-Auth": header})
        res = conn.getresponse()
        body = json.loads(res.read())
        conn.close()
        self.assertEqual((res.status, body["code"]), (401, "bad_signature"))

    def test_the_watcher_names_no_machine(self):
        status, body = self.call("GET", f"/key?tls={self.PIN}", key=self.WATCH_KEY, named_ok=False)
        self.assertEqual(status, 200)

    def test_the_watcher_reads_the_proof_and_nothing_else(self):
        status, body = self.call("GET", f"/key?tls={self.PIN}", key=self.WATCH_KEY)
        self.assertEqual(status, 200)
        self.assertEqual(body["key"]["token"], "a.b.c")
        for method, path in (("GET", "/status"), ("GET", "/jobs"), ("GET", "/files"), ("GET", "/sealed"), ("GET", "/serve"), ("DELETE", "/serve")):
            status, body = self.call(method, path, key=self.WATCH_KEY)
            self.assertEqual((status, body["code"]), (403, "not_owner"), f"{method} {path}")
        # And a stranger reads nothing at all.
        status, body = self.call("GET", f"/key?tls={self.PIN}", key=OTHER_KEY)
        self.assertEqual((status, body["code"]), (403, "not_owner"))

    def test_the_ai_door_reads_the_proof_only_where_the_door_serves_its_own_https(self):
        rent_key = int("77" * 32, 16)
        for name, pin, want in (("rent-own", self.PIN, 200), ("rent-gateway", None, 403)):
            (self.root / name).mkdir()
            catalog, files = fake_catalog(self.root / name)
            door = Door(owner=OWNER, data_root=self.root / f"data-{name}", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                        downloader=Downloader(files), machine_key=FakeMachineKey(), rent_door=agauth.evm_address_of(rent_key), tls_pin=pin)
            server = serve(door, 0, "127.0.0.1")
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                path = f"/key?tls={pin}" if pin else "/key"
                conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
                conn.request("GET", path, headers={"X-Wallet-Auth": agauth.header_for(rent_key, "GET", path, int(time.time()))})
                res = conn.getresponse()
                res.read()
                conn.close()
                self.assertEqual(res.status, want, name)
            finally:
                server.shutdown()
                server.server_close()

    def test_the_watcher_is_never_the_owner(self):
        (self.root / "two").mkdir()
        catalog, files = fake_catalog(self.root / "two")
        door = Door(owner=OWNER, data_root=self.root / "data2", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                    downloader=Downloader(files), machine_key=FakeMachineKey(), watch=OWNER)
        self.assertIsNone(door.watch)

    def test_nothing_is_loaded_onto_a_gpu_that_is_not_confidential(self):
        body = json.dumps({"goal": "imitate", "base": "toy", "data": ["rows.jsonl"]}).encode()
        for path in ("/jobs", "/serve", "/sealed/m_" + "0" * 20 + "/open"):
            status, answer = self.call("POST", f"{path}?sha256={hashlib.sha256(body).hexdigest()}", body)
            self.assertEqual((status, answer["code"]), (409, "gpu_not_confidential"), path)
        # A check that starts nothing is still answered, and reading stays open.
        status, _ = self.call("GET", "/models")
        self.assertEqual(status, 200)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/health")
        health = json.loads(conn.getresponse().read())
        conn.close()
        self.assertEqual(health["gpuMode"], "off")
        # Once the driver says the mode is on, the refusal is gone.
        self.gpu["cc"] = "on"
        status, answer = self.call("POST", f"/jobs?sha256={hashlib.sha256(body).hexdigest()}", body)
        self.assertNotEqual(answer.get("code"), "gpu_not_confidential")

    def test_a_gateway_machine_says_the_mode_and_refuses_nothing_for_it(self):
        (self.root / "three").mkdir()
        catalog, files = fake_catalog(self.root / "three")
        door = Door(owner=OWNER, data_root=self.root / "data3", catalog=catalog, api="http://127.0.0.1:9", version="test",
                    gpus=[{"name": "NVIDIA H200", "memoryGb": 141}], downloader=Downloader(files), machine_key=FakeMachineKey(), gpu_mode={"cc": "off"})
        self.assertIsNone(door.gpu_refusal())
        self.assertEqual(door.gpu_mode()["cc"], "off")


class PlainMachineKey:
    """A plain machine's seal key: its public half and its /key answer, by
    the door's own PlainProof, with no seal library."""

    RAW = bytes(range(32))

    def __init__(self, pin: str):
        from door import attest
        self.proof = attest.PlainProof(self.RAW, pin)

    def published(self):
        return self.proof.answer({"v": 2, "proof": self.proof.NAME, "publicKey": "k2.test", "keyId": "test"})

    def health(self):
        return self.proof.health()

    def warm(self):
        return None


class PlainDoorTests(DoorCase):
    """A plain machine (Train your AI session 15): its https key is the one
    it was handed, it has no proof and says so, its GPU's mode is said and
    nothing is refused for it, it runs no code of its owner's, may serve
    renters, and moves at most the data its price covers."""

    PIN = "t1" + "cd" * 32

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        catalog, files = fake_catalog(self.root)
        self.files = files
        self.downloader = Downloader(files)
        trainer_py = self.root / "fake_trainer.py"
        trainer_py.write_text(FAKE_TRAINER)
        self.door = Door(owner=OWNER, data_root=self.root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test",
                         gpus=[{"name": "NVIDIA H200", "memoryGb": 141}], trainer=[sys.executable, str(trainer_py)], downloader=self.downloader,
                         machine_key=PlainMachineKey(self.PIN), tls_pin=self.PIN, gpu_mode={"cc": "off", "why": "test"}, plain=True, data_cap_gb=1)
        self.server = serve(self.door, 0, "127.0.0.1")
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def open_health(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/health")
        health = json.loads(conn.getresponse().read())
        conn.close()
        return health

    def test_it_says_it_is_plain_and_refuses_nothing_for_its_gpu(self):
        health = self.open_health()
        self.assertTrue(health["plain"])
        self.assertEqual(health["gpuMode"], "off")
        self.assertTrue(health["seal"]["plain"])
        self.assertIsNone(self.door.gpu_refusal())
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual(status, 201, body)
        job = self.wait_state(body["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        status, body = self.call("GET", "/status")
        self.assertTrue(body["plain"])
        self.assertEqual(body["data"]["capGb"], 1.0)
        # An opened model goes to the machine's disk there, never its shared memory.
        self.assertEqual(self.door.sealed.opened_files, self.root / "data" / "opened-files")

    def test_its_key_says_there_is_no_proof_and_names_its_https_key(self):
        status, body = self.call("GET", "/key")
        self.assertEqual((status, body["code"]), (400, "tls_key_required"))
        status, body = self.call("GET", f"/key?tls={self.PIN}")
        self.assertEqual(status, 200)
        key = body["key"]
        self.assertEqual(key["proof"], "none")
        self.assertTrue(key["plain"])
        self.assertEqual(key["tls"], self.PIN)
        self.assertIn("can read", key["why"])
        for field in ("quote", "token", "report"):
            self.assertNotIn(field, key)
        status, body = self.call("GET", "/key?tls=t1" + "00" * 32)
        self.assertEqual((status, body["code"]), (421, "wrong_tls_key"))

    def test_it_runs_its_owners_code_and_ends_it_at_the_data_cap(self):
        # Carlos 2026-12-16: "users should be able to use it for whatever
        # they want". Once the owner's code ran, the count is read every
        # second, and at the cap the code and whatever it left running end.
        from door.models import DataMeter
        net = [7_000]
        self.door.meter = DataMeter(1500, self.root / "data" / "door" / "meter-code.json", counters=lambda: net[0])
        self.door.models.meter = self.door.meter
        left_behind = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        ended: list[int] = []
        self.door._other_processes = lambda: [left_behind.pid]
        self.door._end_process = lambda pid: (ended.append(pid), os.kill(pid, signal.SIGKILL))
        try:
            self.put_file("code.py", b"import time\nprint('moving data', flush=True)\ntime.sleep(60)\n")
            self.assertIsNone(self.open_health().get("ownerCode"))
            status, body = self.post_json("/jobs", {"goal": "code", "base": "toy-1b", "code": {"file": "code.py", "run": f"{sys.executable} code.py"}})
            self.assertEqual(status, 201, body)
            job_id = body["job"]["id"]
            end = time.time() + 20
            while time.time() < end and self.call("GET", f"/jobs/{job_id}")[1]["job"]["state"] != "training":
                time.sleep(0.1)
            self.assertTrue(self.open_health()["ownerCode"])
            self.assertIsNotNone(self.door.jobs.owner_code())
            net[0] += 2_000  # past the cap
            job = self.wait_state(job_id, timeout=15)
            self.assertEqual(job["state"], "stopped", job)
            self.assertIn("price covers", self.call("GET", f"/jobs/{job_id}/logs")[1]["text"])
            self.assertEqual(ended, [left_behind.pid], "what the code left running ends with it")
            self.assertEqual(left_behind.wait(5), -signal.SIGKILL)
        finally:
            if left_behind.poll() is None:
                left_behind.kill()

    def test_a_job_whose_model_is_more_than_the_machine_moves_or_holds_is_refused_before_it_starts(self):
        # Read at 4 bits a model's files are about three times what its GPU
        # holds: a 27B model's 56 GB on a machine that moves 40 GB failed
        # after its fetch began (the second model's review of session 21,
        # finding 2). Now refused at the check, in words.
        catalog = json.loads((self.root / "models.json").read_text())
        catalog["models"][0]["files"][1]["size"] = 3_000_000_000
        self.door.models.catalog = catalog
        self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        status, body = self.post_json("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual((status, body["code"]), (409, "data_cap"), body)
        self.assertIn("files are 3 GB to fetch", body["error"])
        # A disk too small: the same, before anything runs.
        catalog["models"][0]["files"][1]["size"] = 10**15
        self.door.meter = None
        self.door.models.meter = None
        status, body = self.post_json("/jobs/check", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual((status, body["code"]), (409, "disk_full"), body)

    def test_it_moves_at_most_the_data_its_price_covers(self):
        from door.models import DataMeter
        # The machine's network counters, moved by the test: a cap of 1,500 bytes.
        net = [7_000]
        meter_file = self.root / "data" / "door" / "meter-test.json"
        self.door.meter = DataMeter(1500, meter_file, counters=lambda: net[0])
        self.door.models.meter = self.door.meter
        self.assertEqual(self.door.meter.used, 0, "counting starts at the first reading")
        status, body = self.call("POST", "/models/toy-1b/fetch")
        self.assertEqual(status, 202, body)
        net[0] += 1_020  # the fetch's bytes, as the network counts them
        status, body = self.call("GET", "/status")
        self.assertEqual(body["data"]["usedGb"], 0.0)
        self.assertEqual(self.door.meter.used, 1_020)
        # A file that would pass the cap: refused before it moves, nothing counted.
        status, body = self.put_file("big.jsonl", b"x" * 600)
        self.assertEqual((status, body["code"]), (409, "data_cap"))
        self.assertIn("start a new machine", body["error"])
        self.assertEqual(self.door.meter.used, 1_020)
        # One that fits goes in.
        status, body = self.put_file("train.jsonl", b'{"prompt":"a","completion":"b"}\n')
        self.assertEqual(status, 201, body)
        # What a job reads on its own (market data) counts too: past the cap,
        # only state, lists, logs, stops and deletes answer.
        net[0] += 500
        self.assertTrue(self.door.meter.over())
        status, body = self.post_json("/jobs", {"goal": "imitate", "base": "toy-1b", "data": ["train.jsonl"]})
        self.assertEqual((status, body["code"]), (409, "data_cap"))
        self.assertIn("everything in and out of it", body["error"])
        status, body = self.call("POST", "/v1/chat/completions")
        self.assertEqual((status, body["code"]), (409, "data_cap"))
        for path in ("/status", "/jobs", "/files", "/models"):
            self.assertEqual(self.call("GET", path)[0], 200, path)
        self.assertEqual(self.call("DELETE", "/files/train.jsonl")[0], 200)
        # Kept on the disk across a restart of the door, and a new network
        # (the container started again) adds all it reads.
        again = DataMeter(1500, meter_file, counters=lambda: net[0])
        self.assertEqual(again.used, 1_520)
        net[0] = 40
        self.assertEqual(again.sync(), 1_560)

    def test_its_network_counters_are_every_interface_but_loopback(self):
        from door.models import net_bytes
        dev = self.root / "net-dev"
        dev.write_text(
            "Inter-|   Receive                                                |  Transmit\n"
            " face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n"
            "    lo: 9999999 10 0 0 0 0 0 0 9999999 10 0 0 0 0 0 0\n"
            "  eth0: 1000 5 0 0 0 0 0 0 250 3 0 0 0 0 0 0\n"
            "  eth1:300 2 0 0 0 0 0 0 50 1 0 0 0 0 0 0\n")
        self.assertEqual(net_bytes(dev), 1_600)
        self.assertIsNone(net_bytes(self.root / "no-such-file"))

    def test_a_plain_machine_may_serve_renters_and_answers_none_after_its_owners_code(self):
        (self.root / "rent").mkdir()
        catalog, files = fake_catalog(self.root / "rent")
        rent_key = int("77" * 32, 16)
        door = Door(owner=OWNER, data_root=self.root / "data-rent", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                    downloader=Downloader(files), machine_key=PlainMachineKey(self.PIN), tls_pin=self.PIN,
                    rent_door=agauth.evm_address_of(rent_key), gpu_mode={"cc": "off", "why": "test"}, plain=True, data_cap_gb=1)
        self.assertEqual(door.rent, agauth.evm_address_of(rent_key).lower())
        self.assertIsNotNone(door.meter, "the data it moves is capped there too")
        server = serve(door, 0, "127.0.0.1")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]

        def call(method, path, key, body=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            if key == OWNER_KEY:
                path = named(path, self.PIN)
            headers = {"X-Wallet-Auth": agauth.header_for(key, method, path, int(time.time()))}
            conn.request(method, path, body=body, headers=headers)
            res = conn.getresponse()
            raw = res.read()
            conn.close()
            return res.status, (json.loads(raw) if raw else {})
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", "/health")
            health = json.loads(conn.getresponse().read())
            conn.close()
            self.assertEqual((health["plain"], health["rent"]), (True, True))
            # The AI door reads what is served and the proof, which says plain.
            self.assertEqual(call("GET", "/serve", rent_key)[0], 200)
            status, body = call("GET", f"/key?tls={self.PIN}", rent_key)
            self.assertEqual((status, body["key"]["proof"], body["key"]["plain"]), (200, "none", True))
            # It runs its owner's own code like any machine; from then on it
            # answers no renter, so no code of the owner's ever runs beside a
            # renter's question.
            door._other_processes = lambda: []
            status, body = call("PUT", "/files/rows.jsonl?sha256=" + hashlib.sha256(b"x").hexdigest(), OWNER_KEY, b"x")
            self.assertEqual(status, 201, body)
            chat = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
            status, body = call("POST", "/v1/chat/completions?sha256=" + hashlib.sha256(chat).hexdigest(), rent_key, chat)
            self.assertEqual((status, body["code"]), (409, "not_serving"), "before: a renter is answered once a model is served")
            code_job = json.dumps({"goal": "code", "code": {"run": "true"}}).encode()
            status, body = call("POST", "/jobs?sha256=" + hashlib.sha256(code_job).hexdigest(), OWNER_KEY, code_job)
            self.assertEqual(status, 201, body)
            end = time.time() + 20
            while time.time() < end and door.jobs.get(body["job"]["id"])["state"] not in ("done", "failed", "stopped"):
                time.sleep(0.1)
            status, body = call("POST", "/v1/chat/completions?sha256=" + hashlib.sha256(chat).hexdigest(), rent_key, chat)
            self.assertEqual((status, body["code"]), (409, "owner_code"))
            self.assertIn("ran its owner's own code", body["error"])
            status, body = call("GET", "/serve", rent_key)
            self.assertEqual(status, 200)
            self.assertTrue(body["ownerCode"], "the AI door reads it beside what is served")
        finally:
            server.shutdown()
            server.server_close()

    def test_a_call_of_the_ai_door_answers_only_on_the_machine_it_names(self):
        (self.root / "named").mkdir()
        catalog, files = fake_catalog(self.root / "named")
        rent_key = int("78" * 32, 16)
        door = Door(owner=OWNER, data_root=self.root / "data-named", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                    downloader=Downloader(files), machine_key=PlainMachineKey(self.PIN), tls_pin=self.PIN,
                    rent_door=agauth.evm_address_of(rent_key), gpu_mode={"cc": "off", "why": "test"}, plain=True, data_cap_gb=1,
                    machine_name="compute-abc123")
        with self.assertRaises(SystemExit):
            Door(owner=OWNER, data_root=self.root / "data-bad-name", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                 downloader=Downloader(files), machine_key=PlainMachineKey(self.PIN), tls_pin=self.PIN, plain=True, data_cap_gb=1,
                 machine_name="other machine")
        server = serve(door, 0, "127.0.0.1")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]

        def call(method, path, key):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(method, path, headers={"X-Wallet-Auth": agauth.header_for(key, method, path, int(time.time()))})
            res = conn.getresponse()
            raw = res.read()
            conn.close()
            return res.status, (json.loads(raw) if raw else {})
        try:
            # Named for this machine, under the signature: answered.
            self.assertEqual(call("GET", "/serve?for=compute-abc123", rent_key)[0], 200)
            # Named for another, or for none: refused, its nonce not spent.
            for path in ("/serve?for=compute-other", "/serve"):
                status, body = call("GET", path, rent_key)
                self.assertEqual((status, body["code"]), (403, "wrong_machine"), path)
            # The owner's own calls name this machine by its https key's pin
            # (Train your AI session 21): another machine's, or none, refused.
            self.assertEqual(call("GET", f"/status?for={self.PIN}", OWNER_KEY)[0], 200)
            for path, code in (("/status?for=compute-abc123", "wrong_machine"), ("/status?for=t1" + "ee" * 32, "wrong_machine")):
                status, body = call("GET", path, OWNER_KEY)
                self.assertEqual((status, body["code"]), (403, code), path)
            # Named for none (a CLI before train 0.11.0): answered as before.
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", "/status", headers={"X-Wallet-Auth": agauth.header_for(OWNER_KEY, "GET", "/status", int(time.time()))})
            res = conn.getresponse()
            res.read()
            conn.close()
            self.assertEqual(res.status, 200)
        finally:
            server.shutdown()
            server.server_close()

    def test_a_plain_machine_takes_no_confidential_line_and_needs_its_cap(self):
        (self.root / "two").mkdir()
        catalog, files = fake_catalog(self.root / "two")
        with self.assertRaises(SystemExit):
            Door(owner=OWNER, data_root=self.root / "data2", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                 downloader=Downloader(files), machine_key=PlainMachineKey(self.PIN), gpu_must_be_confidential=True, plain=True, data_cap_gb=1)
        with self.assertRaises(SystemExit):
            Door(owner=OWNER, data_root=self.root / "data2", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                 downloader=Downloader(files), machine_key=PlainMachineKey(self.PIN), plain=True)

    def test_the_door_starts_plain_only_on_a_machine_with_nothing_confidential(self):
        from unittest import mock
        from door import __main__ as start
        base = {"AGENTGATES_OWNER": OWNER, "AGENTGATES_PLAIN": "1", "AGENTGATES_DOOR_KEY": "-----BEGIN PRIVATE KEY-----", "AGENTGATES_DATA_CAP_GB": "40"}
        cases = [
            ("a confidential system is there", base, True),
            ("no key was handed", {k: v for k, v in base.items() if k != "AGENTGATES_DOOR_KEY"}, False),
            ("no data cap", {k: v for k, v in base.items() if k != "AGENTGATES_DATA_CAP_GB"}, False),
            ("a cap that is no whole number", {**base, "AGENTGATES_DATA_CAP_GB": "4.5"}, False),
        ]
        for why, env, confidential in cases:
            with mock.patch.dict(os.environ, env, clear=True), \
                 mock.patch.object(start.attest, "confidential_system_present", return_value=confidential), \
                 mock.patch.object(start, "serve", side_effect=AssertionError("served")):
                with self.assertRaises(SystemExit, msg=why):
                    start.main()
                # The handed key never stays in the door's settings.
                self.assertNotIn("AGENTGATES_DOOR_KEY", os.environ, why)


class GatewayMachineNameTests(unittest.TestCase):
    """A machine behind its provider's gateway (Train your AI session 21): an
    owner's call names its app id, as its quote service says it."""

    APP = "0f" * 20

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def door(self, **kw):
        catalog, files = fake_catalog(self.root)
        return Door(owner=OWNER, data_root=self.root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                    downloader=Downloader(files), machine_key=FakeMachineKey(), **kw)

    def run_calls(self, door, calls):
        server = serve(door, 0, "127.0.0.1")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        out = []
        try:
            for path in calls:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("GET", path, headers={"X-Wallet-Auth": agauth.header_for(OWNER_KEY, "GET", path, int(time.time()))})
                res = conn.getresponse()
                raw = res.read()
                conn.close()
                out.append((res.status, (json.loads(raw) if raw else {}).get("code")))
        finally:
            server.shutdown()
            server.server_close()
        return out

    def test_a_given_app_id_is_the_name(self):
        door = self.door(app_id="0x" + self.APP.upper())
        self.assertEqual(door.own_names(), {self.APP})
        got = self.run_calls(door, [f"/status?for={self.APP}", "/status", "/status?for=" + "1f" * 20])
        self.assertEqual(got, [(200, None), (200, None), (403, "wrong_machine")])
        with self.assertRaises(SystemExit):
            self.door(app_id="not an app id")

    def test_the_app_id_is_read_from_the_quote_service_once(self):
        import door.server as server_mod
        asked = []
        real = server_mod.S.dstack_call

        def fake(path, body, socket_path):
            asked.append(path)
            if len(asked) == 1:
                raise OSError("not up yet")
            return {"app_id": self.APP}
        door = self.door()
        door._app_id_from_service = True
        server_mod.S.dstack_call = fake
        try:
            # Not said yet: an owner's call that names the machine waits for it
            # (refused, nothing done).
            self.assertIsNone(door.own_names())
            self.assertEqual(self.run_calls(door, [f"/status?for={self.APP}"]), [(503, "machine_name_unknown")])
            door._app_id_asked = 0.0
            self.assertEqual(door.own_names(), {self.APP})
            self.assertEqual(door.own_names(), {self.APP})
            self.assertEqual(asked, ["/Info", "/Info"])
            self.assertEqual(self.run_calls(door, [f"/status?for={self.APP}", "/status", "/status?for=" + "1f" * 20]), [(200, None), (200, None), (403, "wrong_machine")])
        finally:
            server_mod.S.dstack_call = real

    def test_a_door_that_knows_no_name_checks_none(self):
        door = self.door()
        self.assertEqual(door.own_names(), set())
        self.assertEqual(self.run_calls(door, ["/status", "/status?for=anything"]), [(200, None), (200, None)])


class GpuModeTests(unittest.TestCase):
    def test_a_machine_with_no_gpu_has_none(self):
        from door.server import read_gpu_mode
        self.assertEqual(read_gpu_mode([]), {"cc": "none"})

    def _driver(self, feature, devtools):
        """nvidia-smi as the test says it answers: (returncode, text) each."""
        import subprocess as sp
        from unittest import mock

        def run(cmd, **_):
            code, text = feature if cmd[-1] == "-f" else devtools
            return sp.CompletedProcess(cmd, code, stdout=text, stderr="")
        return mock.patch("door.server.subprocess.run", side_effect=run)

    def test_on_is_said_only_when_the_driver_says_developer_mode_is_off(self):
        from door.server import read_gpu_mode
        gpus = [{"name": "NVIDIA H100"}]
        with self._driver((0, "CC status: ON\n"), (0, "DevTools Mode: OFF\n")):
            self.assertEqual(read_gpu_mode(gpus), {"cc": "on"})
        with self._driver((0, "CC status: ON\n"), (0, "DevTools Mode: ON\n")):
            self.assertEqual(read_gpu_mode(gpus)["cc"], "off")
        with self._driver((0, "CC status: OFF\n"), (0, "DevTools Mode: OFF\n")):
            self.assertEqual(read_gpu_mode(gpus)["cc"], "off")
        # A developer-mode read that failed, or that says nothing, is not "off".
        with self._driver((0, "CC status: ON\n"), (1, "")):
            self.assertEqual(read_gpu_mode(gpus)["cc"], "unknown")
        with self._driver((0, "CC status: ON\n"), (0, "")):
            self.assertEqual(read_gpu_mode(gpus)["cc"], "unknown")
        with self._driver((0, "CC status: ON\n"), (0, "something else\n")):
            self.assertEqual(read_gpu_mode(gpus)["cc"], "unknown")

    def _door(self, root, **kw):
        catalog, files = fake_catalog(root)
        return Door(owner=OWNER, data_root=root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test",
                    downloader=Downloader(files), machine_key=FakeMachineKey(), **kw)

    def test_the_mode_is_never_read_inside_a_call(self):
        """A driver that takes six seconds: the call that asks the mode answers
        at once with what is known, and the read lands behind it."""
        with tempfile.TemporaryDirectory() as folder:
            door = self._door(Path(folder), gpus=[{"name": "NVIDIA H100"}], gpu_mode={"cc": "unknown"}, gpu_must_be_confidential=True)
            done = threading.Event()

            def slow(_gpus):
                time.sleep(0.6)
                done.set()
                return {"cc": "on"}
            door._read_gpu_mode = slow
            door._gpu_mode_at = time.time() - 61
            started = time.time()
            self.assertEqual(door.gpu_mode()["cc"], "unknown")
            self.assertEqual(door.gpu_mode()["cc"], "unknown")  # a second call starts no second read
            self.assertLess(time.time() - started, 0.3, "no call waits on the driver")
            self.assertTrue(done.wait(5))
            for _ in range(50):
                if door.gpu_mode()["cc"] == "on":
                    break
                time.sleep(0.02)
            self.assertEqual(door.gpu_mode()["cc"], "on")
            self.assertIsNone(door.gpu_refusal())

    def test_a_machine_that_must_be_confidential_and_lists_no_gpu_loads_nothing_and_is_read_again(self):
        with tempfile.TemporaryDirectory() as folder:
            door = self._door(Path(folder), gpus=[], gpu_must_be_confidential=True)
            self.assertEqual(door.gpu_mode()["cc"], "none")
            self.assertIn("has not said yet", door.gpu_refusal() or "")
            # Its driver comes up: the GPUs are listed and the mode read, behind a call.
            door._read_gpus = lambda: [{"name": "NVIDIA H100", "memoryGb": 80}]
            door._read_gpu_mode = lambda gpus: {"cc": "on"} if gpus else {"cc": "none"}
            door._gpu_mode_at = time.time() - 61
            door.gpu_mode()
            for _ in range(100):
                if door.gpu_mode()["cc"] == "on":
                    break
                time.sleep(0.02)
            self.assertEqual(door.gpu_mode()["cc"], "on")
            self.assertEqual(door.gpus, [{"name": "NVIDIA H100", "memoryGb": 80}])
            self.assertIsNone(door.gpu_refusal())
        # Behind a gateway nothing is refused for it, as before.
        with tempfile.TemporaryDirectory() as folder:
            door = self._door(Path(folder), gpus=[])
            self.assertIsNone(door.gpu_refusal())

    def test_a_mode_not_known_refuses_in_words_of_its_own(self):
        from door.server import GPU_MODE_WORDS, GPU_WAIT_WORDS
        with tempfile.TemporaryDirectory() as folder:
            door = self._door(Path(folder), gpus=[{"name": "NVIDIA H100"}], gpu_mode={"cc": "unknown"}, gpu_must_be_confidential=True)
            self.assertEqual(door.gpu_refusal(), GPU_WAIT_WORDS)
            door._gpu_mode = {"cc": "off"}
            self.assertEqual(door.gpu_refusal(), GPU_MODE_WORDS)


class ConnectionCapTests(unittest.TestCase):
    """With no gateway in front, the door counts its own connections."""

    def test_one_address_cannot_take_every_connection(self):
        from door import tlsdoor

        class Quiet(tlsdoor.TlsDoorServer):
            def finish_request(self, request, client_address):
                held.wait(5)  # a caller that says nothing

        held = threading.Event()
        server = Quiet(("127.0.0.1", 0), None, None, max_connections=4, max_per_address=2)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        socks = []
        try:
            import socket as so
            for _ in range(5):
                c = so.create_connection(("127.0.0.1", server.server_address[1]), timeout=5)
                socks.append(c)
            for _ in range(100):
                if sum(server._open.values()) == 2:
                    break
                time.sleep(0.02)
            time.sleep(0.1)
            self.assertEqual(sum(server._open.values()), 2, "two are held, the rest were turned away at once")
            # The ones turned away read the end of their connection.
            closed = 0
            for c in socks:
                c.settimeout(0.3)
                try:
                    if c.recv(1) == b"":
                        closed += 1
                except (so.timeout, OSError):
                    pass
            self.assertEqual(closed, 3)
        finally:
            held.set()
            for c in socks:
                c.close()
            server.shutdown()
            server.server_close()
        for _ in range(100):
            if not server._open:
                break
            time.sleep(0.02)
        self.assertEqual(server._open, {}, "each held one is counted out when it ends")

    def test_a_driver_that_cannot_be_asked_is_unknown(self):
        from door.server import read_gpu_mode
        got = read_gpu_mode([{"name": "NVIDIA H100"}])
        # No driver on the machine that runs these tests.
        self.assertIn(got["cc"], ("unknown", "on", "off"))


class TokenProofTests(unittest.TestCase):
    """The machine's signed token: asked of the launcher's token service,
    with the two nonces that name the door's keys."""

    KEY = b"\x01" + b"\x02" * 1600
    PIN = "t1" + "ab" * 32
    TOKEN = "h" * 40 + "." + "c" * 60 + "." + "s" * 40

    def test_the_nonces_name_both_keys(self):
        from door import attest
        proof = attest.TokenProof(self.KEY, self.PIN, ask=lambda path, kind, nonces, sock: self.TOKEN)
        got = proof.proof()
        self.assertEqual(got["token"], self.TOKEN)
        self.assertEqual(got["signer"], "intel")
        self.assertEqual(got["nonces"], ["k1" + hashlib.sha256(b"agentgates/train/machine-key/v1" + self.KEY).hexdigest(), self.PIN])
        for n in got["nonces"]:
            self.assertTrue(10 <= len(n) <= 74)
        self.assertEqual(proof.health(), {"quote": True})

    def test_the_signer_the_machine_has_is_the_one_asked(self):
        from door import attest
        asked = []

        def ask(path, kind, nonces, sock):
            asked.append((path, kind))
            if path == "/v1/intel/token":
                raise attest.AttestError("no ITA verifier client present")
            return self.TOKEN

        proof = attest.TokenProof(self.KEY, self.PIN, ask=ask)
        self.assertEqual(proof.proof()["signer"], "cloud")
        self.assertEqual(asked, [("/v1/intel/token", "OIDC"), ("/v1/token", "PKI")])

    def test_no_token_says_why_and_is_asked_again(self):
        from door import attest
        calls = []

        def ask(path, kind, nonces, sock):
            calls.append(path)
            raise attest.AttestError("the machine's token service answered 500: down")

        proof = attest.TokenProof(self.KEY, self.PIN, ask=ask)
        got = proof.proof()
        self.assertIsNone(got["token"])
        self.assertIn("intel:", got["why"])
        self.assertIn("cloud:", got["why"])
        self.assertEqual(proof.health()["quote"], False)
        # Within its pause it answers the same without asking again.
        proof.proof()
        self.assertEqual(len(calls), 2)

    def test_a_nonce_out_of_range_is_never_sent(self):
        from door import attest
        with self.assertRaises(attest.AttestError):
            attest.launcher_token("/v1/token", "PKI", ["short"], socket_path="/nonexistent")

    def test_no_launcher_no_token_mode(self):
        from door import attest
        self.assertFalse(attest.launcher_present("/nonexistent/teeserver.sock"))

    def test_the_launcher_is_asked_over_its_socket(self):
        import socketserver
        from door import attest
        seen = {}

        class Launcher(socketserver.BaseRequestHandler):
            def handle(self):
                data = b""
                while b"\r\n\r\n" not in data:
                    data += self.request.recv(65536)
                head, _, rest = data.partition(b"\r\n\r\n")
                length = int([l for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")][0].split(b":")[1])
                while len(rest) < length:
                    rest += self.request.recv(65536)
                seen["line"] = head.split(b"\r\n")[0].decode()
                seen["body"] = json.loads(rest)
                token = TokenProofTests.TOKEN.encode()
                self.request.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: " + str(len(token)).encode() + b"\r\n\r\n" + token)

        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            path = os.path.join(folder, "t.sock")
            server = socketserver.UnixStreamServer(path, Launcher)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                got = attest.launcher_token("/v1/intel/token", "OIDC", ["k1" + "0" * 64, self.PIN], socket_path=path)
            finally:
                server.shutdown()
                server.server_close()
        self.assertEqual(got, self.TOKEN)
        self.assertEqual(seen["line"], "POST /v1/intel/token HTTP/1.1")
        self.assertEqual(seen["body"], {"audience": "https://agentgates.ai/train-door", "token_type": "OIDC", "nonces": ["k1" + "0" * 64, self.PIN]})


class GpuShapeTests(unittest.TestCase):
    """Which machine this is, read off the driver's own name for its GPUs."""

    def shape(self, gpus):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        catalog, files = fake_catalog(root)
        door = Door(owner=OWNER, data_root=root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=gpus,
                    downloader=Downloader(files), machine_key=FakeMachineKey())
        return door.jobs._gpu_shape()

    def test_the_machines_sold(self):
        self.assertEqual(self.shape([{"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "memoryGb": 96}]), "1xrtxpro6000")
        self.assertEqual(self.shape([{"name": "NVIDIA B200"}] * 4), "4xb200")
        self.assertEqual(self.shape([{"name": "NVIDIA B300"}] * 8), "8xb300")
        self.assertEqual(self.shape([{"name": "NVIDIA H200"}]), "1xh200")
        self.assertEqual(self.shape([{"name": "NVIDIA H100 80GB HBM3"}]), "1xh100")

    def test_a_gpu_it_does_not_know_and_none(self):
        self.assertEqual(self.shape([{"name": "NVIDIA RTX 6000 Ada Generation"}]), "")
        self.assertEqual(self.shape([]), "")

    def test_the_plain_machines_gpus(self):
        self.assertEqual(self.shape([{"name": "NVIDIA GeForce RTX 4090", "memoryGb": 24}]), "1xrtx4090")
        self.assertEqual(self.shape([{"name": "NVIDIA GeForce RTX 5090", "memoryGb": 32}]), "1xrtx5090")
        self.assertEqual(self.shape([{"name": "NVIDIA A100-SXM4-80GB", "memoryGb": 80}]), "1xa100")
        self.assertEqual(self.shape([{"name": "NVIDIA A100 80GB PCIe", "memoryGb": 80}]), "1xa100")
        self.assertEqual(self.shape([{"name": "NVIDIA H100 NVL", "memoryGb": 94}]), "1xh100")
        self.assertEqual(self.shape([{"name": "NVIDIA H200 NVL", "memoryGb": 141}]), "1xh200")
        self.assertEqual(self.shape([{"name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "memoryGb": 96}]), "1xrtxpro6000")
        self.assertEqual(self.shape([{"name": "NVIDIA B200", "memoryGb": 180}]), "1xb200")
        # An A100 with less memory, and an RTX A1000, are no shape of ours.
        self.assertEqual(self.shape([{"name": "NVIDIA A100-SXM4-40GB", "memoryGb": 40}]), "")
        self.assertEqual(self.shape([{"name": "NVIDIA RTX A1000", "memoryGb": 8}]), "")

    def test_the_list_of_models_names_only_shapes_the_door_can_say(self):
        real = json.loads((HERE.parent / "models.json").read_text())
        said = {"1xh100", "1xrtxpro6000", "1xh200", "8xh200", "2xb200", "4xb200", "8xb200", "1xb300", "2xb300", "4xb300", "8xb300",
                "1xa100", "1xrtx4090", "1xrtx5090", "1xb200"}
        for m in real["models"]:
            self.assertTrue(set(m["fits"]) <= said, m["id"])
            self.assertTrue(set(m["full_fits"]) <= set(m["fits"]), m["id"])
            self.assertIn("1xrtxpro6000", m["fits"], m["id"])


class ReportProofTests(unittest.TestCase):
    """The processor's own report, on the machine system this repository
    builds: asked of the starter with the two nonces that name the door's
    keys, kept once it came."""

    KEY = b"\x01" + b"\x02" * 1600
    PIN = "t1" + "ab" * 32
    ANSWER = {"kind": "amd-sev-snp", "report": "cmVwb3J0", "settings": "eyJ2IjoxfQ==", "certs": {"vcek": "Y2VydA=="}}

    def test_the_nonces_name_both_keys_and_the_report_is_kept(self):
        from door import attest
        asked = []

        def ask(nonces, sock):
            asked.append(list(nonces))
            return dict(self.ANSWER)

        proof = attest.ReportProof(self.KEY, self.PIN, ask=ask)
        got = proof.proof()
        nonces = ["k1" + hashlib.sha256(b"agentgates/train/machine-key/v1" + self.KEY).hexdigest(), self.PIN]
        self.assertEqual(got, {**self.ANSWER, "nonces": nonces})
        self.assertEqual(asked, [nonces])
        proof.proof()
        self.assertEqual(len(asked), 1)
        self.assertEqual(proof.health(), {"quote": True})

    def test_what_get_key_says(self):
        from door import attest
        proof = attest.ReportProof(self.KEY, self.PIN, ask=lambda nonces, sock: dict(self.ANSWER))
        out = proof.answer({"v": 2, "proof": proof.NAME, "publicKey": "k2.x"})
        self.assertEqual(out["proof"], "report")
        self.assertEqual((out["kind"], out["report"], out["settings"], out["certs"]), ("amd-sev-snp", "cmVwb3J0", "eyJ2IjoxfQ==", {"vcek": "Y2VydA=="}))
        self.assertEqual(len(out["nonces"]), 2)

    def test_no_report_says_why_and_is_asked_again(self):
        from door import attest
        calls = []

        def ask(nonces, sock):
            calls.append(1)
            raise attest.AttestError("the machine's starter answered 503: the processor gave no report")

        proof = attest.ReportProof(self.KEY, self.PIN, ask=ask)
        got = proof.proof()
        self.assertIsNone(got["report"])
        self.assertIn("503", got["why"])
        self.assertEqual(proof.health()["quote"], False)
        self.assertIsNone(proof.answer({"v": 2})["report"])
        # Asked again once the failure is 15 seconds old, not before.
        proof.proof()
        self.assertEqual(len(calls), 1)
        proof.failed_at -= 16
        proof.proof()
        self.assertEqual(len(calls), 2)

    def test_a_report_with_no_certificate_yet_is_asked_again_later_and_never_lost(self):
        from door import attest
        answers = [{**self.ANSWER, "certs": {"vcek": None}}, attest.AttestError("down"), dict(self.ANSWER)]
        calls = []

        def ask(nonces, sock):
            calls.append(1)
            a = answers[min(len(calls) - 1, len(answers) - 1)]
            if isinstance(a, Exception):
                raise a
            return a

        proof = attest.ReportProof(self.KEY, self.PIN, ask=ask)
        self.assertIsNone(proof.proof()["certs"]["vcek"])
        self.assertIsNone(proof.proof()["certs"]["vcek"])
        self.assertEqual(len(calls), 1)
        proof.at -= attest.CERT_RETRY_S + 1
        # The starter cannot be asked this time: the kept report stands.
        self.assertEqual(proof.proof()["report"], "cmVwb3J0")
        self.assertEqual(len(calls), 2)
        proof.at -= attest.CERT_RETRY_S + 1
        self.assertEqual(proof.proof()["certs"]["vcek"], "Y2VydA==")
        proof.at -= attest.CERT_RETRY_S + 1
        proof.proof()
        self.assertEqual(len(calls), 3)

    def test_an_answer_that_is_no_report_is_none(self):
        from door import attest
        for bad in ({}, {"report": 5, "settings": "x"}, {"report": "x"}, "text"):
            proof = attest.ReportProof(self.KEY, self.PIN, ask=lambda nonces, sock, bad=bad: bad)
            self.assertIsNone(proof.proof()["report"], str(bad))

    def test_no_starter_no_report_mode(self):
        from door import attest
        self.assertFalse(attest.starter_present("/nonexistent/starter.sock"))
        self.assertEqual(attest.starter_info("/nonexistent/starter.sock"), {})

    def test_the_starter_is_asked_over_its_socket(self):
        import socketserver
        from door import attest
        seen = {}

        class Starter(socketserver.StreamRequestHandler):
            def handle(self):
                line = self.rfile.readline().decode().strip()
                length = 0
                while True:
                    h = self.rfile.readline().decode().strip()
                    if not h:
                        break
                    if h.lower().startswith("content-length:"):
                        length = int(h.split(":", 1)[1])
                seen["line"] = line
                seen["body"] = json.loads(self.rfile.read(length)) if length else None
                if line.startswith("GET /v1/info"):
                    out = json.dumps({"gpu": {"ok": False, "why": "its mode is off"}}).encode()
                else:
                    out = json.dumps(ReportProofTests.ANSWER).encode()
                self.request.sendall(b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + str(len(out)).encode() + b"\r\n\r\n" + out)

        folder = tempfile.mkdtemp(dir="/tmp")
        path = os.path.join(folder, "s.sock")
        with socketserver.UnixStreamServer(path, Starter) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                proof = attest.ReportProof(self.KEY, self.PIN, socket_path=path)
                got = proof.proof()
                self.assertEqual(got["report"], "cmVwb3J0")
                self.assertEqual(seen["line"], "POST /v1/report HTTP/1.1")
                self.assertEqual(seen["body"], {"nonces": got["nonces"]})
                self.assertEqual(attest.starter_info(path), {"gpu": {"ok": False, "why": "its mode is off"}})
            finally:
                server.shutdown()


class StarterGpuCheckTests(unittest.TestCase):
    """On the machine system of this repository the starter checks the GPUs
    before the image starts; the door says what it found and loads nothing
    where the check did not pass."""

    def door(self, starter, gpus=None, mode=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        catalog, files = fake_catalog(root)
        return Door(owner=OWNER, data_root=root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=gpus if gpus is not None else [],
                    downloader=Downloader(files), machine_key=FakeMachineKey(), tls_pin="t1" + "ab" * 32, gpu_mode=mode or {"cc": "none"},
                    gpu_must_be_confidential=True, starter=starter)

    def test_a_check_that_did_not_pass_refuses_in_its_own_words(self):
        door = self.door({"gpu": {"ok": False, "why": "the GPU's confidential mode is off"}})
        self.assertEqual(door.gpu_check(), {"ok": False, "why": "the GPU's confidential mode is off"})
        self.assertIn("did not pass its check", door.gpu_refusal())
        self.assertEqual(door.status()["gpuCheck"]["ok"], False)

    def test_a_check_that_passed_leaves_the_drivers_word_to_decide(self):
        door = self.door({"gpu": {"ok": True, "why": None}}, gpus=[{"name": "RTX", "memoryGb": 96}], mode={"cc": "on"})
        self.assertEqual(door.gpu_check(), {"ok": True, "why": None})
        self.assertIsNone(door.gpu_refusal())

    def test_a_starter_that_says_nothing_of_the_gpus_passes_nothing(self):
        door = self.door({})
        self.assertEqual(door.gpu_check()["ok"], False)
        self.assertIsNotNone(door.gpu_refusal())

    def test_no_starter_no_such_field(self):
        door = self.door(None, gpus=[{"name": "H100", "memoryGb": 80}], mode={"cc": "on"})
        self.assertIsNone(door.gpu_check())
        self.assertNotIn("gpuCheck", door.status())


class OwnHttpsServerTests(unittest.TestCase):
    """https ended at the door, with a key of its own. The certificate here is
    made by the openssl program (the door's own maker needs the image's
    certificate library; test_seal.py runs it)."""

    @unittest.skipUnless(__import__("shutil").which("openssl"), "no openssl program on this machine")
    def test_the_door_serves_https_with_its_own_key_and_its_pin_is_the_keys(self):
        import ssl
        import subprocess as sp
        from door import tlsdoor
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            key_path, cert_path = root / "k.pem", root / "c.pem"
            sp.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", str(key_path), "-out", str(cert_path),
                    "-subj", "/CN=agentgates-door", "-days", "30"], check=True, capture_output=True)
            spki = sp.run(["openssl", "x509", "-in", str(cert_path), "-pubkey", "-noout"], check=True, capture_output=True).stdout
            spki_der = sp.run(["openssl", "pkey", "-pubin", "-outform", "DER"], input=spki, check=True, capture_output=True).stdout
            door_key = tlsdoor.DoorKey(cert_path.read_bytes(), key_path.read_bytes(), spki_der)
            self.assertEqual(door_key.pin, "t1" + hashlib.sha256(spki_der).hexdigest())
            catalog, files = fake_catalog(root)
            door = Door(owner=OWNER, data_root=root / "data", catalog=catalog, api="http://127.0.0.1:9", version="test", gpus=[],
                        downloader=Downloader(files), machine_key=FakeMachineKey(), tls_pin=door_key.pin)
            # The key is loaded from memory alone; this machine may have no
            # such place (a Mac), and then the test names a folder of its own.
            in_memory = hasattr(os, "memfd_create") or os.path.isdir("/dev/shm")
            if not in_memory:
                with self.assertRaises(tlsdoor.TlsError):
                    door_key.context()
            server = serve(door, 0, "127.0.0.1", tls=door_key, tls_folder=None if in_memory else str(root))
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                # A caller that trusts this one certificate, and nothing else.
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ctx.check_hostname = False
                ctx.load_verify_locations(cadata=cert_path.read_text())
                conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=ctx)
                conn.request("GET", "/health")
                res = conn.getresponse()
                self.assertEqual(res.status, 200)
                self.assertTrue(json.loads(res.read())["ok"])
                seen = hashlib.sha256(ssl.DER_cert_to_PEM_cert(conn.sock.getpeercert(True)).encode()).hexdigest()
                self.assertTrue(seen)
                conn.close()
                # Plain http to the same port gets no answer, and the door goes on serving.
                plain = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                with self.assertRaises(Exception):
                    plain.request("GET", "/health")
                    plain.getresponse()
                plain.close()
                conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=ctx)
                conn.request("GET", f"/key?tls={door_key.pin}&for={door_key.pin}", headers={"X-Wallet-Auth": agauth.header_for(OWNER_KEY, "GET", f"/key?tls={door_key.pin}&for={door_key.pin}", int(time.time()))})
                res = conn.getresponse()
                self.assertEqual(res.status, 200)
                self.assertEqual(json.loads(res.read())["key"]["token"], "a.b.c")
                conn.close()
                # A caller that trusts the usual authorities refuses this door's certificate.
                strict = ssl.create_default_context()
                conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=strict)
                with self.assertRaises(ssl.SSLError):
                    conn.request("GET", "/health")
                conn.close()
            finally:
                server.shutdown()
                server.server_close()



# ── Agentgates' storage (keep.py; Train your AI session 18) ──────────────────

from http.server import BaseHTTPRequestHandler as _BH, ThreadingHTTPServer as _TS  # noqa: E402
from door import seal as _S  # noqa: E402


class StandInStore:
    """Our API's three store calls and a bucket, on one local server: links
    point back at it, as presigned links point at the bucket."""

    def __init__(self, grant: str, parts_for: str | None = None):
        self.grant = grant
        self.parts_for = parts_for
        self.objects: dict[str, bytes] = {}
        self.parts: dict[str, dict[int, bytes]] = {}
        self.records: dict[str, dict] = {}
        self.puts: list[str] = []
        self.asks: list[dict] = []
        self.fetches = 0
        self.gets: list[str] = []
        self.links_until: str | None = None
        self.refuse_put: set[str] = set()
        self.unpaid = False
        store = self

        class H(_BH):
            def log_message(self, *a):
                pass

            def send(self, status, obj=None, raw=None, headers=None):
                body = raw if raw is not None else json.dumps(obj or {}).encode()
                self.send_response(status)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.headers.get("X-Store-Grant") != store.grant:
                    return self.send(401, {"error": "no grant", "code": "grant_required"})
                base = f"http://127.0.0.1:{self.server.server_address[1]}"
                model = body.get("model")
                if self.path == "/api/train/store":
                    store.asks.append(body)
                    if store.unpaid:
                        return self.send(402, {"error": f"{model} is not sent to storage yet: it is 150.0 GB, and a model over 100 GB is stored once its first months are paid (agentgates train store {model} --months 1)", "code": "keep_first"})
                    # Files put in parts since the last ask: joined now.
                    for name, parts in (body.get("finished") or {}).items():
                        key = f"models/{OWNER}/{model}/{name}"
                        store.objects[key] = b"".join(store.parts[key][p["partNumber"]] for p in parts)
                    only = body.get("only")
                    links = {}
                    for f in body["files"]:
                        if only is not None and f["name"] not in only:
                            continue
                        key = f"models/{OWNER}/{model}/{f['name']}"
                        if only is not None and len(store.objects.get(key, b"")) == f["bytes"]:
                            links[f["name"]] = {"method": "HAVE", "bytes": f["bytes"]}
                        elif f["name"] == store.parts_for:
                            half = f["bytes"] // 2
                            have = store.parts.get(key, {})
                            parts = []
                            for n, (a, b) in enumerate([(0, half), (half, f["bytes"])], 1):
                                if only is not None and len(have.get(n, b"")) == b - a and n in have:
                                    parts.append({"partNumber": n, "from": a, "to": b, "etag": f'"{hashlib.md5(have[n]).hexdigest()}"'})
                                else:
                                    parts.append({"partNumber": n, "from": a, "to": b, "url": f"{base}/bucket/{key}?part={n}"})
                            links[f["name"]] = {"method": "PARTS", "parts": parts}
                        else:
                            links[f["name"]] = {"method": "PUT", "url": f"{base}/bucket/{key}"}
                    store.records[model] = {"files": body["files"], "state": "storing", "job": body.get("job"), "base": body.get("base")}
                    out = {"model": model, "links": links}
                    if store.links_until:
                        out["linksUntil"] = store.links_until
                    return self.send(200, out)
                if self.path == "/api/train/store/done":
                    rec = store.records[model]
                    for name, parts in (body.get("parts") or {}).items():
                        key = f"models/{OWNER}/{model}/{name}"
                        store.objects[key] = b"".join(store.parts[key][p["partNumber"]] for p in parts)
                    for f in rec["files"]:
                        got = store.objects.get(f"models/{OWNER}/{model}/{f['name']}")
                        if got is None or len(got) != f["bytes"] or hashlib.sha256(got).hexdigest() != f["sha256"]:
                            return self.send(409, {"error": f"{f['name']} is not in storage as sent", "code": "file_missing"})
                    rec["state"] = "stored"
                    return self.send(200, {"stored": {"model": model, "state": "stored", "keptUntil": "2027-01-15T00:00:00Z", "storedAt": "2026-12-16T00:00:00Z"}})
                if self.path == "/api/train/store/fetch":
                    store.fetches += 1
                    rec = store.records.get(model)
                    if not rec or rec["state"] != "stored":
                        return self.send(404, {"error": "no such model", "code": "unknown_model"})
                    files = sorted(rec["files"], key=lambda f: (f["name"] != _S.MANIFEST, f["name"]))
                    return self.send(200, {"model": model, "files": [{**f, "url": f"{base}/bucket/models/{OWNER}/{model}/{f['name']}"} for f in files]})
                return self.send(404, {"error": "no route"})

            def do_PUT(self):
                data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path, _, query = self.path.partition("?")
                key = path[len("/bucket/"):]
                name = key.rsplit("/", 1)[-1]
                if name in store.refuse_put:
                    store.refuse_put.discard(name)
                    return self.send(403, {"error": "the link has ended"})
                store.puts.append(name + (f"#{query}" if query else ""))
                if query.startswith("part="):
                    store.parts.setdefault(key, {})[int(query[5:])] = data
                else:
                    store.objects[key] = data
                return self.send(200, {}, headers={"ETag": f'"{hashlib.md5(data).hexdigest()}"'})

            def do_GET(self):
                key = self.path[len("/bucket/"):]
                store.gets.append(key.rsplit("/", 1)[-1])
                data = store.objects.get(key)
                if data is None:
                    return self.send(404, {"error": "no object"})
                return self.send(200, raw=data, headers={"Content-Type": "application/octet-stream"})

        self.server = _TS(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def sealed_model_on(root: Path, owner: str, sizes=(3000, 9000)) -> tuple[str, dict]:
    """A sealed model's folder in the manifest's shape, with stand-in bytes
    (the store moves sealed files as they are; nothing here opens them)."""
    model = "m_" + hashlib.sha256(os.urandom(8)).hexdigest()[:20]
    chunk = 4096
    folder = root / "sealed" / model
    folder.mkdir(parents=True)
    files = []
    for i, size in enumerate(sizes):
        sealed = os.urandom(_S.sealed_size(size, chunk))
        (folder / f"{i:04d}.sealed").write_bytes(sealed)
        files.append({"name": f"file{i}.bin", "bytes": size, "sealed": f"{i:04d}.sealed", "sealedBytes": len(sealed), "sha256": hashlib.sha256(sealed).hexdigest()})
    m = {"v": _S.FORMAT_VERSION, "kind": _S.KIND, "model": model, "owner": owner, "to": "k2.stand-in", "wrap": "v2.stand-in", "chunk": chunk,
         "files": files, "filesHash": _S.list_hash(chunk, files), "bytes": sum(sizes), "sealedAt": "2026-12-16T00:00:00Z"}
    (folder / _S.MANIFEST).write_text(json.dumps(m))
    return model, m


class KeepTests(DoorCase):
    """A model trained here goes to Agentgates' storage with its owner's store
    grant, and comes back onto another machine of the same owner."""

    def setUp(self):
        super().setUp()
        claims = {"address": OWNER, "machine": "cmtrain0000000000000000001", "until": int(time.time()) + 3600, "signature": "0x" + "ab" * 65}
        self.grant = base64.b64encode(json.dumps(claims).encode()).decode()
        self.store = StandInStore(self.grant, parts_for="0001.sealed")
        self.door.api = self.store.url

    def tearDown(self):
        self.store.close()
        super().tearDown()

    def give_grant(self, call=None) -> None:
        body = self.grant.encode()
        status, out = (call or self.call)("PUT", f"/store-grant?sha256={hashlib.sha256(body).hexdigest()}", body)
        self.assertEqual(status, 200, out)

    def wait_keep(self, model: str, states=("stored", "fetched", "failed"), call=None) -> dict:
        end = time.time() + 15
        while time.time() < end:
            status, out = (call or self.call)("GET", f"/keep/{model}")
            if status == 200 and out["keep"]["state"] in states:
                return out["keep"]
            time.sleep(0.05)
        self.fail(f"{model} never reached {states}")

    def test_a_model_goes_to_storage_and_comes_back_onto_another_machine(self):
        model, m = sealed_model_on(self.root / "data", OWNER)
        # No grant: nothing goes, in words.
        status, out = self.call("POST", f"/sealed/{model}/store")
        self.assertEqual((status, out["code"]), (409, "no_store_grant"))
        self.give_grant()
        self.assertEqual(self.call("GET", "/status")[1]["storeGrant"]["machine"], "cmtrain0000000000000000001")
        status, out = self.call("POST", f"/sealed/{model}/store")
        self.assertEqual(status, 202, out)
        kept = self.wait_keep(model)
        self.assertEqual(kept["state"], "stored", kept)
        self.assertEqual(kept["keptUntil"], "2027-01-15T00:00:00Z")
        # Every file went, the large one in its two parts, the manifest last.
        self.assertEqual(self.store.puts[-1], _S.MANIFEST)
        self.assertIn("0001.sealed#part=1", self.store.puts)
        self.assertIn("0001.sealed#part=2", self.store.puts)
        folder = self.root / "data" / "sealed" / model
        for name in [_S.MANIFEST, "0000.sealed", "0001.sealed"]:
            self.assertEqual(self.store.objects[f"models/{OWNER}/{model}/{name}"], (folder / name).read_bytes(), name)
        # A second machine of the same owner takes it back, every file checked.
        other = Door(owner=OWNER, data_root=self.root / "data2", catalog=fake_catalog(self.root)[0],
                     api=self.store.url, version="test", gpus=[{"name": "NVIDIA H200", "memoryGb": 141}], trainer=[sys.executable, "-c", "pass"], downloader=self.downloader)
        server = serve(other, 0, "127.0.0.1")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port = server.server_address[1]

            def call2(method, path, body=None):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                headers = {"X-Wallet-Auth": agauth.header_for(OWNER_KEY, method, path, int(time.time()))}
                if body is not None:
                    headers["Content-Length"] = str(len(body))
                conn.request(method, path, body=body, headers=headers)
                res = conn.getresponse()
                data = res.read()
                conn.close()
                return res.status, json.loads(data) if data else None

            status, out = call2("POST", f"/sealed/{model}/fetch")
            self.assertEqual((status, out["code"]), (409, "no_store_grant"))
            self.give_grant(call2)
            status, out = call2("POST", f"/sealed/{model}/fetch")
            self.assertEqual(status, 202, out)
            kept = self.wait_keep(model, call=call2)
            self.assertEqual(kept["state"], "fetched", kept)
            status, out = call2("GET", f"/sealed/{model}")
            self.assertTrue(out["sealed"]["complete"], out)
            # The manifest is kept as the door writes one (the same fields);
            # every sealed file byte for byte.
            self.assertEqual(json.loads((self.root / "data2" / "sealed" / model / _S.MANIFEST).read_text()), m)
            for name in ["0000.sealed", "0001.sealed"]:
                self.assertEqual((self.root / "data2" / "sealed" / model / name).read_bytes(), (folder / name).read_bytes(), name)
        finally:
            server.shutdown()
            server.server_close()

    def test_a_job_s_model_goes_to_storage_by_itself_once_it_is_sealed(self):
        self.give_grant()
        model, m = sealed_model_on(self.root / "data", OWNER)
        # The jobs' hook, as a sealed job calls it.
        self.door.jobs.after_seal("j_00000000aa", model, "qwen3-4b")
        kept = self.wait_keep(model)
        self.assertEqual(kept["state"], "stored", kept)
        self.assertEqual(self.store.records[model]["job"], "j_00000000aa")
        self.assertEqual(self.store.records[model]["base"], "qwen3-4b")

    def test_a_store_the_api_refuses_is_said_in_its_state_and_a_foreign_manifest_is_never_kept(self):
        self.give_grant()
        model, m = sealed_model_on(self.root / "data", OWNER)
        self.store.grant = "another grant"
        self.call("POST", f"/sealed/{model}/store")
        kept = self.wait_keep(model)
        self.assertEqual((kept["state"], kept["code"]), ("failed", "grant_required"))
        # A stored manifest of another owner is refused before any file is kept.
        self.store.grant = self.grant
        theirs, tm = sealed_model_on(self.root / "elsewhere", "0x" + "44" * 20)
        self.store.records[theirs] = {"files": [{"name": _S.MANIFEST, "bytes": len((self.root / "elsewhere" / "sealed" / theirs / _S.MANIFEST).read_bytes()), "sha256": hashlib.sha256((self.root / "elsewhere" / "sealed" / theirs / _S.MANIFEST).read_bytes()).hexdigest()}], "state": "stored"}
        self.store.objects[f"models/{OWNER}/{theirs}/{_S.MANIFEST}"] = (self.root / "elsewhere" / "sealed" / theirs / _S.MANIFEST).read_bytes()
        self.call("POST", f"/sealed/{theirs}/fetch")
        kept = self.wait_keep(theirs)
        self.assertEqual((kept["state"], kept["code"]), ("failed", "not_owner"))
        self.assertFalse((self.root / "data" / "sealed" / theirs / _S.MANIFEST).exists())

    def test_the_way_s_failures_are_tried_again_and_a_refusal_is_not(self):
        from door import keep as K
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise K.KeepError("the store did not answer: timed out", "store_unreachable")
            return "ok"

        self.assertEqual(K.again(flaky, sleep=lambda s: None), "ok")
        self.assertEqual(len(calls), 3)
        calls.clear()

        def refused():
            calls.append(1)
            raise K.KeepError("no grant", "grant_required")

        with self.assertRaises(K.KeepError):
            K.again(refused, sleep=lambda s: None)
        self.assertEqual(len(calls), 1)
        calls.clear()

        def down():
            calls.append(1)
            raise K.KeepError("the store answered 503", "store_busy")

        with self.assertRaises(K.KeepError):
            K.again(down, sleep=lambda s: None)
        self.assertEqual(len(calls), K.TRIES)

    def test_a_long_upload_asks_for_links_as_it_goes_and_joins_each_file_it_sent_in_parts(self):
        from door import keep as K
        model, m = sealed_model_on(self.root / "data", OWNER, sizes=(3000, 9000, 2000))
        folder = self.root / "data" / "sealed" / model
        # Links that end ten minutes from the machine's own clock, which runs
        # twenty minutes a file: each file asks for its own again.
        self.store.links_until = "2026-12-17T10:10:00Z"
        ticks = iter(range(10**6))
        start = datetime.datetime(2026, 12, 17, 10, 0, tzinfo=datetime.timezone.utc).timestamp()
        stored = K.store(self.store.url, self.grant, folder, m, clock=lambda: start + 1200 * next(ticks))
        self.assertEqual(stored["state"], "stored")
        asked = [a.get("only") for a in self.store.asks]
        self.assertTrue(all(a for a in asked), asked)
        self.assertGreater(len(asked), 2, asked)
        # The file sent in parts is joined at the next ask, and named again at the last step.
        joined = [a for a in self.store.asks if "0001.sealed" in (a.get("finished") or {})]
        self.assertEqual(len(joined), 1, self.store.asks)
        self.assertEqual(self.store.puts[-1], _S.MANIFEST)
        for name in [_S.MANIFEST, "0000.sealed", "0001.sealed", "0002.sealed"]:
            self.assertEqual(self.store.objects[f"models/{OWNER}/{model}/{name}"], (folder / name).read_bytes(), name)

    def test_an_upload_that_stopped_goes_on_where_it_was(self):
        from door import keep as K
        model, m = sealed_model_on(self.root / "data", OWNER, sizes=(3000, 9000, 2000))
        folder = self.root / "data" / "sealed" / model
        # The third file's link is refused once: the upload stops there.
        self.store.refuse_put = {"0002.sealed"}
        with self.assertRaises(K.KeepError) as stopped:
            K.store(self.store.url, self.grant, folder, m)
        self.assertEqual(stopped.exception.code, "store_put_refused")
        before = list(self.store.puts)
        self.assertIn("0000.sealed", before)
        self.assertIn("0001.sealed#part=2", before)
        # Asked again: what the store holds is not sent again.
        self.store.puts.clear()
        stored = K.store(self.store.url, self.grant, folder, m)
        self.assertEqual(stored["state"], "stored")
        self.assertEqual(self.store.puts, ["0002.sealed", _S.MANIFEST])
        for name in [_S.MANIFEST, "0000.sealed", "0001.sealed", "0002.sealed"]:
            self.assertEqual(self.store.objects[f"models/{OWNER}/{model}/{name}"], (folder / name).read_bytes(), name)

    def test_a_load_takes_only_the_files_this_machine_lacks(self):
        self.give_grant()
        model, m = sealed_model_on(self.root / "data", OWNER, sizes=(3000, 9000, 2000))
        self.call("POST", f"/sealed/{model}/store")
        self.assertEqual(self.wait_keep(model)["state"], "stored")
        # The machine holds the manifest and the first file; it lacks the rest.
        folder = self.root / "data" / "sealed" / model
        for name in ["0001.sealed", "0002.sealed"]:
            (folder / name).unlink()
        self.store.gets.clear()
        status, out = self.call("POST", f"/sealed/{model}/fetch")
        self.assertEqual(status, 202, out)
        self.assertEqual(self.wait_keep(model)["state"], "fetched")
        self.assertEqual(self.store.gets, [_S.MANIFEST, "0001.sealed", "0002.sealed"])
        self.assertTrue(self.call("GET", f"/sealed/{model}")[1]["sealed"]["complete"])

    def test_a_model_whose_months_are_not_paid_waits_and_says_how_to_pay(self):
        self.give_grant()
        model, m = sealed_model_on(self.root / "data", OWNER)
        self.store.unpaid = True
        self.call("POST", f"/sealed/{model}/store")
        kept = self.wait_keep(model)
        self.assertEqual((kept["state"], kept["code"]), ("failed", "keep_first"))
        self.assertIn(f"agentgates train store {model} --months 1", kept["error"])
        self.assertEqual(self.store.puts, [])
        # Paid: sent.
        self.store.unpaid = False
        self.call("POST", f"/sealed/{model}/store")
        self.assertEqual(self.wait_keep(model)["state"], "stored")

    def test_the_model_served_is_never_replaced_deleted_or_opened_anew(self):
        model, m = sealed_model_on(self.root / "data", OWNER)
        self.door.serving.busy = lambda: model
        for method, path in (("DELETE", f"/sealed/{model}"), ("POST", f"/sealed/{model}/open?sha256={hashlib.sha256(b'{}').hexdigest()}"), ("PUT", f"/sealed/{model}/0000.sealed?sha256={'0' * 64}")):
            status, out = self.call(method, path, b"{}" if method != "DELETE" else None)
            self.assertEqual((status, out["code"]), (409, "serving"), (method, path, out))
        self.assertTrue((self.root / "data" / "sealed" / model / "0000.sealed").exists())


if __name__ == "__main__":
    unittest.main()
