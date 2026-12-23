"""The build's check, inside the built image, on CPU: the door started for a
test owner, then every preset (imitate, prefer, reward) trained for two steps
on a tiny model of each architecture the catalog lists, and the owner's own
code run once. Every call is signed and sent over HTTP, as the CLI sends it.
The tiny models are fetched by the door itself and checked against their
hashes, the way a machine fetches a listed model.

Chats with tools, on each architecture: an imitate job on an agent's kept
turns (its messages, its tools, its calls), each answer one example written
by the model's own chat template; and each listed model's own template
writes such an example whose prompt is the prompt it is served with and
whose answer the door reads back as the same call.

Serving, on each architecture: the trained adapter served on its base and
asked a chat with a swarm's tools, as itself and as its base with the adapter
off, while a job waits its turn; each listed model's own chat template
writes a call that the door reads back as the same call.

Then sealed weights, on each architecture: a job sealed to the owner's key
when it is done, its sealed files read back by the owner, sent to a second
machine of the same owner, opened there with the owner's grant for that
machine's key, trained on from where it ended, and served from the
machine's memory. A third machine of the same owner, given the second one's
grant, opens nothing; a machine of another owner takes none of it.

On top of a model trained in full, on each architecture: every weight
trained, that model opened on a second machine with the owner's grant, an
adapter trained on top of it there, sealed and opened again: it holds that
model's weights, value for value as a machine reads them at 16 bits (and not
the base's), is served on them with that model deleted, answers as that model
with its adapter off and as no base model, is served to renters, and a job
goes on from it on the same weights.

A caller that leaves: the serving process's stop ends a real answer at the
word it comes, and a chat whose caller ends its connection through the door
while the model answers is stopped, and the model goes on serving.

    python3 /opt/train/smoke/smoke.py
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/opt/train")
# The build has no GPU: the door and the trainer are told it may train on CPU.
os.environ["AGENTGATES_ALLOW_CPU"] = "1"

from door import agauth  # noqa: E402
from door import seal as S  # noqa: E402
from door import toolcalls as T  # noqa: E402
from door.server import Door, serve  # noqa: E402

HUB = "https://huggingface.co"
# A tiny model of each architecture models.json lists, made by the trainer's
# own makers for their tests.
TINY = {
    "Qwen3ForCausalLM": "trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507",
    "Qwen3MoeForCausalLM": "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
    "Qwen3_5ForConditionalGeneration": "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8",
    "Qwen3_5MoeForConditionalGeneration": "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
    "Qwen4MoeForConditionalGeneration": "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
}
KEY = int("5a" * 32, 16)
SETTINGS = {"max_steps": 2, "batch_size": 2, "grad_accum": 1, "max_length": 256, "lora_r": 4, "lora_alpha": 8,
            "generations": 2, "max_completion_length": 16, "seed": 7}
# A swarm trader's turn, as the CLI's swarm sends it to a served model.
TOOLS = [
    {"type": "function", "function": {"name": "wait", "description": "Nothing to do now; say why in a few words.",
                                      "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
    {"type": "function", "function": {"name": "open_position", "description": "Open a position in one of your markets, with a stop loss.",
                                      "parameters": {"type": "object", "properties": {"market": {"type": "string"}, "side": {"type": "string", "enum": ["long", "short"]},
                                                                                      "margin_usd": {"type": "number"}, "leverage": {"type": "integer"}, "stop_loss": {"type": "number"},
                                                                                      "reason": {"type": "string"}}, "required": ["market", "side", "margin_usd", "leverage", "stop_loss", "reason"]}}},
]
CHAT = [{"role": "system", "content": "You are momo, a trader: you alone trade BTC in this swarm."},
        {"role": "user", "content": "BTC moved 2% in the last hour and funding is high. Decide with your tools."}]


# An agent's kept turn as a row to imitate: what it read, its tools, its
# call (its arguments as the CLI keeps them, a JSON string), what the runner
# answered, and its last words.
CALL = {"market": "BTC", "side": "short", "margin_usd": 20.5, "leverage": 3, "stop_loss": 101250.5, "reason": "The figure came hot.\nFunding is crowded."}
TURN = {
    "messages": CHAT + [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "open_position", "arguments": json.dumps(CALL)}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "opened BTC short 20.5 USD at 3x, stop 101250.5"},
        {"role": "assistant", "content": "Short BTC, stop above the high."},
    ],
    "tools": TOOLS,
}


def hub(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "agentgates-train-smoke"}), timeout=60) as r:
        return json.loads(r.read())


def tiny_catalog(folder: Path) -> Path:
    listed = json.loads(Path("/opt/train/models.json").read_text())
    archs = sorted({m["architecture"] for m in listed["models"]})
    missing = [a for a in archs if a not in TINY]
    if missing:
        raise SystemExit(f"no tiny model to check {missing}: add one to TINY")
    models = []
    for arch in archs:
        repo = TINY[arch]
        info = hub(f"{HUB}/api/models/{repo}?blobs=true")
        files = []
        for s in info["siblings"]:
            name = s["rfilename"]
            if name.endswith((".md", ".gitattributes")) or "/" in name:
                continue
            lfs = s.get("lfs") or {}
            f = {"name": name, "size": s.get("size", lfs.get("size"))}
            f.update({"sha256": lfs["sha256"]} if lfs.get("sha256") else {"blob": s["blobId"]})
            files.append(f)
        models.append({
            "id": arch.lower(), "name": arch, "maker": "test", "repo": repo, "revision": info["sha"],
            "license": {"spdx": "Apache-2.0", "file": "-", "sha256": "-"}, "architecture": arch,
            "params": 0, "bytes": sum(f["size"] for f in files), "fits": ["1xh200"], "full_fits": ["1xh200"], "about": "",
            "files": files,
        })
    path = folder / "tiny-models.json"
    path.write_text(json.dumps({"version": "smoke", "weights_url": listed["weights_url"], "models": models}))
    return path


class Client:
    def __init__(self, port: int, key: int = KEY):
        self.port = port
        self.key = key

    def raw(self, method: str, path: str):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        conn.request(method, path, headers={"X-Wallet-Auth": agauth.header_for(self.key, method, path, int(time.time()))})
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return res.status, data

    def call(self, method: str, path: str, body: bytes | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        headers = {"X-Wallet-Auth": agauth.header_for(self.key, method, path, int(time.time()))}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn.request(method, path, body=body, headers=headers)
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return res.status, json.loads(data) if data else None

    def put(self, name: str, data: bytes):
        return self.call("PUT", f"/files/{name}?sha256={hashlib.sha256(data).hexdigest()}", data)

    def post(self, path: str, obj):
        body = json.dumps(obj).encode()
        return self.call("POST", f"{path}?sha256={hashlib.sha256(body).hexdigest()}", body)


def lines(rows) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def data_for() -> dict[str, bytes]:
    asks = [f"BTC moved {p}% in the last hour and funding is {f}. What do you do for the next hour?" for p, f in
            [(2, "high"), (-1, "low"), (0.5, "flat"), (-3, "high"), (1.2, "low"), (-0.4, "flat"), (4, "high"), (-2, "low")]]
    # Half of each goal's rows are text, half chats: every row is trained as
    # the chat it is served (session 23), and a job takes both.
    imitate = [{"messages": [{"role": "user", "content": a}, {"role": "assistant", "content": "Funding says the crowd is long. ANSWER: flat"}]} if i % 2 else
               {"prompt": a, "completion": "Funding says the crowd is long. ANSWER: flat"} for i, a in enumerate(asks)]
    prefer = [{"prompt": [{"role": "user", "content": a}],
               "chosen": [{"role": "assistant", "content": "Wait for the close, the move is crowded. ANSWER: flat"}],
               "rejected": [{"role": "assistant", "content": "Buy everything now. ANSWER: long"}]} if i % 2 else
              {"prompt": a, "chosen": "Wait for the close, the move is crowded. ANSWER: flat", "rejected": "Buy everything now. ANSWER: long"}
              for i, a in enumerate(asks)]
    reward = [{"prompt": [{"role": "user", "content": a}] if i % 2 else a, "outcomes": {"long": 0.8, "short": -0.6, "flat": 0.0}} for i, a in enumerate(asks)]
    turns = [TURN] * 6 + [{"messages": [{"role": "user", "content": asks[0]}, {"role": "assistant", "content": "Wait for the close."}]}] * 2
    return {"imitate.jsonl": lines(imitate), "prefer.jsonl": lines(prefer), "reward.jsonl": lines(reward), "turns.jsonl": lines(turns)}


def wait(client: Client, job_id: str, timeout: float = 900) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        _, body = client.call("GET", f"/jobs/{job_id}")
        if body["job"]["state"] in ("done", "failed", "stopped"):
            return body["job"]
        time.sleep(2)
    raise SystemExit(f"{job_id} did not end in {timeout} s")


def listed_models_load(work: Path) -> list[str]:
    """Each listed model's own tokenizer, processor, config and chat
    template, fetched at its pinned revision and checked against their
    hashes, loaded the way the trainer loads them: no code from the
    repository. The weights are not fetched."""
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer
    from door.models import file_holds

    listed = json.loads(Path("/opt/train/models.json").read_text())
    failures = []
    for m in listed["models"]:
        folder = work / "listed" / m["id"]
        small = [f for f in m["files"] if not f["name"].endswith(".safetensors") and f["size"] < 64 << 20]
        try:
            for f in small:
                dest = folder / f["name"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                url = listed["weights_url"].format(repo=m["repo"], revision=m["revision"], name=f["name"])
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "agentgates-train-smoke"}), timeout=120) as r:
                    dest.write_bytes(r.read())
                if not file_holds(dest, f):
                    raise RuntimeError(f"{f['name']} does not match its hash")
            AutoConfig.from_pretrained(folder, trust_remote_code=False)
            tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
            text = tok.apply_chat_template([{"role": "user", "content": "BTC moved 2% in the hour. ANSWER: long | short | flat"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if not isinstance(text, str) or "BTC moved" not in text:
                raise RuntimeError("its chat template wrote no prompt")
            trip = template_round_trip(tok)
            if trip:
                raise RuntimeError(f"a tool call through its own chat template: {trip}")
            # The form the serving process finds from its template when it
            # loads the model: every listed model writes Qwen's.
            reader = T.reader_for(tok, T.template_render(tok), {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")})
            if reader.form != "qwen":
                raise RuntimeError(f"the serving process would read its calls in the form {reader.form}: {reader.words}")
            trip = tool_rows_round_trip(str(folder))
            if trip:
                raise RuntimeError(f"a kept turn as rows to train on: {trip}")
            trip = engine_reads_the_same(tok, folder, work)
            if trip:
                raise RuntimeError(f"the inference engine's own Python: {trip}")
            names = {f["name"] for f in m["files"]}
            if names & {"processor_config.json", "preprocessor_config.json"}:
                AutoProcessor.from_pretrained(folder, trust_remote_code=False)
            print(f"{m['id']:40} tokenizer, config, template{' and processor' if names & {'processor_config.json', 'preprocessor_config.json'} else ''} load; a tool call reads back through its template; a kept turn's examples read as the model is served, their calls read back")
        except Exception as err:  # noqa: BLE001
            failures.append(f"{m['id']}: {type(err).__name__}: {str(err)[:400]}")
    return failures


ENGINE_TOKENS = r'''
import json, sys
sys.path.insert(0, "/opt/train")
from transformers import AutoTokenizer
from door import toolcalls as T
folder, chat = sys.argv[1], json.load(open(sys.argv[2]))
tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
# The door's one writer, as server/engine.py writes a chat (how this
# template is given a call's arguments is found here, in this Python).
text = T.template_render(tok)(chat["messages"], chat["tools"], True, False)
print(json.dumps(tok(text, add_special_tokens=False)["input_ids"]))
'''


def engine_reads_the_same(tok, folder: Path, work: Path) -> str | None:
    """The inference engine's own Python (its own transformers) writes a
    swarm's turn for this model in exactly the tokens the trainer's Python
    writes it in: what the model was trained on is what it is served.
    None when it holds, or where the image has no engine."""
    engine = Path("/opt/engine/bin/python3")
    if not engine.is_file():
        return None
    chat = {"messages": TURN["messages"][:4], "tools": TOOLS}
    (work / "engine-chat.json").write_text(json.dumps(chat))
    (work / "engine-tokens.py").write_text(ENGINE_TOKENS)
    text = tok.apply_chat_template(T.template_messages(chat["messages"]), tools=TOOLS, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    mine = tok(text, add_special_tokens=False)["input_ids"]
    got = subprocess.run([str(engine), "-I", str(work / "engine-tokens.py"), str(folder), str(work / "engine-chat.json")], capture_output=True, text=True, timeout=300)
    if got.returncode != 0:
        return f"it did not write the turn: {got.stderr.strip()[-300:]}"
    theirs = json.loads(got.stdout.strip().splitlines()[-1])
    if theirs != list(mine):
        at = next((i for i, (a, b) in enumerate(zip(theirs, mine)) if a != b), min(len(theirs), len(mine)))
        return f"it writes the turn in other tokens ({len(theirs)} against {len(mine)}, first apart at {at})"
    return None


def template_round_trip(tok) -> str | None:
    """The model's own chat template writes an earlier call of the swarm's
    (its arguments as the CLI sends them, a JSON string), and the door's
    reader reads that text back as the same call: what the model learned to
    write is what the door reads. None when it holds."""
    args = {"market": "BTC", "side": "short", "margin_usd": 20.5, "leverage": 3, "stop_loss": 101250.5, "reason": "The figure came hot.\nFunding is crowded."}
    messages = CHAT + [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "open_position", "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "opened BTC short"},
        {"role": "user", "content": "An hour later: decide again."},
    ]
    text = tok.apply_chat_template(T.template_messages(messages), tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if "open_position" not in text.split("<|im_start|>assistant", 1)[0]:
        return "its prompt does not list the tools"
    start = text.index("<|im_start|>assistant") + len("<|im_start|>assistant")
    written = text[start:text.index("<|im_end|>", start)]
    read = T.read_answer(written, TOOLS)
    calls = read["tool_calls"]
    if len(calls) != 1 or calls[0]["function"]["name"] != "open_position":
        return f"the reader found {len(calls)} calls in {written!r}"
    got = json.loads(calls[0]["function"]["arguments"])
    return None if got == args else f"the call read back as {got}, written as {written!r}"


def tool_rows_round_trip(folder: str) -> str | None:
    """The trainer's own writer on a kept turn, with this model's template:
    each answer one example; what it reads is the prompt the serving process
    writes for the same chat, and what it learns to write is read back by the
    door as the same call. None when it holds."""
    import importlib.util

    from door import rows as R

    # The trainer's own file, by its path: no other package of that name.
    spec = importlib.util.spec_from_file_location("agentgates_trainer_run", "/opt/train/trainer/run.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    tok, render = trainer.chat_writer(folder)
    examples = R.chat_examples([TURN], render)
    if len(examples) != 2:
        return f"{len(examples)} examples from a turn of two answers"
    first, second = examples
    served = tok.apply_chat_template(T.template_messages(TURN["messages"][:2]), tools=TOOLS, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    if first["prompt"] != served:
        return "the first prompt is not the prompt the model is served with"
    served = tok.apply_chat_template(T.template_messages(TURN["messages"][:4]), tools=TOOLS, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    if second["prompt"] != served:
        return "the second prompt is not the prompt the model is served with"
    if "opened BTC short" not in second["prompt"]:
        return "the second prompt does not hold what the runner answered"
    end = "<|im_end|>"
    if not first["completion"].endswith(end) or not second["completion"].endswith(end):
        return f"an answer does not end where the model's turn ends: {first['completion'][-40:]!r}"
    read = T.read_answer(first["completion"][: -len(end)], TOOLS, served.rstrip().endswith(T.THINK_OPEN))
    calls = read["tool_calls"]
    if len(calls) != 1 or calls[0]["function"]["name"] != "open_position":
        return f"the door read {len(calls)} calls in {first['completion']!r}"
    got = json.loads(calls[0]["function"]["arguments"])
    if got != CALL:
        return f"the call read back as {got}, written as {first['completion']!r}"
    if "Short BTC, stop above the high." not in second["completion"]:
        return f"the last words are not in the second answer: {second['completion']!r}"
    ids = tok(first["prompt"] + first["completion"], add_special_tokens=False)["input_ids"]
    if tok.convert_tokens_to_ids(end) != ids[-1]:
        return "the answer's end is not one token of this tokenizer"
    return None


def wait_serving(client: Client, timeout: float = 900) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        _, body = client.call("GET", "/serve")
        s = body["serving"]
        if s and s["state"] in ("ready", "failed", "stopped"):
            return s
        time.sleep(1)
    raise SystemExit(f"serving did not get ready in {timeout} s")


def serve_and_ask(client: Client, what: str, base: str | None, job_base: str | None = None) -> tuple[bool, str]:
    """Serves `what`, asks it a swarm's turn (and its base, for an adapter:
    the model it answers as with its adapter off), and stops it. `job_base`:
    the base model a job names, where that is another. (it held, the line
    said)."""
    t = time.time()
    status, body = client.post("/serve", {"model": what})
    if status != 202:
        return False, f"serve refused {status} {body}"
    s = wait_serving(client)
    if s["state"] != "ready":
        logs = client.call("GET", "/serve/logs?from=-4000&max=4000")[1]["text"]
        return False, f"not ready: {s}\n{logs}"
    status, a = client.post("/v1/chat/completions", {"messages": CHAT, "tools": TOOLS, "max_tokens": 24, "temperature": 0})
    if status != 200:
        client.call("DELETE", "/serve")
        return False, f"the chat answered {status} {a}"
    words = f"{a['usage']['prompt_tokens']} tokens in, {a['usage']['completion_tokens']} out, {a['choices'][0]['finish_reason']}"
    ok = a["usage"]["completion_tokens"] > 0 and a["choices"][0]["finish_reason"] in ("stop", "length", "tool_calls") and a["model"] == what
    if base:
        status, b = client.post("/v1/chat/completions", {"model": base, "messages": CHAT, "tools": TOOLS, "max_tokens": 8, "temperature": 0})
        ok = ok and status == 200 and b["model"] == base
        words += f"; as its base {status}"
    status, body = client.post("/jobs", {"goal": "imitate", "base": job_base or base or what, "data": ["imitate.jsonl"], "settings": SETTINGS})
    ok = ok and status == 409 and body.get("code") == "serving"
    words += f"; a job waited its turn: {status}"
    status, body = client.call("DELETE", "/serve")
    ok = ok and status == 200 and body["serving"]["state"] == "stopped"
    return ok, f"{words}; {round(time.time() - t)} s"


def stops_when_its_caller_leaves(door: Door, client: Client, model: str, results: list[str], failures: list[str]) -> None:
    """Train your AI session 14, on the real serving process and a real tiny
    model: generate stops at the word after the door says the caller left,
    and a chat whose caller ends its connection through the door is stopped
    there while the model answers, and the model goes on serving."""
    import importlib.util

    loader = importlib.util.spec_from_file_location("serve_worker", "/opt/train/server/serve.py")
    worker = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(worker)
    path = str(door.models.dir_of(model))
    served = worker.Served({"model": model, "method": "base", "path": path, "base": {"id": model, "path": path}, "thinking": False, "gpus": 0})
    asked = []

    def stopped() -> bool:
        asked.append(1)
        return len(asked) > 5

    try:
        a = served.answer({"messages": CHAT, "max_tokens": 64, "temperature": 0}, stopped)
        failures.append(f"{model}: a stop after five words did not stop the answer ({a['usage']}, asked {len(asked)} times)")
        words = "NOT stopped"
    except worker.Cancelled:
        words = f"stopped at the word the stop came, asked {len(asked)} times"
        if len(asked) < 6:
            failures.append(f"{model}: the stop was asked {len(asked)} times, fewer than once a word")
    a = served.answer({"messages": CHAT, "max_tokens": 8, "temperature": 0}, lambda: False)
    if a["usage"]["completion_tokens"] < 1:
        failures.append(f"{model}: with no stop the answer wrote nothing: {a}")
    del served
    results.append(f"{model:40} a stop in generate: {words}; with none, {a['usage']['completion_tokens']} words")

    # Through the door: a caller that ends its connection while the model answers.
    t = time.time()
    status, body = client.post("/serve", {"model": model})
    s = wait_serving(client)
    if status != 202 or s["state"] != "ready":
        failures.append(f"{model}: served for the stop through the door {status} {body} {s}")
        return
    chat = json.dumps({"messages": CHAT, "max_tokens": 4096, "temperature": 0}).encode()
    path = f"/v1/chat/completions?sha256={hashlib.sha256(chat).hexdigest()}"
    conn = socket.create_connection(("127.0.0.1", client.port), timeout=30)
    conn.sendall(f"POST {path} HTTP/1.1\r\nHost: door\r\nContent-Length: {len(chat)}\r\nX-Wallet-Auth: {agauth.header_for(client.key, 'POST', path, int(time.time()))}\r\n\r\n".encode() + chat)
    time.sleep(1.0)
    conn.setblocking(False)
    try:
        early = conn.recv(1)
    except BlockingIOError:
        early = None
    conn.close()
    if early is not None:
        failures.append(f"{model}: the long answer came within a second, so the stop through the door was not tested")
    left_at = time.time()
    end = left_at + 60
    s = {}
    while time.time() < end:
        s = client.call("GET", "/serve")[1]["serving"]
        if s.get("left") == 1:
            break
        time.sleep(0.2)
    took = time.time() - left_at
    logs = client.call("GET", "/serve/logs?from=-8000&max=8000")[1]["text"]
    if s.get("left") != 1 or "an answer was stopped: its caller left" not in logs:
        failures.append(f"{model}: a caller that left through the door: serving {s}; the log's end:\n{logs[-1500:]}")
    status, a = client.post("/v1/chat/completions", {"messages": CHAT, "max_tokens": 8, "temperature": 0})
    if status != 200:
        failures.append(f"{model}: after a stop the model did not answer: {status} {a}")
    client.call("DELETE", "/serve")
    results.append(f"{model:40} a caller that left through the door: stopped {took:.1f} s after it left, the next chat {status}; {round(time.time() - t)} s")


def stand_in_quote(report_data: bytes) -> dict:
    """The build has no quote service: the door's key is the real one, its
    quote a stand-in (the owner's computer checks a real one)."""
    return {"quote": None, "why": "the build has no quote service", "reportDataSeen": report_data.hex()}


# The AI door, as a machine that serves renters names it (Train your AI session 7).
AI_DOOR_KEY = int("6b" * 32, 16)


def start_door(work: Path, name: str, catalog: Path, owner_key: int = KEY, rent: bool = False):
    # Opened models in the machine's memory, as on a machine: /dev/shm.
    door = Door(owner=agauth.evm_address_of(owner_key), data_root=work / name, catalog=catalog, api="https://api.agentgates.ai",
                version="smoke", machine_key=S.MachineKey(quote_fn=stand_in_quote), opened_dir=Path("/dev/shm") / f"smoke-{name}",
                rent_door=agauth.evm_address_of(AI_DOOR_KEY) if rent else None)
    server = serve(door, 0, "127.0.0.1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return door, Client(server.server_address[1], owner_key)


def rented(rent: "Client", files: dict, m_id: str, m: dict, owner_seal, model: str) -> tuple[bool, str]:
    """A trained model on a machine that serves renters: sent, granted to
    that machine's key, opened, served from safetensors alone, asked with the
    AI door's signature, counted as a renter's; a job there refused."""
    for name, data in files.items():
        status, body = rent.call("PUT", f"/sealed/{m_id}/{name}?sha256={hashlib.sha256(data).hexdigest()}", data)
        if status != 201:
            return False, f"took {name}: {status} {body}"
    status, body = rent.call("GET", "/key")
    key = S.decode_public_key(body["key"]["publicKey"])
    grant = json.dumps({"grant": S.make_grant(owner_seal, m, key), "key": key.key_id()}).encode()
    status, out = rent.call("POST", f"/sealed/{m_id}/open?sha256={hashlib.sha256(grant).hexdigest()}", grant)
    end = time.time() + 300
    state = out.get("opened", {}).get("state")
    while state == "opening" and time.time() < end:
        time.sleep(1)
        state = rent.call("GET", f"/opened/{m_id}")[1]["opened"]["state"]
    if state != "opened":
        return False, f"not opened: {state}"
    # It trains too (Carlos 2026-12-16): a preset's job is never refused for
    # serving renters, and its owner's own code passes the check (once it
    # runs, the machine answers no renters: the door's tests).
    status, body = rent.post("/jobs/check", {"goal": "code", "code": {"run": "python3 -c 0"}})
    if status != 200:
        return False, f"the owner's own code did not pass the check: {status} {body}"
    status, body = rent.post("/jobs", {"goal": "imitate", "base": model, "data": ["imitate.jsonl"], "settings": SETTINGS})
    if body.get("code") == "rent_machine":
        return False, f"a preset's job was refused for serving renters: {status} {body}"
    status, body = rent.post("/serve", {"model": m_id})
    if status != 202:
        return False, f"serve refused {status} {body}"
    s = wait_serving(rent)
    if s.get("state") != "ready":
        logs = rent.call("GET", "/serve/logs?from=-4000&max=4000")[1]["text"]
        return False, f"{s.get('state')}: {s.get('why')}\n{logs}"
    door = Client(rent.port, AI_DOOR_KEY)
    chat = json.dumps({"model": m_id, "messages": TURN["messages"][:2], "tools": TOOLS, "max_tokens": 24}).encode()
    status, answer = door.call("POST", f"/v1/chat/completions?sha256={hashlib.sha256(chat).hexdigest()}", chat)
    if status != 200:
        return False, f"the AI door's chat answered {status} {answer}"
    s = door.call("GET", "/serve")[1]["serving"]
    rent.call("DELETE", "/serve")
    if s.get("rentAnswered") != 1:
        return False, f"renters' answers counted {s.get('rentAnswered')}"
    if not s.get("identity") or answer.get("identity") != s["identity"]:
        return False, f"the answer's fingerprint {answer.get('identity')} is not what is served {s.get('identity')}"
    return True, f"{answer['usage']['prompt_tokens']} tokens in, {answer['usage']['completion_tokens']} out, fingerprint {s['identity'][:12]}"



def sealed_weights(work: Path, catalog: Path, client: Client, models: list[str], results: list[str], failures: list[str]) -> None:
    """Seal, keep, send, grant, open and go on, on each architecture."""
    owner = agauth.evm_address_of(KEY).lower()
    owner_seal = S.key_from_root(hashlib.sha256(b"smoke owner words").digest(), f"agentgates.ai/account-seal|{owner}")
    _, two = start_door(work, "data-two", catalog)
    _, three = start_door(work, "data-three", catalog)
    _, stranger = start_door(work, "data-stranger", catalog, owner_key=int("77" * 32, 16))
    _, rent = start_door(work, "data-rent", catalog, rent=True)
    status, body = two.call("GET", "/key")
    key_two = S.decode_public_key(body["key"]["publicKey"])
    if body["key"]["reportData"] != hashlib.sha512(S.MACHINE_KEY_LABEL.encode() + key_two.raw()).hexdigest():
        failures.append("sealed weights: the second machine's report data is not its key's")
    for data in data_for().items():
        for c in (two, three):
            c.put(*data)
    for model in models:
        t = time.time()
        status, body = client.post("/jobs", {"goal": "imitate", "base": model, "data": ["imitate.jsonl"], "settings": SETTINGS,
                                             "name": "smoke sealed", "sealTo": owner_seal.public.text()})
        if status != 201:
            failures.append(f"{model} sealed: start refused {body}")
            continue
        job = wait(client, body["job"]["id"])
        sealed = job.get("sealed") or {}
        if job["state"] != "done" or sealed.get("state") != "sealed":
            failures.append(f"{model} sealed: {job['state']} {sealed}")
            continue
        m_id = sealed["model"]
        status, manifest = client.raw("GET", f"/sealed/{m_id}/sealed.json")
        m = json.loads(manifest)
        files = {"sealed.json": manifest}
        for f in m["files"]:
            status, data = client.raw("GET", f"/sealed/{m_id}/{f['sealed']}")
            if status != 200 or hashlib.sha256(data).hexdigest() != f["sha256"]:
                failures.append(f"{model} sealed: {f['sealed']} read back {status}")
            files[f["sealed"]] = data
        # The owner opens the wrap on their own computer: here, the same code.
        try:
            S.content_key_with(owner_seal, m)
        except S.SealError as err:
            failures.append(f"{model} sealed: the owner's key does not open it: {err}")
        for c in (two, three):
            for name, data in files.items():
                status, body = c.call("PUT", f"/sealed/{m_id}/{name}?sha256={hashlib.sha256(data).hexdigest()}", data)
                if status != 201:
                    failures.append(f"{model} sealed: machine {c.port} took {name} {status} {body}")
        grant = S.make_grant(owner_seal, m, key_two)
        body3 = json.dumps({"grant": grant}).encode()
        status, out = three.call("POST", f"/sealed/{m_id}/open?sha256={hashlib.sha256(body3).hexdigest()}", body3)
        refused_three = status == 403 and out.get("code") == "cannot_open"
        if not refused_three:
            failures.append(f"{model} sealed: a machine without the grant answered {status} {out}")
        body2 = json.dumps({"grant": grant, "key": key_two.key_id()}).encode()
        status, out = two.call("POST", f"/sealed/{m_id}/open?sha256={hashlib.sha256(body2).hexdigest()}", body2)
        end = time.time() + 300
        state = out.get("opened", {}).get("state")
        while state == "opening" and time.time() < end:
            time.sleep(1)
            state = two.call("GET", f"/opened/{m_id}")[1]["opened"]["state"]
        if state != "opened":
            failures.append(f"{model} sealed: the second machine did not open it: {two.call('GET', f'/opened/{m_id}')[1]}")
            continue
        if not (Path("/dev/shm") / "smoke-data-two" / m_id / "model.json").is_file() or (work / "data-two" / "opened" / m_id).exists():
            failures.append(f"{model} sealed: the opened model is not in the machine's memory alone")
        status, body = two.post("/jobs", {"goal": "imitate", "base": model, "data": ["imitate.jsonl"], "settings": SETTINGS,
                                          "name": "smoke going on", "from": m_id})
        if status != 201:
            failures.append(f"{model} going on: start refused {body}")
            continue
        on = wait(two, body["job"]["id"])
        record = None
        if on["state"] == "done":
            status, data = two.raw("GET", f"/jobs/{on['id']}/outputs/model.json")
            record = json.loads(data) if status == 200 else None
        logs = two.call("GET", f"/jobs/{on['id']}/logs?from=-4000&max=4000")[1]["text"]
        ok = on["state"] == "done" and record and record.get("from") == m_id and "adapter's" in logs
        served, words = serve_and_ask(two, m_id, model)
        to_renters, rent_words = rented(rent, files, m_id, m, owner_seal, model)
        results.append(f"{model:40} sealed {m['bytes'] / 1e6:.1f} MB in {sealed.get('seconds')} s, opened on its grant's machine, "
                       f"went on {on['state']}, served from its memory: {'yes' if served else 'NO'}; without the grant: {'refused' if refused_three else 'OPENED'}; "
                       f"to renters from safetensors alone: {rent_words if to_renters else 'NO'}  {time.time() - t:.0f} s")
        if not to_renters:
            failures.append(f"{model} served to renters: {rent_words}")
        if not ok:
            failures.append(f"{model} going on: {on['state']} {on.get('error')} record {record}\n{logs}")
        if not served:
            failures.append(f"{model} served from memory: {words}")
    first = client.call("GET", "/sealed")[1]["sealed"]
    if first:
        m_id = first[0]["model"]
        status, manifest = client.raw("GET", f"/sealed/{m_id}/sealed.json")
        status, body = stranger.call("PUT", f"/sealed/{m_id}/sealed.json?sha256={hashlib.sha256(manifest).hexdigest()}", manifest)
        results.append(f"{'a machine of another owner':40} took the manifest: {status} {body.get('code') if body else ''}")
        if status != 403:
            failures.append(f"a machine of another owner took a sealed model: {status} {body}")


def sealed_here(client: Client, spec: dict, owner_seal) -> tuple[dict, str | None]:
    """A job run to its end with its model sealed to the owner: (the job, the
    model's id or None)."""
    status, body = client.post("/jobs", {**spec, "sealTo": owner_seal.public.text()})
    if status != 201:
        return {"state": f"refused {status} {body}", "id": None}, None
    job = wait(client, body["job"]["id"])
    sealed = job.get("sealed") or {}
    return job, sealed.get("model") if job["state"] == "done" and sealed.get("state") == "sealed" else None


def open_on(client: Client, source: Client, model: str, owner_seal) -> tuple[str, dict, dict]:
    """A sealed model sent from one machine to another (or opened where it
    is) and opened there with the owner's grant: (its state, its files as they
    are sent, its manifest)."""
    status, manifest = source.raw("GET", f"/sealed/{model}/sealed.json")
    m = json.loads(manifest)
    files = {"sealed.json": manifest, **{f["sealed"]: source.raw("GET", f"/sealed/{model}/{f['sealed']}")[1] for f in m["files"]}}
    if client is not source:
        for name, data in files.items():
            client.call("PUT", f"/sealed/{model}/{name}?sha256={hashlib.sha256(data).hexdigest()}", data)
    key = S.decode_public_key(client.call("GET", "/key")[1]["key"]["publicKey"])
    status, out = client.post(f"/sealed/{model}/open", {"grant": S.make_grant(owner_seal, m, key), "key": key.key_id()})
    end = time.time() + 300
    state = (out.get("opened") or {}).get("state")
    while state == "opening" and time.time() < end:
        time.sleep(1)
        state = client.call("GET", f"/opened/{model}")[1]["opened"]["state"]
    return state or f"refused {status} {out}", files, m


def first_other_weight(one: Path, other: Path) -> str | None:
    """The first weight two folders' models do not hold alike when each is
    read at 16 bits, as a machine reads them on its GPUs; None when every one
    is the same, value for value and at the same width."""
    import torch
    import transformers
    from transformers import AutoConfig

    def held(folder: Path) -> dict:
        cls = getattr(transformers, AutoConfig.from_pretrained(folder, trust_remote_code=False).architectures[0])
        return cls.from_pretrained(folder, dtype=torch.bfloat16, trust_remote_code=False).state_dict()

    a, b = held(one), held(other)
    if sorted(a) != sorted(b):
        return f"the names differ: {sorted(set(a) ^ set(b))[:3]}"
    return next((k for k in sorted(a) if a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k])), None)


PLAIN = [{"role": "user", "content": "BTC moved 2% in the hour. What do you do?"}]


def adapter_on(weights: Path, adapter: Path) -> str:
    """What an adapter answers on the weights in this folder, loaded the way
    an adapter on its base always was: the serving process's own reading,
    told nothing of the model the adapter was trained on top of."""
    import importlib.util

    loader = importlib.util.spec_from_file_location("serve_worker_plain", "/opt/train/server/serve.py")
    worker = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(worker)
    one = worker.Served({"model": "it", "method": "lora", "path": str(adapter), "base": {"id": "under", "path": str(weights)}, "thinking": False, "gpus": 0})
    return json.dumps(one.answer({"messages": PLAIN, "max_tokens": 24, "temperature": 0})["message"], sort_keys=True)


def on_top_of_full(work: Path, catalog: Path, client: Client, models: list[str], results: list[str], failures: list[str]) -> None:
    owner = agauth.evm_address_of(KEY).lower()
    owner_seal = S.key_from_root(hashlib.sha256(b"smoke owner words").digest(), f"agentgates.ai/account-seal|{owner}")
    second, two = start_door(work, "data-ontop", catalog)
    _, rent = start_door(work, "data-ontop-rent", catalog, rent=True)
    memory = Path("/dev/shm") / "smoke-data-ontop"
    # (None on the machine that serves renters: the job asked there would run,
    # and a machine trains or serves, one at a time.)
    for data in data_for().items():
        two.put(*data)
    for model in models:
        t = time.time()
        say = lambda words: failures.append(f"{model} on top of a model trained in full: {words}")  # noqa: B023,E731
        spec = {"goal": "imitate", "base": model, "data": ["imitate.jsonl"]}
        # A learning rate that moves the weights past what 16 bits round off.
        job, full = sealed_here(client, {**spec, "settings": {**SETTINGS, "method": "full", "learning_rate": 0.01}, "name": "smoke every weight"}, owner_seal)
        if full is None:
            say(f"every weight: {job['state']} {job.get('error')} {job.get('sealed')}\n" + (client.call("GET", f"/jobs/{job['id']}/logs?from=-4000&max=4000")[1]["text"] if job.get("id") else ""))
            continue
        served, words = serve_and_ask(client, job["id"], None, model)
        if not served:
            say(f"the model trained in full was not served: {words}")
        state, _, _ = open_on(two, client, full, owner_seal)
        job, model_b = sealed_here(two, {**spec, "settings": SETTINGS, "from": full, "name": "smoke on top"}, owner_seal) if state == "opened" else ({"state": f"its model was not opened: {state}", "id": None}, None)
        log = two.call("GET", f"/jobs/{job['id']}/logs?from=-6000&max=6000")[1]["text"] if job.get("id") else ""
        if model_b is None:
            say(f"the adapter: {job['state']} {job.get('error')} {job.get('sealed')}\n{log}")
            continue
        kept = work / f"full-{model}"
        shutil.copytree(memory / full, kept)
        two.call("DELETE", f"/opened/{full}")
        state, files, m = open_on(two, two, model_b, owner_seal)
        folder = memory / model_b
        record = json.loads((folder / "model.json").read_text()) if state == "opened" else {}
        if (record.get("method"), record.get("base"), (record.get("root") or {}).get("id"), (record.get("on") or {}).get("model")) != ("lora", None, model, full):
            say(f"opened {state}, its record {record}")
            continue
        other = first_other_weight(kept, folder / "weights")
        if other:
            say(f"it holds other weights than the model it was trained on: {other}")
        if first_other_weight(second.models.dir_of(model), folder / "weights") is None:
            say("the weights it holds are the base model's, so this check tells nothing")
        # Served with the model it was trained on gone from the machine.
        served, words = serve_and_ask(two, model_b, full, model)
        if not served:
            say(f"served: {words}")
        two.post("/serve", {"model": model_b})
        s = wait_serving(two)
        status, body = two.post("/v1/chat/completions", {"model": model, "messages": CHAT, "max_tokens": 4})
        if s.get("base") != full or status != 409 or body.get("code") != "not_served":
            say(f"it answers as its base model, whose weights are not there: base {s.get('base')}, {status} {body}")
        # What the machine answers is what the adapter answers on the weights
        # it was trained on, and not what it answers on the base's.
        status, body = two.post("/v1/chat/completions", {"messages": PLAIN, "max_tokens": 24, "temperature": 0})
        two.call("DELETE", "/serve")
        got = json.dumps(body["choices"][0]["message"], sort_keys=True) if status == 200 else f"{status} {body}"
        right, wrong = adapter_on(folder / "weights", folder), adapter_on(second.models.dir_of(model), folder)
        if right == wrong:
            say(f"it answers alike on the weights it was trained on and on the base's, so its answers tell nothing: {right}")
        if got != right:
            say(f"the machine answers {got}; on the weights it was trained on it answers {right}, on the base's {wrong}")
        to_renters, rent_words = rented(rent, files, model_b, m, owner_seal, model)
        if not to_renters:
            say(f"to renters: {rent_words}")
        job, model_c = sealed_here(two, {**spec, "settings": SETTINGS, "from": model_b, "name": "smoke going on on top"}, owner_seal)
        log = two.call("GET", f"/jobs/{job['id']}/logs?from=-6000&max=6000")[1]["text"] if job.get("id") else ""
        out = work / "data-ontop" / "jobs" / str(job.get("id")) / "output"
        same = model_c is not None and all((out / "weights" / p.name).read_bytes() == p.read_bytes() for p in (folder / "weights").glob("*.safetensors"))
        if not same or f"weights of {full}" not in log:
            say(f"a job that goes on from it: {job['state']} {job.get('error')}, on the same weights: {same}\n{log}")
        results.append(f"{model:40} on top of every weight trained: {m['bytes'] / 1e6:.1f} MB with the weights it trained on, served with that model gone, to renters: {rent_words}, gone on from: {job['state']}  {time.time() - t:.0f} s")
        two.call("DELETE", f"/opened/{model_b}")
        shutil.rmtree(kept, ignore_errors=True)


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="smoke-"))
    catalog = tiny_catalog(work)
    door = Door(owner=agauth.evm_address_of(KEY), data_root=work / "data", catalog=catalog, api="https://api.agentgates.ai", version="smoke")
    server = serve(door, 0, "127.0.0.1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = Client(server.server_address[1])
    failures = []
    for name, data in data_for().items():
        status, body = client.put(name, data)
        assert status == 201, body
    script = (b"import os, json, torch, transformers\n"
              b"cfg = json.load(open(os.path.join(os.environ['BASE_MODEL_DIR'], 'config.json')))\n"
              b"open(os.path.join(os.environ['OUTPUT_DIR'], 'mine.txt'), 'w').write(cfg.get('model_type', '?'))\n"
              b"print('my code ran with torch', torch.__version__, 'and transformers', transformers.__version__)\n")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("mine.py")
        info.size = len(script)
        tar.addfile(info, io.BytesIO(script))
    client.put("mine.tar.gz", buf.getvalue())
    models = [m["id"] for m in json.loads(catalog.read_text())["models"]]
    results = []
    # Checkpointing on, rows to evaluate on, and the output read back.
    status, body = client.post("/jobs", {"goal": "imitate", "base": models[0], "data": ["imitate.jsonl"], "eval": ["imitate.jsonl"],
                                         "settings": {**SETTINGS, "gradient_checkpointing": True, "epochs": 1}, "name": "smoke checkpointing"})
    job = wait(client, body["job"]["id"]) if status == 201 else {"state": f"refused {body}"}
    got = None
    if job.get("state") == "done":
        conn = http.client.HTTPConnection("127.0.0.1", client.port, timeout=60)
        path = f"/jobs/{job['id']}/outputs/model.json"
        conn.request("GET", path, headers={"X-Wallet-Auth": agauth.header_for(KEY, "GET", path, int(time.time()))})
        res = conn.getresponse()
        data = res.read()
        got = res.status == 200 and res.getheader("X-Content-Sha256") == hashlib.sha256(data).hexdigest() and json.loads(data)["goal"] == "imitate"
        conn.close()
    results.append(f"{models[0]:40} imitate  {job.get('state')} with checkpointing and eval rows; output read back: {got}")
    if job.get("state") != "done" or not got:
        failures.append(f"checkpointing and eval: {job}")
    trained = {}
    for model in models:
        for goal in ("imitate", "prefer", "reward"):
            t = time.time()
            status, body = client.post("/jobs", {"goal": goal, "base": model, "data": [f"{goal}.jsonl"], "settings": SETTINGS, "name": f"smoke {goal}"})
            if status != 201:
                failures.append(f"{model} {goal}: start refused {body}")
                continue
            job = wait(client, body["job"]["id"])
            outputs = [o["name"] for o in client.call("GET", f"/jobs/{job['id']}/outputs")[1]["outputs"]]
            ok = job["state"] == "done" and "model.json" in outputs and any(o.startswith("adapter_model") for o in outputs)
            if ok and goal == "imitate":
                trained[model] = job["id"]
            results.append(f"{model:40} {goal:8} {job['state']:7} steps {job.get('step')} loss {job.get('loss')} reward {job.get('reward')} {time.time() - t:.0f} s")
            if not ok:
                logs = client.call("GET", f"/jobs/{job['id']}/logs?from=-6000&max=6000")[1]["text"]
                failures.append(f"{model} {goal}: {job['state']} {job.get('error')} outputs {outputs}\n{logs}")
        # An agent's kept turns: chats with tools, each answer one example.
        t = time.time()
        status, body = client.post("/jobs", {"goal": "imitate", "base": model, "data": ["turns.jsonl"], "settings": {**SETTINGS, "max_length": 4096}, "name": "smoke turns"})
        if status != 201:
            failures.append(f"{model} turns: start refused {body}")
        else:
            job = wait(client, body["job"]["id"])
            record = None
            if job["state"] == "done":
                got_status, data = client.raw("GET", f"/jobs/{job['id']}/outputs/model.json")
                record = json.loads(data).get("examples") if got_status == 200 else None
            # Six turns of two answers and two plain chats of one: 14
            # examples, each written as the model is served.
            ok = (job["state"] == "done" and record and record.get("rows") == 8 and record.get("examples") == 14 and record.get("left_out") == 0
                  and record.get("written") == "the model's own chat template, as it is served")
            results.append(f"{model:40} turns    {job['state']:7} {record} loss {job.get('loss')} {time.time() - t:.0f} s")
            if not ok:
                logs = client.call("GET", f"/jobs/{job['id']}/logs?from=-6000&max=6000")[1]["text"]
                failures.append(f"{model} turns: {job['state']} {job.get('error')} record {record}\n{logs}")
        # A run of one step learns: its adapter's second matrices begin at
        # zero and leave it only when the step ran at a learning rate above
        # zero (a warm-up would spend the only step at zero).
        if model == models[0]:
            status, body = client.post("/jobs", {"goal": "imitate", "base": model, "data": ["turns.jsonl"],
                                                 "settings": {**{k: v for k, v in SETTINGS.items() if k != "max_steps"}, "max_steps": 1, "max_length": 4096}, "name": "smoke one step"})
            job = wait(client, body["job"]["id"]) if status == 201 else {"state": f"refused {body}", "id": None}
            moved = None
            if job.get("state") == "done":
                from safetensors.torch import load as load_tensors

                got_status, data = client.raw("GET", f"/jobs/{job['id']}/outputs/adapter_model.safetensors")
                if got_status == 200:
                    tensors = load_tensors(data)
                    second = [t for k, t in tensors.items() if "lora_B" in k]
                    moved = bool(second) and any(float(t.abs().sum()) > 0 for t in second)
            results.append(f"{model:40} one step {job.get('state')}; its adapter left zero: {moved}")
            if not moved:
                failures.append(f"{model} one step: {job.get('state')} {job.get('error')}; its adapter left zero: {moved}")
            # Chats with tools in one file and rows of a prompt and a
            # completion in another: each file passes the door's own check,
            # and the job trains them together (the trainer stopped it after
            # the job was paid, until session 24): 14 and 8 examples.
            status, body = client.post("/jobs", {"goal": "imitate", "base": model, "data": ["turns.jsonl", "imitate.jsonl"],
                                                 "settings": {**SETTINGS, "max_length": 4096}, "name": "smoke turns and rows"})
            job = wait(client, body["job"]["id"]) if status == 201 else {"state": f"refused {body}", "id": None}
            record = None
            if job.get("state") == "done":
                got_status, data = client.raw("GET", f"/jobs/{job['id']}/outputs/model.json")
                record = json.loads(data).get("examples") if got_status == 200 else None
            results.append(f"{model:40} turns and rows {job.get('state')} {record}")
            if not (job.get("state") == "done" and record and record.get("examples") == 22 and record.get("left_out") == 0):
                failures.append(f"{model} turns and rows together: {job.get('state')} {job.get('error')} record {record}")
            with urllib.request.urlopen(f"http://127.0.0.1:{client.port}/health", timeout=30) as r:
                health = json.loads(r.read())
            if health.get("job", {}).get("state") != "done" or not health["job"].get("n"):
                failures.append(f"the open health check after a done job: {health}")
        status, body = client.post("/jobs", {"goal": "code", "base": model, "code": {"file": "mine.tar.gz", "run": "python3 mine.py"}})
        job = wait(client, body["job"]["id"])
        results.append(f"{model:40} code     {job['state']}")
        if job["state"] != "done":
            logs = client.call("GET", "/jobs/" + job["id"] + "/logs")[1]["text"][-3000:]
            failures.append(f"{model} code: {job.get('error')}\n{logs}")
    for model in models:
        if model not in trained:
            continue
        served, words = serve_and_ask(client, trained[model], model)
        results.append(f"{model:40} served   {words}")
        if not served:
            failures.append(f"{model} served: {words}")
    served, words = serve_and_ask(client, models[0], None)
    results.append(f"{models[0]:40} a base model served alone: {words}")
    if not served:
        failures.append(f"{models[0]} served alone: {words}")
    stops_when_its_caller_leaves(door, client, models[0], results, failures)
    sealed_weights(work, catalog, client, models, results, failures)
    on_top_of_full(work, catalog, client, models, results, failures)
    failures.extend(listed_models_load(work))
    print("\n".join(results))
    if failures:
        print("\nFAILED\n" + "\n\n".join(failures))
        raise SystemExit(1)
    print(f"\nevery preset trained on {len(models)} architectures, and the owner's code ran")


if __name__ == "__main__":
    main()
