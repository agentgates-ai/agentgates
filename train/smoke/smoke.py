"""The build's check, inside the built image, on CPU: the door started for a
test owner, then every preset (imitate, prefer, reward) trained for two steps
on a tiny model of each architecture the catalog lists, and the owner's own
code run once. Every call is signed and sent over HTTP, as the CLI sends it.
The tiny models are fetched by the door itself and checked against their
hashes, the way a machine fetches a listed model.

    python3 /opt/train/smoke/smoke.py
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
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
    def __init__(self, port: int):
        self.port = port

    def call(self, method: str, path: str, body: bytes | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        headers = {"X-Wallet-Auth": agauth.header_for(KEY, method, path, int(time.time()))}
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
    imitate = [{"messages": [{"role": "user", "content": a}, {"role": "assistant", "content": "Funding says the crowd is long. ANSWER: flat"}]} for a in asks]
    prefer = [{"prompt": [{"role": "user", "content": a}],
               "chosen": [{"role": "assistant", "content": "Wait for the close, the move is crowded. ANSWER: flat"}],
               "rejected": [{"role": "assistant", "content": "Buy everything now. ANSWER: long"}]} for a in asks]
    reward = [{"prompt": [{"role": "user", "content": a}], "outcomes": {"long": 0.8, "short": -0.6, "flat": 0.0}} for a in asks]
    return {"imitate.jsonl": lines(imitate), "prefer.jsonl": lines(prefer), "reward.jsonl": lines(reward)}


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
            names = {f["name"] for f in m["files"]}
            if names & {"processor_config.json", "preprocessor_config.json"}:
                AutoProcessor.from_pretrained(folder, trust_remote_code=False)
            print(f"{m['id']:40} tokenizer, config, template{' and processor' if names & {'processor_config.json', 'preprocessor_config.json'} else ''} load")
        except Exception as err:  # noqa: BLE001
            failures.append(f"{m['id']}: {type(err).__name__}: {str(err)[:400]}")
    return failures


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
            results.append(f"{model:40} {goal:8} {job['state']:7} steps {job.get('step')} loss {job.get('loss')} reward {job.get('reward')} {time.time() - t:.0f} s")
            if not ok:
                logs = client.call("GET", f"/jobs/{job['id']}/logs?from=-6000&max=6000")[1]["text"]
                failures.append(f"{model} {goal}: {job['state']} {job.get('error')} outputs {outputs}\n{logs}")
        status, body = client.post("/jobs", {"goal": "code", "base": model, "code": {"file": "mine.tar.gz", "run": "python3 mine.py"}})
        job = wait(client, body["job"]["id"])
        results.append(f"{model:40} code     {job['state']}")
        if job["state"] != "done":
            logs = client.call("GET", "/jobs/" + job["id"] + "/logs")[1]["text"][-3000:]
            failures.append(f"{model} code: {job.get('error')}\n{logs}")
    failures.extend(listed_models_load(work))
    print("\n".join(results))
    if failures:
        print("\nFAILED\n" + "\n\n".join(failures))
        raise SystemExit(1)
    print(f"\nevery preset trained on {len(models)} architectures, and the owner's code ran")


if __name__ == "__main__":
    main()
