"""One job on two machines, each a container of the built image, on CPU
(door/cluster.py). Run beside Docker, not inside the image:

    python3 train/smoke/cluster.py train:check

Both containers get the same settings but their number, by the names a
provider of clusters sets by itself, and the first one's address on a network
of their own; plain machines, the first one's https key handed to both, as
they are sold. A third container, alone, trains the same jobs.

- Two machines train what one trains: imitate and prefer, half the batch on
  each of two machines against the whole batch on one, the same rows in the
  same order: every weight of the two adapters agrees to rounding.
- The owner's own code runs on both, and PyTorch joins them over their
  network by the settings the job is given.
- The second machine answers nobody, and holds nothing of a job once it ends;
  what the owner's code wrote on it comes back to the first.
- Strangers' silent connections, as many as the owner's door takes, end no job.
- The second machine is killed while a job runs: the job ends on the first,
  in words, and the first goes on alone. Started again it joins again, and the
  next job runs on both.
"""

from __future__ import annotations

import array
import hashlib
import http.client
import json
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from door import agauth  # noqa: E402

IMAGE = sys.argv[1] if len(sys.argv) > 1 else "train:check"
KEY = int("5a" * 32, 16)
NET = "agentgates-cluster-check"
REPO = "trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507"
PORTS = {"first": 18443, "alone": 18444}
NAMES = ("first", "second", "alone")
SETTINGS = {"max_steps": 4, "grad_accum": 1, "max_length": 256, "lora_r": 4, "lora_alpha": 8, "learning_rate": 0.001, "seed": 7}
OWN_CODE = '''
import json, os
import torch, torch.distributed as dist
dist.init_process_group("gloo")
x = torch.tensor([float(dist.get_rank() + 1)])
dist.all_reduce(x)
if dist.get_rank() == 0:
    open(os.path.join(os.environ["OUTPUT_DIR"], "sum.json"), "w").write(json.dumps({"sum": x.item(), "processes": dist.get_world_size(), "interface": os.environ.get("GLOO_SOCKET_IFNAME"), "nccl": os.environ.get("NCCL_SOCKET_IFNAME")}))
open(os.path.join(os.environ["OUTPUT_DIR"], f"part-{dist.get_rank()}.txt"), "w").write("its part")
dist.barrier()
'''


def docker(*args: str, check: bool = True) -> str:
    p = subprocess.run(["docker", *args], capture_output=True, text=True)
    if check and p.returncode != 0:
        raise SystemExit(f"docker {' '.join(args[:3])}: {p.stderr.strip()[-600:]}")
    return p.stdout.strip()


def catalog(folder: Path) -> str:
    """The tiny model's entry, as models.json lists one."""
    def get(url):
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "agentgates-train-smoke"}), timeout=60) as r:
            return json.loads(r.read())

    info = get(f"https://huggingface.co/api/models/{REPO}?blobs=true")
    files = []
    for s in info["siblings"]:
        name, lfs = s["rfilename"], s.get("lfs") or {}
        if name.endswith((".md", ".gitattributes")) or "/" in name:
            continue
        files.append({"name": name, "size": s.get("size", lfs.get("size")), **({"sha256": lfs["sha256"]} if lfs.get("sha256") else {"blob": s["blobId"]})})
    listed = json.loads((HERE.parent / "models.json").read_text())
    (folder / "models.json").write_text(json.dumps({"version": "check", "weights_url": listed["weights_url"], "models": [{
        "id": "tiny", "name": "tiny", "maker": "test", "repo": REPO, "revision": info["sha"], "license": {"spdx": "Apache-2.0", "file": "-", "sha256": "-"},
        "architecture": "Qwen3ForCausalLM", "params": 0, "bytes": sum(f["size"] for f in files), "fits": ["1xh200"], "full_fits": ["1xh200"], "about": "", "files": files}]}))
    folder.chmod(0o755)
    return "tiny"


def call(name: str, method: str, path: str, body: bytes | None = None, raw: bool = False):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE  # this check's own machines, on this computer
    conn = http.client.HTTPSConnection("127.0.0.1", PORTS[name], timeout=60, context=ctx)
    try:
        conn.request(method, path, body=body, headers={"X-Wallet-Auth": agauth.header_for(KEY, method, path, int(time.time()))})
        res = conn.getresponse()
        data = res.read()
        return res.status, data if raw else (json.loads(data) if data else None)
    finally:
        conn.close()


def post(name: str, path: str, obj):
    body = json.dumps(obj).encode()
    return call(name, "POST", f"{path}?sha256={hashlib.sha256(body).hexdigest()}", body)


def until(what, seconds: float, words: str):
    end, last = time.time() + seconds, None
    while time.time() < end:
        try:
            got = what()
            if got:
                return got
        except (OSError, http.client.HTTPException, ValueError) as err:
            last = err
        time.sleep(1)
    for name in NAMES:
        print(f"--- {name}\n{docker('logs', '--tail', '40', name, check=False)}", flush=True)
    raise SystemExit(f"{words} (within {seconds:.0f} s){f': {last}' if last else ''}")


def ended(name: str, job_id: str, seconds: float = 400) -> dict:
    job = until(lambda: (j := call(name, "GET", f"/jobs/{job_id}")[1]["job"])["state"] in ("done", "failed", "stopped") and j, seconds, f"job {job_id} on {name} did not end")
    return job


def run_job(name: str, spec: dict, want: str = "done") -> dict:
    status, body = post(name, "/jobs", spec)
    if status != 201:
        raise SystemExit(f"{name} refused the job: {body}")
    job = ended(name, body["job"]["id"])
    if job["state"] != want:
        print(call(name, "GET", f"/jobs/{job['id']}/logs?from=0&max=60000")[1]["text"][-6000:], flush=True)
        raise SystemExit(f"{spec.get('name')} on {name} ended {job['state']}: {job['error']}")
    return job


def tensors(blob: bytes) -> dict[str, array.array]:
    n = int.from_bytes(blob[:8], "little")
    head = json.loads(blob[8:8 + n])
    out = {}
    for key, t in head.items():
        if key != "__metadata__":
            if t["dtype"] != "F32":
                raise SystemExit(f"{key} is {t['dtype']}: on CPU an adapter is saved at 32 bits")
            out[key] = array.array("f", blob[8 + n + t["data_offsets"][0]:8 + n + t["data_offsets"][1]])
    return out


def apart(a: dict, b: dict) -> tuple[float, float]:
    """The largest difference between two adapters' weights that began at
    zero (every lora_B: what training made), and their largest value."""
    if sorted(a) != sorted(b) or not a:
        raise SystemExit("the two adapters do not name the same weights")
    made = [k for k in a if "lora_B" in k]
    return max(abs(x - y) for k in made for x, y in zip(a[k], b[k])), max(abs(y) for k in made for y in b[k])


def main() -> None:
    started = time.time()
    folder = Path(tempfile.mkdtemp(prefix="agentgates-cluster-"))
    base = catalog(folder)
    door_key = docker("run", "--rm", IMAGE, "python3", "-c",
                      "import base64\nfrom cryptography.hazmat.primitives.asymmetric import ec\nfrom cryptography.hazmat.primitives import serialization as s\n"
                      "print(base64.urlsafe_b64encode(ec.generate_private_key(ec.SECP256R1()).private_bytes(s.Encoding.DER, s.PrivateFormat.PKCS8, s.NoEncryption())).decode().rstrip('='))")
    for name in NAMES:
        docker("rm", "-f", name, check=False)
    docker("network", "rm", NET, check=False)
    docker("network", "create", NET)
    common = ["--network", NET, "--shm-size=2g", "-v", f"{folder}:/check:ro", "-e", "AGENTGATES_TRAIN_MODELS=/check/models.json", "-e", f"AGENTGATES_OWNER={agauth.evm_address_of(KEY)}",
              "-e", "AGENTGATES_PLAIN=1", "-e", "AGENTGATES_ALLOW_CPU=1", "-e", f"AGENTGATES_DOOR_KEY={door_key}", "-e", "OMP_NUM_THREADS=1"]
    # What a provider of clusters sets on every machine, WORLD_SIZE included.
    cluster = ["-e", f"AGENTGATES_CLUSTER_KEY={'c4' * 32}", "-e", "NUM_NODES=2", "-e", "WORLD_SIZE=2", "-e", "PRIMARY_ADDR=first", "-e", "MASTER_ADDR=first", "-e", "MASTER_PORT=29400"]
    try:
        docker("run", "-d", "--name", "first", *common, *cluster, "-e", "NODE_RANK=0", "-p", f"127.0.0.1:{PORTS['first']}:8443", IMAGE)
        docker("run", "-d", "--name", "alone", *common, "-e", "AGENTGATES_DATA_CAP_GB=50", "-p", f"127.0.0.1:{PORTS['alone']}:8443", IMAGE)
        for name in PORTS:
            until(lambda: call(name, "GET", "/health")[0] == 200, 90, f"{name} did not answer")
        asks = [f"BTC moved {p}% in the last hour. What do you do?" for p in (2, -1, 0.5, -3, 1.2, -0.4, 4, -2)]
        words = ["Wait for the close.", "Buy, funding is low and the move is young.", "Flat.", "Short it: the crowd is long and paying for it.", "Hold.", "Sell half now.", "Nothing here.", "Buy."]
        rows = {"imitate.jsonl": [{"messages": [{"role": "user", "content": a}, {"role": "assistant", "content": w}]} for a, w in zip(asks, words)],
                "prefer.jsonl": [{"prompt": a, "chosen": w, "rejected": "Buy everything now."} for a, w in zip(asks, words)]}
        files = {n: "".join(json.dumps(r) + "\n" for r in rs).encode() for n, rs in rows.items()}
        files["own.py"] = OWN_CODE.encode()
        for machine in PORTS:
            for n, data in files.items():
                status, body = call(machine, "PUT", f"/files/{n}?sha256={hashlib.sha256(data).hexdigest()}", data)
                assert status == 201, body
        # Alone, the first machine starts no job.
        spec = {"goal": "imitate", "base": base, "data": ["imitate.jsonl"], "name": "early", "settings": {**SETTINGS, "batch_size": 2}}
        status, body = post("first", "/jobs", spec)
        if status != 409 or body["code"] != "cluster_not_whole":
            raise SystemExit(f"a job started on half a cluster: {status} {body}")
        docker("run", "-d", "--name", "second", *common, *cluster, "-e", "NODE_RANK=1", IMAGE)
        until(lambda: call("first", "GET", "/health")[1]["cluster"]["here"] == 2, 90, "the second machine did not join")
        print(f"both machines are here after {time.time() - started:.0f} s", flush=True)

        # Two machines train what one trains.
        for goal in ("imitate", "prefer"):
            got = {}
            jobs = {}
            for machine, batch in (("alone", 4), ("first", 2)):
                spec = {"goal": goal, "base": base, "data": [f"{goal}.jsonl"], "name": f"{goal}-{machine}", "settings": {**SETTINGS, "batch_size": batch}}
                status, body = post(machine, "/jobs", spec)
                assert status == 201, body
                jobs[machine] = body["job"]["id"]
            for machine, job_id in jobs.items():
                job = ended(machine, job_id)
                log = call(machine, "GET", f"/jobs/{job_id}/logs?from=0&max=60000")[1]["text"]
                if job["state"] != "done":
                    raise SystemExit(f"{goal} on {machine} ended {job['state']}: {job['error']}\n{log[-6000:]}")
                if machine == "first" and ("2 copies" not in log or "it runs on the cluster's 2 machines" not in log):
                    raise SystemExit(f"it did not run on both machines:\n{log[-6000:]}")
                status, blob = call(machine, "GET", f"/jobs/{job_id}/outputs/adapter_model.safetensors", raw=True)
                assert status == 200, blob[:300]
                got[machine] = (tensors(blob), job["loss"])
            far, size = apart(got["first"][0], got["alone"][0])
            print(f"{goal}: loss {got['first'][1]} on two machines, {got['alone'][1]} on one; their adapters {far:.2e} apart at most, the largest weight {size:.2e}", flush=True)
            if not size > 1e-4 or far > size * 0.01:
                raise SystemExit(f"{goal}: two machines did not train what one trains")
            left = docker("exec", "second", "sh", "-c", "ls /data/machine-2")
            until(lambda: docker("exec", "second", "sh", "-c", "ls /data/machine-2") == "models", 30, f"the second machine still holds something of a job: {left}")

        # The owner's own code on both, joined by PyTorch.
        run = 'torchrun --nnodes "$NUM_NODES" --nproc-per-node "$GPUS_PER_NODE" --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" own.py'
        job = run_job("first", {"goal": "code", "name": "own", "code": {"file": "own.py", "run": run}})
        made = json.loads(call("first", "GET", f"/jobs/{job['id']}/outputs/sum.json", raw=True)[1])
        print(f"the owner's own code on both: {made}", flush=True)
        kept = [o["name"] for o in call("first", "GET", f"/jobs/{job['id']}/outputs")[1]["outputs"]]
        if kept != ["part-0.txt", "part-1.txt", "sum.json"]:
            raise SystemExit(f"what each machine's code wrote did not come back: {kept}")
        if made["sum"] != 3.0 or made["processes"] != 2 or made["nccl"] != f"={made['interface']}" or not made["interface"]:
            raise SystemExit("the owner's own code did not run as one job on both machines")

        # The second machine answers nobody.
        shut = docker("exec", "second", "python3", "-c", "import socket\nfor p in (8080, 8443, 8471):\n    s = socket.socket(); s.settimeout(2); print(p, s.connect_ex(('127.0.0.1', p)))")
        if any(line.endswith(" 0") for line in shut.splitlines()):
            raise SystemExit(f"the second machine answers: {shut}")

        # Strangers holding the owner's door, open to the internet, end nothing.
        status, body = post("first", "/jobs", {"goal": "code", "name": "held", "code": {"run": "sleep 75"}})
        assert status == 201, body
        idle = [socket.create_connection(("127.0.0.1", PORTS["first"]), timeout=5) for _ in range(64)]
        time.sleep(70)
        for c in idle:
            c.close()
        job = ended("first", body["job"]["id"], 60)
        print(f"sixty-four silent connections on the owner's door for 70 s: the job ended {job['state']}", flush=True)
        if job["state"] != "done":
            raise SystemExit(f"strangers' connections ended a job: {job['error']}")

        # It dies while a job runs; it comes back, and the next job runs.
        status, body = post("first", "/jobs", {"goal": "code", "name": "long", "code": {"run": "sleep 300"}})
        assert status == 201, body
        until(lambda: call("first", "GET", f"/jobs/{body['job']['id']}")[1]["job"]["state"] == "training", 60, "the long job did not start")
        docker("kill", "second")
        at = time.time()
        job = ended("first", body["job"]["id"], 150)
        print(f"killed the second machine: the job ended {job['state']} after {time.time() - at:.0f} s: {job['error']}", flush=True)
        if job["state"] != "failed" or job["error"] != "machine 2 of 2 was not heard from for a minute":
            raise SystemExit("a machine's end did not end the job in its words")
        # Without it, the first alone still works.
        job = run_job("first", {"goal": "imitate", "base": base, "data": ["imitate.jsonl"], "name": "alone", "machines": 1, "settings": {**SETTINGS, "batch_size": 4, "max_steps": 1}})
        docker("start", "second")
        until(lambda: call("first", "GET", "/health")[1]["cluster"]["here"] == 2, 90, "the second machine did not join again")
        job = run_job("first", {"goal": "imitate", "base": base, "data": ["imitate.jsonl"], "name": "after", "settings": {**SETTINGS, "batch_size": 2, "max_steps": 1}})
        print(f"PASS: one job on two machines, in {time.time() - started:.0f} s", flush=True)
    finally:
        for name in NAMES:
            docker("rm", "-f", name, check=False)
        docker("network", "rm", NET, check=False)


if __name__ == "__main__":
    main()
