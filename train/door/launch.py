"""How a job's processes start, the same on every machine that runs them.

A job runs on this machine alone, or on every machine of a cluster
(cluster.py): each machine then starts its own share of the job's processes,
with the same settings, and PyTorch's launcher joins them at the first
machine's address on the cluster's private network.
"""

from __future__ import annotations

import os
import shutil
import sys
import tarfile
from pathlib import Path

RUNNER = str(Path(__file__).resolve().parent.parent / "trainer" / "run.py")


def env_of(job_id: str, goal: str, folder: Path, *, files_dir: Path, data_dir: Path, api: str, base_dir, start_from: dict | None) -> dict:
    """The settings a job's processes start with: this machine's own, without
    its owner's, and where the job's files are."""
    code = goal == "code"
    env = {k: v for k, v in os.environ.items() if not k.startswith("AGENTGATES_OWNER")}
    env.update({
        "PYTHONUNBUFFERED": "1",
        "AGENTGATES_JOB": job_id,
        "AGENTGATES_API": api,
        "OUTPUT_DIR": str(folder / "output"),
        "FILES_DIR": str(files_dir),
        "DATA_DIR": str(data_dir),
        "HF_HUB_OFFLINE": "1" if not code else env.get("HF_HUB_OFFLINE", "0"),
        # Offline, transformers' download of GPU kernels fails and the
        # model never loads on a GPU (the Dockerfile says why).
        "USE_HUB_KERNELS": "0" if not code else env.get("USE_HUB_KERNELS", "0"),
    })
    if base_dir is not None:
        env["BASE_MODEL_DIR"] = str(base_dir)
    if start_from:
        env["FROM_MODEL_DIR"] = start_from["path"]
        # The weights an adapter was trained on: its base's, or those of
        # the model trained in full under it.
        if start_from["method"] == "lora":
            on = start_from.get("on")
            under = on["path"] if on else base_dir
            if under is not None:
                env["FROM_WEIGHTS_DIR"] = str(under)
    return env


def unpack_code(folder: Path, src: Path | None) -> Path:
    """The folder the owner's own code runs in, its file in it."""
    work = folder / "work"
    work.mkdir(parents=True, exist_ok=True)
    if src is not None:
        if src.name.endswith(".py"):
            shutil.copyfile(src, work / src.name)
        else:
            with tarfile.open(src) as tar:
                tar.extractall(work, filter="data")
    return work


def name_the_network(env: dict, folder: Path) -> None:
    """NCCL writes beside the job which network it took between the machines
    (trainer/run.py network_used reads it), unless the seller set its own."""
    if "NCCL_DEBUG" not in env:
        env.update({"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET", "NCCL_DEBUG_FILE": str(folder / "nccl-%p.txt")})


def across(place, each: int, job_json: str) -> list[str]:
    """One machine's command for a job that runs on every machine of its
    cluster: `each` processes here, one a GPU, joined with the others at the
    first machine's address."""
    return [sys.executable, "-m", "torch.distributed.run", "--nnodes", str(place.machines), "--nproc-per-node", str(each), "--node-rank", str(place.rank),
            "--master-addr", place.head, "--master-port", str(place.port), "--max-restarts", "0", RUNNER, job_json]
