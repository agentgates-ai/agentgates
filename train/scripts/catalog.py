"""Writes models.json: the base models a training machine comes with.

    python3 -I scripts/catalog.py > models.json

Reads each model's published repository at its newest revision and pins that
revision: every file the machine fetches, with its size and hash, and the
model's license file, read and hashed. A model is listed only when its own
repository holds a license file and that license is Apache-2.0 or MIT, its
architecture is one the trainer's libraries know without running code from
the repository, and it trains on at least one machine we sell.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

UA = {"User-Agent": "agentgates-train-catalog"}
HUB = "https://huggingface.co"

# GPU memory a machine's one GPU holds, in GB, and how many GPUs each plan has.
# A B300 is listed at 288 GB by one of its sellers and at 268 GB by another:
# the smaller number decides what fits.
GPU_GB = {"h100": 80, "rtxpro6000": 96, "h200": 141, "b200": 180, "b300": 268, "a100": 80, "rtx4090": 24, "rtx5090": 32}
# The last four are plain GPU machines (Train your AI session 15): an A100 is
# sold in its 80 GB model only.
SHAPES = ["1xh100", "1xrtxpro6000", "1xh200", "8xh200", "2xb200", "4xb200", "8xb200", "1xb300", "2xb300", "4xb300", "8xb300",
          "1xa100", "1xrtx4090", "1xrtx5090", "1xb200"]
# Training with adapters holds the weights and about a quarter more on each
# GPU; every weight trained (Adam, bf16) about eight times the weights.
LORA_ROOM = 1.25
FULL_ROOM = 8.0

LICENSE_FIRST_LINES = {
    "Apache-2.0": "Apache License",
    "MIT": "MIT License",
}

MODELS = [
    {"id": "qwen3-4b", "repo": "Qwen/Qwen3-4B-Instruct-2507", "name": "Qwen3 4B Instruct 2507", "maker": "Qwen (Alibaba Cloud)",
     "about": "Small and fast: a first run takes minutes, and every weight can be trained."},
    {"id": "qwen3-30b-a3b", "repo": "Qwen/Qwen3-30B-A3B-Instruct-2507", "name": "Qwen3 30B-A3B Instruct 2507", "maker": "Qwen (Alibaba Cloud)",
     "about": "A mixture of experts with 3 billion active parameters: strong for its speed."},
    {"id": "qwen3-32b", "repo": "Qwen/Qwen3-32B", "name": "Qwen3 32B", "maker": "Qwen (Alibaba Cloud)",
     "about": "Dense 32 billion parameters, thinks before it answers."},
    {"id": "qwen3.8-27b", "repo": "Qwen/Qwen3.8-27B", "name": "Qwen3.8 27B", "maker": "Qwen (Alibaba Cloud)",
     "about": "Dense 27 billion parameters, from August 2026."},
    {"id": "qwen3.6-35b-a3b", "repo": "Qwen/Qwen3.6-35B-A3B", "name": "Qwen3.6 35B-A3B", "maker": "Qwen (Alibaba Cloud)",
     "about": "A mixture of experts with 3 billion active parameters, from 2026."},
]

KEEP_SUFFIXES = (".safetensors", ".json", ".jinja", ".model", ".tiktoken", ".txt")
DROP_PARTS = ("original/", "gguf", "onnx/", "openvino/", "figures/", "assets/", "images/", "docs/", "examples/")


def get(url: str, binary: bool = False):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
                return data if binary else json.loads(data.decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise SystemExit(f"no answer from {url}")


def kept(name: str) -> bool:
    low = name.lower()
    if any(p in low for p in DROP_PARTS):
        return False
    base = low.rsplit("/", 1)[-1]
    if base.startswith(("license", "licence", "notice")) or base == "readme.md":
        return True
    return low.endswith(KEEP_SUFFIXES) and not low.endswith(".py")


def entry_for(spec: dict) -> dict:
    info = get(f"{HUB}/api/models/{spec['repo']}?blobs=true")
    if info is None:
        raise SystemExit(f"{spec['repo']}: not found")
    if info.get("gated") or info.get("private"):
        raise SystemExit(f"{spec['repo']}: gated or private")
    revision = info["sha"]
    files = []
    licenses = []
    for s in info.get("siblings", []):
        name = s["rfilename"]
        if not kept(name):
            continue
        lfs = s.get("lfs") or {}
        size = s.get("size") if s.get("size") is not None else lfs.get("size")
        if size is None:
            raise SystemExit(f"{spec['repo']}: {name} has no size")
        f = {"name": name, "size": size}
        if lfs.get("sha256"):
            f["sha256"] = lfs["sha256"]
        elif s.get("blobId"):
            f["blob"] = s["blobId"]
        else:
            raise SystemExit(f"{spec['repo']}: {name} has no hash")
        files.append(f)
        if name.rsplit("/", 1)[-1].upper().startswith(("LICENSE", "LICENCE")):
            licenses.append(name)
    if not licenses:
        raise SystemExit(f"{spec['repo']}: no license file in the repository")
    lic_name = licenses[0]
    text = get(f"{HUB}/{spec['repo']}/resolve/{revision}/{lic_name}", binary=True)
    first = next((l.strip() for l in text.decode("utf-8", "replace").splitlines() if l.strip()), "")
    spdx = next((k for k, head in LICENSE_FIRST_LINES.items() if first.startswith(head)), None)
    if spdx is None:
        raise SystemExit(f"{spec['repo']}: its license file begins \"{first[:60]}\", not Apache-2.0 or MIT")
    card = (info.get("cardData") or {}).get("license", "")
    if card.lower() != spdx.lower():
        raise SystemExit(f"{spec['repo']}: the card says {card} and the license file says {spdx}")
    config = get(f"{HUB}/{spec['repo']}/resolve/{revision}/config.json")
    if config.get("auto_map"):
        raise SystemExit(f"{spec['repo']}: needs code from its repository")
    # Its tokenizer and processor too: the trainer loads them with no code
    # from the repository, and with no tokenizer package beyond the image's.
    names = {f["name"] for f in files}
    for side in ("tokenizer_config.json", "processor_config.json", "preprocessor_config.json"):
        if side in names:
            side_cfg = get(f"{HUB}/{spec['repo']}/resolve/{revision}/{side}") or {}
            if side_cfg.get("auto_map"):
                raise SystemExit(f"{spec['repo']}: its {side} needs code from its repository")
    if "tokenizer.json" not in names:
        raise SystemExit(f"{spec['repo']}: no tokenizer.json at its root (the trainer reads no other tokenizer format)")
    weights = sum(f["size"] for f in files if f["name"].endswith(".safetensors"))
    total = sum(f["size"] for f in files)
    gb = weights / 1e9
    fits = [s for s in SHAPES if gb * LORA_ROOM <= GPU_GB[s.split("x", 1)[1]]]
    full = [s for s in SHAPES if gb * FULL_ROOM <= GPU_GB[s.split("x", 1)[1]]]
    if not fits:
        raise SystemExit(f"{spec['repo']}: {gb:.1f} GB trains on no machine we sell, one GPU each")
    params = (info.get("safetensors") or {}).get("total")
    return {
        "id": spec["id"], "name": spec["name"], "maker": spec["maker"], "repo": spec["repo"], "revision": revision,
        "license": {"spdx": spdx, "file": lic_name, "sha256": hashlib.sha256(text).hexdigest(), "first_line": first[:80]},
        "architecture": (config.get("architectures") or [None])[0], "model_type": config.get("model_type"),
        "params": params,
        # Its text part's sizes: a row's memory per token when trained (the
        # door's hub.py token_bytes).
        "vocab": (config.get("text_config") or config).get("vocab_size"), "hidden": (config.get("text_config") or config).get("hidden_size"),
        "layers": (config.get("text_config") or config).get("num_hidden_layers"),
        "bytes": total, "fits": fits, "full_fits": full, "about": spec["about"],
        # A mixture of experts: adapters take no dropout there (PEFT wraps its
        # fused experts, and refuses dropout on them).
        "moe": "moe" in str(config.get("model_type", "")) or "moe" in str((config.get("text_config") or {}).get("model_type", "")),
        # Its routed experts a layer (the door's hub.py experts_of): spread
        # across GPUs, the trainer keeps them whole on their GPU when they
        # divide by the GPUs and its model type keeps them so.
        "experts": next((v for k in ("n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts", "num_routed_experts")
                         if isinstance(v := (config.get("text_config") or config).get(k), int) and v > 1), None),
        # One expert's width (the door's hub.py expert_width_of): how much
        # room a mixture's experts need at 4 bits, and whether one layer's
        # tensor stays within what bitsandbytes counts.
        "expert_width": next((v for k in ("moe_intermediate_size", "expert_intermediate_size", "intermediate_size")
                              if isinstance(v := (config.get("text_config") or config).get(k), int) and v > 0), None)
        if ("moe" in str(config.get("model_type", "")) or "moe" in str((config.get("text_config") or {}).get("model_type", ""))
            or any(isinstance((config.get("text_config") or config).get(k), int) and (config.get("text_config") or config).get(k) > 1
                   for k in ("n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts", "num_routed_experts"))) else None,
        "files": sorted(files, key=lambda f: f["name"]),
    }


def main() -> None:
    models = [entry_for(spec) for spec in MODELS]
    out = {
        "version": time.strftime("%Y-%m-%d", time.gmtime()),
        "weights_url": HUB + "/{repo}/resolve/{revision}/{name}",
        "licenses": "Apache-2.0 or MIT, each read from the model's own license file at its revision",
        "models": models,
    }
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    for m in models:
        print(f"{m['id']}: {m['license']['spdx']} ({m['license']['file']}), {m['bytes'] / 1e9:.1f} GB, {len(m['files'])} files, fits {m['fits']}, full {m['full_fits']}", file=sys.stderr)


if __name__ == "__main__":
    main()
