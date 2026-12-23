"""The weights an adapter trains on, when they are a model's of the owner's
own and not a base model's: that model's files written again at 16 bits into
the job's folder, before any GPU starts.

    python3 weights16.py <the model's folder> <where they go>

A model trained in full (every weight) is saved at 32 bits. An adapter on top
of it trains on its weights read at 16 bits, and is served on them so. The
door runs this first (door/jobs.py), the trainer loads the model from what it
wrote, and the trained model carries those files (its "weights" folder), so
the adapter is served on the very files it trained on, whatever becomes of
the model it was trained on top of: at 16 bits, and at 4 bits too (the
trainer and the inference engine then make their 4 bits from the same 16).
Half the size it was, it opens wherever that model did.

Every number at 64, 32 or 16 (half) bits is written as bf16, rounded as
PyTorch rounds it when the trainer and the serving processes load a model, but
the parts the model's own code keeps at 32 bits (transformers'
_keep_in_fp32_modules_strict: a mixture's router, a few convolutions), kept as
they are. One piece of a tensor in memory at a time, however large the model.
Its configuration, tokenizer and chat templates are copied; nothing else is
(the trainer's own record of its settings is a pickle, and no loader reads
it).
"""

from __future__ import annotations

import json
import math
import re
import resource
import shutil
import sys
import time
from pathlib import Path

TEXT = (".json", ".txt", ".jinja", ".model", ".tiktoken")
# transformers' CHAT_TEMPLATE_DIR.
TEMPLATES = "additional_chat_templates"
BYTES = {"F64": 8, "F32": 4, "F16": 2}
# How wide a value of each kind is, for the order a file holds them in: the
# widest first (safetensors' own order), so none starts at a place its kind
# cannot be read from.
WIDTH = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2}
# Values read, rounded and written at a time.
VALUES = 16 << 20


def sixteen(data: bytes, dtype: str) -> bytes:
    """These numbers as bf16, rounded as a loader rounds them."""
    import torch

    kind = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16}[dtype]
    return torch.frombuffer(bytearray(data), dtype=kind).to(torch.bfloat16).view(torch.uint8).numpy().tobytes()


def kept_at_32(folder: Path) -> list[str]:
    """The names (as transformers matches them, a pattern found anywhere in a
    weight's name) of what this model's own code keeps at 32 bits wherever it
    runs at 16. The model is built empty, on no device."""
    import torch
    import transformers
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(folder), trust_remote_code=False)
    cls = getattr(transformers, (getattr(cfg, "architectures", None) or [""])[0], None)
    if cls is None:
        return []
    with torch.device("meta"):
        model = cls(cfg)
    return sorted(getattr(model, "_keep_in_fp32_modules_strict", None) or [])


def write_file(src: Path, dst: Path, keep: list[str], to16=sixteen) -> int:
    """One safetensors file written again, and how many bytes of tensors it
    holds now."""
    with src.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
        start = 8 + n
        meta = head.pop("__metadata__", None)
        kinds = {name: "BF16" if t["dtype"] in BYTES and not any(re.search(k.replace("*", ".*"), name) for k in keep) else t["dtype"] for name, t in head.items()}
        tensors = sorted(head.items(), key=lambda kv: (-WIDTH.get(kinds[kv[0]], 1), kv[0]))
        new: dict = {"__metadata__": meta} if meta else {}
        at = 0
        for name, t in tensors:
            begin, end = t["data_offsets"]
            size = 2 * math.prod(t["shape"]) if kinds[name] != t["dtype"] else end - begin
            new[name] = {"dtype": kinds[name], "shape": t["shape"], "data_offsets": [at, at + size]}
            at += size
        text = json.dumps(new, separators=(",", ":")).encode("utf-8")
        text += b" " * (-len(text) % 8)
        with dst.open("wb") as g:
            g.write(len(text).to_bytes(8, "little") + text)
            for name, t in tensors:
                begin, end = t["data_offsets"]
                rounds = kinds[name] != t["dtype"]
                step = VALUES * (BYTES[t["dtype"]] if rounds else 1)
                f.seek(start + begin)
                left = end - begin
                while left > 0:
                    data = f.read(min(step, left))
                    if not data:
                        raise SystemExit(f"{src.name} ends before its last weight")
                    g.write(to16(data, t["dtype"]) if rounds else data)
                    left -= len(data)
    return at


def write(src: Path, dst: Path, keep: list[str] | None = None, to16=sixteen) -> dict:
    files = sorted(p for p in src.iterdir() if p.is_file())
    weights = [p for p in files if p.suffix == ".safetensors"]
    if not weights or not (src / "config.json").is_file():
        raise SystemExit(f"{src.name} holds no weights in safetensors beside a config.json, so no adapter trains on top of it")
    keep = kept_at_32(src) if keep is None else keep
    dst.mkdir(parents=True)
    total = sum(write_file(p, dst / p.name, keep, to16) for p in weights)
    for p in files:
        if p.suffix not in TEXT:
            continue
        if p.name.endswith(".safetensors.index.json"):
            index = json.loads(p.read_text("utf-8"))
            index.setdefault("metadata", {})["total_size"] = total
            (dst / p.name).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        else:
            shutil.copyfile(p, dst / p.name)
    # A tokenizer with more than one chat template keeps the others in this
    # folder, the one a chat with tools is written by among them.
    more = src / TEMPLATES
    if more.is_dir():
        (dst / TEMPLATES).mkdir()
        for p in sorted(more.glob("*.jinja")):
            shutil.copyfile(p, dst / TEMPLATES / p.name)
    return {"files": len(weights), "bytes": total, "kept": keep}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: weights16.py <the model's folder> <where they go>")
    started = time.time()
    made = write(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"[trainer] the weights it trains on: {made['files']} files at 16 bits, {made['bytes'] / 1e9:.1f} GB"
          + (f" (kept at 32 bits, as the model's own code keeps them: {', '.join(made['kept'])})" if made["kept"] else "")
          + f", written in {time.time() - started:.0f} s with {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB of memory at most", flush=True)
