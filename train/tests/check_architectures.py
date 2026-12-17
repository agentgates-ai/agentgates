"""Inside the image only: architectures.json (scripts/architectures.py, read
from the libraries' source) says what the image's own libraries hold.

    python3 -I tests/check_architectures.py trainer              # the trainer's Python
    /opt/engine/bin/python3 -I tests/check_architectures.py engine   # the engine's

The trainer's transformers names every class the file says it trains; the
engine's vLLM serves every architecture the file says it serves, and for the
listed models' architectures and a few others, vLLM's own inspection agrees
on whether an adapter is taken (where it can inspect one on a machine with no
GPU; one it cannot is said, not failed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FILE = Path("/opt/train/architectures.json")
SAMPLE = ["Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
          "LlamaForCausalLM", "Glm4MoeForCausalLM", "DeepseekV41ForCausalLM", "KimiK31ForConditionalGeneration"]


def trainer(a: dict) -> int:
    import transformers

    names = set(dir(transformers))
    missing = sorted(set(a["trains"]) - names)
    # Spreading: the sampled classes' own _no_split_modules agree with the file.
    spreads = set(a.get("spreads", []))
    differ = {}
    for arch in SAMPLE + ["LlavaForConditionalGeneration", "Mistral3ForConditionalGeneration"]:
        if arch in a["trains"]:
            named = bool(getattr(getattr(transformers, arch), "_no_split_modules", None))
            if named != (arch in spreads):
                differ[arch] = {"transformers": named, "file": arch in spreads}
    ok = not missing and not differ and transformers.__version__ == a["transformers"]
    print(json.dumps({"ok": ok, "transformers": transformers.__version__, "file": a["transformers"], "trains": len(a["trains"]), "spreads": len(spreads), "missing": missing[:20], "spreadDiffer": differ}))
    return 0 if ok else 1


def engine(a: dict) -> int:
    import vllm
    from vllm.model_executor.models import registry as R

    known = set(R._VLLM_MODELS)
    missing = sorted(set(a["serves"]) - known)
    lora, unread = {}, {}
    for arch in SAMPLE:
        try:
            info = R.ModelRegistry._try_inspect_model_cls(arch)
            lora[arch] = None if info is None else bool(info.supports_lora)
        except Exception as err:  # noqa: BLE001 - a model that will not import without a GPU is said
            unread[arch] = f"{type(err).__name__}: {str(err)[:120]}"
    differ = {k: {"vllm": v, "file": a["serves"].get(k, {}).get("adapters")} for k, v in lora.items() if v is not None and v != a["serves"].get(k, {}).get("adapters")}
    ok = not missing and not differ and vllm.__version__ == a["vllm"]
    print(json.dumps({"ok": ok, "vllm": vllm.__version__, "serves": len(a["serves"]), "missing": missing[:20], "adapters": lora, "differ": differ, "unread": unread}))
    return 0 if ok else 1


if __name__ == "__main__":
    a = json.loads(FILE.read_text("utf-8"))
    raise SystemExit({"trainer": trainer, "engine": engine}[sys.argv[1]](a))
