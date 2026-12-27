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
    # Experts kept whole when spread (expertsWhole, by model type): the
    # trainer's own rule on the installed transformers and PEFT agrees with
    # the file for a sample of mixtures, both ways.
    sys.path.insert(0, "/opt/train/trainer")
    import spread
    from transformers import AutoConfig

    whole = set(a.get("expertsWhole", []))
    experts_differ = {}
    for model_type in ("glm5_next", "glm4_moe", "qwen3_5_moe", "qwen3_moe", "qwen4_moe", "deepseek_v3", "gpt_oss", "mixtral"):
        try:
            live = spread.experts_planned(AutoConfig.for_model(model_type)) and not spread.adapter_takes_experts_of_type(model_type)
        except Exception as err:  # noqa: BLE001 - said in the result
            experts_differ[model_type] = f"unread: {type(err).__name__}: {str(err)[:100]}"
            continue
        if live != (model_type in whole):
            experts_differ[model_type] = {"trainer": live, "file": model_type in whole}
    # Experts read at 4 bits (fourBitExperts, by model type): each experts
    # class of the model's modeling file, built on no device from the
    # model's own config, has the layout trainer/fourbit.py reads, and PEFT
    # leaves the experts alone; for a sample of mixtures, both ways.
    four = set(a.get("fourBitExperts", []))
    four_differ = {}
    for model_type in ("qwen3_5_moe", "qwen4_moe", "glm5_next", "gemma4", "mistral4", "qwen3_moe", "glm4_moe", "gpt_oss", "mixtral"):
        try:
            live = (four_bit_readable(model_type) and not spread.adapter_takes_experts_of_type(model_type)
                    and model_type not in a.get("notFourBit", {}))
        except Exception as err:  # noqa: BLE001 - said in the result
            four_differ[model_type] = f"unread: {type(err).__name__}: {str(err)[:100]}"
            continue
        if live != (model_type in four):
            four_differ[model_type] = {"trainer": live, "file": model_type in four}
    # The kinds the door lets through are those AutoConfig opens.
    from transformers import CONFIG_MAPPING

    kinds_differ = sorted(set(CONFIG_MAPPING.keys()) ^ set(a["kinds"]))
    # What the door refuses for its tokenizer needs a library this image lacks.
    from transformers.utils import is_sentencepiece_available, is_tiktoken_available

    readers = [name for name, held in (("tiktoken", is_tiktoken_available()), ("sentencepiece", is_sentencepiece_available())) if held]
    ok = (not missing and not differ and not experts_differ and not four_differ and not kinds_differ and not readers
          and transformers.__version__ == a["transformers"])
    print(json.dumps({"ok": ok, "transformers": transformers.__version__, "file": a["transformers"], "trains": len(a["trains"]), "spreads": len(spreads),
                      "expertsWhole": len(whole), "fourBitExperts": len(four), "missing": missing[:20], "spreadDiffer": differ, "expertsDiffer": experts_differ,
                      "fourBitDiffer": four_differ, "kindsDiffer": kinds_differ[:20], "tokenizerReadersHeld": readers}))
    return 0 if ok else 1


def four_bit_readable(model_type: str) -> bool:
    """Whether every experts class of this model type's modeling file reads
    at 4 bits the way trainer/fourbit.py does: built on no device from the
    model's own text config, it is not transposed, its gate and up come one
    after the other, it has no bias and no norm after each expert, and it
    holds only fourbit.EXPERT_PARAMS."""
    import importlib
    import inspect

    import torch
    import transformers
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import model_type_to_module_name

    sys.path.insert(0, "/opt/train/trainer")
    import fourbit

    config = AutoConfig.for_model(model_type)
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    # A family whose default config is its dense model (Gemma 4) leaves its
    # mixture's sizes empty: small ones, to build its experts class.
    # Only these names are read: a config can refuse to give another one at
    # its top (Gemma 4's head_dim is per layer).
    for name in list(vars(text)):
        if not (name in fourbit.EXPERT_KEYS or name in ("num_experts_per_tok", "top_k_experts") or name.endswith("intermediate_size")):
            continue
        if vars(text).get(name) is None:
            setattr(text, name, 2 if name in ("num_experts_per_tok", "top_k_experts") else 64 if name.endswith("intermediate_size") else 4)
    folder = model_type_to_module_name(model_type)
    files = sorted((Path(transformers.__file__).parent / "models" / folder).glob("modeling_*.py"))
    modules = [importlib.import_module(f"transformers.models.{folder}.{f.stem}") for f in files]
    found = 0
    for mod in modules:
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ != mod.__name__ or not hasattr(cls, "_apply_gate") or not hasattr(cls.__init__, "__wrapped__"):
                continue
            with torch.device("meta"):
                experts = cls(text)
            found += 1
            weights = {n for n, _ in experts.named_parameters(recurse=False)}
            if experts.is_transposed or not experts.is_concatenated or experts.has_bias or getattr(experts, "has_post_expert_norm", False):
                return False
            if not weights or not weights <= set(fourbit.EXPERT_PARAMS) or "down_proj" not in weights:
                return False
    return found > 0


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
