"""With the trainer's libraries, no GPU and no weights: every class that
architectures.json says trains takes the trainer's adapter (trainer/adapter.py
lora_config), the model built empty on no device from its own default config.
One that PEFT refuses would be sold, and its job would fail once the machine
was paid for: NVIDIA's Nemotron 3 was, for one layer's name (Train your AI
session 32). A class transformers cannot build from its default config alone
is allowed only when named below.

    python3 tests/check_adapters_attach.py [<part> <of parts>]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trainer"))
sys.path.insert(0, str(HERE))

import adapter  # noqa: E402
from check_layer_plans import EXPECTED_UNBUILT  # noqa: E402

# Classes whose default config alone builds no model, for a setting it leaves
# empty or its own numbers that do not agree, read on 2026-12-26
# (transformers 5.26.0). Qwen4Exp's (Qwen3.8 Flash Next) takes the adapter on
# the model's own config (tests/check_row_memory.py survey).
ALLOWED = {"ReformerModelWithLMHead", "AyaVisionForConditionalGeneration", "Gemma4AssistantForCausalLM", "Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration"}


def main() -> int:
    import torch
    import transformers
    from peft import get_peft_model

    a = json.loads((HERE.parent / "architectures.json").read_text())
    names = a["trains"]
    if len(sys.argv) == 3:
        names = names[int(sys.argv[1])::int(sys.argv[2])]
    refused, unbuilt, attached = {}, {}, 0
    for name in names:
        cls = getattr(transformers, name, None)
        try:
            config = cls.config_class()
            with torch.device("meta"):
                model = cls._from_config(config)
        except Exception as err:  # noqa: BLE001 - judged below
            unbuilt[name] = f"{type(err).__name__}: {str(err)[:140]}"
            continue
        try:
            with torch.device("meta"):
                peft = get_peft_model(model, adapter.lora_config(4, 8, 0.0, config.model_type))
            if not any(p.requires_grad for p in peft.parameters()):
                raise ValueError("nothing of it trains")
            attached += 1
        except Exception as err:  # noqa: BLE001 - said, and the check fails
            refused[name] = f"{type(err).__name__}: {str(err)[:220]}"
    bad = {k: v for k, v in refused.items() if k not in ALLOWED}
    odd = {k: v for k, v in unbuilt.items() if k not in EXPECTED_UNBUILT and k not in ALLOWED}
    print(json.dumps({"ok": not bad and not odd, "asked": len(names), "attached": attached, "refused": bad, "unbuilt": odd}, indent=1))
    return 0 if not bad and not odd else 1


if __name__ == "__main__":
    sys.exit(main())
