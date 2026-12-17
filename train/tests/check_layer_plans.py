"""With the trainer's libraries, no GPU and no weights: every class that
architectures.json says spreads across GPUs gets a plan of its layers from
the trainer (trainer/spread.py plan_of_layers), the model built empty on no
device from its own default config. A class that gets none is no class to
sell spread: the door would plan it across a machine's GPUs, and the job
would stop after the machine was paid for (the second model's review of
Train your AI session 22). A class transformers cannot build from its
default config alone is allowed only when named below with its reason.

    python3 tests/check_layer_plans.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trainer"))


# The classes transformers cannot build from their default config alone,
# each for a setting its default leaves empty (a head size, layer types, a
# vocabulary map, an experts count), read on 2026-12-17 (transformers
# 5.26.0). Their layers are made in a numbered list whatever the config
# says (the second model's review of session 22, class by class). Any other
# class that does not build fails the check: it may be a new reason.
EXPECTED_UNBUILT = {
    "ChameleonForConditionalGeneration", "CohereCompassForCausalLM", "CohereCompassForConditionalGeneration", "DbrxForCausalLM",
    "DeepseekOcr2ForConditionalGeneration", "DiffusionGemmaForBlockDiffusion", "Dots1ForCausalLM", "Emu3ForConditionalGeneration",
    "Granite4VisionForConditionalGeneration", "HunYuanDenseV1ForCausalLM", "HunYuanMoEV1ForCausalLM", "HunYuanVLForConditionalGeneration",
    "Lfm2MoeForCausalLM", "MinistralForCausalLM", "NemotronForCausalLM",
}


def main() -> int:
    import transformers

    import spread

    a = json.loads((HERE.parent / "architectures.json").read_text())
    none, failed, planned = [], {}, 0
    for name in a["spreads"]:
        cls = getattr(transformers, name, None)
        if cls is None:
            failed[name] = "transformers names no such class"
            continue
        try:
            plan = spread.plan_of_layers(cls, cls.config_class())
        except Exception as err:  # noqa: BLE001 - said, judged below
            failed[name] = f"{type(err).__name__}: {str(err)[:160]}"
            continue
        if plan:
            planned += 1
        else:
            none.append(name)
    unexpected = {k: v for k, v in failed.items() if k not in EXPECTED_UNBUILT}
    ok = not none and not unexpected
    print(json.dumps({"ok": ok, "spreads": len(a["spreads"]), "planned": planned, "none": none, "unexpectedUnbuilt": unexpected,
                      "expectedUnbuilt": sorted(failed.keys() & EXPECTED_UNBUILT), "nowBuilt": sorted(EXPECTED_UNBUILT - failed.keys())}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
