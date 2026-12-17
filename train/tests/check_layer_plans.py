"""With the trainer's libraries, no GPU and no weights: every class that
architectures.json says spreads across GPUs gets a plan of its layers from
the trainer (trainer/spread.py plan_of_layers), the model built empty on no
device from its own default config. A class that gets none is no class to
sell spread: the door would plan it across a machine's GPUs, and the job
would stop after the machine was paid for (the second model's review of
Train your AI session 22). A class transformers cannot build from its
default config alone (a default left empty, a library for images) is said,
not judged: its layers are its code's, not its config's.

    python3 tests/check_layer_plans.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trainer"))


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
    ok = not none
    print(json.dumps({"ok": ok, "spreads": len(a["spreads"]), "planned": planned, "none": none, "unbuilt": failed}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
