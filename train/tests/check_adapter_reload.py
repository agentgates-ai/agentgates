"""On CPU, with the trainer's libraries: an adapter saved the trainer's way
and loaded the way the serving process loads it (server/serve.py,
PeftModel.from_pretrained on the base) answers as it did when trained.

    python3 tests/check_adapter_reload.py

The small GLM-4.5 Air of tests/check_spread.py (Glm4Moe: PEFT adapts its
routed experts as one fused weight beside every linear layer, its router
left alone: trainer/adapter.py), the small GLM-5 Next (whose experts the
adapter leaves alone), and the small GLM-5.3, whose experts PEFT would adapt
and an adapter spread across GPUs leaves alone. For each: the adapter
attached as the trainer attaches it, from a random start that changes the
answer, saved with save_pretrained; the base loaded again and the adapter
loaded onto it, every key of it checked (strict); the answers to the same
tokens compared, and what PEFT says about keys it did not place.
"""

from __future__ import annotations

import json
import sys
import tempfile
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_spread as C  # noqa: E402


def reload(kind: str, work: Path) -> dict:
    import torch
    from peft import PeftModel

    folder = work / kind
    folder.mkdir()
    C.make(kind, folder)
    if C.left_alone(kind):
        C.adapter.leave_experts_alone(C.adapter.type_of(folder))
    model = C.load(str(folder))
    model.requires_grad_(False)
    peft = C.attach(model)
    peft.eval()
    ids = torch.tensor([C.TOKENS[0]])
    with torch.no_grad():
        trained = peft(input_ids=ids, use_cache=False).logits.float()
        with peft.disable_adapter():
            base = peft(input_ids=ids, use_cache=False).logits.float()
    saved = work / f"{kind}-adapter"
    peft.save_pretrained(str(saved))
    from safetensors import safe_open

    with safe_open(str(saved / "adapter_model.safetensors"), "pt") as h:
        keys = list(h.keys())
    out = {"model": kind, "adapterKeys": len(keys), "fusedExpertKeys": sum(1 for k in keys if ".experts." in k and not any(p.isdigit() for p in k.split(".experts.")[1].split(".")[:1])),
           "routerKeys": sum(1 for k in keys if ".mlp.gate." in k),
           "targetParameters": sorted(json.loads((saved / "adapter_config.json").read_text()).get("target_parameters") or [])[:6]}
    if C.left_alone(kind):
        # A serving process starts with PEFT as it ships, and reads from the
        # adapter whether it left the experts alone (server/serve.py).
        from peft.utils import transformers_weight_conversion as conversion

        kind_of = C.adapter.type_of(folder)
        conversion._MODEL_TO_CONVERSION_PATTERN[kind_of] = "qwen2_moe"
        out["experts"] = "untouched" if C.adapter.experts_untouched(saved) else "trained"
        if out["experts"] == "untouched":
            C.adapter.leave_experts_alone(kind_of)
    fresh = C.load(str(folder))
    fresh.requires_grad_(False)
    said = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            served = PeftModel.from_pretrained(fresh, str(saved), is_trainable=False)
        except Exception as err:  # noqa: BLE001 - said
            out["loadError"] = f"{type(err).__name__}: {str(err)[:300]}"
            return out
        said = [str(w.message)[:300] for w in caught if "key" in str(w.message).lower()]
    served.eval()
    with torch.no_grad():
        got = served(input_ids=ids, use_cache=False).logits.float()
    out["peftSaid"] = said[:3]
    out["sameAsTrained"] = bool(torch.allclose(got, trained, atol=1e-3, rtol=1e-3))
    out["trainedVsBase"] = float((trained - base).abs().max())
    out["reloadedVsTrained"] = float((got - trained).abs().max())
    try:
        PeftModel.from_pretrained(C.load(str(folder)), str(saved), is_trainable=False, strict_adapter_check="error")
        out["strictLoad"] = "every key placed"
    except Exception as err:  # noqa: BLE001
        out["strictLoad"] = f"{type(err).__name__}: {str(err)[:300]}"
    return out


def main() -> int:
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ("glm4", "glm5", "glm53-left"):
            r = reload(kind, Path(tmp))
            print(json.dumps(r), flush=True)
            results.append(r)
    ok = all(passed(r) for r in results)
    print(json.dumps({"ok": ok}))
    return 0 if ok else 1


def passed(r: dict) -> bool:
    """Reloaded as trained, and it says something: the adapter changes the
    answer, every key of it placed, PEFT silent on keys, the experts adapted
    as one fused weight exactly where PEFT adapts them (GLM-4.5 Air, not
    GLM-5 Next), and the router left alone (session 23: PEFT trained GLM-4.5
    Air's though the trainer's note said otherwise). The second model's
    review of session 22: on sameAsTrained alone, an adapter that changed
    nothing would pass."""
    fused = r.get("fusedExpertKeys", 0)
    return (r.get("sameAsTrained") is True and r.get("trainedVsBase", 0.0) > 0.0 and r.get("strictLoad") == "every key placed"
            and not r.get("peftSaid") and (fused > 0 if r.get("model") == "glm4" else fused == 0) and r.get("routerKeys", 1) == 0)


if __name__ == "__main__":
    sys.exit(main())
