"""On CPU, with the trainer's libraries: Kimi delta attention worked out in
parts (trainer/kda.py) gives what transformers' own gives, forward and back,
in less memory.

    python3 tests/check_kda.py

For each model type that has it (GLM-5 Next, Kimi Linear, Bailing hybrid), on
random numbers: rows shorter and longer than a stretch of 64 and no whole
number of them, one and two rows, a state carried in and out. The answer and
every gradient agree to a hundred-thousandth of their largest. Then a small
GLM-5 Next whole: its answer and an adapter's gradients to the rounding of
its 16-bit numbers. And, counted by trainer/rowroom.py on GLM-5.3 Flash at its
real size, a row takes less than a third of what it took.
"""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trainer"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import check_spread as cs  # noqa: E402
import kda  # noqa: E402
import rowroom  # noqa: E402

FLASH = ("zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c")


def one(plain, b: int, s: int, h: int, d: int, state: bool) -> dict:
    import torch

    gen = torch.Generator().manual_seed(b * 1000 + s)
    make = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    given = {"query": make(b, s, h, d), "key": make(b, s, h, d), "value": make(b, s, h, d), "g": -5 * torch.rand(b, s, h, d, generator=gen), "beta": torch.rand(b, s, h, generator=gen)}
    weigh, start = make(b, s, h, d), make(b, h, d, d) if state else None
    got = []
    for f in (plain, kda.chunk_kimi_delta_attention):
        x = {k: v.clone().requires_grad_(True) for k, v in given.items()}
        out, last = f(**x, initial_state=start, output_final_state=True, use_qk_l2norm_in_kernel=True)
        ((out * weigh).sum() + last.square().sum()).backward()
        got.append({"out": out.detach(), "state": last.detach(), **{f"grad {k}": v.grad for k, v in x.items()}})
    worst = {k: float((got[0][k] - got[1][k]).abs().max() / got[0][k].abs().max().clamp_min(1e-30)) for k in got[0]}
    return {"rows": b, "tokens": s, "heads": h, "numbers": d, "stateIn": state, "worst": max(worst.values()), "where": max(worst, key=worst.get), "ok": max(worst.values()) < 1e-5}


def whole() -> dict:
    """A small GLM-5 Next, its linear layers as transformers works them out
    and in parts."""
    import torch

    module = importlib.import_module("transformers.models.glm5_next.modeling_glm5_next")
    plain = module.chunk_kimi_delta_attention
    got = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "glm5"
        folder.mkdir()
        cs.make("glm5", folder)
        for f in (plain, kda.chunk_kimi_delta_attention):
            module.chunk_kimi_delta_attention = f
            model = cs.load(str(folder))
            model.requires_grad_(False)
            answer = cs.forward(model, 0)
            got.append({"answer": answer, **cs.adapter_step(cs.attach(model), 0)})
        module.chunk_kimi_delta_attention = plain
    worst = {k: float((got[0][k].float() - got[1][k].float()).abs().max() / got[0][k].float().abs().max().clamp_min(1e-30)) for k in got[0]}
    return {"model": "a small GLM-5 Next", "compared": len(worst), "worst": max(worst.values()), "where": max(worst, key=worst.get), "ok": max(worst.values()) < 0.06}


def room() -> dict:
    from door import hub

    config = hub._get(f"{hub.HUB}/{FLASH[0]}/raw/{FLASH[1]}/config.json", binary=True)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "config.json").write_bytes(config)
        before = rowroom.rows(tmp, [1024, 4096], lean=False)["rows"]
        after = rowroom.rows(tmp, [1024, 4096])["rows"]
    out = {"model": FLASH[0], "beforeGb": {k: round(v["bytes"] / 1e9, 2) for k, v in before.items()}, "afterGb": {k: round(v["bytes"] / 1e9, 2) for k, v in after.items()}, "at": after["4096"]["at"][-60:]}
    return {**out, "ok": all(3 * after[k]["bytes"] < before[k]["bytes"] for k in before)}


def main() -> int:
    import torch
    import transformers

    ok = True
    for name in sorted(set(kda.MODULES.values())):
        plain = importlib.import_module(f"transformers.models.{name}.modeling_{name}").chunk_kimi_delta_attention
        for case in ((1, 30, 2, 16, False), (1, 64, 2, 16, True), (2, 200, 4, 32, True), (1, 517, 2, 20, False)):
            r = {"type": name, **one(plain, *case)}
            ok = ok and r["ok"]
            print(json.dumps(r), flush=True)
    for r in (whole(), room()):
        ok = ok and r["ok"]
        print(json.dumps(r), flush=True)
    assert kda.install("glm5_next") and not kda.install("qwen3")
    print(json.dumps({"ok": ok, "torch": torch.__version__, "transformers": transformers.__version__}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
