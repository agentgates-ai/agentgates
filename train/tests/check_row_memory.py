"""On CPU, with the trainer's libraries: the memory a row takes beside the
weights while an adapter trains, counted on the models themselves
(trainer/rowroom.py), and held against what the door plans with
(door/hub.py row_need).

    python3 tests/check_row_memory.py method
    python3 tests/check_row_memory.py [<org>/<name> ...]

method: rowroom.py's way of counting (tensors that hold no numbers) against
what PyTorch says it held in a real step of the same small model (its own
memory events): Qwen3's plain layers, Gemma 2's attention of every pair,
GLM-5 Next's linear and sparse layers and DeepSeek V4's compressed ones. It
passes when none is counted under what was held (by more than a twentieth),
nor a quarter over it.

The models: each at its real size from its config alone, on rows of 1,024 and
4,096 tokens (and 16,384 where the door plans one). It passes when the door
counts at least what was measured, and no more than twice.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trainer"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import rowroom  # noqa: E402

MODELS = {
    "zai-org/GLM-5.3-Flash": "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
    "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
    "deepseek-ai/DeepSeek-V4-Pro": "b5968e9190ef611bbf34a7229255be88a0e937c1",
    "deepseek-ai/DeepSeek-V4-Flash": "60d8d70770c6776ff598c94bb586a859a38244f1",
    "deepseek-ai/DeepSeek-V3.2": "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6",
    "openai/gpt-oss-120b": "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
    "openai/gpt-oss-20b": "6cee5e81ee83917806bbde320786a8fb61efebee",
    "Qwen/Qwen3.6-35B-A3B": "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
    "Qwen/Qwen3-30B-A3B": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
    "MiniMaxAI/MiniMax-M2.5": "36f171c15db66576b4b40a4011eb77fe9ac770c2",
    "zai-org/GLM-4.5-Air": "a24ceef6ce4f3536971efe9b778bdaa1bab18daa",
    "XiaomiMiMo/MiMo-V2-Flash": "7bcd25152243a37043045e8196144c8b65e11494",
}
LENGTHS = (1024, 4096)


def held_for_real(folder: str, tokens: int) -> int:
    """The most PyTorch held in one step of the model itself, less its
    weights, by its own memory events."""
    import torch
    import transformers
    from peft import get_peft_model
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoConfig, AutoModelForCausalLM

    import adapter
    import kda

    config = AutoConfig.from_pretrained(folder)
    kda.install(config.model_type)
    adapter.leave_experts_alone(config.model_type)
    cls = getattr(transformers, (config.architectures or [""])[0], None) or AutoModelForCausalLM
    model = cls._from_config(config, dtype=torch.bfloat16)
    model.requires_grad_(False)
    model = get_peft_model(model, adapter.lora_config(16, 32, 0.0, config.model_type))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    ids = torch.randint(3, 500, (1, tokens), generator=torch.Generator().manual_seed(1))

    def step() -> None:
        for p in model.parameters():
            p.grad = None
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1)
        out.logits.float().sum().backward()

    step()  # what is made once
    for p in model.parameters():
        p.grad = None
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as seen:
        step()
    held = most = 0
    for _, n in sorted((e.start_ns(), e.nbytes()) for e in seen.profiler.kineto_results.events() if e.name() == "[memory]"):
        held += n
        most = max(most, held)
    return most


def method() -> bool:
    import check_spread as cs
    import transformers as t

    small = dict(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, head_dim=32,
                 max_position_embeddings=8192, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    long = {"max_position_embeddings": 8192}
    made = {
        "qwen3": (t.Qwen3Config(**small), "Qwen3ForCausalLM"),
        "gemma2": (t.Gemma2Config(**small, query_pre_attn_scalar=32, sliding_window=64), "Gemma2ForCausalLM"),
        "glm5_next": (t.Glm5NextConfig(text_config={**cs.GLM5_TEXT, **long}, vision_config=dict(cs.GLM5_VISION), **cs.GLM5_TOP), "Glm5NextForConditionalGeneration"),
        "deepseek_v4": (t.DeepseekV4Config(**{**cs.V4, **long}), "DeepseekV4ForCausalLM"),
    }
    ok = True
    for kind, (config, arch) in made.items():
        config.architectures = [arch]
        with tempfile.TemporaryDirectory() as tmp:
            config.save_pretrained(tmp)
            for tokens in (512, 2048):
                # (Both on this CPU, its own attention and all.)
                counted = rowroom.rows(tmp, [tokens], gpu=False)
                got = counted["rows"][str(tokens)]
                real = held_for_real(tmp, tokens)
                r = {"type": kind, "tokens": tokens, "counted": got["bytes"], "held": real, "ratio": round(got["bytes"] / real, 3), "at": got["at"], "attention": counted["attention"]}
                r["ok"] = 0.95 <= r["ratio"] <= 1.25
                ok = ok and r["ok"]
                print(json.dumps(r), flush=True)
    return ok


def models(names: list[str]) -> bool:
    from door import hub

    ok = True
    for name in names:
        entry = hub.read_entry(name, MODELS[name])
        with tempfile.TemporaryDirectory() as tmp:
            config = hub._get(f"{hub.HUB}/{name}/raw/{MODELS[name]}/config.json", binary=True)
            Path(tmp, "config.json").write_bytes(config)
            try:
                counted = rowroom.rows(tmp, list(LENGTHS))
            except Exception as err:  # noqa: BLE001 - said, and the check fails
                import traceback

                print(json.dumps({"model": name, "ok": False, "failed": f"{type(err).__name__}: {str(err)[:500]}", "at": traceback.format_exc().splitlines()[-12:]}), flush=True)
                ok = False
                continue
        r = {"model": name, "type": counted["model_type"], "attention": counted["attention"], "seconds": counted["seconds"], "rows": {}}
        good = True
        for tokens, got in counted["rows"].items():
            n = int(tokens)
            door = hub.row_need(entry, n, spread=True) - 2 * int(entry["vocab"] or 0) * n
            r["rows"][tokens] = {"measuredGb": round(got["bytes"] / 1e9, 2), "doorGb": round(door / 1e9, 2), "at": got["at"][-70:]}
            good = good and got["bytes"] <= door <= 2 * got["bytes"]
        r["ok"] = good
        ok = ok and good
        print(json.dumps(r), flush=True)
    return ok


SHOWN = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size", "moe_intermediate_size", "num_experts_per_tok",
         "n_routed_experts", "num_experts", "num_local_experts", "n_shared_experts", "shared_expert_intermediate_size", "index_n_heads", "hc_mult", "linear_attn_config",
         "expert_intermediate_size", "vocab_size", "first_k_dense_replace")


def survey(names: list[str]) -> bool:
    """Each named model's rows and sizes, for the door's table to be made
    from (scripts/row_table.py): nothing is held against anything."""
    from door import hub

    for name in names:
        try:
            config = hub._get(f"{hub.HUB}/{name}/raw/main/config.json", binary=True)
            c = json.loads(config)
            text = c.get("text_config") if isinstance(c.get("text_config"), dict) else c
            with tempfile.TemporaryDirectory() as tmp:
                Path(tmp, "config.json").write_bytes(config)
                counted = rowroom.rows(tmp, [1024, 4096, 16384])
            print(json.dumps({"model": name, "type": counted["model_type"], "attention": counted["attention"], "seconds": counted["seconds"],
                              "rows": {k: v["bytes"] for k, v in counted["rows"].items()}, "at": counted["rows"]["4096"]["at"][-60:],
                              "sizes": {k: text.get(k) for k in SHOWN if text.get(k) is not None}, "kinds": sorted(set(text.get("layer_types") or []))}), flush=True)
        except Exception as err:  # noqa: BLE001
            print(json.dumps({"model": name, "failed": f"{type(err).__name__}: {str(err)[:300]}"}), flush=True)
    return True


def main() -> int:
    import torch
    import transformers

    asked = sys.argv[1:]
    ok = method() if asked == ["method"] else survey(asked[1:]) if asked[:1] == ["survey"] else models(asked or list(MODELS))
    print(json.dumps({"ok": ok, "torch": torch.__version__, "transformers": transformers.__version__}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
