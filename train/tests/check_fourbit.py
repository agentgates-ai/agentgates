"""On CPU, in the image's workflow: a mixture of experts at 4 bits
(trainer/fourbit.py), held to what the engine's loader holds
(server/fourbit_engine.py).

A tiny Qwen3.5 mixture (the family of Qwen3.6 35B-A3B), saved the way its
repository ships its experts (one tensor a projection), loaded the
trainer's way: BitsAndBytesConfig NF4 with its scales quantized again, the
experts made 4 bits as they load. Checked:

1. every experts tensor is held at 4 bits, and its bytes and quantization
   state are those `fourbit.quantize` makes from the same tensor of the
   model's files, which is the call the engine's loader makes;
2. the bytes the engine's loader gives vLLM, cut the way vLLM 0.35's expert
   loader cuts a layer's tensor (gate and up apart, each expert in its
   place), are those bytes, and read back through the state the plugin
   keeps (its scales read back once, as it does), give the trainer's 16-bit
   experts exactly;
3. the layer computes as transformers computes it on those 16-bit experts,
   and close to the full-width model;
4. the trainer's adapter leaves the experts alone and trains: a step moves
   its weights, and the experts stay at 4 bits.

    python3 tests/check_fourbit.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "trainer"))

import adapter  # noqa: E402
import fourbit  # noqa: E402


def main() -> int:
    import bitsandbytes as bnb
    import torch
    from bitsandbytes.functional import QuantState, dequantize_4bit, dequantize_blockwise
    from safetensors.torch import load_file
    from transformers import BitsAndBytesConfig, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    torch.manual_seed(0)
    out: dict = {"bitsandbytes": bnb.__version__}
    config = Qwen3_5MoeTextConfig(vocab_size=512, hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                                  linear_num_key_heads=4, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
                                  num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                                  max_position_embeddings=512)
    full = Qwen3_5MoeForCausalLM(config).to(torch.bfloat16)
    folder = Path(tempfile.mkdtemp())
    full.save_pretrained(folder)
    files = {}
    for f in folder.glob("*.safetensors"):
        files.update(load_file(str(f)))
    fused = sorted(k for k in files if fourbit_name(k))
    out["fusedInFiles"] = len(fused)
    if len(fused) != 2 * config.num_hidden_layers:
        print(json.dumps({"ok": False, "why": "the saved model does not hold each layer's experts as one tensor a projection", "names": sorted(files)[:40]}))
        return 1
    if not fourbit.mixture_at_4_bits(json.loads((folder / "config.json").read_text("utf-8"))):
        print(json.dumps({"ok": False, "why": "architectures.json does not list this mixture's type in fourBitExperts"}))
        return 1

    fourbit.install()
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    four = Qwen3_5MoeForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, quantization_config=q, experts_implementation=fourbit.EXPERTS)
    held, at4 = fourbit.experts_held_at_4_bits(four)
    out["experts"] = {"held": held, "at4Bits": at4}
    problems: list[str] = []
    if held != 2 * config.num_hidden_layers or at4 != held:
        problems.append(f"{at4} of {held} experts tensors at 4 bits")

    # 1 and 2: the trainer's bytes are the engine's.
    E, inter, hidden = config.num_experts, config.moe_intermediate_size, config.hidden_size
    for layer in range(config.num_hidden_layers):
        experts = four.model.layers[layer].mlp.experts
        for name in ("gate_up_proj", "down_proj"):
            p = getattr(experts, name)
            source = files[f"model.layers.{layer}.mlp.experts.{name}"].to(torch.bfloat16)
            packed, state = fourbit.quantize(source)
            same = (torch.equal(p.data, packed) and torch.equal(p.quant_state.absmax, state.absmax) and p.quant_state.offset.item() == state.offset.item()
                    and torch.equal(p.quant_state.state2.absmax, state.state2.absmax) and tuple(p.quant_state.shape) == tuple(source.shape))
            if not same:
                problems.append(f"layer {layer} {name}: the trainer's 4-bit bytes are not the engine's")
            # The engine: [experts, bytes of one expert, 1], cut as vLLM's
            # expert loader cuts it into its own storage.
            three = packed.reshape(E, -1, 1)
            store = torch.zeros_like(three)
            if name == "gate_up_proj":
                gate, up = three.chunk(2, dim=1)
                half = three.shape[1] // 2
                for e in range(E):
                    store[e, :half] = gate[e]
                    store[e, half:] = up[e]
            else:
                for e, one in enumerate(three.unbind()):
                    store[e] = one
            if not torch.equal(store.reshape(-1, 1), packed):
                problems.append(f"layer {layer} {name}: the bytes vLLM keeps are not the trainer's")
            # The plugin's state: its scales read back once at load.
            absmax = dequantize_blockwise(state.absmax, state.state2) + state.offset
            plugin_state = QuantState(absmax=absmax.float(), shape=state.shape, code=state.code, blocksize=state.blocksize, quant_type="nf4", dtype=state.dtype)
            engine_weights = dequantize_4bit(store.reshape(-1, 1), plugin_state).reshape(source.shape)
            trainer_weights = fourbit.dequantized(p, torch.bfloat16)
            if not torch.equal(engine_weights, trainer_weights):
                problems.append(f"layer {layer} {name}: the engine's 16-bit experts are not the trainer's")
        if layer == 0:
            out["layer0"] = {"gateUpBytes": list(getattr(experts, "gate_up_proj").data.shape), "absmax": int(getattr(experts, "gate_up_proj").quant_state.absmax.numel())}

    # 3: the layer computes as transformers computes it on those experts.
    from transformers.integrations.moe import grouped_mm_experts_forward

    experts4 = four.model.layers[1].mlp.experts
    experts16 = full.model.layers[1].mlp.experts
    h = torch.randn(6, hidden, dtype=torch.bfloat16)
    idx = torch.tensor([[0, 3], [1, 2], [7, 0], [5, 6], [4, 4], [2, 7]])
    w = torch.rand(6, 2, dtype=torch.bfloat16)
    got = experts4(h, idx, w)
    read = fourbit._Read(experts4, {"gate_up_proj": fourbit.dequantized(experts4.gate_up_proj, torch.bfloat16),
                                    "down_proj": fourbit.dequantized(experts4.down_proj, torch.bfloat16)})
    if not torch.equal(got, grouped_mm_experts_forward(read, h, idx, w)):
        problems.append("the 4-bit experts do not compute as transformers computes their 16-bit reading")
    ref = experts16(h, idx, w)
    rel = float((got.float() - ref.float()).norm() / ref.float().norm())
    out["expertsRelativeError"] = round(rel, 4)
    if not rel < 0.25:
        problems.append(f"the 4-bit experts are far from the full width's ({rel:.3f})")
    ids = torch.randint(0, config.vocab_size, (1, 12))
    with torch.no_grad():
        lf, l4 = full(ids).logits.float(), four(ids).logits.float()
    cos = float(torch.nn.functional.cosine_similarity(lf.flatten(), l4.flatten(), dim=0))
    out["logitsCosine"] = round(cos, 4)
    if not cos > 0.9:
        problems.append(f"the 4-bit model's readings are far from the full width's (cosine {cos:.3f})")

    # 4: the trainer's adapter leaves the experts alone, and trains.
    from peft import get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(four, use_gradient_checkpointing=False)
    model = get_peft_model(model, adapter.lora_config(8, 16))
    adapted = sorted({n.split(".lora_")[0] for n, _ in model.named_parameters() if ".lora_" in n})
    if any(".experts" in n for n in adapted) or any(getattr(c, "target_parameters", None) for c in model.peft_config.values()):
        problems.append("the adapter trains the experts")
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    batch = torch.randint(0, config.vocab_size, (2, 16))
    loss = model(input_ids=batch, labels=batch).loss
    loss.backward()
    opt.step()
    moved = sum(1 for n, p in model.named_parameters() if p.requires_grad and not torch.equal(before[n], p.detach()))
    out["adapter"] = {"layers": len(adapted), "trainedTensors": len(before), "moved": moved, "loss": round(float(loss), 4)}
    if not before or moved == 0:
        problems.append("a training step moved no weight of the adapter")
    held, at4 = fourbit.experts_held_at_4_bits(model)
    if at4 != held:
        problems.append("the experts left 4 bits while training")
    out["ok"] = not problems
    out["problems"] = problems
    print(json.dumps(out))
    return 0 if not problems else 1


def fourbit_name(key: str) -> bool:
    import re

    return re.search(r"\.experts\.(gate_up_proj|down_proj)$", key) is not None


if __name__ == "__main__":
    raise SystemExit(main())
