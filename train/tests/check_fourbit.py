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
   its weights, and the experts stay at 4 bits;
5. a dense model loaded the same way, its experts implementation named (a
   dense model whose saved config names experts), loads and holds none;
6. in the "block" format (each block of 64 values its own 32-bit scale), the
   bytes and scales are the same made whole, an expert at a time, two at a
   time or half the experts at a time, and read back alone or in runs of
   experts they are what one call reads.

1 to 4 hold for both formats the image reads: "block" (from train 0.20.0)
and train-v0.19.0's "layer".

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
from door import hub  # noqa: E402


def main() -> int:
    import bitsandbytes as bnb
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import BitsAndBytesConfig, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    torch.manual_seed(0)
    out: dict = {"bitsandbytes": bnb.__version__}
    # Every linear layer's output a multiple of 32: bitsandbytes' own CPU
    # path takes no other (its packing for CPU, `N must be divisible by
    # block_n`), so the linear attention has 32 value heads of 4.
    config = Qwen3_5MoeTextConfig(vocab_size=512, hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                                  linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=8, linear_value_head_dim=4,
                                  num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                                  max_position_embeddings=512)
    full = Qwen3_5MoeForCausalLM(config).to(torch.bfloat16)
    # Two folders of the same model: its experts as one tensor a projection,
    # as Qwen3.6's own repository ships them, and one expert at a time, as
    # transformers' save_pretrained writes them (a model saved by it).
    fused_folder, one_folder = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    full.save_pretrained(one_folder)
    config.save_pretrained(fused_folder)
    save_file({k: v.detach().clone().contiguous() for k, v in full.state_dict().items()}, str(fused_folder / "model.safetensors"))
    problems: list[str] = []
    for folder, layout in ((fused_folder, "one tensor a projection"), (one_folder, "one expert at a time")):
        files = {}
        for f in folder.glob("*.safetensors"):
            files.update(load_file(str(f)))
        fused = sorted(k for k in files if fourbit_name(k))
        one = sorted(k for k in files if ".experts.0." in k)
        out[layout] = {"fusedTensors": len(fused), "firstExpertTensors": len(one)}
        if layout == "one tensor a projection" and len(fused) != 2 * config.num_hidden_layers:
            problems.append(f"the folder of {layout} holds {len(fused)} fused tensors")
        if layout == "one expert at a time" and (fused or len(one) != 3 * config.num_hidden_layers):
            problems.append(f"the folder of {layout} holds {len(fused)} fused tensors and {len(one)} of the first expert")
    # The door's decision, from the entry it reads for such a model
    # (door/hub.py read_entry), as a job and the serving spec carry it.
    saved = json.loads((fused_folder / "config.json").read_text("utf-8"))
    entry = {"moe": hub.is_moe(saved), "model_type": saved.get("model_type"), "experts": hub.experts_of(saved),
             "expert_width": hub.expert_width_of(saved), "hidden": hub.text_config(saved).get("hidden_size")}
    if not hub.experts_four(entry):
        print(json.dumps({"ok": False, "why": "the door would not make this mixture's experts 4 bits (architectures.json fourBitExperts, or its experts' size)"}))
        return 1

    # Each format the image reads (fourbit.FORMATS): "block", every mixture
    # trained from train 0.20.0 on, and "layer", train-v0.19.0's.
    # The trainer's own settings (trainer/run.py): the shared experts' gate
    # stays at 16 bits by fourbit.KEEP_16, as vLLM keeps it.
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    for fmt in (fourbit.FORMAT_LAYER, fourbit.FORMAT_BLOCK):
        fourbit.install(fmt)
        for folder, base_layout in ((one_folder, "one expert at a time"), (fused_folder, "one tensor a projection")):
            layout = f"{base_layout}, {fmt}"
            out.setdefault(layout, {})
            four = Qwen3_5MoeForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, quantization_config=q, experts_implementation=fourbit.EXPERTS)
            held, at4 = fourbit.experts_held_at_4_bits(four, fmt)
            out[layout]["experts"] = {"held": held, "at4Bits": at4}
            if held != 2 * config.num_hidden_layers or at4 != held:
                problems.append(f"{layout}: {at4} of {held} experts tensors at 4 bits as {fmt}")
            # The layers that weigh experts stay at 16 bits (vLLM's way); the
            # attention and the shared experts' own layers are 4 bits.
            gate = four.model.layers[0].mlp.shared_expert_gate
            shared = four.model.layers[0].mlp.shared_expert.up_proj
            out[layout]["kinds"] = {"shared_expert_gate": type(gate).__name__, "shared_expert.up_proj": type(shared).__name__}
            if type(gate).__name__ != "Linear" or gate.weight.dtype != torch.bfloat16 or type(shared).__name__ != "Linear4bit":
                problems.append(f"{layout}: shared_expert_gate is {type(gate).__name__}, shared_expert.up_proj {type(shared).__name__}")
            files = {}
            for f in folder.glob("*.safetensors"):
                files.update(load_file(str(f)))
            problems += same_bytes(four, files, config, layout, fmt)
        # `four` is now the model read from the folder of one tensor a
        # projection in this format, `files` that folder's tensors.
        try:
            problems += computes(four, full, config, out.setdefault(fmt, {}))
        except Exception as err:  # noqa: BLE001 - said, with the parts before it
            problems.append(f"3, computing ({fmt}): {type(err).__name__}: {str(err)[:300]}")
        try:
            problems += adapter_trains(four, config, out.setdefault(fmt, {}), fmt)
        except Exception as err:  # noqa: BLE001 - said, with the parts before it
            problems.append(f"4, the adapter ({fmt}): {type(err).__name__}: {str(err)[:300]}")
    try:
        problems += blocks_cut_alike(files, config, out)
    except Exception as err:  # noqa: BLE001 - said, with the parts before it
        problems.append(f"6, the block format cut in pieces: {type(err).__name__}: {str(err)[:300]}")
    try:
        problems += dense_with_experts_named(out)
    except Exception as err:  # noqa: BLE001 - said, with the parts before it
        problems.append(f"5, a dense model: {type(err).__name__}: {str(err)[:300]}")
    out["ok"] = not problems
    out["problems"] = problems
    print(json.dumps(out))
    return 0 if not problems else 1


def dense_with_experts_named(out: dict) -> list[str]:
    """5: a dense model the door took for a mixture (its saved config names
    experts its class has by default: a dense Nemotron-H) loads the
    trainer's way, its experts implementation named, and holds no experts
    tensors: the trainer and serve.py then train and serve it as the dense
    model it is (the second model's review of Train your AI session 29)."""
    import torch
    from transformers import BitsAndBytesConfig, Qwen3Config, Qwen3ForCausalLM

    folder = Path(tempfile.mkdtemp())
    # Every linear layer's output a multiple of 32 (bitsandbytes' CPU path).
    config = Qwen3Config(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=32, max_position_embeddings=512)
    Qwen3ForCausalLM(config).to(torch.bfloat16).save_pretrained(folder)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen3ForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, quantization_config=q, experts_implementation=fourbit.EXPERTS)
    held, at4 = fourbit.experts_held_at_4_bits(model)
    linear4 = sum(type(m).__name__ == "Linear4bit" for m in model.modules())
    out["dense"] = {"expertsHeld": held, "linear4bit": linear4}
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([[1, 2, 3]])).logits
    if held or not linear4 or not torch.isfinite(logits).all():
        return [f"5, a dense model: {held} experts tensors, {linear4} 4-bit linear layers, logits finite {bool(torch.isfinite(logits).all())}"]
    return []


def computes(four, full, config, out: dict) -> list[str]:
    """3: the layer computes as transformers computes it on the 16-bit
    reading of its 4-bit experts, close to the full width's; the whole
    model reads close to the full width's."""
    import torch
    from transformers.integrations.moe import grouped_mm_experts_forward

    problems = []
    hidden = config.hidden_size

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
    return problems


def adapter_trains(four, config, out: dict, fmt: str) -> list[str]:
    """4: the trainer's adapter leaves the experts alone and trains; the
    experts stay at 4 bits."""
    import torch
    from peft import get_peft_model

    problems = []

    # As TRL 1.19 trains it: the adapter on the 4-bit model as loaded, every
    # other weight left at 16 bits (no 32-bit preparation).
    model = get_peft_model(four, adapter.lora_config(8, 16))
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
    held, at4 = fourbit.experts_held_at_4_bits(model, fmt)
    if at4 != held:
        problems.append("the experts left 4 bits while training")
    return problems


def same_bytes(four, files: dict, config, layout: str, fmt: str) -> list[str]:
    """1 and 2: each experts tensor the trainer holds at 4 bits is, byte for
    byte and in its state, what `fourbit.quantize` makes from the layer's
    tensor of the files (for experts given one at a time, the tensor
    `fourbit.fused_experts` makes of them, as the engine's loader does);
    cut as vLLM's expert loader cuts it, those are the bytes vLLM keeps; and
    read back through the state the plugin keeps (its scales read back
    once), they are the trainer's 16-bit experts exactly."""
    import torch
    from bitsandbytes.functional import QuantState, dequantize_4bit, dequantize_blockwise

    problems = []
    E = config.num_experts
    for layer in range(config.num_hidden_layers):
        experts = four.model.layers[layer].mlp.experts
        prefix = f"model.layers.{layer}.mlp.experts"
        if f"{prefix}.gate_up_proj" in files:
            sources = {name: files[f"{prefix}.{name}"] for name in ("gate_up_proj", "down_proj")}
        else:
            one = {(proj, e): files[f"{prefix}.{e}.{proj}.weight"] for e in range(E) for proj in ("gate_proj", "up_proj", "down_proj")}
            sources = fourbit.fused_experts(one, E)
        for name in ("gate_up_proj", "down_proj"):
            p = getattr(experts, name)
            source = sources[name].to(torch.bfloat16)
            packed, state = fourbit.quantize_as(source, fmt)
            if fmt == fourbit.FORMAT_LAYER:
                same = (torch.equal(p.data, packed) and torch.equal(p.quant_state.absmax, state.absmax) and p.quant_state.offset.item() == state.offset.item()
                        and torch.equal(p.quant_state.state2.absmax, state.state2.absmax) and tuple(p.quant_state.shape) == tuple(source.shape))
            else:
                same = (torch.equal(p.data, packed) and not p.quant_state.nested and not state.nested and p.quant_state.absmax.dtype == torch.float32
                        and torch.equal(p.quant_state.absmax, state.absmax) and tuple(p.quant_state.shape) == tuple(source.shape))
            if not same:
                problems.append(f"{layout}, layer {layer} {name}: the trainer's 4-bit bytes are not the engine's")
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
                for e, one_expert in enumerate(three.unbind()):
                    store[e] = one_expert
            if not torch.equal(store.reshape(-1, 1), packed):
                problems.append(f"{layout}, layer {layer} {name}: the bytes vLLM keeps are not the trainer's")
            # The plugin reads scales quantized again back at once; a state
            # with none ("block") it keeps as it is.
            absmax = (dequantize_blockwise(state.absmax, state.state2) + state.offset) if state.nested else state.absmax
            plugin_state = QuantState(absmax=absmax.float(), shape=state.shape, code=state.code, blocksize=state.blocksize, quant_type="nf4", dtype=state.dtype)
            engine_weights = dequantize_4bit(store.reshape(-1, 1), plugin_state).reshape(source.shape)
            if not torch.equal(engine_weights, fourbit.dequantized(p, torch.bfloat16)):
                problems.append(f"{layout}, layer {layer} {name}: the engine's 16-bit experts are not the trainer's")
    return problems


def blocks_cut_alike(files: dict, config, out: dict) -> list[str]:
    """6: the "block" format's bytes and scales are the same made whole, an
    expert at a time, two at a time, or a GPU's half of the experts at a
    time; one call reads every expert back as its own call would, and a
    tensor read back in runs of experts (as one past bitsandbytes' count is)
    reads the same."""
    import torch
    from bitsandbytes.functional import dequantize_4bit

    problems = []
    E = config.num_experts
    compared = 0
    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}.mlp.experts"
        for name in ("gate_up_proj", "down_proj"):
            t = files[f"{prefix}.{name}"].to(torch.bfloat16).contiguous()
            whole, state = fourbit.quantize_blocks(t)
            per_bytes, per_scales = whole.numel() // E, state.absmax.numel() // E
            for k in (1, 2, E // 2):
                for a in range(0, E, k):
                    part, ps = fourbit.quantize_blocks(t[a:a + k].contiguous())
                    if not (torch.equal(part.reshape(-1), whole.reshape(-1)[a * per_bytes:(a + k) * per_bytes])
                            and torch.equal(ps.absmax, state.absmax[a * per_scales:(a + k) * per_scales])):
                        problems.append(f"layer {layer} {name}: experts {a} to {a + k - 1} made apart are other bytes than made whole")
                    compared += 1
            held = fourbit.held_at_4_bits(whole, state)
            read = dequantize_4bit(whole, state)
            for e in range(E):
                one, os_ = fourbit.quantize_blocks(t[e:e + 1].contiguous())
                if not torch.equal(dequantize_4bit(one, os_), read[e:e + 1]):
                    problems.append(f"layer {layer} {name}: expert {e} read back alone is not what one call reads for it")
            # Read back in runs of experts, as fourbit.dequantized reads a
            # tensor past bitsandbytes' count (here, runs of three).
            saved = fourbit.MAX_VALUES
            try:
                fourbit.MAX_VALUES = 3 * t[0].numel()
                if not torch.equal(fourbit.dequantized(held, torch.bfloat16), read):
                    problems.append(f"layer {layer} {name}: read back in runs of experts it is not what one call reads")
            finally:
                fourbit.MAX_VALUES = saved
    out["blocksCutAlike"] = {"compared": compared, "problems": len(problems)}
    return problems


def fourbit_name(key: str) -> bool:
    import re

    return re.search(r"\.experts\.(gate_up_proj|down_proj)$", key) is not None


if __name__ == "__main__":
    raise SystemExit(main())
