"""A mixture of experts at 4 bits: its experts made 4 bits the same way in the
trainer, in transformers' serving (server/serve.py) and in the inference
engine (server/fourbit_engine.py), so an adapter trained on them meets the
same weights wherever it is served.

transformers 5 holds each layer's experts as one parameter per projection
(`gate_up_proj`, `[experts, 2 x width, hidden]`, and `down_proj`), and its
4 bits (bitsandbytes) turn only linear layers into 4 bits: Qwen3.6
35B-A3B's experts, 32 of its 35 billion parameters, stayed at 16 bits, and
the model did not fit a 48 GB card at "4 bits" (Train your AI session 28,
measurement 1). Here such a parameter is made 4 bits whole as it loads, by
the call bitsandbytes makes for a linear layer's weight (NF4, blocks of 64,
their scales quantized again, `quantize_4bit` on the 16-bit tensor), and a
layer's experts are read back to 16 bits for the moment they compute. The
engine's loader makes the same call on the same tensor from the model's
files, so both hold the same bytes.

Only for a model type whose experts the adapter leaves alone
(architectures.json `fourBitExperts`): an adapter that trains the experts
themselves cannot sit on 4-bit ones.
"""

from __future__ import annotations

# What bitsandbytes is asked for, for an expert parameter as for a linear
# layer's weight (the trainer's and serve.py's BitsAndBytesConfig: NF4, the
# scales quantized again, bitsandbytes' own blocks of 64).
BLOCKSIZE = 64
QUANT_TYPE = "nf4"
DOUBLE_QUANT = True
# The experts implementation registered with transformers: the layer's
# experts read back to 16 bits, then transformers' own grouped computation.
EXPERTS = "agentgates_nf4"
# A layer's experts held as one tensor, by transformers' names.
EXPERT_PARAMS = ("gate_up_proj", "up_proj", "down_proj")
# bitsandbytes' GPU calls count a tensor's values in a 32-bit integer
# (backends/cuda/ops.py of 0.50.2); the door plans 4 bits for no mixture
# whose experts tensor holds more (door/hub.py FOUR_BIT_MAX_VALUES).
MAX_VALUES = 2**31 - 1
# Linear layers that choose or weigh experts, kept at 16 bits beside the
# 4-bit experts: vLLM builds them at 16 bits under bitsandbytes, so the
# trainer, transformers' serving and the engine compute with the same values
# (the second model's review of Train your AI session 28, finding 6:
# Qwen3.5's shared_expert_gate, Gemma 4's router.proj, a router written as
# one linear layer). Matched as transformers matches modules it does not
# convert (a module name's end, or a pattern from its start).
KEEP_16 = ("shared_expert_gate", "router.proj", "mlp.gate", "router")
# Whether a model's experts are made 4 bits is the door's decision alone
# (door/hub.py experts_four), carried in the trainer's job and in the
# serving spec: nothing here reads it from a model's config.


# The keys a model's config names its routed experts by (door/hub.py's).
EXPERT_KEYS = ("n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts", "num_routed_experts")


def is_expert_param(module, name: str) -> bool:
    """Whether `name` on `module` is a layer's experts held as one 3-D
    tensor: a module transformers dispatches its experts through
    (@use_experts_implementation sets has_gate and is_transposed on it)."""
    if name not in EXPERT_PARAMS or not (hasattr(module, "has_gate") and hasattr(module, "is_transposed")):
        return False
    p = getattr(module, name, None)
    return p is not None and getattr(p, "dim", lambda: 0)() == 3


def is_quantized(p) -> bool:
    return getattr(p, "quant_state", None) is not None and bool(getattr(p, "bnb_quantized", False))


def quantize(tensor):
    """The 4-bit bytes and their quantization state of one 16-bit tensor,
    exactly as bitsandbytes' Params4bit makes them for the trainer: the
    engine calls this on the tensor read from the model's files."""
    import bitsandbytes as bnb
    import torch

    too_large(tensor.numel())
    return bnb.functional.quantize_4bit(tensor.contiguous(), blocksize=BLOCKSIZE, compress_statistics=DOUBLE_QUANT,
                                        quant_type=QUANT_TYPE, quant_storage=torch.uint8)


def too_large(values: int) -> None:
    """Refuses, in words, a tensor bitsandbytes cannot count."""
    if values > MAX_VALUES:
        raise ValueError(f"an experts tensor of {values:,} values: bitsandbytes counts at most {MAX_VALUES:,} in one call")


# The unit a layer's experts tensor is made 4 bits in. "layer": the whole
# tensor in one call (train-v0.19.0; its scales' own scales are made over the
# whole layer). "expert": each expert's slice of the tensor, `tensor[e]`, in
# a call of its own, so an expert's bytes are the same whichever GPU holds it
# and however many hold the layer, and no call counts more than one expert's
# values. A model trained at 4 bits is served in the unit it trained in.
UNIT_LAYER = "layer"
UNIT_EXPERT = "expert"
UNITS = (UNIT_LAYER, UNIT_EXPERT)


def quantize_experts(tensor):
    """The 4-bit bytes and quantization state of a layer's experts tensor
    `[experts, ...]` (or one GPU's experts of it), made 4 bits one expert at
    a time by the call `quantize` makes, each expert's scales' own scales
    read back at once exactly as bitsandbytes reads them back (its
    dequantize_4bit: those scales read back, the expert's offset added, in
    32 bits): one state for the whole tensor, its scales in 32 bits, so one
    dequantize_4bit call reads every expert back as its own call would. The
    engine's loader makes the same call on the same tensor."""
    import torch
    from bitsandbytes.functional import QuantState, dequantize_blockwise

    if tensor.dim() < 2 or tensor.shape[0] < 1:
        raise ValueError("an experts tensor holds its experts along its first dimension")
    per = tensor[0].numel()
    # One call reads the whole tensor back: each expert must start a block of
    # 64 values (and a byte), or a block would mix two experts' values.
    if per % BLOCKSIZE:
        raise ValueError(f"one expert's tensor holds {per:,} values, not a whole number of blocks of {BLOCKSIZE}: its experts are not made 4 bits one at a time")
    too_large(per)
    packed, scales, code = [], [], None
    for e in range(tensor.shape[0]):
        p, s = quantize(tensor[e])
        a = dequantize_blockwise(s.absmax, s.state2)
        a += s.offset
        packed.append(p.reshape(-1))
        scales.append(a if a.dtype == torch.float32 else a.float())
        code = s.code if code is None else code
    state = QuantState(absmax=torch.cat(scales), shape=tensor.shape, code=code, blocksize=BLOCKSIZE, quant_type=QUANT_TYPE, dtype=tensor.dtype)
    return torch.cat(packed).reshape(-1, 1), state


def quantize_as(tensor, unit: str):
    """A layer's experts tensor made 4 bits in `unit` (UNITS)."""
    if unit == UNIT_EXPERT:
        return quantize_experts(tensor)
    if unit == UNIT_LAYER:
        return quantize(tensor)
    raise ValueError(f"no unit {unit!r} to make experts 4 bits in: {', '.join(UNITS)}")


def held_at_4_bits(packed, state, like=None):
    """A parameter holding 4-bit bytes and their state, as Params4bit holds a
    linear layer's weight once it is 4 bits (frozen)."""
    import bitsandbytes as bnb
    import torch

    return bnb.nn.Params4bit(packed, requires_grad=False, quant_state=state, blocksize=BLOCKSIZE, compress_statistics=state.nested,
                             quant_type=QUANT_TYPE, quant_storage=torch.uint8, bnb_quantized=True)


def fused_experts(one_by_one: dict, experts: int) -> dict:
    """A layer's experts given one at a time, `{(projection, expert):
    tensor}` with transformers' per-expert names (gate_proj, up_proj,
    down_proj), as transformers holds them once loaded: `gate_up_proj`
    `[experts, 2 x width, hidden]` (each expert's gate, then its up), or
    `up_proj` alone, and `down_proj`. Files that a model saved by
    transformers writes hold experts so; the trainer reads them into these
    tensors before making them 4 bits, and the engine's loader does the
    same."""
    import torch

    have = {proj for proj, _ in one_by_one}
    need = [p for p in ("gate_proj", "up_proj", "down_proj") if p in have]
    if "up_proj" not in have or "down_proj" not in have:
        raise ValueError("a layer's experts without an up or a down projection")
    for proj in need:
        if sorted(e for p, e in one_by_one if p == proj) != list(range(experts)):
            raise ValueError(f"a layer's {proj} is missing experts")
    out = {"down_proj": torch.stack([one_by_one[("down_proj", e)] for e in range(experts)])}
    if "gate_proj" in have:
        out["gate_up_proj"] = torch.stack([torch.cat([one_by_one[("gate_proj", e)], one_by_one[("up_proj", e)]], dim=0) for e in range(experts)])
    else:
        out["up_proj"] = torch.stack([one_by_one[("up_proj", e)] for e in range(experts)])
    return out


def dequantized(p, dtype):
    """A parameter read back to `dtype`: its 4-bit bytes through its own
    quantization state, or the parameter itself when it is not 4 bits."""
    if not is_quantized(p):
        return p
    from bitsandbytes.functional import dequantize_4bit

    too_large(int(p.data.numel()) * 2)
    return dequantize_4bit(p.data, p.quant_state).to(dtype)


class _Read:
    """An experts module seen with its 4-bit parameters read back: the rest
    (its flags, its activation, its own gate rule) is the module's own."""

    def __init__(self, module, weights: dict):
        self.__dict__["_module"] = module
        self.__dict__["_weights"] = weights

    def __getattr__(self, name):
        weights = self.__dict__["_weights"]
        if name in weights:
            return weights[name]
        return getattr(self.__dict__["_module"], name)


def experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """transformers' grouped computation of a layer's experts (the one it
    picks for these classes when nothing is asked), on the layer's experts
    read back from 4 bits for this call alone."""
    from transformers.integrations.moe import grouped_mm_experts_forward

    weights = {name: dequantized(getattr(self, name), hidden_states.dtype)
               for name in EXPERT_PARAMS if getattr(self, name, None) is not None and is_quantized(getattr(self, name))}
    return grouped_mm_experts_forward(_Read(self, weights), hidden_states, top_k_index, top_k_weights)


_INSTALLED = False
# The unit a layer's experts are made 4 bits in as they load (UNITS). Set by
# install().
_UNIT = UNIT_LAYER


def install(unit: str = UNIT_LAYER) -> None:
    """Teaches transformers' 4-bit loading to make a layer's experts 4 bits
    as they load, in `unit`, and registers the experts implementation that
    reads them back. Once per process, before the model loads; a model then
    loads with `experts_implementation=EXPERTS` beside its
    BitsAndBytesConfig."""
    global _INSTALLED, _UNIT
    if unit not in UNITS:
        raise ValueError(f"no unit {unit!r} to make experts 4 bits in: {', '.join(UNITS)}")
    _UNIT = unit
    if _INSTALLED:
        return
    import bitsandbytes as bnb
    import torch
    from transformers.integrations import bitsandbytes as tbnb
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    from transformers.quantizers import quantizer_bnb_4bit as q4
    from transformers.quantizers.quantizers_utils import get_module_from_name

    needs = q4.Bnb4BitHfQuantizer.param_needs_quantization

    def param_needs_quantization(self, model, param_name: str, **kwargs) -> bool:
        if needs(self, model, param_name, **kwargs):
            return True
        module, name = get_module_from_name(model, param_name)
        return is_expert_param(module, name)

    convert = tbnb.Bnb4bitQuantize.convert

    def convert_with_experts(self, input_dict, full_layer_name=None, model=None, **kwargs):
        experts, rest = {}, {}
        for param_name, value in input_dict.items():
            module, name = get_module_from_name(model, param_name)
            (experts if is_expert_param(module, name) else rest)[param_name] = value
        result = convert(self, rest, full_layer_name=full_layer_name, model=model, **kwargs) if rest else {}
        cfg = self.hf_quantizer.quantization_config
        if (cfg.bnb_4bit_quant_type, bool(cfg.bnb_4bit_use_double_quant)) != (QUANT_TYPE, DOUBLE_QUANT):
            raise ValueError("a mixture's experts are read at 4 bits as NF4 with its scales quantized again, as the trainer's")
        for param_name, value in experts.items():
            value = value[0] if isinstance(value, list) else value
            module, _ = get_module_from_name(model, param_name)
            if _UNIT == UNIT_EXPERT:
                # One expert at a time, from its 16 bits (bf16) as the engine
                # reads them.
                result[param_name] = held_at_4_bits(*quantize_experts(value.to(torch.bfloat16).contiguous()))
            else:
                too_large(value.numel())
                # Params4bit makes it 4 bits as it moves to its device: the same
                # call as `quantize` (blocks of 64, NF4, scales quantized again).
                result[param_name] = bnb.nn.Params4bit(value.contiguous(), requires_grad=False, blocksize=BLOCKSIZE, compress_statistics=DOUBLE_QUANT,
                                                       quant_type=QUANT_TYPE, quant_storage=torch.uint8).to(value.device)
            module._is_hf_initialized = True
        return result

    # The layers that choose or weigh experts stay at 16 bits, beside the
    # modules transformers keeps so by itself (its own list, extended).
    keep = q4.Bnb4BitHfQuantizer.get_modules_to_not_convert

    def get_modules_to_not_convert(model, skip_modules=None, keep_in_fp32_modules=None, add_default_skips=False):
        found = list(keep(model, skip_modules, keep_in_fp32_modules, add_default_skips))
        if any(hasattr(m, "has_gate") and hasattr(m, "is_transposed") for m in model.modules()):
            found = sorted(set(found) | set(KEEP_16))
        return found

    q4.Bnb4BitHfQuantizer.param_needs_quantization = param_needs_quantization
    q4.Bnb4BitHfQuantizer.get_modules_to_not_convert = staticmethod(get_modules_to_not_convert)
    tbnb.Bnb4bitQuantize.convert = convert_with_experts
    ALL_EXPERTS_FUNCTIONS.register(EXPERTS, experts_forward)
    _INSTALLED = True


def experts_held_at_4_bits(model) -> tuple[int, int]:
    """How many experts parameters a loaded model holds, and how many of
    them at 4 bits: said in the log, and a model that holds any at full
    width is not served or trained as 4 bits."""
    held = at4 = 0
    for module in model.modules():
        for name in EXPERT_PARAMS:
            p = getattr(module, name, None) if hasattr(module, "has_gate") and hasattr(module, "is_transposed") else None
            if p is None:
                continue
            held += 1
            at4 += 1 if is_quantized(p) else 0
    return held, at4
