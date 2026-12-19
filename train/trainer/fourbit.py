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


# The keys a model's config names its routed experts by (door/hub.py's).
EXPERT_KEYS = ("n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts", "num_routed_experts")


def _get(config, key):
    return config.get(key) if isinstance(config, dict) else getattr(config, key, None)


def is_mixture_config(text_config) -> bool:
    """Whether a model's text config (a dict, or transformers' config) is a
    mixture of experts."""
    for key in EXPERT_KEYS:
        value = _get(text_config, key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 1:
            return True
    return "moe" in str(_get(text_config, "model_type") or "").lower()


def mixture_at_4_bits(config: dict) -> bool:
    """Whether a model (its own config.json as a dict, as its folder holds
    it: a config class's defaults can name experts a dense model has none
    of) is a mixture whose experts the image reads at 4 bits: its model type
    in architectures.json's `fourBitExperts`, the door's own rule
    (door/hub.py experts_at_4_bits)."""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    if not is_mixture_config(text):
        return False
    from door import hub

    return str(config.get("model_type")) in set(hub.architectures().get("fourBitExperts", ()))


def read_config(folder) -> dict:
    """A model folder's own config.json ({} where it holds none)."""
    import json
    from pathlib import Path

    try:
        config = json.loads((Path(folder) / "config.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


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


def install() -> None:
    """Teaches transformers' 4-bit loading to make a layer's experts 4 bits
    as they load, and registers the experts implementation that reads them
    back. Once per process, before the model loads; a model then loads with
    `experts_implementation=EXPERTS` beside its BitsAndBytesConfig."""
    global _INSTALLED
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
            too_large(value.numel())
            module, _ = get_module_from_name(model, param_name)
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
