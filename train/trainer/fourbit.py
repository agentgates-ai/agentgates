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


# How a layer's experts tensor is made 4 bits (NF4, blocks of 64), the
# model's "experts_format" (its model.json, the job, the serving spec):
#
# - "block": each block of 64 values keeps its own scale in 32 bits (its
#   largest value), with no scales of the scales. Nothing is worked out over
#   more than one block, so the bytes and the 16-bit values read back are the
#   same however the experts are cut into calls or spread across GPUs, on any
#   GPU (the second model's decision of Train your AI session 30). Every
#   mixture trained from this image on, one GPU or spread, and a base read at
#   4 bits.
# - "layer": a layer's whole tensor in one call, its scales quantized again
#   to 8 bits around their mean over the layer (train-v0.19.0): a model
#   trained so is served so, on one GPU.
FORMAT_BLOCK = "block"
FORMAT_LAYER = "layer"
FORMATS = (FORMAT_BLOCK, FORMAT_LAYER)
# A block's scale in 32 bits, beside its 64 values at half a byte each.
BLOCK_BYTES = 0.5 + 4 / BLOCKSIZE


# A tensor larger than one call counts is read back in runs of about this
# many values (1 GB at 16 bits), written into the one tensor it becomes: no
# second copy of a layer's experts at 16 bits stands beside the first.
READ_VALUES = 2**29


def pieces(experts: int, per: int, most: int = MAX_VALUES) -> list[tuple[int, int]]:
    """Runs of whole experts, `(first, last + 1)`, of at most `most`
    (MAX_VALUES) values each, `per` values an expert: the calls a tensor is
    made 4 bits and read back in."""
    if per % BLOCKSIZE:
        raise ValueError(f"one expert's tensor holds {per:,} values, not a whole number of blocks of {BLOCKSIZE}: its experts are not read at 4 bits")
    too_large(per)
    k = max(1, most // per)
    return [(a, min(a + k, experts)) for a in range(0, experts, k)]


def quantize_blocks(tensor):
    """The 4-bit bytes and quantization state of a layer's experts tensor
    `[experts, ...]` (or one GPU's experts of it) in the "block" format: NF4
    in blocks of 64, each block's scale in 32 bits, made in runs of whole
    experts that bitsandbytes counts in one call. One state for the whole
    tensor. The engine's loader makes the same call on the same tensor."""
    import bitsandbytes as bnb
    import torch
    from bitsandbytes.functional import QuantState

    if tensor.dim() < 2 or tensor.shape[0] < 1:
        raise ValueError("an experts tensor holds its experts along its first dimension")
    codes, scales, code = [], [], None
    for a, b in pieces(tensor.shape[0], tensor[0].numel()):
        packed, state = bnb.functional.quantize_4bit(tensor[a:b].contiguous(), blocksize=BLOCKSIZE, compress_statistics=False,
                                                     quant_type=QUANT_TYPE, quant_storage=torch.uint8)
        codes.append(packed.reshape(-1))
        scales.append(state.absmax.float())
        code = state.code if code is None else code
    state = QuantState(absmax=torch.cat(scales), shape=tensor.shape, code=code, blocksize=BLOCKSIZE, quant_type=QUANT_TYPE, dtype=tensor.dtype)
    return torch.cat(codes).reshape(-1, 1), state


def quantize_as(tensor, fmt: str):
    """A layer's experts tensor made 4 bits in `fmt` (FORMATS)."""
    if fmt == FORMAT_BLOCK:
        return quantize_blocks(tensor)
    if fmt == FORMAT_LAYER:
        return quantize(tensor)
    raise ValueError(f"no format {fmt!r} to make experts 4 bits in: {', '.join(FORMATS)}")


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


def set_four_bits(module, name: str, fmt: str) -> bool:
    """A loaded experts tensor of `module` made 4 bits in `fmt`, in place of
    its 16 bits (from bf16, as the engine reads them; one GPU's own experts
    when the tensor is cut across GPUs by experts). True when it was."""
    import torch

    p = module._parameters.get(name)
    if p is None or is_quantized(p) or not is_expert_param(module, name):
        return False
    local = p.to_local() if hasattr(p, "to_local") else p
    held = held_at_4_bits(*quantize_as(local.detach().to(torch.bfloat16).contiguous(), fmt))
    held._is_hf_initialized = True
    module._parameters[name] = held
    return True


# "Experts alone": a mixture whose experts are 4 bits and every other weight
# 16 bits, as a mixture trained at 4 bits across GPUs holds it
# (trainer/spread.py), loaded in one process whose GPUs each hold whole
# layers (server/serve.py). Each experts tensor is made 4 bits as it is set,
# in the format install_alone() names.
_ALONE: str | None = None
_ALONE_INSTALLED = False
# How many experts tensors were made 4 bits an expert at a time as they were
# read (install_alone), said in the log.
OPENED_ALONE = 0


def install_alone(fmt: str) -> None:
    """Teaches transformers' loading to make each experts tensor 4 bits in
    `fmt` as it is set, with no 4-bit config (every other weight stays as it
    loads). Once a process."""
    global _ALONE, _ALONE_INSTALLED
    if fmt not in FORMATS:
        raise ValueError(f"no format {fmt!r} to make experts 4 bits in: {', '.join(FORMATS)}")
    _ALONE = fmt
    count_experts_at_four_bits()
    load_one_at_a_time()
    if _ALONE_INSTALLED:
        return
    import torch
    from bitsandbytes.functional import QuantState
    from transformers import core_model_loading as loading

    plain_set, plain_convert = loading.set_param_for_module, loading.WeightConverter.convert

    def held_by(model, target_name: str):
        module_path, _, name = target_name.rpartition(".")
        try:
            return (model.get_submodule(module_path) if module_path else model), name
        except AttributeError:
            return None, name

    def convert(self, layer_name, model=None, config=None, hf_quantizer=None, loading_info=None):
        """A layer's experts kept one tensor an expert in the model's files,
        joined by transformers into one a projection: each expert opened and
        made 4 bits before the next is read. Joined first, a layer's experts
        stood twice on the GPU at 16 bits (19 GB for GLM-5.3 Flash) among the
        layers already there, and the load of a model of 321 billion
        parameters on four 96 GB cards ran out of memory (Train your AI
        session 32). In the "block" format an expert made 4 bits alone holds
        the bytes it holds in the whole tensor."""
        global OPENED_ALONE

        def plain():
            return plain_convert(self, layer_name, model=model, config=config, hf_quantizer=hf_quantizer, loading_info=loading_info)

        module, name = held_by(model, layer_name) if _ALONE == FORMAT_BLOCK and model is not None else (None, "")
        if module is None or not is_expert_param(module, name) or self.quantization_operation is not None:
            return plain()
        experts, files = int(getattr(module, name).shape[0]), dict(self.collected_tensors)
        if experts < 2 or not files or any(len(v) != experts for v in files.values()):
            return plain()
        codes, scales, state, said, shape = [], [], None, None, ()
        for e in range(experts):
            self.collected_tensors = {k: [v[e]] for k, v in files.items()}
            opened = plain()
            if len(opened) != 1:
                raise ValueError(f"{layer_name}: one expert opened as {len(opened)} tensors")
            ((said, tensor),) = opened.items()
            tensor = tensor[0] if isinstance(tensor, list) else tensor
            if tensor.dim() != 3 or tensor.shape[0] != 1:
                raise ValueError(f"{layer_name}: one expert opened as a tensor of {list(tensor.shape)}")
            shape = tuple(tensor.shape[1:])
            packed, state = quantize_blocks(tensor.to(torch.bfloat16).contiguous())
            codes.append(packed.reshape(-1))
            scales.append(state.absmax)
        OPENED_ALONE += 1
        whole = QuantState(absmax=torch.cat(scales), shape=torch.Size((experts, *shape)), code=state.code, blocksize=BLOCKSIZE, quant_type=QUANT_TYPE, dtype=state.dtype)
        return {said: held_at_4_bits(torch.cat(codes).reshape(-1, 1), whole)}

    def set_param_for_module(model, target_name, param_value, loading_info, hf_quantizer):
        module, name = held_by(model, target_name) if _ALONE else (None, "")
        if module is not None and is_quantized(param_value) and is_expert_param(module, name):
            # Made 4 bits as it was read (convert, above): set as
            # transformers sets a tensor, its shape the one it stands for.
            loading_info.missing_keys.discard(target_name)
            have, want = tuple(param_value.quant_state.shape), tuple(getattr(module, name).shape)
            if have != want:
                loading_info.mismatched_keys.add((target_name, have, want))
                return None
            param_value._is_hf_initialized = True
            module._parameters[name] = param_value
            return None
        result = plain_set(model, target_name, param_value, loading_info, hf_quantizer)
        if module is not None and set_four_bits(module, name, _ALONE):
            # transformers keeps the tensor it set until the next one is
            # open: its 16 bits are let go now.
            param_value.data = param_value.data.new_empty(0)
        return result

    loading.WeightConverter.convert = convert
    loading.set_param_for_module = set_param_for_module
    _ALONE_INSTALLED = True


# Whether transformers' reserve of each GPU's memory before loading counts a
# mixture's experts at 4 bits (count_experts_at_four_bits).
_WARMUP_FOUR = False
_WARMUP_INSTALLED = False


def load_one_at_a_time() -> None:
    """transformers reads a model's weights onto the GPUs on several threads,
    every one of them before the first is set, unless it quantizes them as
    they load (its own on-the-fly 4 bits) or HF_DEACTIVATE_ASYNC_LOAD says
    not to (core_model_loading.py). Where a mixture's experts are made 4 bits
    as they are set, with no 4-bit config, every experts tensor was read at
    16 bits before any was made 4 bits: 19 GiB a card held when the load
    stopped out of memory (the proof of Train your AI session 30, run 2).
    One tensor at a time, as transformers loads for its own 4 bits."""
    import os

    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"


def count_experts_at_four_bits() -> None:
    """transformers reserves each GPU's memory ahead of loading, from the
    sizes of the weights that go there (modeling_utils
    caching_allocator_warmup). Where a mixture's experts are made 4 bits as
    they are set (spread across GPUs, or served "experts alone"), no 4-bit
    config tells it so, and it reserved them at 16 bits: 20.88 GiB a card of
    Qwen3.6 35B-A3B's share on two 24 GB cards, more than each had free (the
    proof of Train your AI session 30, run 1). Here each experts tensor is
    counted at its 4-bit size (BLOCK_BYTES a value). Once a process."""
    global _WARMUP_FOUR, _WARMUP_INSTALLED
    _WARMUP_FOUR = True
    if _WARMUP_INSTALLED:
        return
    from transformers import modeling_utils

    plain = modeling_utils.get_total_byte_count

    def get_total_byte_count(model, accelerator_device_map, hf_quantizer=None):
        counts = plain(model, accelerator_device_map, hf_quantizer)
        if not _WARMUP_FOUR:
            return counts
        for name, device in accelerator_device_map.items():
            module_path, _, pname = name.rpartition(".")
            try:
                module = model.get_submodule(module_path) if module_path else model
            except AttributeError:
                continue
            if not is_expert_param(module, pname):
                continue
            p = module._parameters[pname]
            local = p._local_tensor if hasattr(p, "_local_tensor") else p
            counted = hf_quantizer.param_element_size(model, name, p) if hf_quantizer is not None else p.element_size()
            counts[device] += int(local.numel() * BLOCK_BYTES) - int(local.numel() * counted)
        return counts

    modeling_utils.get_total_byte_count = get_total_byte_count
    _WARMUP_INSTALLED = True


def alone_device_map(model_path, gpu_bytes: list[int]) -> dict:
    """Where each part of a model loaded "experts alone" goes, across GPUs of
    `gpu_bytes` usable bytes each: whole layers in order, shared as evenly as
    whole layers go, its experts counted at 4 bits (BLOCK_BYTES a value) and
    every other weight at its 16 bits. Built from the model made empty on no
    device. (Filled one after the other, the first cards had no room left to
    open a layer or read a long chat while the last stood empty.)"""
    import torch
    import transformers
    from accelerate import infer_auto_device_map
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(model_path), trust_remote_code=False)
    arch = (getattr(cfg, "architectures", None) or [None])[0]
    cls = getattr(transformers, arch, None) if arch else None
    if cls is None:
        raise ValueError(f"this image's transformers has no class {arch!r} to place the model's parts with")
    try:
        import spread
    except ImportError:  # the serving process, whose path holds the trainer as a package
        from trainer import spread

    with torch.device("meta"):
        model = cls(spread.own_config(cls, cfg, model_path)).to(torch.bfloat16)
    # Each experts tensor counted at its 4-bit size: a tensor of bytes in
    # its place, on no device.
    for module in model.modules():
        for name in EXPERT_PARAMS:
            if is_expert_param(module, name):
                values = module._parameters[name].numel()
                module._parameters[name] = torch.nn.Parameter(torch.empty(int(values * BLOCK_BYTES), dtype=torch.uint8, device="meta"), requires_grad=False)
    no_split = set()
    for m in model.modules():
        if isinstance(m, transformers.PreTrainedModel):
            no_split |= set(getattr(m, "_no_split_modules", None) or [])

    def across(most: float) -> dict:
        return infer_auto_device_map(model, max_memory={i: int(min(b, most)) for i, b in enumerate(gpu_bytes)}, no_split_module_classes=sorted(no_split))

    def off(placed: dict) -> list[str]:
        return sorted({str(v) for v in placed.values() if not isinstance(v, int)})

    placed = across(max(gpu_bytes))
    if off(placed):
        raise ValueError(f"the model at 4 bits (its experts) does not fit this machine's GPUs: parts would go to {', '.join(off(placed))}")
    # The least each GPU can be held to with every layer still on one.
    low, high = 0.0, float(max(gpu_bytes))
    for _ in range(9):
        middle = (low + high) / 2
        tried = across(middle)
        if off(tried):
            low = middle
        else:
            placed, high = tried, middle
    return placed


def experts_read_back_bytes(model_path) -> int:
    """The GPU memory one layer's experts take read back to 16 bits as they
    compute (every expert of the layer, and the run being read: READ_VALUES):
    kept free on each GPU beside the layers it holds."""
    import json
    from pathlib import Path

    cfg = json.loads(Path(model_path, "config.json").read_text("utf-8"))
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    experts = next((int(text[k]) for k in EXPERT_KEYS if isinstance(text.get(k), (int, float)) and not isinstance(text.get(k), bool) and text[k] > 1), 0)
    width = next((int(text[k]) for k in ("moe_intermediate_size", "expert_intermediate_size", "intermediate_size") if isinstance(text.get(k), int) and text[k] > 0), 0)
    hidden = int(text.get("hidden_size") or 0)
    return 3 * experts * width * hidden * 2 + (2 * READ_VALUES if 2 * experts * width * hidden > MAX_VALUES else 0)


def dequantized(p, dtype):
    """A parameter read back to `dtype`: its 4-bit bytes through its own
    quantization state, or the parameter itself when it is not 4 bits. A
    tensor of the "block" format more than bitsandbytes counts in one call
    is read back in runs of whole experts (each block's scale is its own, so
    the values are those of one call)."""
    if not is_quantized(p):
        return p
    import torch
    from bitsandbytes.functional import QuantState, dequantize_4bit

    state = p.quant_state
    values = int(p.data.numel()) * 2
    if values <= MAX_VALUES or state.nested:
        too_large(values)
        return dequantize_4bit(p.data, state).to(dtype)
    shape = tuple(state.shape)
    per = values // shape[0]
    codes, scales = p.data.reshape(-1), state.absmax
    out = torch.empty(shape, dtype=dtype, device=p.data.device)
    for a, b in pieces(shape[0], per, READ_VALUES):
        part = QuantState(absmax=scales[a * per // BLOCKSIZE:b * per // BLOCKSIZE], shape=(b - a, *shape[1:]), code=state.code, blocksize=state.blocksize,
                          quant_type=state.quant_type, dtype=state.dtype)
        out[a:b] = dequantize_4bit(codes[a * per // 2:b * per // 2].reshape(-1, 1), part)
    return out


def dequantized_experts(p, chosen, dtype):
    """The experts numbered `chosen` (a 1-D tensor of their numbers) of a
    parameter held in the "block" format, read back to `dtype`, `[chosen,
    ...]`: each block keeps its own scale, so an expert read alone holds the
    values it holds in the whole tensor."""
    import torch
    from bitsandbytes.functional import QuantState, dequantize_4bit

    state = p.quant_state
    shape = tuple(state.shape)
    per = int(p.data.numel()) * 2 // shape[0]
    codes, scales = p.data.reshape(shape[0], -1), state.absmax.reshape(shape[0], -1)
    out = torch.empty((len(chosen), *shape[1:]), dtype=dtype, device=p.data.device)
    for a, b in pieces(len(chosen), per, READ_VALUES):
        part = QuantState(absmax=scales[chosen[a:b]].reshape(-1), shape=(b - a, *shape[1:]), code=state.code, blocksize=state.blocksize,
                          quant_type=state.quant_type, dtype=state.dtype)
        out[a:b] = dequantize_4bit(codes[chosen[a:b]].reshape(-1, 1), part)
    return out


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


# While a model answers, a layer reads back only the experts its words go to.
# A word goes to a few (8 of GLM-5.3 Flash's 288 a layer), and reading them
# all back took 14.5 GB a layer for each word written.
READ_CHOSEN = True


def experts_chosen(module, held: list[str], top_k_index):
    """The numbers of the experts a call's words go to, in order, when only
    those are read back; None when the layer's experts are read whole: while
    it trains (transformers' own computation, as before), with its experts
    cut across GPUs, held in another format, with a bias or a norm of their
    own looked up by their numbers, or when the words go to more than half of
    them."""
    import torch

    if not READ_CHOSEN or torch.is_grad_enabled() or any(getattr(module, flag, False) for flag in ("_is_expert_parallel", "has_bias", "has_post_expert_norm")):
        return None
    if not held or any(getattr(module, n, None) is not None and format_of(getattr(module, n)) != FORMAT_BLOCK for n in EXPERT_PARAMS):
        return None
    chosen = torch.unique(top_k_index)
    return chosen if 2 * int(chosen.numel()) <= int(module.num_experts) else None


def experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """transformers' grouped computation of a layer's experts (the one it
    picks for these classes when nothing is asked), on the layer's experts
    read back from 4 bits for this call alone: all of them, or while it
    answers those its words go to (experts_chosen), each given its place
    among them."""
    import torch
    from transformers.integrations.moe import grouped_mm_experts_forward

    held = [name for name in EXPERT_PARAMS if getattr(self, name, None) is not None and is_quantized(getattr(self, name))]
    chosen = experts_chosen(self, held, top_k_index)
    if chosen is None:
        weights = {name: dequantized(getattr(self, name), hidden_states.dtype) for name in held}
        return grouped_mm_experts_forward(_Read(self, weights), hidden_states, top_k_index, top_k_weights)
    weights = {name: dequantized_experts(getattr(self, name), chosen, hidden_states.dtype) for name in held}
    return grouped_mm_experts_forward(_Read(self, {**weights, "num_experts": int(chosen.numel())}), hidden_states,
                                      torch.searchsorted(chosen, top_k_index.contiguous()), top_k_weights)


_INSTALLED = False
# The format a layer's experts are made 4 bits in as they load (FORMATS). Set
# by install().
_FORMAT = FORMAT_LAYER


def install(fmt: str = FORMAT_LAYER) -> None:
    """Teaches transformers' 4-bit loading to make a layer's experts 4 bits
    as they load, in `fmt`, and registers the experts implementation that
    reads them back. Once per process, before the model loads; a model then
    loads with `experts_implementation=EXPERTS` beside its
    BitsAndBytesConfig."""
    global _INSTALLED, _FORMAT
    if fmt not in FORMATS:
        raise ValueError(f"no format {fmt!r} to make experts 4 bits in: {', '.join(FORMATS)}")
    _FORMAT = fmt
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
            if _FORMAT == FORMAT_BLOCK:
                # Each block its own scale, from its 16 bits (bf16) as the
                # engine reads them.
                result[param_name] = held_at_4_bits(*quantize_blocks(value.to(torch.bfloat16).contiguous()))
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


def format_of(p) -> str | None:
    """The format an experts parameter is held in at 4 bits (FORMATS), or
    None: "layer" with its scales quantized again, "block" with a 32-bit
    scale for each block of 64 of its values."""
    if not is_quantized(p):
        return None
    state = p.quant_state
    if state.nested:
        return FORMAT_LAYER
    values = int(p.data.numel()) * 2
    return FORMAT_BLOCK if state.absmax.dtype.is_floating_point and int(state.absmax.numel()) * BLOCKSIZE == values else None


def experts_held_at_4_bits(model, fmt: str | None = None) -> tuple[int, int]:
    """How many experts parameters a loaded model holds, and how many of
    them at 4 bits (in `fmt`, when named): said in the log, and a model that
    holds any at full width, or in another format, is not served or trained
    as 4 bits."""
    held = at4 = 0
    for module in model.modules():
        for name in EXPERT_PARAMS:
            p = getattr(module, name, None) if hasattr(module, "has_gate") and hasattr(module, "is_transposed") else None
            if p is None:
                continue
            held += 1
            at4 += 1 if is_quantized(p) and (fmt is None or format_of(p) == fmt) else 0
    return held, at4
