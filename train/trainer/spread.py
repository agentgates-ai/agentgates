"""A model spread across the machine's GPUs, each process reading only its
own share of every weight from the model's files.

transformers loads a model this way when it is given a DistributedConfig:
the model is built empty, spread across the GPUs (FSDP2: each weight cut by
rows, one share a GPU) before any weight is read, and each process then
reads, from the files mapped into memory, only the rows its own GPU keeps.
No process holds the whole model, so a model larger than the machine's
memory loads. Before (accelerate's loading), the first process read the
whole model at full width and handed each GPU its share: about 650 GB of
memory for GLM-5.3 Flash (Train your AI session 22).

Three corrections to that loading, made by install(). Two where a weight
on disk is not cut the way its GPU keeps it:

- A checkpoint kept at 8 bits in blocks (128 rows by 128 columns, one scale
  a block): the rows a GPU keeps of a weight need the scales of the blocks
  those rows are in. transformers cuts the scales by their own rows, which
  belong to other rows of the weight whenever a GPU's share is not a whole
  number of blocks (GLM-5.3 Flash's q_a_proj: 1,536 rows on 8 GPUs, 192 a
  GPU, a block and a half), so those rows were opened with another block's
  scale, or not at all. Here each process reads the scales of its own rows'
  blocks, one row of scales a row of the weight.
- A weight joined from several on disk (GLM-5.3 Flash's q, k and v
  convolutions, one weight in the model) or split from one: transformers
  cuts each piece by its own rows and joins the cuts, which is not the
  joined weight's share. Here such pieces are read whole, joined, and each
  process keeps its share of the result.

And one in how the model is spread: transformers gives each part kept at
32 bits its own share of the GPUs (GLM-5.3 Flash's convolutions, a mixture
of experts' router), apart from its layer. A layer that reads such a part's
weight without calling it (GLM-5.3 Flash's linear attention reads its
convolution's weight) then finds it still cut across the GPUs, and stops.
Here such parts are spread with their layer, gathered with it. Their 32
bits beside the layer's 16 are taken by PyTorch as long as the base
weights do not train, as when an adapter trains (the only way the trainer
spreads a model).

tests/check_spread.py loads small models of both kinds on CPU, spread
across two processes and whole in one, and finds every weight the same.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

# The checkpoint's blocks (rows, columns), when it keeps its weights at 8
# bits in blocks; None otherwise. Set by install().
_BLOCK: tuple[int, int] | None = None
_INSTALLED = False
# A mixture's routed experts at 4 bits while the model is spread (the door's
# decision, the job's "experts_four"): each process makes its own experts 4
# bits as they load, in the "block" format (trainer/fourbit.py
# quantize_blocks: each block of 64 values its own scale, so a GPU's experts
# are the bytes one process would make of them), and FSDP2 leaves them
# alone; every other weight stays at 16 bits, spread as without it. Set by
# install().
_EXPERTS_FOUR = False
# How a block's scale is stored, as the safetensors header names it.
SCALE_DTYPES = ("F32", "BF16", "F16", "U8", "F8_E8M0")
# A weight joined from pieces on disk is read whole on every GPU (its share
# is cut after they are joined): at most this many bytes, or the load stops
# in words (a hashed table of tens of GB would not fit a GPU whole).
JOINED_PIECE_MAX = 4 << 30
ELEMENT_BYTES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
                 "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BOOL": 1}


def config(processes: int, model_path=None) -> dict:
    """For model_init_kwargs: spread the model across `processes` GPUs as it
    loads (a plain dict, so the trainer's settings stay JSON). A mixture of
    experts whose own code can keep each expert whole on one GPU, with as
    many experts on each, and whose adapter leaves the experts alone, keeps
    them so (expert parallelism): each GPU holds its experts and the tokens
    are sent to them, so no step gathers a layer's experts on every GPU
    (GLM-4.5 Air on four 80 GB GPUs ran out of memory gathering them, Train
    your AI session 22, proof 1a). The others gather them, layer by layer."""
    out = {"fsdp_size": int(processes)}
    if model_path is not None and processes > 1:
        plan = layer_plan(model_path)
        if not plan:
            raise SystemExit("this model's code names no list of layers to spread across the GPUs (each GPU would gather the whole model "
                             "at its first step): it does not train spread; a machine whose GPU holds it trains it")
        out["fsdp_plan"] = plan
        n = experts_of(model_path)
        if n and n % processes == 0 and experts_spread(model_path) and not adapter_takes_experts(model_path):
            out["ep_size"] = int(processes)
    return out


def layer_plan(model_path) -> dict:
    """The model's layers as transformers spreads them, one unit a layer:
    each list of the layers its code names as never to be split
    (_no_split_modules, as accelerate wrapped them before), by name with
    the layer's number as *, e.g. {"model.layers.*": "free_full_weight"},
    or {"transformer.h.*": ...} for a model whose layers are not called
    layers (transformers' own plan names "layers.*" alone: such a model was
    one unit, gathered whole on every GPU at its first step). Read from the
    model built empty on no device."""
    import transformers
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(model_path), trust_remote_code=False)
    arch = (getattr(cfg, "architectures", None) or [None])[0]
    cls = getattr(transformers, arch, None) if arch else None
    return plan_of_layers(cls, own_config(cls, cfg, model_path)) if cls is not None else {}


def own_config(cls, cfg, model_path):
    """The config this class takes from the model's folder, as its own
    from_pretrained reads it: a class of the text alone, named by a model of
    several parts, reads the text's (dots3-note names one, and built from the
    whole config it stops)."""
    own = getattr(cls, "config_class", None)
    return cfg if own is None or isinstance(cfg, own) else own.from_pretrained(str(model_path))


def plan_of_layers(cls, cfg) -> dict:
    """layer_plan for a model class and its config, the model built empty on
    no device. Each number of a layer's name is a *, as transformers names
    the rules of a plan (a block at "...down.0.block.1" is
    "...down.*.block.*")."""
    import torch
    import transformers
    from transformers.distributed.parallel_utils import replace_layer_number_by_wildcard

    with torch.device("meta"):
        model = cls(cfg)
    named: set[str] = set()
    for module in model.modules():
        if isinstance(module, transformers.PreTrainedModel):
            named |= set(getattr(module, "_no_split_modules", None) or [])
    plan = {}
    for name, module in model.named_modules():
        if type(module).__name__ in named and name.rpartition(".")[2].isdigit():
            plan[replace_layer_number_by_wildcard(name)] = "free_full_weight"
    return plan


def adapter_takes_experts(model_path) -> bool:
    """Whether the trainer's adapter trains the model's routed experts too:
    PEFT adds the experts' fused weights to every linear layer it adapts for
    the mixtures whose files transformers converts the way Mixtral's or
    Qwen2-MoE's are (GLM-4.5 Air, Qwen3 30B-A3B, DeepSeek V3 among them; not
    GLM-5.3 Flash or Qwen3.6 35B-A3B). Such an adapter has a part on every
    expert, which experts kept on separate GPUs cannot carry, so their
    experts are gathered instead (PEFT 0.22's own lists)."""
    try:
        model_type = json.loads(Path(model_path, "config.json").read_text("utf-8")).get("model_type")
    except (OSError, ValueError):
        return True
    return adapter_takes_experts_of_type(model_type)


def adapter_takes_experts_of_type(model_type) -> bool:
    """adapter_takes_experts by a config's model type (PEFT reads the
    model's own, the top one of a model that reads images too)."""
    try:
        from peft.utils import transformers_weight_conversion as conversion

        family = conversion._MODEL_TO_CONVERSION_PATTERN.get(model_type)
        return bool(family and conversion._MOE_TARGET_MODULE_MAPPING.get(family) and conversion._MOE_FUSED_TARGETS.get(family))
    except Exception:  # noqa: BLE001 - unknown is the safe answer: the experts are gathered
        return True


def experts_of(model_path) -> int:
    """How many routed experts each layer of the model has (its
    config.json), 0 for a dense model."""
    try:
        cfg = json.loads(Path(model_path, "config.json").read_text("utf-8"))
    except (OSError, ValueError):
        return 0
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    for key in ("n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts", "num_routed_experts"):
        value = text.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer() and value > 1:
            return int(value)
    return 0


def experts_spread(model_path) -> bool:
    """Whether the model's own code (transformers, no code of the model's
    repository) keeps each expert whole on one GPU when spread: its
    config's expert-parallel plan dispatches the tokens to the experts."""
    from transformers import AutoConfig

    try:
        cfg = AutoConfig.from_pretrained(str(model_path), trust_remote_code=False)
    except Exception:  # noqa: BLE001 - a config transformers does not read spreads without it
        return False
    return experts_planned(cfg)


# The styles of an expert plan that touch the experts alone: whole experts
# on each GPU, the tokens sent to them. A plan that also cuts other layers
# (Gemma 4's cuts its dense MLP by columns and rows, as tensor parallelism
# does) assumes every GPU of the group reads the same rows, and here each
# reads its own (the second model's review of Train your AI session 22).
EXPERT_STYLES = ("ep_dispatch_experts", "grouped_gemm")


def experts_planned(cfg) -> bool:
    """Whether a transformers config (or its text part) plans the model's
    experts whole on their own GPU and nothing else: an expert-parallel plan
    that sends the tokens to the experts, every rule of it on the experts."""
    for c in (cfg, *(getattr(cfg, name, None) for name in ("text_config", "language_config", "llm_config"))):
        plan = getattr(type(c), "base_model_ep_plan", None) if c is not None else None
        if isinstance(plan, dict) and "ep_dispatch_experts" in plan.values() and all(v in EXPERT_STYLES for v in plan.values()):
            return True
    return False


def block_of(model_path) -> tuple[int, int] | None:
    """The checkpoint's 8-bit blocks from its config.json, or None."""
    try:
        cfg = json.loads(Path(model_path, "config.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None
    quant = cfg.get("quantization_config")
    if not isinstance(quant, dict):
        quant = next((v["quantization_config"] for v in cfg.values()
                      if isinstance(v, dict) and isinstance(v.get("quantization_config"), dict)), None)
    if not quant or str(quant.get("quant_method", "")).lower() != "fp8":
        return None
    # A config that names no blocks has transformers' own, 128 by 128 (its
    # FineGrainedFP8Config); one that names none at all (null) keeps one
    # scale a weight.
    if "weight_block_size" not in quant:
        return (128, 128)
    block = quant.get("weight_block_size")
    if isinstance(block, (list, tuple)) and len(block) == 2 and all(isinstance(b, int) and b > 0 for b in block):
        return int(block[0]), int(block[1])
    return None


def _source_shape(source) -> list[int]:
    import torch

    return list(source.shape) if isinstance(source, torch.Tensor) else list(source.get_shape())


def _is_scale(source, shape: list[int], whole: tuple[int, ...]) -> bool:
    """Whether `source` is the block scales of a weight of shape `whole`:
    one scale a block over its last two dimensions."""
    import torch

    if hasattr(source, "get_dtype"):
        if source.get_dtype() not in SCALE_DTYPES:
            return False
    elif not (source.dtype in (torch.float32, torch.bfloat16, torch.float16, torch.uint8) or "e8m0" in str(source.dtype)):
        return False
    if _BLOCK is None or len(whole) < 2:
        return False
    rows, cols = _BLOCK
    return (shape[:-2] == list(whole[:-2]) and shape[-2] == math.ceil(whole[-2] / rows)
            and shape[-1] == math.ceil(whole[-1] / cols))


def _scale_rows(op, source, whole: tuple[int, ...], cuts, device, dtype):
    """The scales of this process's own rows (and columns) of the weight,
    one a row and one a column: the same shape as its share of the weight,
    so each of its values is opened with its own block's scale."""
    import torch

    nd = len(whole)
    # The weight's share on each dimension, cut as transformers cuts the
    # weight itself (the same function, on the weight's own size).
    spans = [[(0, n)] for n in whole]
    for mesh_dim, placement in cuts:
        d = op._normalize_param_dim(placement.dim)
        sub = op._get_sub_mesh(mesh_dim)
        spans[d] = op._compute_contiguous_slice(spans[d], sub.get_local_rank(), sub.size())
    if any(len(s) > 1 for s in spans):
        raise SystemExit("a weight's share on this GPU is in pieces, which its block scales cannot follow: this model does not spread here")
    local = [(s[0][1] - s[0][0]) if s else 0 for s in spans]
    if 0 in local:
        return torch.empty(local, dtype=torch.float32, device=device)
    reads = []
    for d, ((start, end),) in enumerate(spans):
        if d < nd - 2:
            reads.append(slice(start, end))
        else:
            b = _BLOCK[0] if d == nd - 2 else _BLOCK[1]
            reads.append(slice(start // b, -(-end // b)))
    scales = source[tuple(reads)].to(device=device)
    kept = scales.dtype
    # A one-byte scale other than a plain byte (an exponent alone) is
    # repeated as its bytes.
    one_byte = scales.element_size() == 1 and kept != torch.uint8
    if one_byte:
        scales = scales.view(torch.uint8)
    for d in (nd - 2, nd - 1):
        (start, end), = spans[d]
        b = _BLOCK[0] if d == nd - 2 else _BLOCK[1]
        scales = scales.repeat_interleave(b, dim=d).narrow(d, start - (start // b) * b, end - start)
    if one_byte:
        scales = scales.view(kept)
    scales = scales.contiguous()
    return scales if dtype is None else scales.to(dtype=dtype)


def _expand(scales, rows: int, cols: int):
    """Block scales repeated to one a value of a weight of `rows` by `cols`."""
    import torch

    kept = scales.dtype
    one_byte = scales.element_size() == 1 and kept != torch.uint8
    if one_byte:
        scales = scales.view(torch.uint8)
    nd = scales.dim()
    scales = scales.repeat_interleave(_BLOCK[0], dim=nd - 2).narrow(nd - 2, 0, rows)
    scales = scales.repeat_interleave(_BLOCK[1], dim=nd - 1).narrow(nd - 1, 0, cols)
    return (scales.view(kept) if one_byte else scales).contiguous()


def _fourbit():
    """trainer/fourbit.py, imported as the process imported it: the trainer
    from its own folder, the serving process as the trainer package."""
    try:
        import fourbit
    except ImportError:
        from trainer import fourbit
    return fourbit


def experts_to_four_bits(model, target_name: str) -> bool:
    """After a weight is set as it loads spread: a mixture's experts tensor
    (this process's own experts, kept whole on its GPU by expert
    parallelism) made 4 bits in the "block" format, in place of the 16-bit
    one. True when it was."""
    fourbit = _fourbit()
    module_path, _, name = target_name.rpartition(".")
    try:
        module = model.get_submodule(module_path) if module_path else model
    except AttributeError:
        return False
    if not fourbit.is_expert_param(module, name):
        return False
    p = module._parameters.get(name)
    if p is None or fourbit.is_quantized(p):
        return False
    if not getattr(module, "_is_expert_parallel", False):
        # Cut by rows across the GPUs, a tensor holds parts of every expert,
        # and its blocks of 64 values could straddle the cut (the door plans
        # 4 bits across GPUs only where each GPU keeps whole experts).
        raise SystemExit(f"{target_name} is cut across the GPUs, not kept whole expert by expert: its experts are not read at 4 bits here")
    # Its own experts, from 16 bits (bf16) as the engine reads them,
    # whatever the files held.
    return fourbit.set_four_bits(module, name, fourbit.FORMAT_BLOCK)


_OPENING_INSTALLED = False


def install_fp8_opening(model_path) -> None:
    """The trainer's reading of a checkpoint kept at 8 bits in blocks, for
    any process that opens it to 16 bits: each value opened with its own
    block's scale, where transformers spreads a weight's scales evenly over
    its rows and columns (a weight of 192 rows and two blocks' scales was
    opened as blocks of 96, other weights with no error; one of 576 rows and
    five refused to load). The trainer installs it spread (install) and on
    one GPU (trainer/run.py), the serving process where it opens such a
    checkpoint to serve a model trained with its experts alone at 4 bits
    (server/serve.py), so the 16-bit values are the same everywhere (the
    second model's review of Train your AI session 30, finding 1). Once a
    process; the block size is the model's own."""
    global _BLOCK, _OPENING_INSTALLED
    _BLOCK = block_of(model_path)
    if _OPENING_INSTALLED:
        return
    import torch
    from transformers.integrations import finegrained_fp8

    plain_open = finegrained_fp8.Fp8Dequantize._dequantize_one

    def dequantize_one(self, quantized, scales, output_dtype=None):
        # A GPU whose share of a weight is no rows at all.
        if quantized.numel() == 0:
            return torch.empty(quantized.shape, dtype=output_dtype or torch.bfloat16, device=quantized.device)
        packed = quantized.dtype == torch.int8 or str(quantized.dtype).startswith("torch.float4")
        if _BLOCK is not None and not packed and isinstance(scales, torch.Tensor) and scales.dim() >= 2 and quantized.dim() >= 2:
            rows, cols = quantized.shape[-2:]
            grid = tuple(scales.shape[-2:])
            if grid != (rows, cols):
                # Its blocks' scales: whole blocks as transformers opens them;
                # a last block cut short (a weight whose rows or columns are
                # not whole blocks) opened with each value's own block, which
                # transformers would spread evenly over the rows instead.
                if grid != (math.ceil(rows / _BLOCK[0]), math.ceil(cols / _BLOCK[1])):
                    # SystemExit: transformers records an error in a conversion
                    # and goes on reading every file before it says so.
                    raise SystemExit(f"a weight of {rows} by {cols} came with {grid[0]} by {grid[1]} scales, not one a block of "
                                     f"{_BLOCK[0]} by {_BLOCK[1]}: opened with them its values would be wrong")
                if rows % _BLOCK[0] or cols % _BLOCK[1]:
                    scales = _expand(scales, rows, cols)
        return plain_open(self, quantized, scales, output_dtype)

    finegrained_fp8.Fp8Dequantize._dequantize_one = dequantize_one
    _OPENING_INSTALLED = True


def install(model_path, experts_four: bool = False) -> None:
    """The two corrections, for loading the model at `model_path` spread
    across GPUs (once a process; the block size is the model's own), and,
    with `experts_four`, the mixture's experts at 4 bits."""
    global _INSTALLED, _EXPERTS_FOUR
    install_fp8_opening(model_path)
    _EXPERTS_FOUR = bool(experts_four)
    if _EXPERTS_FOUR:
        # transformers' reserve of each GPU's memory before loading counts
        # the experts at 4 bits, as they are held, and it reads one tensor at
        # a time, each experts tensor made 4 bits before the next is read
        # (fourbit.py).
        _fourbit().count_experts_at_four_bits()
        _fourbit().load_one_at_a_time()
    if _INSTALLED:
        return
    import torch
    from torch.distributed.tensor.placement_types import Shard
    from transformers import core_model_loading as loading
    from transformers.distributed import fsdp, mixin, sharding_utils
    from transformers.distributed.parallel_utils import _get_parameter_plan
    from transformers.distributed.utils import is_dtensor

    op_class = sharding_utils.DtensorShardOperation
    plain_init, plain_shard = op_class.__init__, op_class.shard_tensor
    plain_set = loading.set_param_for_module
    plain_plans = mixin.DistributedMixin._resolve_parallel_plans
    plain_fsdp = mixin.apply_fully_sharded_data_parallelism

    def init(self, param):
        plain_init(self, param)
        self._agentgates_whole = tuple(param.shape)

    def shard_tensor(self, source, tensor_idx=None, device=None, dtype=None):
        whole = getattr(self, "_agentgates_whole", None)
        shape = _source_shape(source)
        # One expert of several (its slot owned or not) and anything shaped
        # as the weight is: transformers' own cut.
        if whole is None or (tensor_idx is not None and len(shape) == self.param_ndim - 1) or len(shape) != len(whole):
            return plain_shard(self, source, tensor_idx, device, dtype)
        cuts = [(m, p) for m, p in enumerate(self.placements) if hasattr(p, "dim")]
        dims = {self._normalize_param_dim(p.dim) for _, p in cuts}
        if not cuts or all(shape[d] == whole[d] for d in dims):
            return plain_shard(self, source, tensor_idx, device, dtype)
        if not all(type(p) is Shard for _, p in cuts):
            return plain_shard(self, source, tensor_idx, device, dtype)
        if _is_scale(source, shape, whole):
            return _scale_rows(self, source, whole, cuts, device, dtype)
        # A piece of a weight joined from several, or a weight split into
        # several: read whole; set_param_for_module keeps this process's
        # share of what the pieces make.
        # The whole weight its pieces make lands on every GPU before its
        # share is cut (a hashed table of 95 GiB comes in 512 small pieces).
        per = source.element_size() if isinstance(source, torch.Tensor) else ELEMENT_BYTES.get(source.get_dtype(), 4)
        size = max(math.prod(shape), math.prod(whole)) * per
        if size > JOINED_PIECE_MAX:
            raise SystemExit(f"a weight joined from pieces on disk ({'x'.join(map(str, whole))}, {size / 2**30:.1f} GiB) "
                             f"would be read whole on every GPU, more than {JOINED_PIECE_MAX >> 30} GiB: this model does not spread here")
        return source[...].to(device=device, dtype=dtype)

    def set_param_for_module(model, target_name, param_value, loading_info, hf_quantizer):
        module_path, _, name = target_name.rpartition(".")
        try:
            ref = getattr(model.get_submodule(module_path) if module_path else model, name, None)
        except AttributeError:
            ref = None
        if (ref is not None and is_dtensor(ref) and isinstance(param_value, torch.Tensor)
                and tuple(param_value.shape) == tuple(ref.shape) and tuple(ref._local_tensor.shape) != tuple(ref.shape)):
            param_value = plain_shard(op_class(ref), param_value.detach())
        result = plain_set(model, target_name, param_value, loading_info, hf_quantizer)
        if _EXPERTS_FOUR:
            experts_to_four_bits(model, target_name)
        return result

    def apply_fsdp(model, mesh_manager, fsdp_plan, ep_plan):
        # With the experts at 4 bits, FSDP2 leaves them alone: their modules
        # get no fully_shard of their own, and every fully_shard over a part
        # that holds them is told to ignore their parameters (FSDP2 records a
        # weight's 16-bit shape before it loads, and a GPU's experts, whole
        # on it, are made 4 bits after). They do not train, so no gradient of
        # theirs is reduced; everything else is spread as without them.
        if not _EXPERTS_FOUR:
            return plain_fsdp(model, mesh_manager, fsdp_plan, ep_plan)
        experts = [m for name, m in model.named_modules() if ep_plan.get(name) == "ep_dispatch_experts"]
        if not experts:
            raise SystemExit("this model's experts are not kept whole on their GPUs, so they are not read at 4 bits across them")
        held = {id(p): p for m in experts for p in m.parameters(recurse=False)}
        real = fsdp.fully_shard

        def fully_shard(module, *args, **kwargs):
            parts = module if isinstance(module, (list, tuple)) else [module]
            inside = {id(p): p for m in parts for p in m.parameters() if id(p) in held}
            if inside:
                kwargs["ignored_params"] = set(kwargs.get("ignored_params") or ()) | set(inside.values())
            return real(module, *args, **kwargs)

        fsdp.fully_shard = fully_shard
        try:
            return plain_fsdp(model, mesh_manager, fsdp_plan, {k: v for k, v in ep_plan.items() if v != "ep_dispatch_experts"})
        finally:
            fsdp.fully_shard = real

    def resolve_parallel_plans(self, distributed_config):
        tp_plan, ep_plan, fsdp_plan = plain_plans(self, distributed_config)
        # Only the parts the model's own plan names (its layers, embeddings,
        # head): a part added for its 32 bits alone stays in its layer.
        own = self.fsdp_plan or {}
        fsdp_plan = {name: style for name, style in fsdp_plan.items()
                     if _get_parameter_plan(parameter_name=name, plan=own, is_weight=False) is not None}
        return tp_plan, ep_plan, fsdp_plan

    op_class.__init__ = init
    op_class.shard_tensor = shard_tensor
    loading.set_param_for_module = set_param_for_module
    mixin.DistributedMixin._resolve_parallel_plans = resolve_parallel_plans
    mixin.apply_fully_sharded_data_parallelism = apply_fsdp
    _INSTALLED = True


class OwnMemoryPeak:
    """The most memory of this process's own (RssAnon, as the kernel counts
    it: not the model's files mapped, which the kernel shares and takes back)
    seen while a block of code runs, read every fifth of a second."""

    def __init__(self):
        self.peak_kb = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    @staticmethod
    def own_kb() -> int:
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("RssAnon:"):
                    return int(line.split()[1])
        except (OSError, ValueError, IndexError):
            pass
        return 0

    def _watch(self) -> None:
        while not self._stop.is_set():
            self.peak_kb = max(self.peak_kb, self.own_kb())
            time.sleep(0.2)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join(timeout=2)
        self.peak_kb = max(self.peak_kb, self.own_kb())
        return False
