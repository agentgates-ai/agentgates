"""The inference engine's 4 bits for a mixture of experts (Train your AI
session 28), a vLLM plugin of the image's own.

vLLM's bitsandbytes plugin (vllm-bnb-plugin 0.0.3) reads a dense model at 4
bits as the trainer reads it (NF4, its scales quantized again), but not a
mixture whose files hold each layer's experts as one tensor, transformers
5's own way (Qwen3.5 and 3.6: `mlp.experts.gate_up_proj` and
`mlp.experts.down_proj`). It makes only one expert's weight at a time 4 bits
(`experts.<n>.gate_proj.weight`), so vLLM 0.35's expert loader handed its
4-bit storage a 16-bit expert and the engine stopped (measurement 1 of
session 28, Qwen3.6 35B-A3B on one L40S).

This loader takes the plugin's place for the same load format. Each such
tensor is made 4 bits with trainer/fourbit.py's call for the format the
model trained in (`quantize_as`: "block", each block of 64 values its own
32-bit scale, or train-v0.19.0's "layer", the whole tensor in one call), the
one the trainer makes on it, so the engine holds the trainer's bytes: a
layer's gate and up, expert after expert, are the bytes vLLM keeps in its
`w13_weight`, and its down those of `w2_weight`. The plugin's own 4-bit experts method
reads them back to 16 bits each time the layer computes. Every other weight
is read as the plugin reads it.

Registered as a vLLM general plugin (the entry point `agentgates_four_bits`
the image's build writes into the engine's Python), so every process the
engine starts uses it. One GPU only: the door serves a model read at 4 bits
on one GPU.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# A layer's experts held as one tensor in a model's files.
FUSED = re.compile(r"(?:^|\.)experts\.(gate_up_proj|up_proj|down_proj)$")
# The key of vLLM's loader settings (model_loader_extra_config) the engine
# names the experts' format by (server/engine.py): "block" or "layer"
# (trainer/fourbit.py FORMATS), the one the model trained in.
FORMAT_KEY = "agentgates_experts_format"
# One expert's weight, as a model saved by transformers writes them.
ONE = re.compile(r"^(?P<layer>.*\.experts)\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$")


def register() -> None:
    """vLLM's general plugin hook: the bitsandbytes plugin registered first
    (it registers once), then this loader in its loader's place."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import vllm_bnb_plugin
    from vllm.model_executor.model_loader import register_model_loader

    vllm_bnb_plugin.register()
    register_model_loader("bitsandbytes")(loader_class())


_CLASS = None


def loader_class():
    global _CLASS
    if _CLASS is not None:
        return _CLASS
    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm_bnb_plugin.bitsandbytes_loader import BitsAndBytesModelLoader
    from vllm_bnb_plugin.quantization.utils import bnb_quantize_stream

    from trainer import fourbit

    class FourBitExpertsLoader(BitsAndBytesModelLoader):
        """The plugin's loader, with a layer's experts held as one tensor
        made 4 bits whole, as the trainer makes them."""

        def __init__(self, load_config):
            super().__init__(load_config)
            # Each experts tensor made 4 bits, by its name in the files: the
            # experts layer it goes to, which tensor it is, and its state.
            self.expert_states: dict = {}
            # The model's experts layers, by name, how many experts each, and
            # whether each expert has a gate beside its up.
            self.expert_layers: list[str] = []
            self.experts = 0
            self.gated = True
            # Experts given one at a time, by layer, until the layer is whole.
            self.one_by_one: dict = {}

        def _initialize_loader_state(self, model, model_config) -> None:
            super()._initialize_loader_state(model, model_config)
            layers = [(name, module) for name, module in model.named_modules() if isinstance(module, RoutedExperts)]
            self.expert_layers = [name for name, _ in layers]
            # Gated experts (a gate and an up each) unless vLLM says not.
            self.gated = all(getattr(getattr(module, "moe_config", None), "is_act_and_mul", True) for _, module in layers)
            text = getattr(model_config, "hf_text_config", None) or model_config.hf_config
            self.experts = next((int(getattr(text, k)) for k in fourbit.EXPERT_KEYS if isinstance(getattr(text, k, None), int) and getattr(text, k) > 1), 0)
            # One expert's weights are this loader's to make 4 bits, never
            # the plugin's one at a time.
            self.target_modules = [t for t in self.target_modules if not re.search(r"experts\.\d+\.(gate_proj|up_proj|down_proj)$", t)]

        def _hf_weight_iter(self, hf_weights_files, use_safetensors: bool):
            """The files' weights, each one this loader makes 4 bits read at
            16 bits first, as the trainer read it (transformers casts a
            weight to bf16, then makes it 4 bits: core_model_loading.py).
            The plugin makes a file's own numbers 4 bits, other bytes where
            the file keeps them at 32 bits, or at 16 as float16: a base kept
            so on Hugging Face, or a model trained in full (the second
            model's reading, Train your AI session 31)."""
            for org_name, mapped_name, param in super()._hf_weight_iter(hf_weights_files, use_safetensors):
                if not self.pre_quant and param.is_floating_point() and param.dtype != torch.bfloat16 \
                        and (mapped_name or "").endswith(".weight") and any(t in mapped_name for t in self.target_modules):
                    param = param.to(torch.bfloat16)
                yield org_name, mapped_name, param

        def _four_bits(self, org_name: str, tensor):
            """One experts tensor made 4 bits, its state kept for its layer:
            the bytes as vLLM's expert loader takes a layer's tensor,
            `[experts, bytes of one expert, 1]` (it cuts a layer's gate and
            up apart, the halves of each expert's bytes, and puts each
            expert in its place)."""
            if get_tensor_model_parallel_world_size() > 1:
                raise ValueError("a mixture's experts read at 4 bits are served on one GPU")
            if self.pre_quant:
                raise ValueError("a mixture kept at 4 bits in its files is not read here")
            # The trainer's tensor: 16 bits (bf16, as transformers loads it
            # for training), on the GPU, made 4 bits in the format the model
            # trained in (the engine's loader settings; "layer" when none is
            # named, as train-v0.19.0 made them).
            fmt = (self.load_config.model_loader_extra_config or {}).get(FORMAT_KEY) or fourbit.FORMAT_LAYER
            tensor = tensor.to(device=current_platform.device_type, dtype=torch.bfloat16)
            experts = tensor.shape[0]
            with set_default_torch_dtype(torch.float32), bnb_quantize_stream():
                packed, state = fourbit.quantize_as(tensor, fmt)
            del tensor
            self.expert_states[org_name] = (self._layer_of(org_name), FUSED.search(org_name).group(1), state)
            return packed.reshape(experts, -1, 1)

        def _layer_of(self, org_name: str) -> str | None:
            """The model's experts layer a tensor of the files belongs to, or
            None (a part the engine does not build, the next-token head's
            layer among them)."""
            mapped = self.weight_mapper(org_name)
            if not mapped:
                return None
            holder = mapped.rpartition(".")[0]
            return next((name for name in self.expert_layers if name == holder or name.startswith(holder + ".")), None)

        def _unquantized_generator(self, hf_weights_files, use_safetensors, quant_state_dict):
            for org_name, weight in super()._unquantized_generator(hf_weights_files, use_safetensors, quant_state_dict):
                one = ONE.search(org_name)
                if one and self.experts and self._layer_of(f"{one.group('layer')}.down_proj") is not None:
                    # One expert at a time (a model transformers saved): the
                    # layer's tensors as transformers holds them once every
                    # expert is in, then 4 bits as the trainer makes them.
                    layer = self.one_by_one.setdefault(one.group("layer"), {})
                    layer[(one.group("proj"), int(one.group("expert")))] = weight.to(torch.bfloat16)
                    if len(layer) == (3 if self.gated else 2) * self.experts:
                        whole = fourbit.fused_experts(self.one_by_one.pop(one.group("layer")), self.experts)
                        for proj, tensor in whole.items():
                            name = f"{one.group('layer')}.{proj}"
                            yield name, self._four_bits(name, tensor)
                    continue
                if not FUSED.search(org_name) or getattr(weight, "dim", lambda: 0)() != 3 or self._layer_of(org_name) is None:
                    yield org_name, weight
                    continue
                yield org_name, self._four_bits(org_name, weight)
            if self.one_by_one:
                raise ValueError(f"the model's files hold only some experts of {sorted(self.one_by_one)[0]}")

        def _fuse_moe_quant_states(self, model, quant_states_dict):
            if not self.expert_states:
                return super()._fuse_moe_quant_states(model, quant_states_dict)
            found: dict = {}
            for mapped, (layer, which, state) in self.expert_states.items():
                found[f"{layer}.{'w2_weight' if which == 'down_proj' else 'w13_weight'}"] = state
            # Every experts layer has both its tensors.
            for layer in self.expert_layers:
                for param in ("w13_weight", "w2_weight"):
                    if f"{layer}.{param}" not in found:
                        raise ValueError(f"the model's files do not hold {layer}'s experts as one tensor")
            return found

    _CLASS = FourBitExpertsLoader
    return _CLASS


def reads_at_16() -> str | None:
    """What is wrong with the precision this loader makes 4 bits from, or
    None: its own pass over the files of a small model kept at 32 bits, at
    float16 and at bf16 gives what it makes 4 bits at bf16, as the trainer
    read it, and every other weight as the file keeps it (engine.py --check,
    in the engine's own Python: the plugin's iterator is the real one)."""
    import tempfile

    import torch
    from safetensors.torch import save_file
    from vllm.config.load import LoadConfig

    loader = loader_class()(LoadConfig(use_tqdm_on_load=False))
    loader.target_modules = ["proj"]
    x = torch.tensor([1.00390625, 1.004, -0.02, 3e-5, 1.0000001])
    files = {"a.proj.weight": x, "b.proj.weight": x.to(torch.float16), "c.proj.weight": x.to(torch.bfloat16), "norm.weight": x.clone(), "a.proj.bias": x.clone()}
    want = {**files, "a.proj.weight": x.to(torch.bfloat16), "b.proj.weight": files["b.proj.weight"].to(torch.bfloat16)}
    with tempfile.TemporaryDirectory() as tmp:
        at = str(Path(tmp) / "model.safetensors")
        save_file(files, at)
        got = {name: param.clone() for name, _, param in loader._hf_weight_iter([at], True)}
    bad = [name for name, tensor in want.items() if name not in got or got[name].dtype != tensor.dtype or not torch.equal(got[name].cpu(), tensor)]
    return f"the loader does not read {', '.join(bad)} as the trainer does" if bad else None


def registered() -> str:
    """The loader vLLM holds for the bitsandbytes load format, by its class
    name (engine.py --check)."""
    from vllm.model_executor.model_loader import _LOAD_FORMAT_TO_MODEL_LOADER

    return getattr(_LOAD_FORMAT_TO_MODEL_LOADER.get("bitsandbytes"), "__name__", "none")
