"""What one row takes on a GPU beside the weights while an adapter trains,
worked out from the model's config alone: no GPU, no weights.

The model is made at its real size of tensors that hold no numbers (PyTorch's
fake tensors: a shape and a type, no memory), an adapter is attached as the
trainer attaches one, and one step runs on a row of so many tokens, forward
and back, every layer's work done again on the way back. Every tensor made is
counted from when it is made until it is let go; the most held at once, less
the weights, is the row's.

    python3 rowroom.py <folder with config.json> <tokens> [<tokens> ...]

prints one JSON object: for each number of tokens, the bytes, and where the
peak was (the module at work). The scores over the vocabulary are left out:
the trainer never holds a row's whole (door/hub.py full_token_bytes counts
them). A model spread across GPUs holds these bytes on each: a row is not cut
between them.

Why it exists: the room a row needs was a formula of width, depth and heads.
GLM-5.3 Flash's needed three times what the formula said, and ran out of
memory on four 96 GB cards on a row the plan had promised (Train your AI
session 32): its linear layers, without their own GPU kernel, hold blocks of
64 by 64 by 128 numbers a head for every 64 tokens.
"""

from __future__ import annotations

import json
import sys
import time
import weakref
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def tracker():
    """A mode that counts what is held: every tensor's memory once, from the
    operation that made it until nothing holds it (a tensor kept for the way
    back is held by PyTorch's own graph)."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    class Held(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.now = self.most = 0
            self.live: dict[int, object] = {}
            self.where, self.at = "", ""

        def see(self, t) -> None:
            st = t.untyped_storage()
            key = st._cdata
            if key in self.live:
                return
            size = st.nbytes()

            def gone(_, key=key, size=size):
                if self.live.pop(key, None) is not None:
                    self.now -= size

            self.live[key] = weakref.ref(st, gone)
            self.now += size
            if self.now > self.most:
                self.most, self.at = self.now, self.where

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for leaf in tree_leaves(out):
                if isinstance(leaf, torch.Tensor):
                    self.see(leaf)
            return out

    return Held()


def as_a_gpu_attends():
    """PyTorch's own attention as it runs on a GPU, for the count: its fused
    kernels hold the answer and nothing for a pair of words. PyTorch picks
    the way by the device, and on a CPU takes the plain one, which holds
    twelve bytes a pair a head, wherever a value's width is not a query's
    (DeepSeek V3's): GPUs have a kernel for those (sdp_utils.cpp
    check_head_dim_size_mem_efficient: a query as wide as its key, every
    width a multiple of 8). The rest is left to PyTorch. Returns what puts
    the CPU's back."""
    import torch
    import torch.nn.functional as F

    plain = F.scaled_dot_product_attention

    class Fused(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value):
            ctx.save_for_backward(query, key, value)
            return query.new_empty((*query.shape[:-1], value.shape[-1]))

        @staticmethod
        def backward(ctx, grad):
            return tuple(torch.empty_like(t) for t in ctx.saved_tensors)

    def attend(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **more):
        if query.dim() == 4 and query.shape[-1] == key.shape[-1] and query.shape[-1] % 8 == 0 and value.shape[-1] % 8 == 0:
            return Fused.apply(query, key, value)
        return plain(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **more)

    F.scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention = attend

    def back() -> None:
        F.scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention = plain

    return back


def rows(folder: str, lengths: list[int], attach=True, dtype=None, lean=True, gpu=True) -> dict:
    """The bytes a row of each of `lengths` takes beside the weights, the
    model run as the trainer runs it (`lean`: kda.py) and its attention as a
    GPU works it out (`gpu`)."""
    import torch
    import transformers
    from peft import get_peft_model
    from torch._subclasses.fake_tensor import FakeTensorMode
    from transformers import AutoConfig

    import adapter
    import kda
    import spread

    config = AutoConfig.from_pretrained(folder, trust_remote_code=False)
    if lean:
        kda.install(config.model_type)
    # The class the trainer loads (TRL's create_model_from_path); a
    # checkpoint kept at 8 bits is opened to 16.
    if getattr(config, "quantization_config", None) is not None:
        del config.quantization_config
    cls = getattr(transformers, (config.architectures or [""])[0], None)
    if cls is None:
        raise ValueError(f"this image's transformers has no class {(config.architectures or ['?'])[0]!r}")
    dtype = dtype or torch.bfloat16
    kind = config.model_type
    if attach:
        adapter.leave_experts_alone(kind)
    config = spread.own_config(cls, config, folder)
    if getattr(config, "quantization_config", None) is not None:
        del config.quantization_config
    out: dict = {"model_type": kind, "class": cls.__name__, "rows": {}}
    started = time.time()
    # Made on no device, then every weight one that holds no numbers: moving
    # a module of those from one type to another is refused.
    with torch.device("meta"):
        model = cls._from_config(config, dtype=dtype)
        out["attention"] = getattr(model.config, "_attn_implementation", None)
        model.requires_grad_(False)
        if attach:
            model = get_peft_model(model, adapter.lora_config(16, 32, 0.0, kind))
    back = as_a_gpu_attends() if gpu else (lambda: None)
    fake = FakeTensorMode(allow_non_fake_inputs=True)
    weights: list = []
    with fake:
        for module in model.modules():
            for kept in (module._parameters, module._buffers):
                for name, t in kept.items():
                    if t is None:
                        continue
                    empty = torch.empty(t.shape, dtype=t.dtype)
                    kept[name] = torch.nn.Parameter(empty, requires_grad=t.requires_grad) if kept is module._parameters else empty
                    weights.append(kept[name])
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.train()
        for tokens in lengths:
            held = tracker()
            for t in weights:
                held.see(t)  # known, so a view of one is no new memory
            before = held.now
            held.most = before
            hooks = [m.register_forward_pre_hook(lambda _, __, name=name: setattr(held, "where", name)) for name, m in model.named_modules() if name]
            with held:
                ids = torch.zeros((1, tokens), dtype=torch.long)
                # (The last word's scores alone: what is before them is whole.)
                said = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1)
                said.logits.float().sum().backward()
                del said
            for h in hooks:
                h.remove()
            for p in model.parameters():
                p.grad = None
            out["rows"][str(tokens)] = {"bytes": held.most - before, "at": held.at}
    back()
    out["seconds"] = round(time.time() - started, 1)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3 or not all(a.isdigit() for a in sys.argv[2:]):
        raise SystemExit("usage: rowroom.py <folder with config.json> <tokens> [<tokens> ...]")
    print(json.dumps(rows(sys.argv[1], [int(a) for a in sys.argv[2:]])))
