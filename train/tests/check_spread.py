"""On CPU, with the trainer's libraries: a model spread across processes as
it loads (trainer/spread.py) holds exactly the weights it holds loaded whole
in one process, and answers the same.

    python3 tests/check_spread.py

Small models with random weights, made here:

- glm5: GLM-5 Next shaped as GLM-5.3 Flash (linear and sparse attention,
  hyper-connections, a mixture of experts, the q, k and v convolutions joined
  into one weight), kept at 8 bits in blocks of 128 by 128 as GLM-5.3
  Flash's files are, with weights whose rows two processes do not cut on
  block lines (384 and 128 rows: 192 and 64 a process);
- glm4: GLM-4.5 Air's architecture (Glm4Moe), at 16 bits, its experts trained
  by the adapter and so gathered, as a job that goes on from such an adapter
  spreads it;
- glm4-left: the same, its experts left alone and so kept whole, as every
  other adapter spread across GPUs leaves them (door/hub.py experts_left);
- glm53-left: GLM-5.3's architecture (GlmMoeDsa: latent attention, its sparse
  attention's indexer), kept at 8 bits in blocks as its files are;
- v4: DeepSeek V4's (shared keys and values, compressed attention of both
  kinds, hyper-connections, a first layer whose experts are picked by a table
  of words), stored as DeepSeek V4 Pro's files are: its attention and shared
  experts at 8 bits in blocks, its routed experts at 4 bits (MXFP4: two values
  a byte, a scale of one power of two every 32 values).
- inkling: Inkling's (952 billion parameters: relative positions, short
  convolutions, two kinds of attention, a dense first layer, layers that
  predict further words), its config and its files laid out as Thinking
  Machines' are: every expert of a layer in one tensor, their gates' and ups'
  rows taking turns.

Each loads the trainer's way (TRL's create_model_from_path), whole in one
process, then spread across two (torchrun on CPU): with the corrections,
spread as the trainer spreads it (glm5's experts kept whole, each on one
process: expert parallelism; glm4's gathered, its adapter training them),
and without the corrections; every weight is gathered and compared, then
the base weights
are frozen as an adapter's training freezes them, one forward pass over the
same tokens is compared, and an adapter attached the trainer's way (the
same random start everywhere) is trained one step's worth: its loss and
every gradient of the adapter are compared. It passes when, with the
corrections, every weight, answer, loss and gradient is the same, and
spread as the trainer spreads it every weight is the same and the answer,
loss and gradients agree to bfloat16's rounding (kept whole, the experts'
sums run in another order). What transformers' own cut does without the
corrections is said, not judged.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINER = HERE.parent / "trainer"
PROCESSES = 2
BLOCK = 128

GLM5_TEXT = {
    "attention_bias": False, "attention_dropout": 0.0, "dtype": "bfloat16", "eos_token_id": [1], "pad_token_id": 0,
    "first_k_dense_replace": 1, "hc_eps": 1e-06, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hidden_act": "silu",
    "hidden_size": 256, "intermediate_size": 384, "moe_intermediate_size": 128,
    "index_head_dim": 64, "index_kpool": 4, "index_kpool_always_select_tail": True, "index_kpool_compress": True,
    "index_n_heads": 2, "index_share_for_mtp_iteration": True, "index_topk": 8, "indexer_rope_interleave": True,
    "indexer_types": ["full", "full", "full", "full"], "initializer_range": 0.02,
    "kv_lora_rank": 128, "q_lora_rank": 384,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention"],
    "linear_attn_config": {"gate_lower_bound": -5.0, "head_dim": 64, "num_heads": 2, "short_conv_kernel_size": 4},
    "max_position_embeddings": 4096, "mhc": True, "mla_use_nope": True,
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"], "model_type": "glm5_next_text",
    "moe_router_dtype": "float32", "n_group": 1, "n_routed_experts": 4, "n_shared_experts": 1, "norm_topk_prob": True,
    "num_attention_heads": 2, "num_experts_per_tok": 2, "num_hidden_layers": 4, "num_key_value_heads": 2,
    "num_nextn_predict_layers": 0, "output_router_logits": False, "qk_nope_head_dim": 64, "qk_rope_head_dim": 0,
    "rms_norm_eps": 1e-05, "routed_scaling_factor": 2.5, "router_aux_loss_coef": 0.001, "scoring_func": "sigmoid",
    "swiglu_limit": 10.0, "tie_word_embeddings": False, "topk_group": 1, "topk_method": "noaux_tc", "use_cache": True,
    "v_head_dim": 64, "vocab_size": 512,
}
GLM5_VISION = {
    "attention_bias": True, "attention_dropout": 0.0, "depth": 1, "hidden_act": "silu", "hidden_size": 64,
    "image_size": 56, "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 128,
    "model_type": "glm5_next_vision", "num_heads": 2, "out_hidden_size": 256, "patch_size": 14,
    "projection_intermediate_size": 256, "rms_norm_eps": 1e-05, "spatial_merge_size": 2, "swiglu_limit": 10.0,
    "temporal_patch_size": 2,
}
GLM5_TOP = {"image_token_id": 500, "video_token_id": 501, "image_start_token_id": 502, "image_end_token_id": 503,
            "video_start_token_id": 504, "video_end_token_id": 505, "tie_word_embeddings": False}
# The weights GLM-5.3 Flash's files keep at 8 bits (its safetensors headers,
# revision 46a050b): the dense layers' MLP, the shared and routed experts,
# and the sparse attention's projections but its kv_b_proj.
EIGHT_BIT = ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "shared_experts.gate_proj.weight",
             "shared_experts.up_proj.weight", "shared_experts.down_proj.weight", "self_attn.kv_a_proj_with_mqa.weight",
             "self_attn.q_a_proj.weight", "self_attn.q_b_proj.weight")
EIGHT_BIT_EXPERT = (".gate_proj.weight", ".up_proj.weight", ".down_proj.weight")

GLM4 = {
    "architectures": ["Glm4MoeForCausalLM"], "attention_bias": True, "attention_dropout": 0.0, "eos_token_id": [1],
    "first_k_dense_replace": 1, "head_dim": 64, "hidden_act": "silu", "hidden_size": 256, "initializer_range": 0.02,
    "intermediate_size": 384, "max_position_embeddings": 4096, "model_type": "glm4_moe", "moe_intermediate_size": 128,
    "n_group": 1, "n_routed_experts": 4, "n_shared_experts": 1, "norm_topk_prob": True, "num_attention_heads": 4,
    "num_experts_per_tok": 2, "num_hidden_layers": 3, "num_key_value_heads": 2, "num_nextn_predict_layers": 0,
    "pad_token_id": 0, "partial_rotary_factor": 0.5, "rms_norm_eps": 1e-05, "rope_theta": 1000000,
    "routed_scaling_factor": 1.0, "tie_word_embeddings": False, "topk_group": 1, "use_cache": True,
    "use_qk_norm": False, "vocab_size": 512,
}
# GLM-5.3's shape: the dense first layer, then its experts.
GLM53 = {
    "attention_bias": False, "attention_dropout": 0.0, "eos_token_id": [1], "pad_token_id": 0, "first_k_dense_replace": 1, "hidden_act": "silu",
    "hidden_size": 256, "initializer_range": 0.02, "intermediate_size": 384, "moe_intermediate_size": 128, "index_head_dim": 64, "index_n_heads": 2,
    "index_topk": 8, "kv_lora_rank": 128, "q_lora_rank": 384, "qk_rope_head_dim": 16, "qk_nope_head_dim": 48, "v_head_dim": 64,
    "max_position_embeddings": 4096, "n_group": 1, "topk_group": 1, "n_routed_experts": 4, "n_shared_experts": 1, "norm_topk_prob": True,
    "num_attention_heads": 4, "num_key_value_heads": 4, "num_experts_per_tok": 2, "num_hidden_layers": 4, "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_type": "default", "rope_theta": 1000000}, "routed_scaling_factor": 2.5, "tie_word_embeddings": False, "vocab_size": 512,
}
HCA, CSA = "heavily_compressed_attention", "compressed_sparse_attention"
V4 = {
    "eos_token_id": 1, "pad_token_id": 0, "hidden_act": "silu", "hidden_size": 256, "initializer_range": 0.02, "moe_intermediate_size": 128,
    "num_hidden_layers": 5, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 64, "q_lora_rank": 128, "o_lora_rank": 128, "o_groups": 2,
    "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2, "layer_types": [HCA, HCA, CSA, HCA, CSA],
    "mlp_layer_types": ["hash_moe", "moe", "moe", "moe", "moe"], "compress_rates": {CSA: 4, HCA: 8}, "sliding_window": 8, "partial_rotary_factor": 0.25,
    "index_n_heads": 2, "index_head_dim": 64, "index_topk": 8, "max_position_embeddings": 4096, "routed_scaling_factor": 2.5, "swiglu_limit": 10.0,
    "num_nextn_predict_layers": 0, "rms_norm_eps": 1e-06, "tie_word_embeddings": False, "vocab_size": 512,
}
# Inkling's config.json, its own names, made small.
INKLING = {
    "architectures": ["InklingForConditionalGeneration"], "model_type": "inkling_mm_model", "eos_token_id": 1,
    "text_config": {
        "model_max_length": 4096, "torch_dtype": "bfloat16", "hidden_size": 256, "num_hidden_layers": 4, "vocab_size": 512, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 64, "d_rel": 8, "rel_extent": 16, "q_bias": False, "o_bias": False, "log_scaling_n_floor": 128000,
        "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-06, "use_embed_norm": True, "local_layer_ids": [0, 1, 2], "dense_mlp_idx": 1, "use_sconv": True,
        "sconv_kernel_size": 4, "unpadded_vocab_size": 504, "logits_mup_width_multiplier": 24.0, "final_logit_softcapping": None, "swa_head_dim": 64,
        "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2, "sliding_window_size": 8, "n_routed_experts": 4, "num_experts_per_tok": 2,
        "n_shared_experts": 2, "shared_expert_sink": True, "dense_intermediate_size": 384, "intermediate_size": 128, "route_scale": 8.0,
        "use_gate_bias": True, "gate_activation": "sigmoid", "norm_after_topk": True, "use_global_scale": True},
    "audio_config": {"decoder_dmodel": 256, "n_mel_bins": 8, "mel_vocab_size": 16, "bias": False, "dmel_min_value": -7.0, "dmel_max_value": 2.0,
                     "use_audio_norm": True, "audio_mode": "dmel"},
    "vision_config": {"vision_encoder_type": "hmlp", "decoder_dmodel": 256, "patch_size": 40, "temporal_patch_size": 2, "n_channels": 3, "n_layers": 4,
                      "use_vision_norm": True},
    "mtp_config": {"num_nextn_predict_layers": 1, "chain_hidden_post_norm": False, "local_layer_ids": [0]},
}
# What DeepSeek V4 Pro's files keep at 8 bits in blocks, by their own names
# (its safetensors headers, 2026-12-26); its routed experts are at 4 bits.
V4_EIGHT = re.compile(r"\.(attn\.(wkv|wq_a|wq_b|wo_a|wo_b|indexer\.wq_b)|ffn\.shared_experts\.w[123])\.weight$")
V4_FOUR = re.compile(r"\.ffn\.experts\.\d+\.w[123]\.weight$")
# MXFP4's eight sizes (e2m1), a sign beside each.
FOUR_BIT_SIZES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Each process its own tokens (the k-th process the k-th row), compared to
# the whole model on the same tokens: an answer or a gradient that came back
# to the wrong process would differ (the second model's review).
TOKENS = [[3, 17, 99, 250, 7, 11, 42, 300, 5, 64, 128, 31],
          [8, 44, 201, 9, 310, 77, 12, 400, 66, 3, 150, 222],
          [120, 5, 260, 33, 71, 499, 18, 2, 333, 90, 47, 111],
          [460, 21, 6, 140, 88, 305, 59, 270, 13, 412, 37, 99]]
# The trainer's own adapter: LoRA leaves the vision part and the router alone.
sys.path.insert(0, str(TRAINER))
import adapter  # noqa: E402


def randomize(model) -> None:
    import torch

    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for _, p in model.named_parameters():
            p.copy_((torch.randn(p.shape, generator=gen) * 0.05).to(p.dtype))


def eight_bit_names(names) -> list[str]:
    out = []
    for n in names:
        if "visual." in n:
            continue  # the vision part stays at 16 bits
        if ".mlp.experts." in n and n.endswith(EIGHT_BIT_EXPERT):
            out.append(n)
        elif any(n.endswith(s) for s in EIGHT_BIT):
            out.append(n)
        elif n.endswith("self_attn.o_proj.weight") and ".layers.3." in n:
            out.append(n)  # the sparse attention layer's o_proj (the linear ones' stay at 16 bits)
    return out


def quantize(folder: Path) -> list[str]:
    """Keeps the folder's 8-bit weights as GLM-5.3 Flash keeps them: float8
    (e4m3) in blocks of 128 by 128, a float32 scale a block
    (weight_scale_inv: the weight is the stored value times it)."""
    import torch
    from safetensors.torch import load_file, save_file

    files = sorted(folder.glob("*.safetensors"))
    changed = []
    index = {}
    for f in files:
        tensors = load_file(str(f))
        for name in eight_bit_names(list(tensors)):
            w = tensors[name].float()
            rows, cols = w.shape
            rb, cb = -(-rows // BLOCK), -(-cols // BLOCK)
            padded = torch.zeros(rb * BLOCK, cb * BLOCK)
            padded[:rows, :cols] = w
            blocks = padded.reshape(rb, BLOCK, cb, BLOCK)
            scale = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
            q = (blocks / scale[:, None, :, None]).reshape(rb * BLOCK, cb * BLOCK)[:rows, :cols]
            tensors[name] = q.to(torch.float8_e4m3fn)
            tensors[name[: -len("weight")] + "weight_scale_inv"] = scale.to(torch.float32).contiguous()
            changed.append(name)
        save_file(tensors, str(f), metadata={"format": "pt"})
        index.update(dict.fromkeys(tensors, f.name))
    index_file = folder / "model.safetensors.index.json"
    if index_file.exists():
        data = json.loads(index_file.read_text())
        data["weight_map"] = index
        index_file.write_text(json.dumps(data))
    cfg = json.loads((folder / "config.json").read_text())
    cfg["quantization_config"] = {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8",
                                  "weight_block_size": [BLOCK, BLOCK], "modules_to_not_convert": ["lm_head", "model.embed_tokens"]}
    (folder / "config.json").write_text(json.dumps(cfg, indent=1))
    return changed


def two_to(exponent):
    """Powers of two as the files keep a scale: an exponent alone, one byte."""
    import torch

    return (exponent + 127).to(torch.uint8).view(torch.float8_e8m0fnu).contiguous()


def store_as_v4(folder: Path) -> dict:
    """Keeps the folder's weights as DeepSeek V4 Pro's files keep them."""
    import torch
    from safetensors.torch import load_file, save_file

    index, made = {}, {"eightBit": 0, "fourBit": 0}
    for f in sorted(folder.glob("*.safetensors")):
        tensors = load_file(str(f))
        for name in list(tensors):
            w = tensors[name].float()
            if V4_EIGHT.search(name):
                rows, cols = w.shape
                rb, cb = -(-rows // BLOCK), -(-cols // BLOCK)
                padded = torch.zeros(rb * BLOCK, cb * BLOCK)
                padded[:rows, :cols] = w
                blocks = padded.reshape(rb, BLOCK, cb, BLOCK)
                e = torch.ceil(torch.log2(blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0))
                tensors[name] = (blocks / torch.exp2(e)[:, None, :, None]).reshape(rb * BLOCK, cb * BLOCK)[:rows, :cols].to(torch.float8_e4m3fn)
                made["eightBit"] += 1
            elif V4_FOUR.search(name):
                rows, cols = w.shape
                runs = w.reshape(rows, cols // 32, 32)
                e = torch.ceil(torch.log2(runs.abs().amax(dim=-1).clamp(min=1e-12) / 6.0))
                sizes = torch.tensor(FOUR_BIT_SIZES)
                q = (runs / torch.exp2(e)[..., None]).reshape(rows, cols)
                code = (q.abs()[..., None] - sizes).abs().argmin(dim=-1) + 8 * (q < 0).long()
                tensors[name] = (code[:, 0::2] + 16 * code[:, 1::2]).to(torch.uint8).view(torch.int8).contiguous()
                made["fourBit"] += 1
            else:
                continue
            tensors[name[: -len("weight")] + "scale"] = two_to(e)
        save_file(tensors, str(f), metadata={"format": "pt"})
        index.update(dict.fromkeys(tensors, f.name))
    index_file = folder / "model.safetensors.index.json"
    if index_file.exists():
        data = json.loads(index_file.read_text())
        data["weight_map"] = index
        index_file.write_text(json.dumps(data))
    cfg = json.loads((folder / "config.json").read_text())
    cfg["expert_dtype"] = "fp4"
    cfg["quantization_config"] = {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "scale_fmt": "ue8m0", "weight_block_size": [BLOCK, BLOCK]}
    (folder / "config.json").write_text(json.dumps(cfg, indent=1))
    if not made["eightBit"] or not made["fourBit"]:
        raise SystemExit(f"the small DeepSeek V4 was not saved under its files' own names: {sorted(index)[:12]}")
    return made


def left_alone(kind: str) -> bool:
    """Whether the adapter leaves this model's experts alone where PEFT would
    adapt them (the door's decision, a job's "experts_left")."""
    return kind.endswith("-left")


def make(kind: str, folder: Path) -> dict:
    import torch

    if kind == "v4":
        from transformers import DeepseekV4Config, DeepseekV4ForCausalLM

        model = DeepseekV4ForCausalLM(DeepseekV4Config(**V4))
        with torch.no_grad():
            for name, b in model.named_buffers():
                if name.endswith("tid2eid"):
                    b.copy_(torch.stack([torch.randperm(4, generator=torch.Generator().manual_seed(i))[:2] for i in range(b.shape[0])]))
    elif kind.startswith("glm53"):
        from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

        model = GlmMoeDsaForCausalLM(GlmMoeDsaConfig(**GLM53))
    elif kind == "inkling":
        from transformers import InklingConfig, InklingForConditionalGeneration

        model = InklingForConditionalGeneration(InklingConfig.from_dict(json.loads(json.dumps(INKLING))))
    elif kind == "glm5":
        from transformers import Glm5NextConfig, Glm5NextForConditionalGeneration

        model = Glm5NextForConditionalGeneration(Glm5NextConfig(text_config=dict(GLM5_TEXT), vision_config=dict(GLM5_VISION), **GLM5_TOP))
    else:
        from transformers import Glm4MoeConfig, Glm4MoeForCausalLM

        cfg = dict(GLM4)
        cfg.pop("architectures")
        model = Glm4MoeForCausalLM(Glm4MoeConfig(**cfg))
    model = model.to(torch.bfloat16)
    randomize(model)
    model.save_pretrained(str(folder))
    if kind == "v4":
        return {"kind": kind, **store_as_v4(folder)}
    names = []
    for f in folder.glob("*.safetensors"):
        from safetensors import safe_open

        with safe_open(str(f), "pt") as h:
            names += list(h.keys())
    made = {"kind": kind, "files": len(list(folder.glob("*.safetensors"))), "tensors": len(names)}
    if kind == "glm5":
        joined = [n for n in names if "conv1d" in n]
        made["convolutions"] = len(joined)
        if not any(".q_conv1d." in n for n in joined):
            raise SystemExit(f"the small GLM-5 Next was not saved with its q, k and v convolutions apart: {joined[:3]}")
        made["eightBit"] = len(quantize(folder))
    if kind == "inkling":
        # Read back by the config its repository ships, not the one saved.
        (folder / "config.json").write_text(json.dumps(INKLING))
        made["experts"] = sorted({n.rpartition(".")[2] for n in names if ".mlp.experts." in n})
        if made["experts"] != ["w13_weight", "w2_weight"]:
            raise SystemExit(f"the small Inkling was not saved as its files are: {[n for n in names if 'mlp' in n][:8]}")
    if kind.startswith("glm53"):
        made["eightBit"] = len(quantize(folder))
        if not any(".experts.0." in n for n in names):
            raise SystemExit(f"the small GLM-5.3 was not saved one expert at a time: {names[:6]}")
    return made


def load(folder: str, distributed: dict | None = None):
    """The trainer's own loading (TRL's create_model_from_path), whole or
    spread across processes."""
    import torch
    from trl.trainer.utils import create_model_from_path

    kwargs = {"dtype": torch.bfloat16, "use_kernels": False, "device_map": None}
    if distributed:
        kwargs["distributed_config"] = distributed
    return create_model_from_path(folder, **kwargs)


def forward(model, row: int):
    import torch

    with torch.no_grad():
        out = model(input_ids=torch.tensor([TOKENS[row]]), use_cache=False)
    return out.logits.float()


def attach(model):
    """An adapter attached as the trainer attaches one (trainer/adapter.py:
    PEFT, every linear layer but the vision part and the router), from the
    same random start in every process, its activations worked out again on
    the way back as the trainer does."""
    import torch
    from peft import get_peft_model

    torch.manual_seed(11)
    peft = get_peft_model(model, adapter.lora_config(8, 16, 0.0, init_lora_weights=False))
    peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft.train()
    return peft


def adapter_step(peft, row: int) -> dict:
    """One forward and backward over one row of tokens: the loss and every
    gradient of the adapter."""
    import torch

    peft.zero_grad(set_to_none=True)
    ids = torch.tensor([TOKENS[row]])
    out = peft(input_ids=ids, labels=ids, use_cache=False)
    out.loss.backward()
    grads = {f"__grad__.{n}": p.grad.detach().float().contiguous() for n, p in peft.named_parameters() if p.requires_grad and p.grad is not None}
    return {"__loss__": out.loss.detach().float().reshape(1), **grads}


def mine(results: dict, row: int) -> dict:
    """The whole model's results on one row, named as one process's."""
    return {k[: -len(f"@{row}")]: v for k, v in results.items() if k.endswith(f"@{row}")}


def worker(folder: str, out_file: str, how: str) -> None:
    """One process of a spread load (under torchrun): every weight
    gathered, the first process writing them and the forward's answer.
    `how`: plain (transformers alone), corrected, trainer (corrected, and
    spread as the trainer spreads it: spread.config)."""
    import torch.distributed as dist
    from safetensors.torch import save_file

    sys.path.insert(0, str(TRAINER))
    import spread

    world = int(os.environ["WORLD_SIZE"])
    distributed = {"fsdp_size": world}
    if left_alone(Path(folder).name):
        adapter.leave_experts_alone(adapter.type_of(folder))
    if how != "plain":
        spread.install(folder)
    if how == "trainer":
        distributed = spread.config(world, folder)
    with spread.OwnMemoryPeak() as peak:
        model = load(folder, distributed)
    rank = dist.get_rank()
    full = {}
    for name, value in model.state_dict().items():
        value = value.full_tensor() if hasattr(value, "full_tensor") else value
        if rank == 0:
            full[name] = value.detach().to("cpu").contiguous()
    units = sum(1 for m in model.modules() if type(m).__name__.startswith("FSDP"))
    model.requires_grad_(False)
    said, own = {}, {}
    try:
        own["__logits__"] = forward(model, rank).contiguous()
    except Exception as err:  # noqa: BLE001 - said, compared against the whole model's
        import traceback

        said["forwardError"] = f"{type(err).__name__}: {str(err)[:200]}"
        said["forwardTrace"] = [l.strip()[:160] for l in traceback.format_exc().splitlines() if l.strip().startswith("File")][-8:]
    try:
        own.update(adapter_step(attach(model), rank))
    except Exception as err:  # noqa: BLE001
        import traceback

        said["adapterError"] = f"{type(err).__name__}: {str(err)[:200]}"
        said["adapterTrace"] = [l.strip()[:160] for l in traceback.format_exc().splitlines() if l.strip().startswith(("File", "return", "result", "out", "hidden", "x ", "y "))][-14:]
    # Every process its own answer and step, on its own row of tokens.
    save_file(own, f"{out_file}.{rank}")
    if rank == 0:
        save_file(full, out_file)
        Path(out_file + ".json").write_text(json.dumps({"ownPeakMb": round(peak.peak_kb / 1e3, 1), "fsdpUnits": units, "distributed": distributed,
                                                        "processes": dist.get_world_size(), **said}))
    dist.barrier()
    dist.destroy_process_group()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def spread_load(folder: Path, work: Path, how: str, processes: int = PROCESSES) -> dict:
    out = work / f"spread-{folder.name}-{how}-{processes}.safetensors"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(processes), "--master_addr", "127.0.0.1",
           "--master_port", str(free_port()), str(Path(__file__).resolve()), "--worker", str(folder), str(out), how]
    try:
        run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return {"failed": "no answer in 15 minutes"}
    if run.returncode != 0 or not out.exists():
        lines = [l.strip() for l in (run.stderr or "").splitlines() + (run.stdout or "").splitlines() if l.strip()]
        why = [l for l in lines if re.match(r"^[A-Za-z_.]*(Error|Exception)\b", l)]
        return {"failed": " | ".join(l[:300] for l in (why[:2] or lines[-4:]))}
    return {"file": str(out), **json.loads(Path(str(out) + ".json").read_text())}


def compare(whole: dict, spread_file: str, processes: int, exact: bool = True) -> dict:
    """Every weight byte for byte; each process's answer, loss and gradients
    against the whole model's on that process's row: exactly, or (`exact`
    False: kept whole, the experts' sums run in another order) to
    bfloat16's rounding: the loss within 1%, the answer within 1% of its
    largest value, each gradient within 2% of its largest value. The worst
    of each is said."""
    import torch
    from safetensors.torch import load_file

    got = load_file(spread_file)
    special = lambda n: n.startswith("__") or "@" in n
    differ = sorted(n for n in whole if not special(n) and (n not in got or got[n].shape != whole[n].shape or not torch.equal(got[n], whole[n])))
    extra = sorted(n for n in set(got) - set(whole) if not special(n))
    out = {"weights": sum(1 for n in whole if not special(n)), "differ": differ[:12], "differCount": len(differ), "extra": extra[:6]}
    answers, steps, worst_answer, worst_grad, worst_loss, grads_seen = [], [], 0.0, 0.0, 0.0, 0
    for row in range(processes):
        want = mine(whole, row)
        have = load_file(f"{spread_file}.{row}") if Path(f"{spread_file}.{row}").exists() else {}
        if "__logits__" in want and "__logits__" in have:
            diff = float((have["__logits__"] - want["__logits__"]).abs().max())
            worst_answer = max(worst_answer, diff / max(float(want["__logits__"].abs().max()), 1e-12))
            answers.append(bool(torch.equal(have["__logits__"], want["__logits__"])) if exact else diff <= 0.01 * float(want["__logits__"].abs().max()))
        else:
            answers.append(False)
        if "__loss__" in want and "__loss__" in have:
            grads = [n for n in want if n.startswith("__grad__.")]
            grads_seen = len(grads)
            missing = [n for n in grads if n not in have]
            worst = max((float((have[n] - want[n]).abs().max() / want[n].abs().max().clamp(min=1e-12)) for n in grads if n in have), default=None)
            loss_diff = abs(float(have["__loss__"][0]) - float(want["__loss__"][0])) / max(1.0, abs(float(want["__loss__"][0])))
            worst_grad, worst_loss = max(worst_grad, worst or 0.0), max(worst_loss, loss_diff)
            grad_room, loss_room = (1e-2, 1e-3) if exact else (2e-2, 1e-2)
            steps.append(not missing and worst is not None and worst <= grad_room and loss_diff <= loss_room)
        else:
            steps.append(False)
    out.update(sameAnswer=bool(answers) and all(answers), sameStep=bool(steps) and all(steps), rows=processes, adapterGradients=grads_seen,
               answerWorstRelativeDiff=worst_answer, gradientWorstRelativeDiff=worst_grad, lossWorstRelativeDiff=worst_loss)
    return out


def check(kind: str, work: Path) -> dict:
    import torch

    # The whole model runs on one thread, as each spread process does
    # (OMP_NUM_THREADS=1 in spread_load): in bfloat16 the backward's sums
    # come out in another order on several threads, by the machine, and a
    # runner once gave every spread way the same 1.3% gradient difference
    # from a whole model worked out on all its threads (run 50160596248).
    torch.set_num_threads(1)
    folder = work / kind
    folder.mkdir()
    result = {"model": kind, "made": make(kind, folder)}
    if left_alone(kind):
        adapter.leave_experts_alone(adapter.type_of(folder))
    # Opened as the trainer opens it on one GPU: a weight whose rows are not
    # whole blocks (GLM-5.3's kv_a_proj_with_mqa: 576 rows, here 144) is
    # opened wrong by transformers alone.
    import spread

    spread.install_fp8_opening(folder)
    model = load(str(folder))
    whole = {n: v.detach().to("cpu").contiguous() for n, v in model.state_dict().items()}
    model.requires_grad_(False)
    rows = range(len(TOKENS))
    try:
        for row in rows:
            whole[f"__logits__@{row}"] = forward(model, row)
        result["forward"] = "ran on CPU"
    except Exception as err:  # noqa: BLE001
        result["forward"] = f"not on CPU: {type(err).__name__}: {str(err)[:160]}"
    try:
        peft = attach(model)
        for row in rows:
            whole.update({f"{k}@{row}": v for k, v in adapter_step(peft, row).items()})
        result["adapterWeights"] = sum(1 for _, p in peft.named_parameters() if p.requires_grad)
    except Exception as err:  # noqa: BLE001
        result["adapter"] = f"not on CPU: {type(err).__name__}: {str(err)[:160]}"
    del model
    runs = [("corrected", "corrected", PROCESSES), ("trainer", "asTrained", PROCESSES), ("plain", "transformersAlone", PROCESSES)]
    if kind in ON_FOUR:
        # Four processes: some take no rows of the smallest weights.
        runs.append(("trainer", "asTrainedOnFour", 4))
    for how, key, processes in runs:
        s = spread_load(folder, work, how, processes)
        result[key] = {**{k: v for k, v in s.items() if k != "file"}, **(compare(whole, s["file"], processes, exact=how != "trainer") if "file" in s else {})}

    def passed(c: dict) -> bool:
        # The whole model's answer and step are what a spread one is held
        # to: a check in which they did not run compared nothing.
        return ("failed" not in c and c.get("differCount") == 0 and not c.get("extra")
                and "__logits__@0" in whole and c.get("sameAnswer") is True and "__loss__@0" in whole and c.get("sameStep") is True)

    # The trainer keeps every one's experts whole but glm4's (its adapter
    # trains them, so they are gathered).
    want_whole = kind != "glm4"
    chose = bool((result["asTrained"].get("distributed") or {}).get("ep_size"))
    result["expertsWhole"] = chose
    result["ok"] = (passed(result["corrected"]) and passed(result["asTrained"]) and chose == want_whole
                    and (kind not in ON_FOUR or passed(result["asTrainedOnFour"])))
    return result


ON_FOUR = ("glm5", "glm53-left", "v4", "inkling")


def main() -> int:
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], sys.argv[4])
        return 0
    import torch
    import transformers

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        # (glm4 first of its type: once its experts are left alone in this
        # process, they are for every later model of the type.)
        for kind in sys.argv[1:] or ("glm5", "glm4", "glm4-left", "glm53-left", "v4", "inkling"):
            r = check(kind, Path(tmp))
            print(json.dumps(r), flush=True)
            results.append(r)
    ok = all(r["ok"] for r in results)
    print(json.dumps({"ok": ok, "torch": torch.__version__, "transformers": transformers.__version__, "processes": PROCESSES}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
