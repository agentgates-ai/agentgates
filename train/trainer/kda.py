"""Kimi delta attention in less memory: the linear layers of GLM-5.3 Flash,
Kimi Linear and Ling's hybrids, the same numbers.

Without its own GPU kernel (the fla package, not in this image) transformers
works each stretch of 64 tokens out pair by pair, holding for every head a
block of 64 by 64 by the head's 128 numbers, six at once, for every stretch of
the row: 15.6 MB a token on GLM-5.3 Flash, 64 GB for a row of 4,096 tokens.
Four 96 GB cards ran out of memory on such a row, and would on such a
question asked of the trained model (Train your AI session 32).

What those blocks are for is one sum over the head's numbers for each pair.
Here the sum is worked out a few of the head's numbers at a time (SLICE),
each part again on the way back, so only one part's blocks ever stand. The
parts are added in another order than one sum adds them: the result is the
same to the rounding of 32-bit numbers (tests/check_kda.py holds it to
transformers' own, forward and back).

    kda.install(model_type)    before the model runs; other types: nothing
"""

from __future__ import annotations

# The model types whose modeling file holds the function, by its name.
MODULES = {"glm5_next": "glm5_next", "glm5_next_text": "glm5_next", "kimi_linear": "kimi_linear", "bailing_hybrid": "bailing_hybrid"}
SLICE = 8  # of a head's numbers at a time


def _pairs(k_beta, key, query, g, strict):
    """For every two places i and j of a stretch, j not after i: the sum over
    these numbers of k_beta[i] key[j] and of query[i] key[j], each faded by
    exp(g[i] - g[j])."""
    faded = (g.unsqueeze(-2) - g.unsqueeze(-3)).masked_fill(strict[..., None], float("-inf")).exp().float()
    faded = key.unsqueeze(-3) * faded
    return (k_beta.unsqueeze(-2) * faded).sum(dim=-1), (query.unsqueeze(-2) * faded).sum(dim=-1)


def chunk_kimi_delta_attention(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
    """transformers 5.26's chunk_kimi_delta_attention, its two sums over pairs
    worked out in parts."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    initial_dtype = query.dtype
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
    if use_qk_l2norm_in_kernel:
        query, key = [x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6) for x in (query, key)]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    total_sequence_length = sequence_length + pad_size
    query = F.pad(query, (0, 0, 0, pad_size)) * scale
    key, value, g = [F.pad(x, (0, 0, 0, pad_size)) for x in (key, value, g)]
    beta = F.pad(beta, (0, pad_size))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, g, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, g, k_beta, v_beta)]

    # Within each stretch.
    g = g.cumsum(dim=-2)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    strict_mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
    attn = intra = None
    for a in range(0, k_head_dim, SLICE):
        part = [x[..., a:a + SLICE] for x in (k_beta, key, query, g)]
        if torch.is_grad_enabled() and any(x.requires_grad for x in part):
            one, two = checkpoint(_pairs, *part, strict_mask, use_reentrant=False, preserve_rng_state=False)
        else:
            one, two = _pairs(*part, strict_mask)
        attn, intra = (one, two) if attn is None else (attn + one, intra + two)
    attn = (-attn).masked_fill(mask, 0)
    intra = intra.masked_fill(strict_mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)

    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp())

    state = (torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
             if initial_state is None else initial_state.to(value))
    out = torch.zeros_like(value)
    # From one stretch to the next.
    for i in range(total_sequence_length // chunk_size):
        q_i, k_i, g_i = query[:, :, i], key[:, :, i], g[:, :, i]
        inter = (q_i * g_i.exp()) @ state
        v_new = value[:, :, i] - k_cumdecay[:, :, i] @ state
        out[:, :, i] = inter + intra[:, :, i] @ v_new
        state = state * g_i[:, :, -1].exp().unsqueeze(-1) + (k_i * (g_i[:, :, -1:] - g_i).exp()).transpose(-1, -2) @ v_new

    out = out.reshape(out.shape[0], out.shape[1], -1, out.shape[-1])[:, :, :sequence_length]
    return out.transpose(1, 2).contiguous().to(initial_dtype), state if output_final_state else None


def install(model_type) -> bool:
    """In this process, a model of this type works its linear layers out in
    parts, unless their own GPU kernel is here. True when it does."""
    name = MODULES.get(str(model_type or ""))
    if name is None:
        return False
    import importlib
    import importlib.util

    if importlib.util.find_spec("fla") is not None:
        return False
    module = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
    module.chunk_kimi_delta_attention = chunk_kimi_delta_attention
    return True
