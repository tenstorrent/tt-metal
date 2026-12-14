"""The on-device weight values both sides must produce: norm-gain folds, column order and dtype.

One function per consumer. Each returns the bf16 [K, N] matrix (``x @ W`` orientation) exactly as
decode builds it, BEFORE the ttnn conversion named in DEVICE_DTYPE. bfloat4_b/bfloat8_b group 16
consecutive N elements of one K row, so equal [K, N] bf16 inputs (same column order) give equal
device values; m4quant.formats.bfp_ttnn models that conversion bit for bit.

Folds are computed as decode does: ``(W.float() * (1 + gain).float()[:, None]).bfloat16()`` (fp32
multiply, one RNE to bf16), with the gain applied per K row. Inputs come from keymap_dequant
(bf16 dequantized checkpoint tensors). Torch only.

Decode references (tt-blaze-m4-dev): weights/minimax_m4/ffn.py (routed/shared/dense, router),
weights/minimax_m4/attention.py (QKV fold + latent_row_permutation),
models/minimax_m4/decoder/moe_stage_harness.py (indexer Q order, O, dtypes).
"""

from __future__ import annotations

import torch

from .keymap_dequant import CheckpointReader

DEVICE_DTYPE = {
    "routed_gate_up": "bfloat4_b",
    "routed_down": "bfloat4_b",
    "shared_gate_up": "bfloat8_b",
    "shared_down": "bfloat8_b",
    "dense_gate_up": "bfloat8_b",
    "dense_down": "bfloat8_b",
    "router": "bfloat16",
    "qkv": "bfloat8_b",  # M4_PROJ_WEIGHT_DTYPE default
    "o": "bfloat8_b",
    "index_q": "bfloat8_b",
    "index_k": "bfloat16",  # the pool/compressor weight; decode uploads it with the stage's bf16 default
}


def fold_rows(w_kn: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """bf16((W fp32) * gain[k]) for [K, N] W and a [K] gain (already 1 + w)."""
    return (w_kn.float() * gain.float()[:, None]).bfloat16()


def ffn_gain(r: CheckpointReader, layer: int) -> torch.Tensor:
    return 1 + r.layer(layer, "ffn_norm").float()


def attention_gain(r: CheckpointReader, layer: int) -> torch.Tensor:
    return 1 + r.layer(layer, "attention_norm").float()


def rotary_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    half = rotary_dim // 2
    pairs = torch.arange(rotary_dim).reshape(2, half).T.flatten()
    return torch.cat((pairs, torch.arange(rotary_dim, head_dim)))


def latent_row_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Device column order inside each 256-wide Q head and the shared latent: [V | rope pairs]."""
    return torch.cat((torch.arange(rotary_dim, head_dim), rotary_permutation(rotary_dim, rotary_dim)))


# ---------------------------------------------------------------------------------------- FFN
def ffn_gate_up(r: CheckpointReader, layer: int, prefix: str, expert: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Folded logical gate, up [H, W] for prefix 'routed_', 'shared_' or '' (dense).

    Decode slices W into 8 TP columns blocks of W/8 and face-interleaves gate/up per bank; both moves
    keep every 16-column group intact, so these logical matrices define the device values.
    """
    gate, up, _ = r.ffn_expert(layer, prefix, expert)
    g = ffn_gain(r, layer)
    return fold_rows(gate, g), fold_rows(up, g)


def ffn_down(r: CheckpointReader, layer: int, prefix: str, expert: int = 0) -> torch.Tensor:
    """Unfolded logical down [W, H]."""
    return r.ffn_expert(layer, prefix, expert)[2].contiguous()


def router(r: CheckpointReader, layer: int) -> torch.Tensor:
    """Folded router [H, E] (bf16 on device). The correction bias is unfolded: r.layer(layer, 'router_bias')."""
    return fold_rows(r.layer(layer, "router").T, ffn_gain(r, layer))


# ---------------------------------------------------------------------------------- attention
def qkv(
    r: CheckpointReader, layer: int, *, head_dim: int = 256, rotary_dim: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Folded Q [H, heads*head_dim] and shared KV [H, head_dim], columns in decode's per-head order."""
    perm = latent_row_permutation(head_dim, rotary_dim)
    q = r.layer(layer, "q")  # [heads*head_dim, H]
    kv = r.layer(layer, "shared_kv")  # [head_dim, H]
    hidden = q.shape[1]
    q = q.reshape(-1, head_dim, hidden)[:, perm, :].reshape(-1, hidden)
    kv = kv[perm]
    g = attention_gain(r, layer)
    return fold_rows(q.T, g), fold_rows(kv.T, g)


def o_proj(r: CheckpointReader, layer: int) -> torch.Tensor:
    """Unfolded O [heads*v_head_dim, H]."""
    return r.layer(layer, "o").T.contiguous()


def index_q(r: CheckpointReader, layer: int, *, heads: int = 16, dim: int = 128, rotary_dim: int = 64) -> torch.Tensor:
    """Unfolded indexer Q [H, heads*dim], rotary pairs adjacent within each head."""
    w = r.layer(layer, "indexer.query")
    hidden = w.shape[1]
    perm = rotary_permutation(dim, rotary_dim)
    return w.reshape(heads, dim, hidden)[:, perm, :].reshape(heads * dim, hidden).T.contiguous()


def index_k(r: CheckpointReader, layer: int, *, dim: int = 128, rotary_dim: int = 64) -> torch.Tensor:
    """Unfolded indexer key / compressor weight [H, dim], columns in rotary-pair order (bf16 on device).

    Decode: ``pool_weight[:, perm]`` with pool_weight = key.T (SyntheticM4IndexerWeights.compressor_weights).
    """
    perm = rotary_permutation(dim, rotary_dim)
    return r.layer(layer, "indexer.key").T[:, perm].contiguous()
