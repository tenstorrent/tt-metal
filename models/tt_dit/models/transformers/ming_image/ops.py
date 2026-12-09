# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Small attention helpers for Ming-Image (DiT, connector, VAE).

Caption padding (`alignment_padding_mode: zero_masked`) only ever masks keys at the tail of a sequence, so on
device it is expressed as a logical length rather than a dense mask wherever possible:

- main layers: the unified sequence [image ; caption] is the ring-sharded spatial sequence of
  `ttnn.transformer.ring_joint_scaled_dot_product_attention`, padded at the tail to whole tiles per device, and
  `logical_n = image_len + caption_len` masks the padding (`unified_padded_length`).
- context refiner (caption only, not sequence-parallel): plain SDPA over the tile-padded caption with an additive
  key-padding bias (`key_padding_bias`).
- connector (Qwen2, |logit| up to ~7000) and VAE mid-block (65536 keys): `dense_attention_fp32`, whose fp32 scores
  avoid the SDPA kernels' bf16 score / accumulator stages.
"""

from __future__ import annotations

import math

import torch

import ttnn

# Same value as tt_dit encoders/transformer.py; finite so that exp(bias - max) is exactly 0 in bf16.
MASK_VALUE = -(2.0**127)


def unified_padded_length(seq_len: int, sp_factor: int) -> int:
    """Smallest length >= seq_len that is a whole number of tiles on each of sp_factor devices.

    Ring-joint SDPA only needs whole tiles per device (it masks keys past logical_n itself), so padding to
    k_chunk_size * sp_factor as `Attention.pad_spatial_sequence` does is not needed and costs ~10% at
    16384 + 331 tokens on SP 4.
    """
    divisor = ttnn.TILE_SIZE * sp_factor
    return -(-seq_len // divisor) * divisor


def key_padding_bias_torch(valid_len: int, padded_len: int, *, query_len: int | None = None) -> torch.Tensor:
    """[1, 1, query_len, padded_len] additive bias: 0 on keys < valid_len, MASK_VALUE on the padding keys."""
    query_len = padded_len if query_len is None else query_len
    bias = torch.zeros(1, 1, query_len, padded_len)
    bias[..., valid_len:] = MASK_VALUE
    return bias


def dense_attention_fp32(
    q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, *, scale: float | None = None, packer_l1_acc: bool = False
) -> ttnn.Tensor:
    """Non-causal attention with fp32 scores: matmul -> max shift -> exp -> matmul -> normalize.

    For short sequences whose logits are too large for the SDPA kernels (the Qwen2 connector reaches
    |q.k| ~ 80000, |logit| ~ 7000). Any FPU op (matmul, reduce, ttnn.softmax) reads fp32 operands at ~tf32
    precision, i.e. ~3 logit units at that size, so the raw scores only go through SFPU ops (fp32 x fp32
    subtract, unary multiply / exp), which keep fp32 in dest. The row max is only a shift shared by numerator and
    denominator, so its own precision does not matter; after the shift the values that matter are O(1).
    q [b, h, s, d], k/v [b, h_kv, s_k, d] with h % h_kv == 0 (GQA). Memory is b * h * s * s_k * 4 bytes.
    """
    b, heads, s, d = q.shape
    kv_heads = k.shape[1]
    # GQA: query head h uses kv head h // (heads / kv_heads), so fold each group's heads into the rows
    q = ttnn.reshape(q, [b, kv_heads, heads // kv_heads * s, d])
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=packer_l1_acc
    )
    # bf16 x bf16 products are exact at HiFi4 and accumulate in fp32 dest
    scores = ttnn.matmul(q, k, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=ckc)
    row_max = ttnn.max(scores, dim=-1, keepdim=True)
    shifted = ttnn.subtract(scores, row_max)
    ttnn.deallocate(scores)
    ttnn.deallocate(row_max)
    probs = ttnn.exp(ttnn.multiply(shifted, scale), fast_and_approximate_mode=False)
    ttnn.deallocate(shifted)
    denom = ttnn.sum(probs, dim=-1, keepdim=True, compute_kernel_config=ckc)
    out = ttnn.matmul(probs, ttnn.typecast(v, ttnn.float32), dtype=ttnn.float32, compute_kernel_config=ckc)
    ttnn.deallocate(probs)
    out = ttnn.typecast(ttnn.divide(out, denom), ttnn.bfloat16)
    return ttnn.reshape(out, [b, heads, s, d])


def key_padding_bias(
    valid_len: int, padded_len: int, *, device: ttnn.MeshDevice, query_len: int | None = None
) -> ttnn.Tensor:
    """Replicated bf16 tile-layout key-padding bias for `ttnn.transformer.scaled_dot_product_attention`."""
    return ttnn.from_torch(
        key_padding_bias_torch(valid_len, padded_len, query_len=query_len),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )
