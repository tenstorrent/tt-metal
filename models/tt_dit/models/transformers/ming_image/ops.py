# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Small attention helpers for Ming-Image (DiT, connector, VAE).

Caption padding (`alignment_padding_mode: zero_masked`) only ever masks keys at the tail of a sequence, so on
device it is expressed as a logical length rather than a dense mask wherever possible:

- main layers: the unified sequence [image ; caption] is the ring-sharded spatial sequence of
  `ttnn.transformer.ring_joint_scaled_dot_product_attention`, padded at the tail to whole tiles per device, and
  `logical_n = image_len + caption_len` masks the padding (`unified_padded_length`).
- context refiner (caption only, not sequence-parallel): plain SDPA with an additive key-padding bias
  (`key_padding_bias`), because non-ring SDPA mis-handles a sequence that is not a whole number of tiles.
"""

from __future__ import annotations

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
