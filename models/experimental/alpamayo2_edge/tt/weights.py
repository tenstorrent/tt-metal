# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Checkpoint tensors converted to the layouts and formats the TTNN modules take."""

import torch.nn.functional as F

import ttnn
from models.experimental.alpamayo2_edge.tt.model_config import TILE, WEIGHT_DTYPE


def linear_weight(state_dict, name, in_features=None, out_features=None):
    """HF ``[out, in]`` weight -> ``[in, out]``, zero-padded to the given sizes. ``name`` is the
    linear's key prefix, empty for the state dict of a lone linear."""
    w = state_dict[f"{name}.weight" if name else "weight"].T
    in_pad = (in_features or w.shape[0]) - w.shape[0]
    out_pad = (out_features or w.shape[1]) - w.shape[1]
    return F.pad(w, (0, out_pad, 0, in_pad)).contiguous()


def linear_bias(state_dict, name, out_features=None):
    b = state_dict[f"{name}.bias"]
    return F.pad(b, (0, (out_features or b.shape[0]) - b.shape[0]))


def as_weight(tensor, device, dtype=WEIGHT_DTYPE):
    """A ``[in, out]`` matmul weight, tiled in DRAM."""
    return ttnn.as_tensor(
        tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def as_bias(tensor, device):
    """A ``[n]`` bias as ``[1, n]`` bf16 tiles in DRAM; biases stay bf16 whatever the weight format."""
    return ttnn.as_tensor(
        tensor.reshape(1, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def as_row_major_norm_weight(tensor, device):
    """An RMSNorm's ``[hidden]`` weight as ``[1, 1, hidden / 32, 32]`` row-major bf16 in L1. Every core of a norm
    reads the whole weight; in this layout that is one tile's worth of bytes per 32 columns, not a 32-row tile."""
    host = ttnn.from_torch(tensor.reshape(1, 1, -1, TILE), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.to_device(host, device, memory_config=ttnn.L1_MEMORY_CONFIG)


def as_norm_weight(tensor, device):
    """A norm's ``[hidden]`` weight or bias as one bf16 tile row in DRAM, which the norm kernels
    broadcast over the sequence."""
    return ttnn.as_tensor(
        tensor.reshape(1, 1, -1).expand(1, TILE, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
