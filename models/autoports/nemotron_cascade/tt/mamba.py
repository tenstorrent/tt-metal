# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP4 sharding and circular buffers for the Mamba-2 decode mixer."""

import os

import torch


def pack_in(state_dict):
    """Shard each field independently so each rank holds contiguous complete heads."""
    z, x, b, c, dt = state_dict["in_proj.weight"].split((4096, 4096, 1024, 1024, 64))
    fields = [w.reshape(4, -1, 2688) for w in (z, x, b, c, dt)]
    fields[-1] = torch.nn.functional.pad(fields[-1], (0, 0, 0, 16))
    return torch.cat(fields, dim=1).transpose(1, 2).contiguous().bfloat16()


def cbs():
    import ttnn

    # Format-independent buffers include raw history and metadata in 24.
    # Up to six users per worker. During decode let the reader prefetch
    # their states, and overlap the next vector gather with the current
    # state update and previous writeback.
    fp32 = {10: 24, 11: 8, 16: 2, 17: 2, 19: 4, 25: 2}
    bf16 = {12: 3, 13: 7, 14: 1, 15: 1, 18: 20, 20: 1, 21: 32, 24: 2, 27: 1, 28: 1}
    return {i: (n, ttnn.float32) for i, n in fp32.items()} | {i: (n, ttnn.bfloat16) for i, n in bf16.items()}


def _constants(state_dict):
    def channels(w):
        return torch.cat([v.reshape(4, -1, *v.shape[1:]) for v in w.split((4096, 1024, 1024))], dim=1)

    # Row 0 of each tiled operand is split between two 16x16 faces. Coefficients
    # are stored as compact 64-byte sticks in DRAM and expanded during load.
    weights = channels(state_dict["conv1d.weight"].reshape(6144, 4))
    bias = channels(state_dict["conv1d.bias"])
    coeff = torch.zeros((4, 48, 7, 32), dtype=torch.bfloat16)
    coeff[:, :, :4] = weights.reshape(4, 48, 32, 4).transpose(2, 3)
    coeff[:, :, 4] = bias.reshape(4, 48, 32)
    coeff[:, :32, 5] = state_dict["norm.weight"].reshape(4, 32, 32)
    coeff[:, :32, 6, 0] = state_dict["D"].reshape(4, 16).repeat_interleave(2, 1)
    dt = torch.zeros((4, 2, 4, 16, 16), dtype=torch.float32)
    for i, value in enumerate((state_dict["dt_bias"], -state_dict["A_log"].float().exp())):
        dt[:, i, (0, 2), :, :] = value.reshape(4, 1, 1, 16).float()
    return coeff, dt


def face_bits():
    """Significant bits kept after a shared leading exponent, zero disables the split experiment."""
    n = int(os.getenv("CASCADE_FACE_SPLIT_BITS", "3"))
    if n not in range(7):
        raise ValueError("Expected CASCADE_FACE_SPLIT_BITS in 0..6")
    return n


def face_k():
    """Projection activation group size for nonzero face_bits()."""
    n = int(os.getenv("CASCADE_FACE_SPLIT_K", "8"))
    if n not in (8, 16):
        raise ValueError("Expected CASCADE_FACE_SPLIT_K in (8, 16)")
    return n


def wide(index):
    """Select the full-precision history and mixer for specified Mamba layers."""
    policy = os.getenv("CASCADE_WIDE_MAMBA", "all")
    if not policy:
        return False
    if policy == "all":
        return True
    return index in {int(i) for i in policy.split(",")}


def prepare(mesh, state_dict, batch_capacity, *, high_precision=False):
    import ttnn

    def upload(data, width):
        return ttnn.from_torch(
            data.reshape(-1, width),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    coeff, dt = _constants(state_dict)
    # Slot zero is immutable. Reset by reading from zero and writing to slot+1.
    history = torch.zeros(
        (4, batch_capacity + 1, 48, 3 * 32), dtype=torch.float32 if high_precision else torch.bfloat16
    )
    state = torch.zeros((4, batch_capacity + 1, 32, 4, 1024), dtype=torch.float32)
    return [upload(coeff, 32), upload(dt, 1024), upload(history, 96), upload(state, 1024)]
