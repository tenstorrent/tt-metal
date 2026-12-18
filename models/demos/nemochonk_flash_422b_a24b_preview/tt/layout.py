# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Host <-> device layouts at the harness boundary (never called inside a module's forward).

Mesh [SP, TP] = [8, 4]. SP row r holds the chunk positions p with (p / blk) % SP == r, blk = chunk / SP (640),
in ascending order. TP column c holds hidden columns [c H/TP, (c + 1) H/TP) of every stream.

    residual   reference [T * S, H] token-major (row t * S + s)  <->  per chip [1, 1, blk, S x H/TP] bf16, stream-major
               column blocks (stream s of column c at [s H/TP, (s + 1) H/TP))
    full row   reference [T, H]  <->  per chip [1, 1, blk, H], identical on the TP chips of an SP row
    col split  reference [T, H]  <->  per chip [1, 1, blk, H/TP], column c holds hidden [c H/TP, (c + 1) H/TP)
"""

from __future__ import annotations

import torch

import ttnn


def sp_order(start: int, length: int, sp: int) -> torch.Tensor:
    """Local positions [0, length) in device order: SP row 0's rows first, then row 1's, ... (each ascending)."""
    blk = length // sp
    assert blk * sp == length, f"chunk {length} not divisible by SP {sp}"
    row = ((start + torch.arange(length)) // blk) % sp
    order = torch.argsort(row * length + torch.arange(length))
    return order


def residual_to_device(mesh, h: torch.Tensor, start: int, streams: int) -> ttnn.Tensor:
    sp, tp = tuple(mesh.shape)
    th, H = h.shape
    T = th // streams
    x = h.reshape(T, streams, tp, H // tp)[sp_order(start, T, sp)]  # [T, S, TP, H/TP] in device row order
    x = x.permute(0, 2, 1, 3).reshape(1, 1, T, tp * streams * (H // tp))  # column c: [s0_c | s1_c | s2_c]
    return ttnn.from_torch(
        x.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)),
    )


def full_row_to_host(mesh, t: ttnn.Tensor, start: int) -> torch.Tensor:
    """[1, 1, blk, H] per chip, replicated over TP -> [T, H] fp32 in chunk order (TP column 0's copy)."""
    sp, tp = tuple(mesh.shape)
    x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)))
    H = x.shape[-1] // tp
    x = x.reshape(-1, tp * H)[:, :H].float()
    out = torch.empty_like(x)
    out[sp_order(start, x.shape[0], sp)] = x
    return out


def full_row_to_device(mesh, x: torch.Tensor, start: int) -> ttnn.Tensor:
    """[T, H] -> per chip [1, 1, blk, H] bf16, the SP row's positions, replicated over TP."""
    sp, _ = tuple(mesh.shape)
    T, H = x.shape
    x = x[sp_order(start, T, sp)].reshape(1, 1, T, H)
    return ttnn.from_torch(
        x.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(2, None)),
    )


def col_split_to_host(mesh, t: ttnn.Tensor, start: int) -> torch.Tensor:
    """per chip [1, 1, blk, H/TP] -> [T, H] fp32 in chunk order."""
    x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)))
    x = x.reshape(-1, x.shape[-1]).float()
    out = torch.empty_like(x)
    out[sp_order(start, x.shape[0], tuple(mesh.shape)[0])] = x
    return out


def col_split_to_device(mesh, x: torch.Tensor, start: int) -> ttnn.Tensor:
    """[T, H] -> per chip [1, 1, blk, H/TP] bf16: the SP row's positions, column c's hidden slice."""
    sp, _ = tuple(mesh.shape)
    T, H = x.shape
    x = x[sp_order(start, T, sp)].reshape(1, 1, T, H)
    return ttnn.from_torch(
        x.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)),
    )


def residual_to_host(mesh, t: ttnn.Tensor, start: int, streams: int) -> torch.Tensor:
    """per chip [1, 1, blk, S x H/TP] -> reference [T * S, H] fp32, token-major, chunk order."""
    sp, tp = tuple(mesh.shape)
    x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)))
    T, W = x.shape[-2], x.shape[-1]
    hs = W // (tp * streams)
    x = x.reshape(T, tp, streams, hs).permute(0, 2, 1, 3).reshape(T, streams, tp * hs).float()
    out = torch.empty_like(x)
    out[sp_order(start, T, sp)] = x
    return out.reshape(T * streams, tp * hs)
