# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Dense clamped-ReLU^2 MLP (linear_dense mlp, layers 0, 1, 50, 51; the MoE layers' shared_mlp, I = 7168) on the
[SP, TP] = [8, 4] mesh.

    h   = x w1^T                       w1 [I, H] column-parallel: column c holds rows [c I/TP, (c + 1) I/TP); fp32 out
    a   = relu(clamp tanh(h / clamp))^2    the clamp (16) in fp32, accurate tanh, cast to bf16 like the reference,
                                       then relu and square
    out = a w2^T                       w2 [H, I] row-parallel (the same I slice): fp32 partial [blk, H],
                                       reduce_scatter over axis 1 (fp32) -> [blk, H/TP], bf16

In: ffn_norm's full row [1, 1, blk, H] bf16 (identical on the TP chips of an SP row). Out: the column split
[1, 1, blk, H/TP] bf16 (tt/layout.py), as ffn_residual reads it.
"""

from __future__ import annotations

import torch

import ttnn

from .gdp import compute_config
from .settings import settings


class TtDenseMlp:
    def __init__(self, mesh, w1: torch.Tensor, w2: torch.Tensor, clamp: float, sp_axis: int = 0, tp_axis: int = 1):
        assert (sp_axis, tp_axis) == (0, 1), "mesh [SP, TP]"
        self.mesh, self.tp_axis = mesh, tp_axis
        shape = tuple(mesh.shape)
        tp = shape[tp_axis]
        inter, H = w1.shape
        assert w2.shape == (H, inter) and inter % (tp * 32) == 0
        self.clamp = float(clamp)
        dram = ttnn.DRAM_MEMORY_CONFIG

        def shard(t, dim):
            return ttnn.from_torch(
                t.contiguous(),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=dram,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(None, dim)),
            )

        # [1, 1, H, I] sharded on I (dim 3) / [1, 1, I, H] sharded on I (dim 2); replicated over the SP rows
        self.w1 = shard(w1.T.reshape(1, 1, H, inter), 3)
        self.w2 = shard(w2.T.reshape(1, 1, inter, H), 2)
        self.mm_cfg = compute_config(mesh, settings.get("MLP_FIDELITY"), settings.get("MLP_FP32_ACC"))

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        dram = ttnn.DRAM_MEMORY_CONFIG
        h = ttnn.linear(x, self.w1, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=self.mm_cfg)
        if self.clamp > 0:
            t = ttnn.multiply(h, 1.0 / self.clamp, memory_config=dram)
            ttnn.deallocate(h)
            th = ttnn.tanh(t, fast_and_approximate_mode=False, memory_config=dram)
            ttnn.deallocate(t)
            h = ttnn.multiply(th, self.clamp, memory_config=dram)
            ttnn.deallocate(th)
        c = ttnn.typecast(h, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(h)
        r = ttnn.relu(c, memory_config=dram)
        ttnn.deallocate(c)
        a = ttnn.square(r, memory_config=dram)
        ttnn.deallocate(r)
        part = ttnn.linear(a, self.w2, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=self.mm_cfg)
        ttnn.deallocate(a)
        red = ttnn.reduce_scatter(part, dim=3, cluster_axis=self.tp_axis, memory_config=dram)
        ttnn.deallocate(part)
        out = ttnn.typecast(red, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(red)
        return out
