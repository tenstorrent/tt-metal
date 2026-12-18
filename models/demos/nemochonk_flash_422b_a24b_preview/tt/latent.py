# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Latent MoE projections (dsa_moe / linear_moe latent_down, latent_up) on the [SP, TP] = [8, 4] mesh.

    z = x down_proj^T                  down_proj [L, H] replicated (LATENT_WEIGHT_DTYPE, bfp8 9 MB); HiFi4 + fp32 acc,
                                       bf16 out
    y = rms_norm(acc) up_proj_c^T      routed_expert_norm [L] replicated, up_proj rows [c H/TP, (c + 1) H/TP) on TP
                                       column c (LATENT_WEIGHT_DTYPE); HiFi4 + fp32 acc, bf16 out

latent_down in: shortcut_norm's full row [1, 1, blk, H] bf16 (identical on the TP chips of an SP row). Out: the full
latent row [1, 1, blk, L] bf16, identical on the TP chips of a row (no collective): the dispatch needs whole latent
rows, so the replicated weight replaces K3's column-parallel down_proj + all_gather (tt_latent_proj.py).

latent_up in: the experts' full latent row [1, 1, blk, L] (fp32 or bf16, identical on the TP chips of a row; the norm
needs the whole row). Out: the column split [1, 1, blk, H/TP] bf16, the residual's own slice (no collective).
"""

from __future__ import annotations

import torch

import ttnn

from .gdp import compute_config
from .settings import settings


class TtLatentDown:
    def __init__(self, mesh, down_proj: torch.Tensor):
        self.mesh = mesh
        L, H = down_proj.shape
        assert L % 32 == 0 and H % 32 == 0
        self.w = ttnn.from_torch(
            down_proj.T.contiguous().reshape(1, 1, H, L),
            dtype=getattr(ttnn, settings.get("LATENT_WEIGHT_DTYPE")),
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.mm_cfg = compute_config(mesh, settings.get("LATENT_FIDELITY"), settings.get("LATENT_FP32_ACC"))

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.linear(
            x,
            self.w,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.mm_cfg,
        )


class TtLatentUp:
    def __init__(self, mesh, norm_w: torch.Tensor, up_proj: torch.Tensor, eps: float, tp_axis: int = 1):
        self.mesh, self.eps = mesh, eps
        H, L = up_proj.shape
        tp = tuple(mesh.shape)[tp_axis]
        assert L % 32 == 0 and H % (32 * tp) == 0 and norm_w.numel() == L
        # TILE gamma (tt/norm.py: a ROW_MAJOR one keeps rms_norm on its whole-row kernel)
        self.norm_w = ttnn.from_torch(
            norm_w.to(torch.bfloat16).reshape(1, 1, 1, L),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        dims = (None, 3) if tp_axis == 1 else (3, None)
        self.w = ttnn.from_torch(
            up_proj.T.contiguous().reshape(1, 1, L, H),
            dtype=getattr(ttnn, settings.get("LATENT_WEIGHT_DTYPE")),
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=dims),
        )
        self.mm_cfg = compute_config(mesh, settings.get("LATENT_FIDELITY"), settings.get("LATENT_FP32_ACC"))

    def __call__(self, acc: ttnn.Tensor) -> ttnn.Tensor:
        mc = ttnn.DRAM_MEMORY_CONFIG
        # the reference rounds the experts' fp32 sum to bf16 before the norm
        xb = ttnn.typecast(acc, ttnn.bfloat16, memory_config=mc) if acc.dtype != ttnn.bfloat16 else acc
        x = ttnn.rms_norm(xb, weight=self.norm_w, epsilon=self.eps, memory_config=mc, compute_kernel_config=self.mm_cfg)
        if xb is not acc:
            ttnn.deallocate(xb)
        out = ttnn.linear(x, self.w, dtype=ttnn.bfloat16, memory_config=mc, compute_kernel_config=self.mm_cfg)
        ttnn.deallocate(x)
        return out
