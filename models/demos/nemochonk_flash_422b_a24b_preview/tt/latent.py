# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Latent MoE down projection (dsa_moe / linear_moe latent_down) on the [SP, TP] = [8, 4] mesh.

    z = x down_proj^T                  down_proj [L, H] replicated (LATENT_WEIGHT_DTYPE, bfp8 9 MB); HiFi4 + fp32 acc,
                                       bf16 out

In: shortcut_norm's full row [1, 1, blk, H] bf16 (identical on the TP chips of an SP row). Out: the full latent row
[1, 1, blk, L] bf16, identical on the TP chips of a row (no collective): the dispatch needs whole latent rows, so the
replicated weight replaces K3's column-parallel down_proj + all_gather (tt_latent_proj.py).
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
