# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Sigmoid noaux_tc router (dsa_moe / linear_moe router) on the [SP, TP] = [8, 4] mesh.

    logits  = x gate^T                 gate [E, H] replicated (ROUTER_WEIGHT_DTYPE, bf16 default); fp32 out, HiFi4
    scores  = sigmoid(logits)          fp32, accurate
    keys    = logits + router_biases   logit-space bias, fp32 [1, E] broadcast (selection only)
    ids     = topk(keys, k)            ttnn.topk on fp32 keys (not moe_grouped_topk: it sorts TF32 keys)
    weights = scores[ids] / sum x routed_scaling_factor     fp32

In: shortcut_norm's full row [1, 1, blk, H] bf16 (identical on the TP chips of an SP row). Out: (ids [1, 1, blk, k]
uint32, weights [1, 1, blk, k] fp32), TILE, the same on every TP chip of a row (no collective): the dispatch reads
them directly. The reference's dense [S, E] form is built only at the harness boundary (router_to_host).
"""

from __future__ import annotations

import torch

import ttnn

from .gdp import compute_config
from .layout import sp_order
from .settings import settings


class TtRouter:
    def __init__(self, mesh, gate: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float, bias_space: str):
        assert bias_space == "logit", f"router bias space {bias_space!r}: only logit-space selection"
        self.mesh, self.top_k, self.scale = mesh, int(top_k), float(scale)
        E, H = gate.shape
        assert bias.shape == (E,) and E % 32 == 0
        dram = ttnn.DRAM_MEMORY_CONFIG

        def rep(t, dtype):
            return ttnn.from_torch(
                t.contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=dram,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        # ROUTER_WEIGHT_DTYPE (bf16 default): selection is precision-bound, a bfp8 gate drops the layer-3 golden's
        # mean selection overlap to 0.9949 in the CPU model (fp32 gate 0.9992, gate 0.995)
        self.gate = rep(gate.float().T.reshape(1, 1, H, E), getattr(ttnn, settings.get("ROUTER_WEIGHT_DTYPE")))
        self.bias = rep(bias.float().reshape(1, 1, 1, E), ttnn.float32)  # fp32 as stored
        self.mm_cfg = compute_config(mesh, settings.get("ROUTER_FIDELITY"), settings.get("ROUTER_FP32_ACC"))

    def __call__(self, x: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        dram = ttnn.DRAM_MEMORY_CONFIG
        logits = ttnn.linear(x, self.gate, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=self.mm_cfg)
        scores = ttnn.sigmoid(logits, memory_config=dram)
        keys = ttnn.add(logits, self.bias, memory_config=dram)
        ttnn.deallocate(logits)
        _, ids = ttnn.topk(keys, self.top_k, dim=-1, largest=True, sorted=True, memory_config=dram)
        ttnn.deallocate(keys)
        sel = ttnn.gather(scores, -1, index=ids, memory_config=dram)
        ttnn.deallocate(scores)
        tot = ttnn.sum(sel, dim=-1, keepdim=True, memory_config=dram, compute_kernel_config=self.mm_cfg)
        tot = ttnn.multiply(tot, 1.0 / self.scale, memory_config=dram)
        wt = ttnn.divide(sel, tot, memory_config=dram)
        ttnn.deallocate(sel)
        ttnn.deallocate(tot)
        return ids, wt


def router_to_host(mesh, ids: ttnn.Tensor, wt: ttnn.Tensor, start: int, experts: int) -> torch.Tensor:
    """per chip ids / weights [1, 1, blk, k] (the same on the TP chips of a row) -> the reference's dense routing
    weights [T, E] fp32 in chunk order (TP column 0's copy)."""
    sp, tp = tuple(mesh.shape)
    comp = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3))
    i = ttnn.to_torch(ids, mesh_composer=comp).to(torch.int64)
    w = ttnn.to_torch(wt, mesh_composer=comp).float()
    k = i.shape[-1] // tp
    i, w = i.reshape(-1, tp * k)[:, :k], w.reshape(-1, tp * k)[:, :k]
    order = sp_order(start, i.shape[0], sp)
    dense = torch.zeros(i.shape[0], experts, dtype=torch.float32)
    dense[order] = torch.zeros(i.shape[0], experts, dtype=torch.float32).scatter_(1, i, w)
    return dense
