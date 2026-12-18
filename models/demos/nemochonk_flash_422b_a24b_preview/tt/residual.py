# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Wide-residual write (attn_residual, ffn_residual of a dense layer).

    out_s = stream_s * retention_s + u * write_s     fp32 on the chip's [blk, H/TP] slices, then bf16
    retention_s = 1 - max_forget * sigmoid(-retention_logit_s),  write_s = 2 sigmoid(write_logit_s)

In: the residual [1, 1, blk, S x H/TP] bf16 (tt/layout.py) and the sublayer output u [1, 1, blk, H/TP] (column split,
as the attention / MLP reduce_scatter leaves it). Out: the residual layout. No collective.
"""

from __future__ import annotations

import torch

import ttnn


class TtWideWrite:
    def __init__(self, mesh, write_logit: torch.Tensor, retention_logit: torch.Tensor, max_forget: float):
        self.mesh = mesh
        # load-time scalars in fp32, as the reference computes them
        self.write = [float(v) for v in 2.0 * torch.sigmoid(write_logit.float())]
        self.retention = [float(v) for v in 1.0 - max_forget * torch.sigmoid(-retention_logit.float())]

    def __call__(self, h: ttnn.Tensor, u: ttnn.Tensor) -> ttnn.Tensor:
        mc = ttnn.DRAM_MEMORY_CONFIG
        hf = ttnn.typecast(h, ttnn.float32, memory_config=mc)
        uf = ttnn.typecast(u, ttnn.float32, memory_config=mc)
        rows, hs = uf.shape[2], uf.shape[3]
        parts = []
        for s, (r, w) in enumerate(zip(self.retention, self.write)):
            st = ttnn.slice(hf, [0, 0, 0, s * hs], [1, 1, rows, (s + 1) * hs], memory_config=mc)
            kept = ttnn.multiply(st, r, memory_config=mc)
            ttnn.deallocate(st)
            upd = ttnn.multiply(uf, w, memory_config=mc)
            o = ttnn.add(kept, upd, memory_config=mc)
            ttnn.deallocate(kept)
            ttnn.deallocate(upd)
            parts.append(o)
        ttnn.deallocate(hf)
        ttnn.deallocate(uf)
        cat = ttnn.concat(parts, dim=3, memory_config=mc)
        for p in parts:
            ttnn.deallocate(p)
        out = ttnn.typecast(cat, ttnn.bfloat16, memory_config=mc)
        ttnn.deallocate(cat)
        return out
