# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Wide-residual write (attn_residual, ffn_residual).

    out_s = stream_s * retention_s + u * write_s     fp32 on the chip's [blk, H/TP] slices, then bf16
    retention_s = 1 - max_forget * sigmoid(-retention_logit_s),  write_s = 2 sigmoid(write_logit_s)

In: the residual [1, 1, blk, S x H/TP] bf16 and the sublayer output u [1, 1, blk, H/TP] (column split,
as the attention / MLP reduce_scatter leaves it). MoE combines its paths before this write. No collective.
"""

from __future__ import annotations

import torch

import ttnn

from .wide import WideMix


class TtWideWrite:
    def __init__(self, mesh, write_logit: torch.Tensor, retention_logit: torch.Tensor, max_forget: float):
        write = (2.0 * torch.sigmoid(write_logit.float())).tolist()
        retention = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).tolist()
        self.mix = WideMix(mesh, retention, write)

    def __call__(self, h: ttnn.Tensor, u: ttnn.Tensor) -> ttnn.Tensor:
        return self.mix(h, u)
