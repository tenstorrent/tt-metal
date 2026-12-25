# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Optional second BFP4_B up projection for Flash MoE and its stored-weight reference."""

import torch

from ..tt.stage import CHUNK
from .routed_rounding import round_projection


class UpResiduals:
    """Choose a fixed number of local slots using only calibration routes.

    The device consumes two BFP4_B up matrices for those slots. The stored
    reference uses their sum in FP32, before the single nonlinear activation.
    """

    def __init__(self, fitted, per_chip):
        self.fitted = fitted
        self.per_chip = per_chip
        self.delta = {}
        energy = fitted.routes.view(-1, CHUNK, fitted.source.n).square().sum(1)
        if not torch.isfinite(energy).all() or (energy.sum(1) <= 0).any():
            raise ValueError("Expected nonzero finite calibration route energy")
        self.score = (energy / energy.sum(1, keepdim=True)).mean(0)

    @torch.inference_mode()
    def prepare(self, owners):
        from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip

        if owners.ndim != 2 or not 0 < self.per_chip <= owners.shape[1]:
            raise ValueError("Invalid number of corrected local experts")
        if not torch.equal(owners.flatten().sort().values, torch.arange(len(self.score))):
            raise ValueError("Expected every checkpoint expert on exactly one chip")
        order = self.score[owners].argsort(dim=1, descending=True, stable=True)
        slots = owners.gather(1, order)
        self.delta.clear()
        for e in slots[:, : self.per_chip].flatten().tolist():
            target = self.fitted.source.weight(e, "w1").float()
            primary = self.fitted.weight(e, "w1").float()
            delta = round_projection(target - primary).bfloat16()
            if not torch.equal(_bfp4_round_trip(delta), delta):
                raise ValueError(f"BFP4_B pack changed residual for expert {e}")
            self.delta[e] = delta
        return slots

    def weight(self, expert, projection):
        primary = self.fitted.weight(expert, projection)
        if projection == "w1" and expert in self.delta:
            return primary.float() + self.delta[expert].float()
        return primary
