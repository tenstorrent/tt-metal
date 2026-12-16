# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule


class TtLocalRouter(LightweightModule):
    """V4.1 Flash text router with all 384 experts local to the projection."""

    def __init__(self, device, *, weight: torch.Tensor, bias: torch.Tensor):
        if weight.shape != (384, 5120) or bias.shape != (384,):
            raise ValueError("Expected V4.1 gate weight [384, 5120] and text bias [384]")
        self.weight = ttnn.from_torch(
            weight.T.contiguous(), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16
        )
        self.bias = ttnn.from_torch(bias.float()[None, :], device=device, layout=ttnn.TILE_LAYOUT)
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def forward(self, x: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Map [tokens, 5120] to paired [tokens, 6] weights and expert IDs.

        Rank by sqrt(softplus(logit)) + bias, breaking ties by lower expert ID.
        Normalize the unbiased affinities of the winners to sum to 1.5.
        """
        if len(x.shape) != 2 or x.shape[-1] != self.weight.shape[0] or x.dtype != ttnn.bfloat16:
            raise ValueError("Expected local BF16 FFN inputs [tokens, 5120]")
        logits = ttnn.matmul(x, self.weight, dtype=ttnn.float32, compute_kernel_config=self.compute)
        return ttnn.experimental.deepseek_prefill.moe_grouped_topk(
            logits,
            ttnn.expand(self.bias, tuple(logits.shape)),
            n_groups=1,
            summed_experts_per_group=1,
            topk_groups=1,
            n_activated_experts=6,
            route_scale=1.5,
            stable_sort=True,
            epsilon=1e-20,
            score_func="sqrtsoftplus",
        )
