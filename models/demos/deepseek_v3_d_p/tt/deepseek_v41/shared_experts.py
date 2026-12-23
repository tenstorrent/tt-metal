# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Adapt whole Flash rows to the common MoE block's 8 x 4 boundary."""

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import EXPERTS, HIDDEN, INNER
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockFfnOptions, TtMoEBlockFfn

from .expert_cache import expert_cache
from .norm import TtLocalRmsNorm


def _exchange(tensor, source, target):
    """Move the sharded dimension across the four columns of one physical row."""
    return ttnn.experimental.all_to_all_async_generic(
        tensor,
        in_dim=source,
        out_dim=target,
        num_links=2,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cluster_axis=1,
    )


class SharedFlashExperts:
    """Normalize locally, borrow main's router, planner, dispatch, experts and combine, then restore full rows."""

    def __init__(self, mesh, weights, layer, config, cache):
        if tuple(mesh.shape) != (8, 4) or tuple(
            config[k]
            for k in (
                "hidden_size",
                "n_routed_experts",
                "num_experts_per_tok",
                "moe_intermediate_size",
                "n_shared_experts",
                "swiglu_limit",
                "routed_scaling_factor",
            )
        ) != (
            HIDDEN,
            EXPERTS,
            FlashConfig.NUM_EXPERTS_PER_TOKEN,
            INNER,
            FlashConfig.NUM_SHARED_EXPERTS,
            FlashConfig.SWIGLU_LIMIT,
            FlashConfig.ROUTE_SCALE,
        ):
            raise ValueError("Expected Flash 1017 expert dimensions on an 8 by 4 Galaxy")
        name = f"layers.{layer}.ffn_norm.weight"
        self.norm = TtLocalRmsNorm(mesh, weight=weights.load(name)[name].bfloat16(), norm_eps=config["rms_norm_eps"])
        self.ffn = TtMoEBlockFfn(
            mesh,
            FlashConfig,
            layer,
            hf_config=weights,
            cache_path=expert_cache(weights, cache, layer),
            options=MoEBlockFfnOptions(combine_snap=2.0**-15),
        )

    def normalized(self, x, span):
        if tuple(x.shape) != (1, 1, 160, HIDDEN):
            raise ValueError("Expected full hidden rows for 160 tokens per chip")
        # FlashInput has already undone rotation. Pass the relative live span.
        split = _exchange(x, 2, 3)
        y = self.ffn(split, forward_metadata=span)
        return _exchange(y, 3, 2)

    def __call__(self, x, span):
        return self.normalized(self.norm(ttnn.typecast(x, ttnn.bfloat16)), span)
