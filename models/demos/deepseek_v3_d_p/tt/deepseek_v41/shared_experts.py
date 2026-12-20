# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Adapt whole Flash rows to the common MoE block's 8 x 4 boundary."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockFfnOptions, TtMoEBlockFfn

from .expert_cache import EXPERTS, HIDDEN, INNER, load_experts
from .norm import TtLocalRmsNorm


class FlashMoEDims:
    EMB_SIZE = HIDDEN
    MOE_BLOCK_SPLIT_ROWS = 1
    # Five whole packed BFP8 tiles cannot split evenly. Match the Galaxy GLM-5.3 payload.
    FABRIC_PAYLOAD_SIZE = 6208
    NUM_ROUTED_EXPERTS = EXPERTS
    NUM_EXPERTS_PER_TOKEN = 6
    NUM_SHARED_EXPERTS = 1
    MOE_INTERMEDIATE_SIZE = INNER
    SWIGLU_LIMIT = 10.0
    SCORE_FUNC = "sqrtsoftplus"
    ROUTE_SCALE = 1.5
    ROUTED_EXPERT_ACTIVATION = "clamped_silu"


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


def _state(weights, layer, cache):
    prefix = f"layers.{layer}.ffn."
    names = ["gate.weight", "gate.bias", *(f"shared_experts.w{i}.weight" for i in (1, 2, 3))]
    values = weights.load(*(prefix + name for name in names))
    gate, bias, w1, w2, w3 = (values[prefix + name] for name in names)
    # The common packer expects checkpoint orientation. Views avoid copying
    # the complete set of 384 host experts when constructing each layer.
    gu = load_experts(cache, layer, "gate_up")[0]
    down = load_experts(cache, layer, "down")[0]
    return {
        "gate_weights": {"weight": gate, "e_score_correction_bias": bias},
        "shared_expert_weights": {"gate_proj": w1, "down_proj": w2, "up_proj": w3},
        "routed_expert_weights": [
            {"gate_proj": gu[i, :, :INNER].T, "up_proj": gu[i, :, INNER:].T, "down_proj": down[i].T}
            for i in range(EXPERTS)
        ],
    }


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
        ) != (HIDDEN, EXPERTS, 6, INNER, 1, 10, 1.5):
            raise ValueError("Expected Flash 1017 expert dimensions on an 8 by 4 Galaxy")
        name = f"layers.{layer}.ffn_norm.weight"
        self.norm = TtLocalRmsNorm(mesh, weight=weights.load(name)[name].bfloat16(), norm_eps=config["rms_norm_eps"])
        self.ffn = TtMoEBlockFfn(
            mesh,
            FlashMoEDims,
            layer,
            state_dict=_state(weights, layer, cache),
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
