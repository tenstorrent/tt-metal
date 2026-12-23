# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MoE MLP for MiniMax-M3 / M3.1 on the shared C++ MoEBlock (ttnn.experimental.moe_block).

Consumes post-norm TP-sharded hidden states ``[1, 1, S/SP, H/TP]`` (bf16 TILE, DRAM) and returns
``[1, 1, S/SP, H/TP]`` (routed + always-on shared expert):
    moe_head (router + shared expert + dispatch x gather)
    -> sparse_dispatch_2d
    -> routed_experts_combine (flat routed experts + streaming combine)
    -> moe_tail (combine rows back to TP-sharded residual)
"""

from pathlib import Path
from types import SimpleNamespace

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockFfnOptions, TtMoEBlockFfn
from models.demos.minimax_m3.utils.checkpoint import (
    ROUTED_EXPERT_SWIGLU,
    centered_correction_bias,
    load_moe_nonrouted_weights,
)
from models.demos.minimax_m3.utils.substate import substate

from .compute_configs import routed_expert_fidelity, shared_expert_fidelity
from .residual import use_sharded_residual


class _MiniMaxMoEAdapter:
    """Minimal adapter object for TtMoEBlockFfn (dims from hf_config, non-routed weights from checkpoint)."""

    moe_impl = "block"

    def __init__(self, hf_config):
        self.model_config = SimpleNamespace(
            EMB_SIZE=hf_config.hidden_size,
            NUM_ROUTED_EXPERTS=hf_config.num_local_experts,
            NUM_EXPERTS_PER_TOKEN=hf_config.num_experts_per_tok,
            NUM_SHARED_EXPERTS=hf_config.n_shared_experts,
            MOE_INTERMEDIATE_SIZE=hf_config.intermediate_size,
            SHARED_EXPERT_INTERMEDIATE_SIZE=hf_config.shared_intermediate_size,
            ROUTE_SCALE=hf_config.routed_scaling_factor,
            SCORE_FUNC=hf_config.scoring_func,
            NUM_EXPERT_GROUPS=1,
            ROUTED_EXPERT_ACTIVATION=hf_config.hidden_act,
            SWIGLU_ALPHA=hf_config.swiglu_alpha,
            SWIGLU_LIMIT=hf_config.swiglu_limit,
        )

    def moe_block_nonrouted_weights(self, layer_idx: int, hf_config=None) -> dict:
        return load_moe_nonrouted_weights(layer_idx)


def _convert_state_dict(state_dict: dict, num_experts: int) -> dict:
    """Convert MiniMax block_sparse_moe state dict to TtMoEBlockFfn's host_sd format."""
    gate = dict(substate(state_dict, "gate"))
    if "e_score_correction_bias" in state_dict:
        gate["e_score_correction_bias"] = centered_correction_bias(state_dict["e_score_correction_bias"])
    shared = substate(state_dict, "shared_experts")
    experts = substate(state_dict, "experts")
    routed = [
        {
            "gate_proj": experts[f"{e}.w1.weight"],
            "up_proj": experts[f"{e}.w3.weight"],
            "down_proj": experts[f"{e}.w2.weight"],
        }
        for e in range(num_experts)
    ]
    return {
        "gate_weights": gate,
        "shared_expert_weights": {
            "gate_proj": shared["gate_proj.weight"],
            "up_proj": shared["up_proj.weight"],
            "down_proj": shared["down_proj.weight"],
        },
        "routed_expert_weights": routed,
    }


def _needs_chunk_metadata(chunks, total_tokens: int) -> bool:
    """True when chunks carry padding, packing (F > 1), or a mid-slab rotated start."""
    if not chunks:
        return False
    if len(chunks) > 1:
        return True
    c = chunks[0]
    return (c.actual_end - c.actual_start) != total_tokens or (c.actual_start % total_tokens) != 0


class MLP:
    """MiniMax-M3 MoE layer backed by TtMoEBlockFfn (ttnn.experimental.moe_block)."""

    def __init__(
        self,
        mesh_device,
        hf_config,
        state_dict,
        ccl_manager,
        layer_idx: int = 0,
        dtype=ttnn.bfloat16,
        tensor_cache_path=None,
        mesh_config=None,
        expert_weight_dtype=ttnn.bfloat4_b,
        use_ep_moe=True,
        ep_seq_len_per_chip=1024,
        overlap_shared_expert=False,
        expert_fidelity=None,  # ttnn.MathFidelity of the routed experts (None: compute_configs.routed_expert_fidelity)
        shared_fidelity=None,  # ... of the shared expert (None: compute_configs.shared_expert_fidelity)
    ):
        del ccl_manager, dtype, ep_seq_len_per_chip, overlap_shared_expert
        self.mesh_device = mesh_device
        self.mesh_config = mesh_config
        self.sharded_residual = use_sharded_residual() and (mesh_config is None or mesh_config.tp > 1)
        if not (use_ep_moe and mesh_device.get_num_devices() > 1):
            raise NotImplementedError("MiniMax-M3 MoE requires multi-device MoEBlock (use_ep_moe=True).")
        if not self.sharded_residual:
            raise NotImplementedError("MiniMax-M3 MoEBlock requires sharded residual (M3_SHARDED_RESIDUAL=1).")
        if expert_weight_dtype not in (ttnn.bfloat4_b, ttnn.bfloat8_b):
            raise NotImplementedError(
                f"MiniMax-M3 MoEBlock supports bfloat4_b or bfloat8_b routed experts (got {expert_weight_dtype})."
            )
        assert hf_config.n_shared_experts == 1, f"n_shared_experts={hf_config.n_shared_experts}: expected 1"
        assert (hf_config.swiglu_alpha, hf_config.swiglu_limit) == ROUTED_EXPERT_SWIGLU, (
            f"config swiglu alpha/limit {(hf_config.swiglu_alpha, hf_config.swiglu_limit)} != "
            f"kernel's {ROUTED_EXPERT_SWIGLU}"
        )
        assert hf_config.scoring_func == "sigmoid", f"scoring_func={hf_config.scoring_func!r}: expected sigmoid"

        sp_axis = mesh_config.sp_axis if mesh_config is not None else 0
        self.sp_factor = int(tuple(mesh_device.shape)[sp_axis])
        adapter = _MiniMaxMoEAdapter(hf_config)
        block_sd = _convert_state_dict(state_dict, hf_config.num_local_experts) if state_dict else None
        routed_cache = (Path(str(tensor_cache_path)) / "experts_ep") if tensor_cache_path else None
        self.ffn = TtMoEBlockFfn(
            mesh_device=mesh_device,
            model_cfg=adapter,
            layer_idx=layer_idx,
            hf_config=hf_config,
            cache_path=routed_cache,
            state_dict=block_sd,
            options=MoEBlockFfnOptions(
                sp_axis=sp_axis,
                routed_weights_dtype=expert_weight_dtype,
                routed_fidelity=expert_fidelity if expert_fidelity is not None else routed_expert_fidelity(),
                shared_fidelity=shared_fidelity if shared_fidelity is not None else shared_expert_fidelity(),
            ),
            # MiniMax per-layer cache dirs (model.layers.{L}/mlp/experts_ep) store files prefixed with layer_0.*
            cache_layer_idx=0,
        )

    def __call__(self, hidden_states, chunks=None):
        """Forward: hidden_states [1, 1, S/SP, H/TP] -> [1, 1, S/SP, H/TP] (routed + shared)."""
        total_tokens = int(hidden_states.shape[-2]) * self.sp_factor
        if _needs_chunk_metadata(chunks, total_tokens):
            return self.ffn(hidden_states, chunks=chunks, forward_chunks=len(chunks))
        return self.ffn(hidden_states)
