# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash checkpoint and shortcut inputs for Blaze's shared MoE block."""

import hashlib
from dataclasses import dataclass

import ttnn
from models.demos.common.prefill.prefill_chunk import metadata_size_bytes
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import (
    MoEBlockFfnOptions,
    MoEBlockPacking,
    TtMoEBlockFfn,
    block_order_perm,
)
from models.demos.deepseek_v3_d_p.tt.moe_block.routed_weights import (
    ROUTED_CONVERSION,
    CheckpointExperts,
    expert_placement,
)
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_5_flash import FlashAdapter

from .model_config import FlashConfig
from .stage import CHUNK


def moe_forward_kwargs(chunks, metadata_msg=None):
    """Share Blaze's received padding record across all MoE heads on this stage."""
    width = len(chunks)
    if width == 1 and chunks[0].actual_end - chunks[0].actual_start == CHUNK:
        # An eager, full F1 chunk needs no mask.
        return {}
    # Capture chunks are placeholders. Never substitute them for a malformed device record.
    if metadata_msg is None:
        packing = MoEBlockPacking(chunks=chunks)
    elif (
        ttnn.is_tensor_storage_on_device(metadata_msg)
        and metadata_msg.dtype == ttnn.uint32
        and metadata_msg.layout == ttnn.ROW_MAJOR_LAYOUT
        and tuple(metadata_msg.shape) == (1, 1, 1, metadata_size_bytes(width) // 4)
        and metadata_msg.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    ):
        packing = MoEBlockPacking(forward_metadata=metadata_msg)
    else:
        raise ValueError("MoE metadata must be one row-major uint32 DRAM record for this forward")
    return dict(forward_chunks=width, **packing.ffn_kwargs())


@dataclass(frozen=True)
class _Expert:
    """Dequantize only the projections requested by the donor's bounded gather batch."""

    source: CheckpointExperts
    expert: int

    def __getitem__(self, projection):
        return self.source.weight(self.expert, {"up_proj": "w1", "down_proj": "w2"}[projection])


def build_moe(mesh, layer, w, *, cache_path=None):
    """Translate the checkpoint into the shared MoE block's state dictionary."""
    options = MoEBlockFfnOptions(align_head_to_chunks=True)
    chips = mesh.shape[0] * mesh.shape[1]
    router_ids = block_order_perm(mesh, FlashConfig.NUM_ROUTED_EXPERTS // chips, options.sp_axis)
    # Keep the router order (including SFPU ties) independent of physical placement.
    checkpoint_ids = expert_placement(w["gate.weight"], chips)
    experts = CheckpointExperts(w["experts"], w["routed_expert_down_proj.weight"])
    state = {
        "router_to_expert": checkpoint_ids.argsort()[router_ids].tolist(),
        "gate_weights": {
            "weight": w["gate.weight"][router_ids].contiguous(),
            "e_score_correction_bias": w["router_biases"][router_ids].contiguous(),
        },
        "shared_expert_weights": {
            "up_proj": w["shared_experts.w1.weight"],
            "down_proj": w["shared_experts.w2.weight"],
        },
        "latent_weights": {
            "down_proj": w["routed_expert_down_proj.weight"],
            "norm": w["routed_expert_norm.weight"],
            "up_proj": w["routed_expert_up_proj.weight"],
        },
        "routed_expert_weights": [_Expert(experts, e) for e in checkpoint_ids.tolist()],
    }
    if cache_path is not None:
        order = hashlib.sha256(str(checkpoint_ids.tolist()).encode()).hexdigest()
        cache_path = cache_path / order / ROUTED_CONVERSION
    return TtMoEBlockFfn(mesh, FlashAdapter(), layer, state_dict=state, options=options, host_source_cache=cache_path)
