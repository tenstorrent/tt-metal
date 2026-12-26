# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash checkpoint and shortcut inputs for Blaze's shared MoE block."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import metadata_size_bytes
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import (
    MoEBlockFfnOptions,
    MoEBlockPacking,
    TtMoEBlockFfn,
    block_order_perm,
)
from models.demos.nemochonk_flash_422b_a24b_preview.reference.weights import RoutedExperts

from .adapter import FlashAdapter
from .model_config import FlashConfig
from .routed_weights import CheckpointExperts
from .stage import CHUNK


def moe_forward_kwargs(chunks, metadata_msg=None):
    """Share Blaze's received padding record across all MoE heads on this stage."""
    width = len(chunks)
    if width == 1 and chunks[0].actual_end - chunks[0].actual_start == CHUNK:
        # All rows are live, including for the shape captured in the F1 trace.
        return {}
    # The head reads one interleaved DRAM page. A standalone block replay or
    # a socket with an incompatible buffer retains the donor's eager packing.
    if (
        metadata_msg is not None
        and ttnn.is_tensor_storage_on_device(metadata_msg)
        and metadata_msg.dtype == ttnn.uint32
        and metadata_msg.layout == ttnn.ROW_MAJOR_LAYOUT
        and tuple(metadata_msg.shape) == (1, 1, 1, metadata_size_bytes(width) // 4)
        and metadata_msg.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    ):
        packing = MoEBlockPacking(forward_metadata=metadata_msg)
    else:
        packing = MoEBlockPacking(chunks=chunks)
    return dict(forward_chunks=width, **packing.ffn_kwargs())


@dataclass(frozen=True)
class _Expert:
    """Dequantize only the projections requested by the donor's bounded gather batch."""

    source: RoutedExperts | CheckpointExperts
    expert: int

    def __getitem__(self, projection):
        return self.source.weight(self.expert, {"up_proj": "w1", "down_proj": "w2"}[projection])


def expert_placement(gate, chips):
    """Spread experts with similar router rows across equal-capacity chips.

    The largest positive cosines identify pairs likely to activate together. Use
    the eighth power so many weak matches do not dominate a close match. This
    is checkpoint-only, with stable checkpoint and chip order for equal costs.
    """
    if gate.ndim != 2 or not gate.numel() or chips <= 0 or len(gate) % chips:
        raise ValueError("Expected a gate matrix with the same number of experts per chip")
    rows = torch.nn.functional.normalize(gate.detach().float(), dim=1)
    similarity = rows @ rows.T
    similarity.fill_diagonal_(0)
    costs = np.maximum(similarity.numpy(), 0) ** 8
    if not np.isfinite(costs).all():
        raise ValueError("Nonfinite expert similarity")
    capacity = len(gate) // chips
    placement = np.empty((chips, capacity), dtype=np.int64)
    used = np.zeros(chips, dtype=np.int32)
    score = np.zeros((chips, len(gate)))
    for expert in np.argsort(-costs.max(axis=1), kind="stable"):
        chip = np.argmin(np.where(used < capacity, score[:, expert], np.inf))
        placement[chip, used[chip]] = expert
        used[chip] += 1
        score[chip] += costs[expert]
    return torch.from_numpy(placement.ravel())


def moe_state_dict(w, checkpoint_ids, *, router_ids):
    """Keep top-K independent of the physical order of the lazy projections."""
    state = {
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
        "routed_expert_weights": [_Expert(w["experts"], e) for e in checkpoint_ids.tolist()],
    }
    if router_ids is not None:
        state["router_to_expert"] = checkpoint_ids.argsort()[router_ids].tolist()
    return state


class FlashMoE(TtMoEBlockFfn):
    def __init__(self, mesh, layer, w, *, cache_path=None, combine_landing=None, pin_two_experts=False):
        options = MoEBlockFfnOptions(
            combine_landing=combine_landing,
            pin_two_experts=pin_two_experts,
            align_head_to_chunks=True,
        )
        # Keep the donor's router order, including its SFPU tie-break. Only
        # the physical order of the expert weights changes.
        rows, cols = mesh.shape
        per_chip = FlashConfig.NUM_ROUTED_EXPERTS // (rows * cols)
        router_ids = block_order_perm(mesh, per_chip, options.sp_axis)
        self.checkpoint_ids = expert_placement(w["gate.weight"], rows * cols)
        self.source = CheckpointExperts(w)
        state = moe_state_dict({**w, "experts": self.source}, self.checkpoint_ids, router_ids=router_ids)
        super().__init__(mesh, FlashAdapter(), layer, state_dict=state, cache_path=cache_path, options=options)

    def _host_sources(self, experts, *, nongated=False):
        # Preserve existing tensorbin identities. F1 and F4 read the same
        # owner-sharded sources with the donor's bounded flat gather.
        folder = None
        if self.cache is not None:
            order = hashlib.sha256(str(self.checkpoint_ids.tolist()).encode()).hexdigest()
            folder = self.cache / order / "projected-v1"
        try:
            return super()._host_sources(experts, nongated=nongated, cache_path=folder)
        finally:
            self.source.pairs.clear()

    def __call__(self, shortcut, shared, **kwargs):
        return super().__call__(shortcut, shared_input=shared, **kwargs)
