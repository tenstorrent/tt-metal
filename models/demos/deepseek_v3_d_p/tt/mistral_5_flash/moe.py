# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash checkpoint and shortcut inputs for Blaze's shared MoE block."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import metadata_size_bytes
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockPacking, TtMoEBlockFfn
from models.demos.deepseek_v3_d_p.tt.moe_block.routed_weights import ROUTED_CONVERSION, CheckpointExperts
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_5_flash import FlashAdapter

from .stage import CHUNK
from .weight_cache import is_read_only_cache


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
    """Dequantize only the projections requested by the current expert gather batch."""

    source: CheckpointExperts | None
    expert: int

    def __getitem__(self, projection):
        if self.source is None:
            raise FileNotFoundError(f"Missing cached {projection} for routed expert {self.expert}")
        return self.source.weight(self.expert, {"up_proj": "w1", "down_proj": "w2"}[projection])


def _expert_order(gate, chips):
    """Keep co-activated experts on different chips using only the checkpoint router.

    Place the most similar pairs first, then minimise the sum of positive cosine
    similarities to experts on each chip. Ties use checkpoint order.
    """
    if gate.ndim != 2 or not gate.numel() or len(gate) % chips:
        raise ValueError("Expected a gate matrix with equal expert counts per chip")
    rows = torch.nn.functional.normalize(gate.detach().float(), dim=1)
    costs = np.maximum((rows @ rows.T).fill_diagonal_(0).numpy(), 0)
    if not np.isfinite(costs).all():
        raise ValueError("Nonfinite expert similarity")
    capacity = len(gate) // chips
    order = np.empty((chips, capacity), dtype=np.int64)
    used = np.zeros(chips, dtype=np.int32)
    load = np.zeros((chips, len(gate)))
    for expert in np.argsort(-costs.max(axis=1), kind="stable"):
        chip = np.argmin(np.where(used < capacity, load[:, expert], np.inf))
        order[chip, used[chip]] = expert
        used[chip] += 1
        load[chip] += costs[expert]
    return torch.from_numpy(order.ravel())


def build_moe(mesh, layer, w, *, cache_path=None):
    """Translate the checkpoint into the shared MoE block's state dictionary."""
    chips = mesh.shape[0] * mesh.shape[1]
    # One physical order for the router, correction bias and weights. No device ID remap.
    router_ids = _expert_order(w["gate.weight"], chips)
    # The first forward gathers the experts after the stage constructor's cache scope has closed.
    # A read-only cache must supply both projections, so never provide a conversion source on a miss.
    experts = None
    if cache_path is None or not is_read_only_cache(cache_path):
        experts = CheckpointExperts(w["experts"], w["routed_expert_down_proj.weight"])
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
        "routed_expert_weights": [_Expert(experts, e) for e in router_ids.tolist()],
    }
    if cache_path is not None:
        # A warm tensorbin is valid only for these owners, including tie breaks.
        order = hashlib.sha256(str(router_ids.tolist()).encode()).hexdigest()
        cache_path = cache_path / order / ROUTED_CONVERSION
    return TtMoEBlockFfn(mesh, FlashAdapter(), layer, state_dict=state, host_source_cache=cache_path)
