# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash checkpoint and shortcut inputs for Blaze's shared MoE block."""

import hashlib
from dataclasses import dataclass
from functools import cached_property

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
from .routed_source import RoutedSource, SecondTerm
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

    source: RoutedExperts | RoutedSource
    expert: int
    up_residuals: dict | SecondTerm | None = None
    down_residuals: dict | SecondTerm | None = None

    def __getitem__(self, projection):
        if projection == "up_residual" and self.up_residuals is not None:
            return self.up_residuals[self.expert]
        if projection == "down_residual" and self.down_residuals is not None:
            return self.down_residuals[self.expert]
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


def moe_state_dict(w, checkpoint_ids, *, router_ids=None, up_residuals=None, down_residuals=None):
    """Keep top-K independent of the physical order of the lazy projections."""
    ids = checkpoint_ids if router_ids is None else router_ids
    state = {
        "gate_weights": {
            "weight": w["gate.weight"][ids].contiguous(),
            "e_score_correction_bias": w["router_biases"][ids].contiguous(),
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
        "routed_expert_weights": [
            _Expert(w["experts"], e, up_residuals, down_residuals) for e in checkpoint_ids.tolist()
        ],
    }
    if router_ids is not None:
        state["router_to_expert"] = checkpoint_ids.argsort()[router_ids].tolist()
    return state


def _order_folder(cache, ids):
    # Keep the same key as the donor-order and previously balanced tensorbins.
    return cache / hashlib.sha256(str(ids.tolist()).encode()).hexdigest()


def _shard_file(folder, layer, local, projection):
    return folder / f"layer_{layer}.local_{local}_{projection}_dtype_BFLOAT4_B_layout_TILE.tensorbin"


def _cached_batch(folder, layer, slots, experts, mesh_shape, width, hidden):
    """Reassemble the donor's packed shards in new chip order without converting to Torch.

    On SP axis 0 each tensorbin contains one local expert from each chip in
    mesh order. Resolve the whole gather batch before transferring anything.
    A cold or partial cache falls back to the shared block's normal loader.
    """
    chips, per_chip = slots.shape
    projections = (("up_proj", width, hidden), ("down_proj", hidden, width))
    owners = [[divmod(i, per_chip) for i in slots[:, le].tolist()] for le in experts]
    paths = {
        (local, name): _shard_file(folder, layer, local, name)
        for row in owners
        for _, local in row
        for name, _, _ in projections
    }
    if not all(path.is_file() for path in paths.values()):
        return None

    # Several owners may need different shards of the same tensorbin.
    # Hold each file only for this gather batch, never across layers or requests.
    loaded = {}
    sources = []
    for row in owners:
        for name, rows, cols in projections:
            shards = []
            for chip, local in row:
                path = paths[local, name]
                if path not in loaded:
                    tensor = ttnn.load_tensor(path)
                    parts = ttnn.get_device_tensors(tensor)
                    if (
                        len(parts) != chips
                        or tensor.dtype != ttnn.bfloat4_b
                        or tensor.layout != ttnn.TILE_LAYOUT
                        or tuple(tensor.shape) != (1, 1, rows, cols)
                    ):
                        raise ValueError(f"Unexpected Flash expert shards in {path}")
                    loaded[path] = parts
                shards.append(loaded[path][chip])
            sources.append(ttnn.from_host_shards(shards, ttnn.MeshShape(*mesh_shape)))
    return sources


class FlashMoE(TtMoEBlockFfn):
    def __init__(
        self,
        mesh,
        layer,
        w,
        *,
        routed_bf8=FlashConfig.ROUTED_BF8,
        cache_path=None,
        combine_landing=None,
        pin_two_experts=False,
        balance_experts=False,
        up_residuals=None,
        routed_conversion=None,
    ):
        self._stream = None
        if routed_conversion is not None:
            if (
                routed_bf8
                or up_residuals is not None
                or tuple(mesh.shape) != (4, 4)
                or (balance_experts and routed_conversion != "projected")
            ):
                raise ValueError(
                    "Flash conversion requires a 4x4 BFP4_B block. Only projected weights support remapping"
                )
            self._stream = RoutedSource(w, routed_conversion)
            w = {**w, "experts": self._stream}
            up_residuals = self._stream if self._stream.per_chip else None
        options = MoEBlockFfnOptions(
            routed_bf8=routed_bf8,
            combine_landing=combine_landing,
            pin_two_experts=pin_two_experts,
            align_head_to_chunks=True,
            up_residual_experts=0 if up_residuals is None else up_residuals.per_chip,
            up_residual_k_blocks=getattr(up_residuals, "k_blocks", 0),
            down_residual_k_blocks=getattr(up_residuals, "down_k_blocks", 0),
        )
        # The router always retains the donor's order, including its SP axis.
        # Changing that order changes the SFPU tie-break on close scores.
        rows, cols = mesh.shape
        per_chip = FlashConfig.NUM_ROUTED_EXPERTS // (rows * cols)
        router_ids = block_order_perm(mesh, per_chip, options.sp_axis)
        self.checkpoint_ids = expert_placement(w["gate.weight"], rows * cols) if balance_experts else router_ids
        if up_residuals is not None and self._stream is None:
            if routed_bf8 or cache_path is not None or up_residuals.fitted is not w["experts"]:
                raise ValueError("Up residuals require the matching uncached BFP4_B weights")
            self.checkpoint_ids = up_residuals.prepare(self.checkpoint_ids.view(rows * cols, per_chip)).flatten()
        self.balance_experts = balance_experts
        self._router_ids = router_ids
        super().__init__(
            mesh,
            FlashAdapter(),
            layer,
            state_dict=moe_state_dict(
                w,
                self.checkpoint_ids,
                router_ids=router_ids if balance_experts or up_residuals is not None else None,
                up_residuals=None if up_residuals is None else up_residuals.delta,
                down_residuals=getattr(up_residuals, "down_delta", None),
            ),
            cache_path=cache_path,
            options=options,
        )

    def _source_folder(self, order):
        if self.cache is None:
            return None
        folder = _order_folder(self.cache, order)
        if self._stream is not None and not self._stream.per_chip:
            # Both the original and remapped orders need the same conversion version.
            return folder / self._stream.cache_key
        return folder

    @cached_property
    def _cache_order(self):
        if self.balance_experts:
            return self._router_ids
        rows, cols = self.mesh.shape
        return expert_placement(self._stream.layer["gate.weight"], rows * cols)

    @cached_property
    def _cached_slots(self):
        rows, cols = self.mesh.shape
        return self._cache_order.argsort()[self.checkpoint_ids].view(rows * cols, -1)

    def _other_order_sources(self, folder, experts):
        # Prefer the direct donor load when this order already exists. On an
        # F1-first deployment the only warm files may be in balanced order.
        if not self.balance_experts and (self._stream is None or self._stream.mode != "projected"):
            return None
        if self.options.sp_axis != 0 or all(
            _shard_file(folder, self.layer_idx, local, projection).is_file()
            for local in experts
            for projection in ("up_proj", "down_proj")
        ):
            return None
        return _cached_batch(
            self._source_folder(self._cache_order),
            self.layer_idx,
            self._cached_slots,
            experts,
            self.mesh.shape,
            self.dims.routed_width,
            self.dims.routed_expert_hidden_dim,
        )

    def _host_sources(self, experts, *, nongated=False, down_rows=0):
        stream = self._stream
        if stream is not None and (not nongated or down_rows != stream.down_k_blocks * 8 * 64):
            raise ValueError("Flash source and split-down plan disagree")
        folder = self._source_folder(self.checkpoint_ids)
        try:
            if stream is not None and stream.per_chip:
                return super()._host_sources(
                    experts,
                    nongated=True,
                    cache_path=folder,
                    down_rows=down_rows,
                    residual_cache_key=stream.cache_key,
                )
            if folder is not None and (self.options.up_residual_experts or down_rows):
                raise ValueError("Up residuals require uncached weights")
            if folder is not None and nongated and not self.options.routed_bf8:
                experts = tuple(experts)
                sources = self._other_order_sources(folder, experts)
                if sources is not None:
                    return [source.to(self.mesh, ttnn.DRAM_MEMORY_CONFIG) for source in sources]
            return super()._host_sources(experts, nongated=nongated, cache_path=folder, down_rows=down_rows)
        finally:
            if stream is not None:
                stream.release_batch()

    def __call__(self, shortcut, shared, **kwargs):
        return super().__call__(shortcut, shared_input=shared, **kwargs)
