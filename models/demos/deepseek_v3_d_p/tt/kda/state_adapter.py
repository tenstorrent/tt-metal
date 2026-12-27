# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The KDA state migration contract: segment geometry, contract layouts, the engine-owned slabs.

The square, single-update layout below is the Kimi reference. For rectangular state,
each head has ``value_dim / 32`` bands of shape ``[head_dim, 32]``. The multi-update
layout stores one Q and ``updates_per_token`` K/V branches per head. Their 64-channel
pages can be grouped by head. The first SP rows own any remainder heads. Each slab
reserves ``ceil(H_local / SP)`` lanes and only ``live_heads(row)`` enter the table.

``ttKDA`` reads and writes its state in the *native* form: ``recurrent`` ``[1, H_local, D, D]`` FP32
TILE and ``convolution`` ``[1, SEG, (K-1)*64]`` BF16 ROW_MAJOR, channel-paged with 64-channel pages (the layer's
``KDAProgramConfig.convolution_page_channels`` set to ``KDA_CONVOLUTION_PAGE_CHANNELS``), both interleaved DRAM, heads
sharded across TP and the complete state replicated across SP. The contract form, the carries' only store and what
migration reads, stores every head once on the mesh: SP row ``r`` of TP column ``c`` stores only the column's local
heads ``[r * H_store, (r + 1) * H_store)``, ``H_store = num_heads / (SP * TP)``. A model layer's ops read and write
the slabs in place (``KdaStates.entry``): only the chronologically first SP rank of a chunk reads the old carry, so the
other ranks send it their heads of the slot's entry over the fabric inside the ops (``relay_chunk_scan``,
``qkv_causal_conv1d_silu``), and each rank writes back only its own heads of the replacement.

The contract fixes what one migration segment is and requires every segment to be one contiguous
DRAM span, round-robin over the DRAM banks exactly like the kvpe cache:

* recurrent: one ``[D, 32]`` FP32 V-band per (head, band), ``D/32`` tiles = 16384 bytes at D=128;
  ``num_heads * D/32`` segments per layer (384 for Kimi-K3).
* convolution: one ``[K-1, 64]`` BF16 rectangle per (branch, head, half), one 384-byte page;
  ``3 * num_heads * D/64`` segments per layer (576 for Kimi-K3).

Two physical forms hold identical bytes at identical addresses, so the address table cannot tell
them apart:

* a single-layer ND-sharded tensor whose shard IS the segment (``[1, 1, D, 32]`` / ``[1, 1, (K-1)*64]``),
  the form PR #56443 measured and the one ``to_memory_config`` produces from a native tensor;
* the consolidated per-chip slabs the engine owns (``KdaStates``): the recurrent slab keeps the ND
  form over ``[slots * layers, H_store, D, D]``; the convolution slab is an INTERLEAVED row-major
  ``[slots * layers, 3 * H_store * halves, (K-1)*64]`` tensor whose 384-byte pages are the segments.
  Interleaved page ``p`` lives at bank ``p % N``, offset ``(p // N) * 384``, which is where ND shard
  ``s = p`` would live, so the bytes and the table math are the same. The native convolution tail has the
  same pages, so a slab batch holds the chip's pages of the native tail.

(The single-layer form describes one chip's whole native carry; it is not the slabs' per-chip layout.)

The KDA ops take the slot as a replicated one-element UINT32 device tensor (``device_scalar``, or the traced
metadata's slot word) and address slab batch ``slot * L + layer_position`` on device (``SlabEntry``), so a captured
layer follows the slot written before each replay.

Segment numbering (``g`` is the GLOBAL head ``tp_col * H_local + h_local``, ``branch`` is q/k/v =
0/1/2, the golden's ``[all q | all k | all v]`` order):

    recurrent   G = g * bands + band
    convolution G = (branch * num_heads + g) * halves + half

The numbering, segment bytes and table positions depend only on the model, never on how the mesh
stores the state. A stored head is addressed as ``(sp_row, j)`` with ``h_local = sp_row * H_store + j``, and its
segments live on the one device ``(sp_row, tp_col)``:

    recurrent   local shard s = (batch * H_store + j) * bands + band
    convolution local shard s = batch * shards_per_layer + (branch * H_store + j) * halves + half
    bank = s % num_banks ; offset = base + (s // num_banks) * segment_bytes

``batch`` is the slab's leading index, ``slot * num_layers + layer_position`` (user-major, the kvpe
cache convention). The per-chip native convolution channel order is ``[q_local | k_local | v_local]``
with ``D`` channels per head inside each branch, so native page ``(branch * H_local + h_local) * halves + half``
holds (branch, head, half). A stored convolution layer keeps the same branch-major order over its own
``H_store`` heads: per branch, SP row ``r`` stores the branch's channel slice ``[r * W_b / SP, (r + 1) * W_b / SP)``,
the layout ``qkv_causal_conv1d_silu`` reads and writes as an SP-sharded slab.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Mapping

import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.kda.config import KDAConfig
from models.demos.deepseek_v3_d_p.tt.kda.config import convolution_tail_shape
from models.demos.deepseek_v3_d_p.tt.kda.kda import KdaState
from models.demos.deepseek_v3_d_p.tt.kda.relay_chunk_scan import SlabEntry
from models.demos.deepseek_v3_d_p.tt.kda.state_contract import KDA_CONVOLUTION_PAGE_CHANNELS, KDA_RECURRENT_BAND_WIDTH

KDA_RECURRENT_DTYPE = ttnn.float32
KDA_CONVOLUTION_DTYPE = ttnn.bfloat16
_RECURRENT_ELEMENT_BYTES = 4
_CONVOLUTION_ELEMENT_BYTES = 2
_TILE = 32
_FACE = 16


@dataclass(frozen=True)
class KdaContractGeometry:
    """Segment geometry of one model's KDA state on one mesh. ``sequence_parallel_axis`` is the mesh axis the SP rows
    lie on (TP on the other): where each stored head lives, and the axis the KDA ops move heads along."""

    num_heads: int
    head_dim: int
    conv_history: int
    sequence_parallel_size: int
    tensor_parallel_size: int
    sequence_parallel_axis: int
    value_dim: int | None = None
    updates_per_token: int = 1
    head_major_history: bool = False

    def __post_init__(self) -> None:
        if self.num_heads <= 0 or self.head_dim <= 0 or self.conv_history <= 0:
            raise ValueError("KDA contract geometry needs positive heads, head_dim and conv_history")
        if self.sequence_parallel_size <= 0 or self.tensor_parallel_size <= 0:
            raise ValueError("KDA contract geometry needs positive SP and TP sizes")
        if self.sequence_parallel_axis not in (0, 1):
            raise ValueError(f"sequence_parallel_axis must be mesh axis 0 or 1, got {self.sequence_parallel_axis}")
        if self.num_heads % self.tensor_parallel_size != 0:
            raise ValueError(f"{self.num_heads} heads cannot be divided over TP{self.tensor_parallel_size}")
        if self.value_dim is None:
            object.__setattr__(self, "value_dim", self.head_dim)
        if self.updates_per_token < 1 or self.value_dim <= 0:
            raise ValueError("KDA value dimension and updates per token must be positive")
        if self.updates_per_token == 1 and self.local_heads % self.sequence_parallel_size != 0:
            raise ValueError(
                f"{self.local_heads} heads per TP column cannot be sharded over SP{self.sequence_parallel_size}"
            )
        # Whole convolution pages per head; this also gives whole recurrent bands.
        if self.head_dim % KDA_CONVOLUTION_PAGE_CHANNELS != 0:
            raise ValueError(f"head_dim {self.head_dim} must be a multiple of {KDA_CONVOLUTION_PAGE_CHANNELS}")
        if self.value_dim % KDA_CONVOLUTION_PAGE_CHANNELS:
            raise ValueError(f"value_dim {self.value_dim} must be a multiple of {KDA_CONVOLUTION_PAGE_CHANNELS}")

    @classmethod
    def from_kda_config(
        cls,
        config: KDAConfig,
        *,
        mesh_shape: tuple[int, int],
        sp_axis: int,
        tp_axis: int,
    ) -> "KdaContractGeometry":
        """The geometry of a GLOBAL ``KDAConfig`` (``num_heads`` is the model's, not the TP-local count)."""
        if sp_axis == tp_axis or sp_axis not in (0, 1) or tp_axis not in (0, 1):
            raise ValueError(f"KDA requires distinct 2D SP/TP axes, got SP={sp_axis}, TP={tp_axis}")
        if config.head_k_dim != config.head_v_dim:
            raise ValueError("the KDA state contract assumes head_k_dim == head_v_dim")
        return cls(
            num_heads=config.num_heads,
            head_dim=config.head_k_dim,
            conv_history=config.conv_kernel_size - 1,
            sequence_parallel_size=mesh_shape[sp_axis],
            tensor_parallel_size=mesh_shape[tp_axis],
            sequence_parallel_axis=sp_axis,
        )

    # --- native shapes ---
    @property
    def local_heads(self) -> int:
        return self.num_heads // self.tensor_parallel_size

    @property
    def recurrent_shape(self) -> tuple[int, int, int, int]:
        return (1, self.local_heads, self.head_dim, self.value_dim)

    @property
    def convolution_width(self) -> int:
        return self.local_heads * sum(self.branch_pages) * KDA_CONVOLUTION_PAGE_CHANNELS

    @property
    def convolution_shape(self) -> tuple[int, int, int]:
        """The native tail, channel-paged with one segment per page.

        ``TtK3KdaAttention`` rejects a layer built with other ``convolution_page_channels``.
        """
        return convolution_tail_shape(self.conv_history, self.convolution_width, KDA_CONVOLUTION_PAGE_CHANNELS)

    # --- segments ---
    @property
    def bands(self) -> int:
        return self.value_dim // KDA_RECURRENT_BAND_WIDTH

    @property
    def halves(self) -> int:
        return self.head_dim // KDA_CONVOLUTION_PAGE_CHANNELS

    @cached_property
    def branch_pages(self) -> tuple[int, int, int]:
        """Convolution pages of one head in Q, K and V order, including all updates."""
        return (
            self.halves,
            self.updates_per_token * self.halves,
            self.updates_per_token * (self.value_dim // KDA_CONVOLUTION_PAGE_CHANNELS),
        )

    @cached_property
    def history_page_order(self) -> tuple[int, ...]:
        """Map convolution rows in branch/update/head order to their stored pages."""
        if not self.head_major_history and self.updates_per_token == 1:
            return ()
        result = []
        for branch, width in enumerate(self.branch_pages):
            per_update = width if branch == 0 else width // self.updates_per_token
            for start in range(0, width, per_update):
                for j in range(self.stored_heads):
                    result.extend(self.convolution_stored_page(branch, j, start + p) for p in range(per_update))
        return tuple(result)

    @property
    def recurrent_segment_bytes(self) -> int:
        return self.head_dim * KDA_RECURRENT_BAND_WIDTH * _RECURRENT_ELEMENT_BYTES

    @property
    def convolution_segment_bytes(self) -> int:
        return self.convolution_slab_row_width * _CONVOLUTION_ELEMENT_BYTES

    @property
    def recurrent_segments_per_layer(self) -> int:
        """Unique segments per layer across the whole mesh, however it stores them."""
        return self.num_heads * self.bands

    @property
    def convolution_segments_per_layer(self) -> int:
        return self.num_heads * sum(self.branch_pages)

    @property
    def recurrent_shards_per_layer(self) -> int:
        """Segments one device stores per layer."""
        return self.stored_heads * self.bands

    @property
    def convolution_shards_per_layer(self) -> int:
        return self.stored_heads * sum(self.branch_pages)

    @property
    def convolution_slab_row_width(self) -> int:
        """Elements per convolution slab row: one segment, the native tail's page."""
        return self.convolution_shape[-1]

    # --- storage: each head stored once on the mesh ---
    @property
    def stored_heads(self) -> int:
        """``H_store``: heads one device stores per layer, its SP row's share of the TP column's ``H_local``."""
        return -(-self.local_heads // self.sequence_parallel_size)

    @property
    def stored_recurrent_shape(self) -> tuple[int, int, int, int]:
        """One layer of one device's recurrent store."""
        return (1, self.stored_heads, self.head_dim, self.value_dim)

    @property
    def stored_convolution_shape(self) -> tuple[int, int, int]:
        """One layer of one device's convolution store: one segment per row."""
        return (1, self.convolution_shards_per_layer, self.convolution_slab_row_width)

    def live_heads(self, sp_row: int) -> range:
        """Distribute the remainder over the first rows. Padding lanes are never exported."""
        self._check(sp_row, self.sequence_parallel_size, "sp_row")
        per_row, extra = divmod(self.local_heads, self.sequence_parallel_size)
        first = sp_row * per_row + min(sp_row, extra)
        return range(first, first + per_row + (sp_row < extra))

    def local_head(self, sp_row: int, j: int) -> int:
        heads = self.live_heads(sp_row)
        self._check(j, len(heads), "j")
        return heads[j]

    def head_owner(self, head: int) -> tuple[int, int, int]:
        self._check(head, self.num_heads, "head")
        tp_col, local = divmod(head, self.local_heads)
        for sp_row in range(self.sequence_parallel_size):
            heads = self.live_heads(sp_row)
            if local in heads:
                return sp_row, tp_col, local - heads.start
        raise AssertionError("missing KDA head")

    # --- segment maps ---
    def recurrent_segment(self, tp_col: int, h_local: int, band: int) -> int:
        self._check(tp_col, self.tensor_parallel_size, "tp_col")
        self._check(h_local, self.local_heads, "h_local")
        self._check(band, self.bands, "band")
        return (tp_col * self.local_heads + h_local) * self.bands + band

    def decompose_recurrent(self, segment: int) -> tuple[int, int, int]:
        self._check(segment, self.recurrent_segments_per_layer, "segment")
        head, band = divmod(segment, self.bands)
        tp_col, h_local = divmod(head, self.local_heads)
        return tp_col, h_local, band

    def _history_page(self, branch: int, head: int, page: int, heads: int) -> int:
        self._check(branch, 3, "branch")
        self._check(page, self.branch_pages[branch], "half")
        offset = sum(self.branch_pages[:branch])
        if self.head_major_history:
            return head * sum(self.branch_pages) + offset + page
        return offset * heads + head * self.branch_pages[branch] + page

    def convolution_segment(self, branch: int, tp_col: int, h_local: int, half: int) -> int:
        self._check(tp_col, self.tensor_parallel_size, "tp_col")
        self._check(h_local, self.local_heads, "h_local")
        return self._history_page(branch, tp_col * self.local_heads + h_local, half, self.num_heads)

    def decompose_convolution(self, segment: int) -> tuple[int, int, int, int]:
        self._check(segment, self.convolution_segments_per_layer, "segment")
        head, offset = divmod(segment, sum(self.branch_pages)) if self.head_major_history else (0, segment)
        for branch, pages in enumerate(self.branch_pages):
            width = pages if self.head_major_history else pages * self.num_heads
            if offset < width:
                index, page = divmod(offset, pages)
                tp_col, h_local = divmod(head + index, self.local_heads)
                return branch, tp_col, h_local, page
            offset -= width
        raise AssertionError("missing KDA history page")

    def recurrent_local_shard(self, batch: int, j: int, band: int) -> int:
        """Shard index of stored head ``j``'s ``band`` in slab batch ``batch``."""
        self._check(j, self.stored_heads, "j")
        self._check(band, self.bands, "band")
        return (batch * self.stored_heads + j) * self.bands + band

    def convolution_stored_page(self, branch: int, j: int, half: int) -> int:
        """The row of one stored convolution layer holding (branch, stored head ``j``, half)."""
        self._check(j, self.stored_heads, "j")
        return self._history_page(branch, j, half, self.stored_heads)

    def convolution_local_shard(self, batch: int, branch: int, j: int, half: int) -> int:
        return batch * self.convolution_shards_per_layer + self.convolution_stored_page(branch, j, half)

    @staticmethod
    def _check(value: int, limit: int, name: str) -> None:
        if not 0 <= value < limit:
            raise ValueError(f"{name}={value} out of range [0, {limit})")


def dram_bank_grid(device: ttnn.Device | ttnn.MeshDevice) -> ttnn.CoreRangeSet:
    num_banks = device.dram_grid_size().x
    if num_banks <= 0:
        raise ValueError("KDA state contract requires at least one DRAM bank")
    return ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(bank, 0), ttnn.CoreCoord(bank, 0)) for bank in range(num_banks)}
    )


def nd_dram_memory_config(device: ttnn.Device | ttnn.MeshDevice, shard_shape: list[int]) -> ttnn.MemoryConfig:
    return ttnn.MemoryConfig(
        buffer_type=ttnn.BufferType.DRAM,
        nd_shard_spec=ttnn.NdShardSpec(
            shard_shape=shard_shape,
            grid=dram_bank_grid(device),
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )


def deallocate_state(state: KdaState) -> None:
    ttnn.deallocate(state.recurrent)
    ttnn.deallocate(state.convolution)


# --- consolidated slabs and the per-layer adapter ---


def device_scalar(device: ttnn.Device | ttnn.MeshDevice, value: int) -> ttnn.Tensor:
    """A host integer as the replicated one-element UINT32 row-major DRAM tensor the KDA ops and copies read on device."""
    return ttnn.from_torch(
        torch.tensor([value], dtype=torch.int64),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )


@dataclass
class KdaStates:
    """The engine-owned store of every KDA layer's state on this mesh, in the contract form.

    ``recurrent`` and ``convolution`` are the two slabs described in the module docstring; both are
    single allocations so a ``KvCacheStage`` can name each by one base address. Each chip's slabs hold its
    ``H_store`` heads. ``layer_ids`` are this rank's GLOBAL KDA layer indices in ascending order and fix the
    layer axis of both slabs.

    The slabs are never cleared; at a request's head (``actual_start == 0``) the layer's ops start from zeros
    instead of the slot's carry.
    """

    recurrent: ttnn.Tensor
    convolution: ttnn.Tensor
    geometry: KdaContractGeometry
    layer_ids: tuple[int, ...]
    num_slots: int

    def __post_init__(self) -> None:
        if not self.layer_ids or list(self.layer_ids) != sorted(set(self.layer_ids)):
            raise ValueError(f"layer_ids must be non-empty, unique and ascending, got {self.layer_ids}")
        if self.num_slots < 1:
            raise ValueError(f"num_slots must be at least 1, got {self.num_slots}")
        batches = self.num_slots * self.num_layers
        expected_recurrent = (batches, *self.geometry.stored_recurrent_shape[1:])
        expected_convolution = (batches, *self.geometry.stored_convolution_shape[1:])
        if tuple(self.recurrent.shape) != expected_recurrent:
            raise ValueError(f"recurrent slab shape {tuple(self.recurrent.shape)} != {expected_recurrent}")
        if tuple(self.convolution.shape) != expected_convolution:
            raise ValueError(f"convolution slab shape {tuple(self.convolution.shape)} != {expected_convolution}")

    @property
    def num_layers(self) -> int:
        return len(self.layer_ids)

    def layer_position(self, layer_idx: int) -> int:
        try:
            return self.layer_ids.index(layer_idx)
        except ValueError:
            raise KeyError(f"layer {layer_idx} is not one of this rank's KDA layers {self.layer_ids}") from None

    def batch_index(self, slot: int, layer_idx: int) -> int:
        self._check_slot(slot)
        return slot * self.num_layers + self.layer_position(layer_idx)

    def _check_slot(self, slot: int) -> None:
        if not 0 <= slot < self.num_slots:
            raise ValueError(f"slot {slot} out of range [0, {self.num_slots})")

    @classmethod
    def allocate(
        cls,
        mesh_device: ttnn.MeshDevice,
        geometry: KdaContractGeometry,
        *,
        layer_ids: tuple[int, ...],
        num_slots: int,
    ) -> "KdaStates":
        """Allocate both slabs, uninitialized. The recurrent slab keeps the ND contract form; the convolution slab is
        the interleaved row form (see the module docstring). Neither is ever reallocated: a trace capture bakes their
        addresses in."""
        batches = num_slots * len(layer_ids)
        recurrent = ttnn.allocate_tensor_on_device(
            ttnn.Shape([batches, *geometry.stored_recurrent_shape[1:]]),
            KDA_RECURRENT_DTYPE,
            ttnn.TILE_LAYOUT,
            mesh_device,
            nd_dram_memory_config(mesh_device, [1, 1, geometry.head_dim, KDA_RECURRENT_BAND_WIDTH]),
        )
        convolution = ttnn.allocate_tensor_on_device(
            ttnn.Shape([batches, *geometry.stored_convolution_shape[1:]]),
            KDA_CONVOLUTION_DTYPE,
            ttnn.ROW_MAJOR_LAYOUT,
            mesh_device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        states = cls(
            recurrent=recurrent,
            convolution=convolution,
            geometry=geometry,
            layer_ids=tuple(layer_ids),
            num_slots=num_slots,
        )
        states.validate_physical_layout()
        return states

    def validate_physical_layout(self) -> None:
        """The address table assumes these strides; refuse to be described otherwise."""
        recurrent_page = self.recurrent.buffer_aligned_page_size()
        if self.geometry.recurrent_segment_bytes % recurrent_page != 0:
            raise ValueError(
                f"recurrent slab page {recurrent_page} does not tile a {self.geometry.recurrent_segment_bytes}-byte segment"
            )
        convolution_page = self.convolution.buffer_aligned_page_size()
        if convolution_page != self.geometry.convolution_segment_bytes:
            raise ValueError(
                f"convolution slab page {convolution_page} != segment {self.geometry.convolution_segment_bytes} bytes; "
                "the interleaved row form only matches the contract when one row is one aligned page"
            )

    def load(self, layer_position, slot, start, end, record=None, *, chunk_size):
        """Gather a transient local entry and both pairs of bounds for a multi-update scan."""
        return ttnn.experimental.kda.load_state(
            self.recurrent,
            self.convolution,
            layer=layer_position,
            num_layers=self.num_layers,
            chunk_size=chunk_size,
            slot=slot,
            start=start,
            end=end,
            metadata=record,
            updates_per_token=self.geometry.updates_per_token,
            history_page_order=self.geometry.history_page_order,
        )

    def store(self, layer_position, slot, carry, taps, record=None):
        """Write only this chip's carry and convolution history. Inactive records are ignored."""
        ttnn.experimental.kda.store_state(
            self.recurrent,
            self.convolution,
            carry,
            taps,
            layer=layer_position,
            num_layers=self.num_layers,
            slot=slot,
            metadata=record,
            history_page_order=self.geometry.history_page_order,
        )

    def entry(self, slot: ttnn.Tensor, layer_idx: int) -> KdaState:
        """Layer ``layer_idx``'s carry at the device ``slot`` scalar, as ``ttKDA.forward`` state (SP > 1 only): this
        chip's ``H_store`` heads, which the layer's ops read and replace in place."""
        entry = {"index": slot, "scale": self.num_layers, "offset": self.layer_position(layer_idx)}
        return KdaState(recurrent=SlabEntry(self.recurrent, **entry), convolution=SlabEntry(self.convolution, **entry))

    def deallocate(self) -> None:
        ttnn.deallocate(self.recurrent)
        ttnn.deallocate(self.convolution)


# --- host-side decoding of raw segments (read-back through the address table) ---


def recurrent_segment_to_torch(raw: bytes, geometry: KdaContractGeometry) -> torch.Tensor:
    """16384 raw bytes of one V-band -> ``[D, 32]`` FP32, undoing the tile face order."""
    if len(raw) != geometry.recurrent_segment_bytes:
        raise ValueError(f"expected {geometry.recurrent_segment_bytes} bytes, got {len(raw)}")
    tiles = geometry.head_dim // _TILE
    values = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    # A 32x32 tile is stored as four 16x16 faces: (0,0), (0,1), (1,0), (1,1), each row-major.
    return values.reshape(tiles, 2, 2, _FACE, _FACE).permute(0, 1, 3, 2, 4).reshape(geometry.head_dim, _TILE)


def convolution_segment_to_torch(raw: bytes, geometry: KdaContractGeometry) -> torch.Tensor:
    """384 raw bytes of one rectangle -> ``[K-1, 64]`` BF16."""
    if len(raw) != geometry.convolution_segment_bytes:
        raise ValueError(f"expected {geometry.convolution_segment_bytes} bytes, got {len(raw)}")
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(
        geometry.conv_history, KDA_CONVOLUTION_PAGE_CHANNELS
    )


def assemble_recurrent(segments: Mapping[int, torch.Tensor], geometry: KdaContractGeometry) -> torch.Tensor:
    """Global segments -> ``[num_heads, K, V]`` in the layer's ``[k, v]`` orientation."""
    out = torch.zeros(geometry.num_heads, geometry.head_dim, geometry.value_dim, dtype=torch.float32)
    for segment, band_values in segments.items():
        tp_col, h_local, band = geometry.decompose_recurrent(segment)
        head = tp_col * geometry.local_heads + h_local
        start = band * KDA_RECURRENT_BAND_WIDTH
        out[head, :, start : start + KDA_RECURRENT_BAND_WIDTH] = band_values
    return out


def assemble_convolution(segments: Mapping[int, torch.Tensor], geometry: KdaContractGeometry) -> torch.Tensor:
    """Reconstruct the checkpoint's Q/K/V history, in branch then head order."""
    pages = geometry.branch_pages
    out = torch.zeros(
        geometry.conv_history, geometry.num_heads * sum(pages) * KDA_CONVOLUTION_PAGE_CHANNELS, dtype=torch.bfloat16
    )
    for segment, rectangle in segments.items():
        branch, tp_col, h_local, half = geometry.decompose_convolution(segment)
        head = tp_col * geometry.local_heads + h_local
        start = (sum(pages[:branch]) * geometry.num_heads + head * pages[branch] + half) * KDA_CONVOLUTION_PAGE_CHANNELS
        out[:, start : start + KDA_CONVOLUTION_PAGE_CHANNELS] = rectangle
    return out
