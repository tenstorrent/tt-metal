# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 pass-2 attention over pass-1 top-k rows and a sliding window.

Sparse dispatch addresses two tensors through one index list. Positions below
``active_kv_base`` select the layer's pass-1 KV. Higher positions select a
two-chunk workspace shared by successive layers and slots. Both sources use
the same row format, scaled FP8 or BF16.

A chunk starting at s writes once at s modulo chunk size. Its preceding history
is restored immediately before that offset, wrapping at the workspace boundary.
Each layer saves its last 128 rows before the workspace is reused.

Each query lists the window first and the injected top-k second. Sparse SDPA
stops at the first sentinel. For early queries, compact away window positions
before zero so that sentinels form a single tail. Causality bounds the number
of valid top-k entries there by W - 1, so only the first 2W columns need a
gather. Clamp padding queries to the last valid key to avoid reading stale KV.
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import loop_count
from models.demos.deepseek_v3_d_p.tt.mla.indexer import indexer_layer_is_reused
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

WINDOW_FORMATS = {"scaled_fp8": MlaKvCacheFormat.SCALED_FP8, "bf16": MlaKvCacheFormat.BF16_RM}


def window_kv_format(config) -> MlaKvCacheFormat:
    """The window's (and so the cache's) format, from ``config.loop_window_format``."""
    try:
        return WINDOW_FORMATS[config.loop_window_format]
    except KeyError as error:
        raise ValueError(
            f"loop_window_format must be one of {sorted(WINDOW_FORMATS)}, got {config.loop_window_format!r}"
        ) from error


def loop_pass2_layers(config) -> range:
    """The layers that run loop pass 2 (GLM-5.4 loop layers when the loop runs at least twice), else empty."""
    if loop_count(config) < 2:
        return range(0)
    return range(config.loop_first_layer, config.loop_last_layer + 1)


def pass1_index_set(config, layer: int) -> int:
    """Which of the loop's pass-1 top-k sets (the full layers of the loop, in layer order, as
    ``tt.loop_handoff`` sends them) pass-2 layer ``layer`` reuses: its pass-1 reuse group's (A5). ``config`` is the
    model config, whose ``indexer_types`` is pass 1's map (not G2's stage map, ``schedule.stage_indexer_types``)."""
    first, last = config.loop_first_layer, config.loop_last_layer
    if not first <= layer <= last:
        raise ValueError(f"layer {layer} is outside the loop {first}..{last}")
    if indexer_layer_is_reused(config, first):
        raise ValueError(f"the loop's first layer {first} must own an indexer: its group's set is not sent")
    return sum(not indexer_layer_is_reused(config, i) for i in range(first, layer + 1)) - 1


class TwoBankIndex:
    """Per-mesh constants and device math of pass 2's index list and workspace writes; pass-2 layers run serially and
    share it. Built once (outside any trace capture); every per-chunk input is read on device."""

    def __init__(
        self,
        mesh_device,
        *,
        active_kv_base: int,
        window: int,
        chunk_global: int,
        query_rows: int,
        topk: int,
        sp_axis: int,
        tp_sequence_sharded: bool,
    ):
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        sp, tp = mesh_device.shape[sp_axis], mesh_device.shape[1 - sp_axis]
        self.chunk_local = chunk_global // sp
        if chunk_global % (sp * 32) or self.chunk_local % query_rows:
            raise ValueError(f"chunk {chunk_global} must split into 32-row SP shards of whole query-row blocks")
        if active_kv_base < chunk_global or active_kv_base % chunk_global or window - 1 > chunk_global:
            raise ValueError(
                f"workspace base {active_kv_base} must be whole chunks and window {window} at most a chunk + 1"
            )
        self.mesh_device = mesh_device
        self._zero = ttnn.from_torch(
            torch.zeros(1, 1, 1, 1, dtype=torch.int32),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self.active_kv_base = active_kv_base
        self.window = window
        self.chunk_global = chunk_global
        self.width = window + topk  # index list width
        if self.width % 32:
            raise ValueError(f"index list width {self.width} must be a multiple of 32 for sparse_sdpa's k chunks")

        # Per chip: chip (s, t) holds row block [s, t] of a [sp, tp, ...] host tensor.
        dims = [None, None]
        dims[sp_axis], dims[1 - sp_axis] = 0, 1
        mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims))

        def per_chip(host, dtype, layout):
            return ttnn.from_torch(
                host.to(torch.float32 if dtype == ttnn.float32 else torch.int32),
                device=mesh_device,
                dtype=dtype,
                layout=layout,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        # Query row r of chip (s, t) is SP-shard row i = t * query_rows + r (TP-sequence-sharded queries) or r.
        s_idx = torch.arange(sp).view(sp, 1, 1, 1)
        t_idx = (
            torch.arange(tp).view(1, tp, 1, 1) if tp_sequence_sharded else torch.zeros(1, tp, 1, 1, dtype=torch.int64)
        )
        # Two per-chip constants instead of three expanded [rows,width] coordinate grids.
        offsets = torch.cat(
            (s_idx.expand(sp, tp, 1, 1) * self.chunk_local, t_idx.expand(sp, tp, 1, 1) * query_rows), dim=-1
        )
        self._offsets = per_chip(offsets, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self.writer_metadata = None
        # Source of the compacting gather: [window ids | top-k | sentinel column], ids written per chunk.
        source = torch.zeros(sp, tp, query_rows, self.width + 1, dtype=torch.int64)
        source[..., -1] = -1  # 0xFFFFFFFF through int32
        self._source = per_chip(source, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self._perm = None  # the current chunk's compacting permutation (start_chunk), its first compacted columns
        # Columns the compaction can change (see the module docstring): the rest of a row is a copy.
        self.compacted = min(self.width, 2 * self.window)
        self._joint = None  # (pass-1 top-k set number, index list) held for the set's other pass-2 layers

    def start_chunk(self, chunk_start: ttnn.Tensor, chunk_end: ttnn.Tensor):
        """Prepare the workspace write extent and window once for this chunk, including on trace replay."""
        if self._joint is not None:
            ttnn.deallocate(self._joint[1])
            self._joint = None
        self._perm, start, end = ttnn.experimental.prepare_two_bank_window(
            chunk_start,
            chunk_end,
            self._offsets,
            self._source,
            chunk=self.chunk_global,
            local=self.chunk_local,
            base=self.active_kv_base,
            window=self.window,
        )
        self.writer_metadata = [self._zero, start, end]
        return self.writer_metadata

    def joint_for(self, index_set: int, topk_indices: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
        """The chunk's index list for pass-1 top-k set number ``index_set`` (``pass1_index_set``), whose indices are
        ``topk_indices``, and whether it was built now: the held one when it was built for this set since
        ``start_chunk``, else ``joint_list`` (held, the previous one freed). Keyed by the set's number, not its buffer:
        a set's contents change per chunk (``start_chunk`` drops the held list), and a buffer freed within a chunk can
        come back as another set's."""
        if self._joint is None or self._joint[0] != index_set:
            if self._joint is not None:
                ttnn.deallocate(self._joint[1])
            self._joint = (index_set, self.joint_list(topk_indices))
            return self._joint[1], True
        return self._joint[1], False

    def joint_list(self, topk_indices: ttnn.Tensor) -> ttnn.Tensor:
        """The chunk's index list for one pass-1 top-k set ``[1, 1, query_rows, top-k]``: ``[window ids | top-k]``
        compacted (see the module docstring), after ``start_chunk`` for the chunk. A new tensor."""
        if self._perm is None:
            raise ValueError("joint_list needs the chunk's window: call start_chunk first")
        rows = self._source.shape[2]
        ttnn.experimental.slice_write(
            topk_indices, self._source, start=[0, 0, 0, self.window], end=[1, 1, rows, self.width], step=[1, 1, 1, 1]
        )
        joint = ttnn.slice(self._source, [0, 0, 0, 0], [1, 1, rows, self.width])
        compacted = ttnn.gather(self._source, -1, self._perm)
        ttnn.experimental.slice_write(
            compacted, joint, start=[0, 0, 0, 0], end=[1, 1, rows, self.compacted], step=[1, 1, 1, 1]
        )
        ttnn.deallocate(compacted)
        return joint
