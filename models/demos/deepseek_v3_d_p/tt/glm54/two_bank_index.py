# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 pass-2 attention over pass-1 top-k rows and a sliding window.

Sparse dispatch addresses two tensors through one index list. Positions below
``active_kv_base`` select the layer's pass-1 KV. Higher positions select a
two-chunk workspace shared by successive layers and slots. Both sources use
the same row format, scaled FP8 or BF16.

A chunk starting at s writes once at s modulo chunk size. Its preceding history
is restored immediately before that offset, wrapping at the workspace boundary.
Each layer saves its last LOOP_WINDOW_ROWS rows before the workspace is reused.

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
        self.period = 2 * chunk_global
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
        r_idx = torch.arange(query_rows).view(1, 1, query_rows, 1)
        shape = (sp, tp, query_rows, self.width)
        # fp32 is exact for every value here (< 2**24); see start_chunk.
        self._shard_base = per_chip((s_idx * self.chunk_local).expand(shape), ttnn.float32, ttnn.TILE_LAYOUT)
        self._shard_row = per_chip((t_idx * query_rows + r_idx).expand(shape), ttnn.float32, ttnn.TILE_LAYOUT)
        self._column = per_chip(
            torch.arange(self.width).view(1, 1, 1, -1).expand(shape), ttnn.float32, ttnn.TILE_LAYOUT
        )
        # Source of the compacting gather: [window ids | top-k | sentinel column], ids written per chunk.
        source = torch.zeros(sp, tp, query_rows, self.width + 1, dtype=torch.int64)
        source[..., -1] = -1  # 0xFFFFFFFF through int32
        self._source = per_chip(source, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self._perm = None  # the current chunk's compacting permutation (start_chunk), its first compacted columns
        # Columns the compaction can change (see the module docstring): the rest of a row is a copy.
        self.compacted = min(self.width, 2 * self.window)
        self._joint = None  # (pass-1 top-k set number, index list) held for the set's other pass-2 layers

    def active_kv_metadata(self, metadata):
        """One batch-zero write, with the original rotation and valid extent."""
        start = _scalar_f32(metadata[1])
        a = ttnn.subtract(start, _floor_mul(start, self.chunk_global, 16.0))
        end = ttnn.add(a, ttnn.subtract(_scalar_f32(metadata[2]), start))
        return [self._zero, _scalar_u32(a), _scalar_u32(end)]

    def start_chunk(self, chunk_start: ttnn.Tensor, chunk_end: ttnn.Tensor) -> None:
        """The chunk's window part of every index list, shared by all pass-2 layers and top-k sets of the chunk (it
        depends only on the start and end): the window row ids (written into the gather source) and the compacting
        permutation. Index lists of the chunk (``joint_list``) are valid only after this call for the chunk, and the
        held one (``joint_for``) is dropped here.

        An index list is ``[1, 1, query_rows, W + top-k]`` uint32: workspace ids of each query row's window, then its
        pass-1 top-k, compacted for rows before position W - 1. ``chunk_start`` is the chunk's start as a
        ``[1, 1, 1, 1]`` uint32 device tensor (metadata[1]) and ``chunk_end`` its end (metadata[2]); everything derived
        from them is computed here on device, in float32, exact below 2**24 (floors are taken half a step above an
        integer quotient).

        Per query row (chip s, shard row i) and column c (window slot j = c):
            sigma_s = start mod chunk; S, off = the boundary chip's block base and the start's offset in it
            a = i + off [s's block base == S]  (mod chunk_local)      -- the row's position in its block
            o = (s * chunk_local + a - sigma_s) mod chunk              -- its position p minus start
            q = min(start + o - (W - 1) + j, end - 1)                 -- window slot j's position; padding rows
                                                                         (p >= end) read only rows this chunk wrote,
                                                                         so they do not depend on earlier requests
            id = active_kv_base + ((q - start + sigma_s) mod (2 * chunk))
            perm = min(c + max(0, W - 1 - start - o), W + top-k)      -- slide rows with p < W - 1 left
        """
        L, W, chunk = self.chunk_local, self.window, self.chunk_global
        start = _scalar_f32(chunk_start)  # [1, 1, 1, 1]
        sigma_s = ttnn.subtract(start, _floor_mul(start, chunk, 16.0))  # starts are 32-aligned
        block_s = _floor_mul(sigma_s, L, 16.0)
        off = ttnn.subtract(sigma_s, block_s)
        a = ttnn.add(self._shard_row, ttnn.multiply(ttnn.eq(self._shard_base, block_s), off))
        a = _wrap_above(a, L)
        o = _wrap_below(ttnn.subtract(ttnn.add(self._shard_base, a), sigma_s), chunk)
        q = ttnn.add(ttnn.add(start, ttnn.subtract(o, float(W - 1))), self._column)
        q = ttnn.minimum(q, ttnn.subtract(_scalar_f32(chunk_end), 1.0))
        q = ttnn.relu(q)  # slots before position 0 are compacted away below; keep their arithmetic in range
        # The current chunk fits without wrapping. Only its preceding
        # history can cross row zero. Keep all arithmetic exact in fp32.
        relative = ttnn.subtract(q, ttnn.subtract(start, sigma_s))
        ids = ttnn.add(_wrap_below(relative, self.period), float(self.active_kv_base))
        shift = ttnn.relu(ttnn.subtract(ttnn.rsub(o, float(W - 1)), start))
        perm = ttnn.minimum(ttnn.add(self._column, shift), float(self.width))

        def to_rm_u32(x, cols):
            x = ttnn.slice(x, [0, 0, 0, 0], [1, 1, x.shape[2], cols]) if cols != x.shape[3] else x
            return ttnn.to_layout(ttnn.typecast(x, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)

        rows = self._source.shape[2]
        ttnn.experimental.slice_write(
            to_rm_u32(ids, W), self._source, start=[0, 0, 0, 0], end=[1, 1, rows, W], step=[1, 1, 1, 1]
        )
        # Held until the next chunk's call: every joint_list of this chunk gathers through it.
        if self._joint is not None:
            ttnn.deallocate(self._joint[1])
            self._joint = None
        if self._perm is not None:
            ttnn.deallocate(self._perm)
        self._perm = to_rm_u32(perm, self.compacted)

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


def _scalar_f32(t: ttnn.Tensor) -> ttnn.Tensor:
    return ttnn.typecast(ttnn.to_layout(t, ttnn.TILE_LAYOUT), ttnn.float32)


def _scalar_u32(t: ttnn.Tensor) -> ttnn.Tensor:
    """A [1, 1, 1, 1] fp32 TILE value as the 1-element uint32 ROW_MAJOR tensor the chunked ops read."""
    return ttnn.to_layout(ttnn.typecast(t, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)


def _floor_mul(x, step, nudge):
    """step * floor(x / step) for integer-valued x; nudge is below the distance from x to the next multiple."""
    return ttnn.multiply(ttnn.floor(ttnn.multiply(ttnn.add(x, nudge), 1.0 / step)), float(step))


def _wrap_below(x, bound):  # x + bound where x < 0
    return ttnn.add(x, ttnn.multiply(ttnn.lt(x, 0.0), float(bound)))


def _wrap_above(x, bound):  # x - bound where x >= bound
    return ttnn.subtract(x, ttnn.multiply(ttnn.ge(x, float(bound)), float(bound)))
