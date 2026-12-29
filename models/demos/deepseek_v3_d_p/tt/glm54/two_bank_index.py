# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 pass-2 attention over pass-1 top-k rows and a sliding window.

Pass 2 dispatches pass-1 KV and window rows with separate plans into disjoint
regions of one compact buffer. Window positions start at zero in the workspace.
The merged list contains compact buffer indices for both sources.

Standalone calls without a bank-A plan use one joint plan. Positions below
``active_kv_base`` select pass-1 KV and higher positions select the two-chunk
workspace. Both sources use the same row format, scaled FP8 or BF16.

A chunk starting at s writes once at s modulo chunk size. Its preceding history
is restored immediately before that offset, wrapping at the workspace boundary.
Each layer saves its last 128 rows before the workspace is reused.

Each query lists the window first and the injected top-k second. Sparse SDPA
stops at the first sentinel. For early queries, compact away window positions
before zero so that sentinels form a single tail. Causality bounds the number
of valid top-k entries there by W - 1, so only the first 2W columns need
compaction. Clamp padding queries to the last valid key to avoid reading stale KV.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import loop_count
from models.demos.deepseek_v3_d_p.tt.mla.indexer import indexer_layer_is_reused
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SparseKvDispatchPlan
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


class _Chunk(NamedTuple):
    metadata: tuple[ttnn.Tensor, ...]
    writer: tuple[ttnn.Tensor, ...]
    window_rows: ttnn.Tensor
    host_bounds: tuple[int, int, int] | None
    window_plan: SparseKvDispatchPlan | None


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
        if window != 128 or not 128 <= topk <= 8192 or topk % 32:
            raise ValueError(f"expected a 128-row window and 32-aligned top-k in [128,8192], got {window}, {topk}")
        if sp_axis not in (0, 1) or query_rows <= 0 or chunk_global < window:
            raise ValueError(f"invalid SP axis {sp_axis}, query rows {query_rows} or chunk size {chunk_global}")
        sp, tp = mesh_device.shape[sp_axis], mesh_device.shape[1 - sp_axis]
        self.chunk_local = chunk_global // sp
        if chunk_global % (sp * 32) or query_rows * (tp if tp_sequence_sharded else 1) != self.chunk_local:
            raise ValueError(f"query rows {query_rows} must cover one 32-aligned SP shard of chunk {chunk_global}")
        if active_kv_base < chunk_global or active_kv_base % chunk_global:
            raise ValueError(f"workspace base {active_kv_base} must be a positive multiple of {chunk_global}")
        self.mesh_device = mesh_device
        self.active_kv_base = active_kv_base
        self.chunk_global = chunk_global
        self.query_rows = query_rows
        self.topk = topk
        self._zero = self._scalar(0)

        # One SP block offset and one query-row offset per chip.
        offsets = torch.zeros(sp, tp, 1, 2, dtype=torch.int32)
        offsets[:, :, 0, 0] = torch.arange(sp)[:, None] * self.chunk_local
        if tp_sequence_sharded:
            offsets[:, :, 0, 1] = torch.arange(tp) * query_rows
        self._offsets = ttnn.from_torch(
            offsets,
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(sp_axis, 1 - sp_axis)
            ),
        )

        # Pass-2 layers execute serially. Allocate once so eager launches and captured traces
        # write the same buffers for every chunk and every group.
        def empty(rows, width):
            return ttnn.empty(
                (1, 1, rows, width),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self._window_outputs = (empty(query_rows, window), empty(1, 1), empty(1, 1))
        self._joint_buffer = empty(query_rows, window + topk)
        self._chunk: _Chunk | None = None
        self._joint = None

    def _scalar(self, value: int):
        return ttnn.from_torch(
            torch.tensor([[[[value]]]], dtype=torch.int32),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

    def start_chunk(self, metadata, *, host_bounds=None, plan_window=None) -> _Chunk:
        """The first pass-2 layer uploads eager bounds or borrows the trace's three persistent scalars."""
        self._chunk = None
        self.drop_joint()
        if metadata is None:
            metadata = tuple(self._scalar(v) for v in host_bounds)
        else:
            metadata = tuple(metadata[:3])
        rows, start, end = ttnn.experimental.prepare_two_bank_window(
            metadata[1],
            metadata[2],
            self._offsets,
            rows=self.query_rows,
            chunk=self.chunk_global,
            local=self.chunk_local,
            base=self.active_kv_base if plan_window is None else 0,
            output_tensors=self._window_outputs,
        )
        plan = plan_window(rows) if plan_window is not None else None
        self._chunk = _Chunk(
            metadata, (self._zero, start, end), rows if plan is None else plan.compact_indices, host_bounds, plan
        )
        return self._chunk

    def chunk_for(self, metadata, *, first: bool, host_bounds=None, plan_window=None) -> _Chunk:
        if first:
            return self.start_chunk(metadata, host_bounds=host_bounds, plan_window=plan_window)
        chunk = self._chunk
        if chunk is None:
            raise ValueError("pass 2 needs the first layer to prepare the window")
        if (plan_window is None) != (chunk.window_plan is None):
            raise ValueError("pass-2 dispatch layout changed within a chunk")
        # Compare device inputs by identity. Replay updates their contents in place.
        if host_bounds != chunk.host_bounds or (
            host_bounds is None and any(prev is not metadata[i] for i, prev in enumerate(chunk.metadata))
        ):
            raise ValueError("pass-2 metadata changed since the first layer prepared the window")
        return chunk

    def drop_joint(self):
        """Forget the current top-k set. Its storage stays allocated."""
        self._joint = None

    def joint_for(self, index_set: int, topk_indices: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
        """Rebuild once per set. A new set may occupy the same input buffer as the previous one."""
        if self._joint is not None and self._joint[0] == index_set:
            return self._joint[1], False
        if self._chunk is None:
            raise ValueError("joint_for needs the first layer to prepare the window")
        self.drop_joint()
        joint = ttnn.experimental.build_two_bank_indices(
            self._chunk.window_rows, topk_indices, output_tensor=self._joint_buffer
        )
        self._joint = (index_set, joint)
        return joint, True
