# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 loop layer attention: ttMLA plus loop pass 2's two-bank attention (A2-A6, ``tt.glm54.two_bank_index``).

Pass 2 uses pass 1's physical top-k plan for bank A. One window plan per chunk fills
a separate tail of the same compact buffer. Standalone callers without a physical plan
use a joint plan over the cache and workspace.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import ttnn
from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import TwoBankIndex, window_kv_format
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import (
    PresendStep,
    SparseKvDispatchPart,
    SparseKvDispatchPlan,
)
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache


def handoff_split():
    """A pre-send of no rows: attention keeps the split grid it has when the next layer runs on the same mesh, so
    split-K reductions stay bit-identical where a stage or visit ends. The next one sends its own bank A."""


@dataclass(frozen=True)
class _HistoryPrefetch:
    save_and_restore: Callable
    send: Callable | None

    def __call__(self) -> None:
        # Both fabric users run in order on the same communication sub-device.
        self.save_and_restore()
        if self.send is not None:
            self.send()


@dataclass
class BankA:
    """One pass-2 consumer. The producer and consumer share this record for one forward only."""

    plan: SparseKvDispatchPlan
    cache_layer_idx: int
    parity: int | None
    sent: bool = False

    def presend(self, mla, kvpe_cache, cache_user_id, metadata):
        storage = kvpe_cache.storage
        output = mla._pass2_buffer(self.parity)
        batch = mla._cache_batch_idx(cache_user_id, self.cache_layer_idx)
        slot = mla._sparse_dispatch_slot_kwargs(storage, batch, metadata)

        def send():
            # Pass 1 has finished writing even the current chunk. PREFIX alone would omit it.
            mla._kv_send(storage, output, self.plan, SparseKvDispatchPart.ALL, slot)
            self.sent = True

        return send


@dataclass(frozen=True)
class Pass2Attention:
    """Pass-2 call with the schedule information needed before the Q and KV stems split."""

    mla: TtGlm54LoopMLA
    index_set: int
    window_prepared: bool = False
    visit_start: bool = False
    visit_end: bool = False
    prepare_next: bool = False
    bank_a: BankA | None = None

    def __call__(self, **kwargs):
        return self.mla.pass2_attention(
            index_set=self.index_set,
            window_prepared=self.window_prepared,
            visit_start=self.visit_start,
            visit_end=self.visit_end,
            prepare_next=self.prepare_next,
            bank_a=self.bank_a,
            **kwargs,
        )

    def prepare_overlap(self, indices, metadata, next_step, cache_layer_idx):
        if not self.mla._pass2_presends(next_step, cache_layer_idx):
            return None
        # Window restore and index/plan construction need the unsplit mesh. The plan addresses
        # KV rows but does not read them, so the workspace write can run later on dispatch cores.
        chunk = self.mla._prepare_window(
            indices, metadata, self.window_prepared, self.bank_a, visit_start=self.visit_start
        )
        plan = self.mla._joint_dispatch_plan(self.index_set, indices, self.bank_a)
        # Both parities are used on a pre-send. Allocate them on first use before loading
        # the split grid, without consuming the previous layer's pre-send record here.
        self.mla._pass2_buffer(None)
        self.mla._pass2_buffer(0)
        return (chunk, plan), lambda fields: self.mla._write_pass2(fields, chunk, self.mla._dispatch_cores)


class TtGlm54LoopMLA(ttMLA):
    """A GLM-5.4 loop layer's MLA on a stage that runs loop pass 2 (one rank, or G2)."""

    def __init__(self, *args, get_sliding_window_cache: Callable[[TtGlm54LoopMLA], SlidingWindowCache], **kwargs):
        super().__init__(*args, **kwargs)
        self._dispatch_plan_slot = ("glm54", self.layer_idx)
        self._two_bank = self._build_two_bank_index()
        self._sliding_window_cache = get_sliding_window_cache(self)
        if self._sliding_window_cache.overlap:
            self._history_manager = self._dispatch.history_prefetch_manager()

    def _pass2_distinct_rows(self) -> int:
        """Each pass-2 query can select its window in addition to the pass-1 top-k."""
        _, _, query_rows, topk = self.indexer_indices_shape()
        return query_rows * (int(self.config.loop_window_size) + topk)

    def _sparse_kv_gather_rows(self) -> int:
        """ttMLA's rows, and pass 2's compact buffer (window ids beside the top-k), which the dense buffer holds as one
        of pass 2's two parities (_pass2_buffer)."""
        pass2_rows = self._pass2_distinct_rows()
        slab = self.active_seq_len
        return min(self.max_seq_len, max(super()._sparse_kv_gather_rows(), -(-pass2_rows // slab) * slab))

    def _build_two_bank_index(self):
        """Pass 2's index math (two_bank_index.py), shared with the mesh's other pass-2 layers, and its workspace placement."""
        if not (self._has_indexer and self.is_chunked and not self.kv_only):
            raise ValueError(f"loop pass-2 layer {self.layer_idx} must be a chunked, non-kv-only sparse layer")
        if self._dispatch is None:
            raise ValueError(
                "loop pass 2 needs the sparse KV dispatch (its keys reach attention through it); this mesh or cache "
                "does not support it (sparse_kv_dispatch_supported)"
            )
        window_format = window_kv_format(self.config)
        if window_format != self.sparse_kv_cache_format:
            raise ValueError(
                f"two-bank dispatch requires window format {window_format} must equal the cache format "
                f"{self.sparse_kv_cache_format}"
            )
        # Every window format is row-major, so the block's pad-zero after pass 2 (zero_pad_and_ack) writes nothing:
        # pass 2 never touches the slot's pass-1 rows.
        assert self.sparse_kv_cache_format.storage_layout == ttnn.ROW_MAJOR_LAYOUT
        _, _, query_rows, topk = self.indexer_indices_shape()
        window = int(self.config.loop_window_size)
        self._pass2_dispatch_geometry = dict(
            self._dispatch_geometry,
            distinct_rows=self._pass2_distinct_rows(),
            max_rows=self.max_seq_len + 2 * self.active_seq_len,
        )
        geometry = dict(
            active_kv_base=self.max_seq_len,
            window=window,
            chunk_global=self.active_seq_len,
            query_rows=query_rows,
            topk=topk,
            sp_axis=self.sp_axis,
            tp_sequence_sharded=self._needs_head_to_seq_reshard,
        )
        key = ("glm54_two_bank", *sorted(geometry.items()))
        return self.tt_ccl.get_layer_shared(key, lambda: TwoBankIndex(self.mesh_device, **geometry))

    def _pass2_plan(self, joint):
        return self._dispatch.plan(
            joint,
            stripe_chunk=self._dispatch_stripe_chunk,
            max_rows=self._pass2_dispatch_geometry["max_rows"],
            chunk_start=self.max_seq_len,
            chunk_start_tensor=None,
        )

    def _kv_send(self, storage, output, plan, part, slot):
        # Only the standalone joint plan spans both sources. A window alone can also
        # exceed the physical cache when the cache holds a single chunk.
        if plan.max_rows == self._pass2_dispatch_geometry["max_rows"]:
            slot = dict(slot, workspace=self._sliding_window_cache.active_kv)
        return super()._kv_send(storage, output, plan, part, slot)

    def _beside_prefetch(self, prefetch, attention):
        if isinstance(prefetch, _HistoryPrefetch) and prefetch.send is None:
            with self._sub_device_manager(self._history_manager):
                out = attention()
                prefetch()
                return out
        return super()._beside_prefetch(prefetch, attention)

    @property
    def _splits_beside_attention(self) -> bool:
        return self._dispatch_own_layer or self._dispatch_next_layer or self._remote_shared_successor

    def _plan_window(self, rows):
        # Bank A keeps its original compact addresses. Place the window after its maximum extent.
        offset = min(self.max_seq_len, self._dispatch_geometry["distinct_rows"])
        window_rows = min(2 * self.active_seq_len, rows.shape[2] * rows.shape[3])
        assert offset + window_rows <= min(
            self._pass2_dispatch_geometry["distinct_rows"], self._pass2_dispatch_geometry["max_rows"]
        )
        return self._dispatch.build(
            "glm54_window", rows, self._dispatch_stripe_chunk, 2 * self.active_seq_len, compact_offset=offset
        )

    def _prepare_window(self, indices, metadata, window_prepared, bank_a=None, *, visit_start=False, host_bounds=None):
        expected_shape = self.indexer_indices_shape()
        if tuple(indices.shape) != expected_shape:
            raise ValueError(f"pass-2 attention needs this chip's top-k {expected_shape}, got {tuple(indices.shape)}")
        local_layer = self.layer_idx - self.config.loop_first_layer
        # Each visit of a split loop starts a chunk: the stage may have run another chunk since its last visit.
        chunk = self._two_bank.chunk_for(
            metadata,
            first=visit_start or local_layer == 0,
            host_bounds=host_bounds,
            plan_window=self._plan_window if bank_a is not None else None,
        )
        if not window_prepared:
            self._sliding_window_cache.restore(chunk.metadata, local_layer)
        return chunk

    def _joint_dispatch_plan(self, index_set, indices, bank_a):
        joint, built = self._two_bank.joint_for(index_set, indices)
        if bank_a is not None:
            return bank_a.plan, joint
        # Standalone callers can supply top-k without a saved physical plan.
        # Rebuilding overwrites the same buffer. Invalidate the address-keyed plan and pre-send record.
        if built:
            self._dispatch.invalidate()
        plan = self._pass2_plan(joint)
        return plan, plan.compact_indices

    def _write_pass2(self, tt_kvpe, chunk, cores=None):
        self._sliding_window_cache.write(tt_kvpe, chunk.writer, self.tp_shard_kv_axis, sub_core_grids=cores)
        for value in tt_kvpe if isinstance(tt_kvpe, tuple) else (tt_kvpe,):
            ttnn.deallocate(value)

    def pass2_attention(
        self,
        *,
        tt_q,
        tt_kvpe,
        indices,
        index_set: int,
        kvpe_cache,
        kv_actual_isl,
        cache_layer_idx,
        cache_user_id,
        seq_len_local,
        actual_end=None,
        metadata=None,
        injected=False,
        next_step=None,
        dispatch=None,
        window_prepared: bool = False,
        visit_start: bool = False,
        visit_end: bool = False,
        prepare_next: bool = False,
        bank_a: BankA | None = None,
        **_,
    ):
        """Fill one compact buffer from pass-1 KV and this layer's window, then run one sparse SDPA."""
        local_layer = self.layer_idx - self.config.loop_first_layer
        if dispatch is None:
            if not injected:
                raise ValueError("loop pass 2 runs no indexer: inject the pass-1 group's top-k (indexer_indices)")
            host_bounds = None
            if metadata is None:
                start = kv_actual_isl or 0
                end = start + seq_len_local * self.sp_factor if actual_end is None else actual_end
                if not 0 <= start < end <= start + self._two_bank.chunk_global:
                    raise ValueError(f"invalid pass-2 chunk [{start}, {end})")
                host_bounds = (cache_user_id, start, end)
            chunk = self._prepare_window(
                indices, metadata, window_prepared, bank_a, visit_start=visit_start, host_bounds=host_bounds
            )
            self._write_pass2(tt_kvpe, chunk)
            plan, compact_indices = self._joint_dispatch_plan(index_set, indices, bank_a)
        else:
            chunk, (plan, compact_indices) = dispatch
        metadata = chunk.metadata
        storage = kvpe_cache.storage
        if bank_a is None:
            entry = self._dispatch.prefetched.pop(self.layer_idx, None)
            prefetched = entry is not None and entry[0] is plan
            parity = entry[1] if prefetched else None
        else:
            assert bank_a.cache_layer_idx == cache_layer_idx
            parity, prefetched = bank_a.parity, bank_a.sent
        compact = self._pass2_buffer(parity)
        if bank_a is None or not prefetched:
            batch = self._cache_batch_idx(cache_user_id, cache_layer_idx)
            part = SparseKvDispatchPart.REST if prefetched else SparseKvDispatchPart.ALL
            self._kv_send(storage, compact, plan, part, self._sparse_dispatch_slot_kwargs(storage, batch, metadata))
        if bank_a is not None:
            self._kv_send(
                self._sliding_window_cache.active_kv,
                compact,
                chunk.window_plan,
                SparseKvDispatchPart.REST,
                {"batch_index": 0},
            )
        prefetch = self._pass2_presend(
            next_step,
            plan,
            parity,
            kvpe_cache=kvpe_cache,
            cache_user_id=cache_user_id,
            cache_layer_idx=cache_layer_idx,
            metadata=metadata,
        )
        # The visit that continues this pass-2 run is on another stage, or later on this one. Keep the unsplit loop's
        # attention grid at the cut (split-K reduction order depends on it) without sending that visit any rows.
        if visit_end and self._dispatch.presend and self._splits_beside_attention:
            prefetch = handoff_split
        # Only a scheduled successor can consume a prepared workspace. The first restore, the loop's last save and
        # standalone calls stay serial. A visit saves its last layer and leaves the restore to the next visit.
        overlap = (prepare_next or visit_end) and self._sliding_window_cache.overlap
        if overlap:
            prefetch = _HistoryPrefetch(
                lambda: self._sliding_window_cache.save(metadata, local_layer, prepare_next=prepare_next), prefetch
            )
        out = self._finish_sparse_chunked_attn(
            tt_q=tt_q,
            kvpe_dev=MlaKvCache(format=kvpe_cache.format, storage=compact, geometry=kvpe_cache.geometry),
            indices=compact_indices,
            kvpe_cache=kvpe_cache,
            seq_len_local=seq_len_local,
            compact=True,
            prefetch=prefetch,
        )
        if not overlap:
            self._sliding_window_cache.save(metadata, local_layer, prepare_next=prepare_next)
        return out

    def _pass2_buffer(self, parity):
        """The compact buffer pass 2 reads or fills at ``parity``: None, the idle dense gather buffer (which holds pass
        2's compact buffer: _sparse_kv_gather_rows); 0, a compact buffer at pass 2's geometry, which a layer's pre-send
        fills while that layer reads the dense one (consecutive layers of a top-k set alternate the two)."""
        needed = min(self._pass2_dispatch_geometry["distinct_rows"], self._pass2_dispatch_geometry["max_rows"])
        if self.max_seq_len < needed:
            # Short contexts need two virtual-sized buffers. On G2 the
            # physical gather buffer would otherwise be allocated and idle.
            return self._dispatch.compact_buffer(
                1 if parity is None else parity, self._sliding_window_cache.active_kv, **self._pass2_dispatch_geometry
            )
        dense = self._sparse_kv_gather_buffer
        if parity is None:
            assert dense.shape[2] >= needed, f"{dense.shape[2]} gather rows, pass 2 needs {needed}"
            return dense
        return self._dispatch.compact_buffer(parity, dense, **self._pass2_dispatch_geometry)

    def _pass2_presends(self, next_step, cache_layer_idx):
        if isinstance(next_step, BankA):
            return (
                self._dispatch.presend
                and (self._dispatch_own_layer or self._dispatch_next_layer)
                and next_step.cache_layer_idx == cache_layer_idx + 1
            )
        # Pass 2 follows the injected top-k sets, which can differ from the stage's indexer map.
        return (
            isinstance(next_step, PresendStep)
            and next_step.layer_offset == 1
            and next_step.indices is None
            and self._dispatch.presend
            and self.layer_num is not None
            and cache_layer_idx + 1 < self.layer_num
        )

    def _pass2_presend(self, next_step, plan, parity, *, kvpe_cache, cache_user_id, cache_layer_idx, metadata):
        """Send the next physical plan, or the current joint plan's prefix for standalone top-k reuse."""
        if not self._pass2_presends(next_step, cache_layer_idx):
            return None
        if isinstance(next_step, BankA):
            assert next_step.parity != parity
            return next_step.presend(self, kvpe_cache, cache_user_id, metadata)
        target_layer_idx = cache_layer_idx + 1
        other = self._other_dispatch_parity(parity)
        self._dispatch.prefetched[self.layer_idx + 1] = (plan, other)
        storage = kvpe_cache.storage
        output = self._pass2_buffer(other)
        slot = self._sparse_dispatch_slot_kwargs(
            storage, self._cache_batch_idx(cache_user_id, target_layer_idx), metadata
        )
        return lambda: self._kv_send(storage, output, plan, SparseKvDispatchPart.PREFIX, slot)
