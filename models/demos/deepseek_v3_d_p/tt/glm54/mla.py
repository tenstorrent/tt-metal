# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 loop layer attention: ttMLA plus loop pass 2's two-bank attention (A2-A6, ``tt.glm54.two_bank_index``).

A loop layer runs pass 1 as a GLM-5.3 layer (``forward``) and pass 2 with the same weights
(``forward(..., indexer_indices=<set>, attention=Pass2Attention(mla, index_set=<its number>))``):
attention over the pass-1 KVPE in its cache slot at the injected pass-1 top-k plus this pass's own KVPE in a
``config.loop_window_size`` window. The planner addresses the shared workspace immediately
after the physical pass-1 cache.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import ttnn
from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import TwoBankIndex, window_kv_format
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import PresendStep, SparseKvDispatchPart
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache


@dataclass(frozen=True)
class _HistoryPrefetch:
    save_and_restore: Callable
    prefix: Callable | None

    def __call__(self) -> None:
        # Both fabric users run in order on the same communication sub-device.
        self.save_and_restore()
        if self.prefix is not None:
            self.prefix()


@dataclass(frozen=True)
class Pass2Attention:
    """Pass-2 call with the schedule information needed before the Q and KV stems split."""

    mla: TtGlm54LoopMLA
    index_set: int
    window_prepared: bool = False
    prepare_next: bool = False

    def __call__(self, **kwargs):
        return self.mla.pass2_attention(
            index_set=self.index_set, window_prepared=self.window_prepared, prepare_next=self.prepare_next, **kwargs
        )

    def prepare_overlap(self, indices, metadata, next_step, cache_layer_idx):
        if not self.mla._pass2_presends(next_step, cache_layer_idx):
            return None
        # Window restore and index/plan construction need the unsplit mesh. The plan addresses
        # KV rows but does not read them, so the workspace write can run later on dispatch cores.
        chunk = self.mla._prepare_window(indices, metadata, self.window_prepared)
        plan = self.mla._joint_dispatch_plan(self.index_set, indices)
        # Both parities are used on a pre-send. Allocate them on first use before loading
        # the split grid, without consuming the previous layer's pre-send record here.
        self.mla._pass2_buffer(None)
        self.mla._pass2_buffer(0)
        return (chunk, plan), lambda fields: self.mla._write_pass2(fields, chunk, self.mla._dispatch_cores)


class TtGlm54LoopMLA(ttMLA):
    """A GLM-5.4 loop layer's MLA on a stage that runs loop pass 2 (one rank, or G2)."""

    def __init__(self, *args, get_sliding_window_cache: Callable[[TtGlm54LoopMLA], SlidingWindowCache], **kwargs):
        super().__init__(*args, **kwargs)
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
        # Pass 2 runs no full layer, so the dense gather buffer is idle while it runs and holds one of its two compact
        # buffers (as GLM-5.3's shared layers do, _dispatch_parity). Safe because the layers use the buffer serially
        # (pass 1 is done before pass 2 writes it) and pass2_attention calls self._dispatch.invalidate() whenever it
        # builds an index list, which the loop's first pass-2 layer always does (start_chunk drops the held one): that
        # drops any pre-send record a pass-1 layer left for a buffer pass 2 is about to overwrite.
        # Only the pass-1 prefix is ready for the previous layer to pre-send.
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
        # Pass 1 on SC1 still uses the physical cache alone.
        if plan.max_rows > self.max_seq_len:
            slot = dict(slot, workspace=self._sliding_window_cache.active_kv)
        return super()._kv_send(storage, output, plan, part, slot)

    def _beside_prefetch(self, prefetch, attention):
        if isinstance(prefetch, _HistoryPrefetch) and prefetch.prefix is None:
            with self._sub_device_manager(self._history_manager):
                out = attention()
                prefetch()
                return out
        return super()._beside_prefetch(prefetch, attention)

    def _prepare_window(self, indices, metadata, window_prepared, *, host_bounds=None):
        expected_shape = self.indexer_indices_shape()
        if tuple(indices.shape) != expected_shape:
            raise ValueError(f"pass-2 attention needs this chip's top-k {expected_shape}, got {tuple(indices.shape)}")
        local_layer = self.layer_idx - self.config.loop_first_layer
        chunk = self._two_bank.chunk_for(metadata, first=local_layer == 0, host_bounds=host_bounds)
        if not window_prepared:
            self._sliding_window_cache.restore(chunk.metadata, local_layer)
        return chunk

    def _joint_dispatch_plan(self, index_set, indices):
        # Rebuilding overwrites the same buffer. Invalidate the address-keyed plan and pre-send record.
        joint, built = self._two_bank.joint_for(index_set, indices)
        if built:
            self._dispatch.invalidate()
        return self._pass2_plan(joint)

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
        prepare_next: bool = False,
        **_,
    ):
        """Loop pass-2 attention core (A2-A6, two_bank_index.py; ttMLA's attention-core signature): this chunk's KV goes to
        the shared workspace, then one sparse KV dispatch of [window ids | injected pass-1 top-k]
        and one sparse_sdpa over the sent rows. next_step == PresendStep(layer_offset=1) (the caller's word that the
        next layer runs pass 2 on this chunk with the same top-k set): beside this attention, pre-send that layer's
        bank-A rows into the other compact buffer (_pass2_presend); a layer whose rows were pre-sent receives only its
        workspace rows.
        Any other next_step, the default SAME_CHUNK_NEXT_LAYER included, pre-sends nothing: the layer cannot tell
        whether the next layer shares its set. index_set: the number of the pass-1 top-k set in indices
        (pass1_index_set), which keys the chunk's held index list. The slot's pass-1 rows are read, never written. One
        path, trace-safe: the workspace write, the index list, the dispatch slot and the plan's chunk start read the chunk's metadata on device
        (an eager call uploads it)."""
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
            chunk = self._prepare_window(indices, metadata, window_prepared, host_bounds=host_bounds)
            self._write_pass2(tt_kvpe, chunk)
            plan = self._joint_dispatch_plan(index_set, indices)
        else:
            chunk, plan = dispatch
        metadata = chunk.metadata
        # The previous layer pre-sent this layer's bank-A rows into a buffer iff it recorded this very plan (same set).
        entry = self._dispatch.prefetched.pop(self.layer_idx, None)
        prefetched = entry is not None and entry[0] is plan
        parity = entry[1] if prefetched else None
        part = SparseKvDispatchPart.REST if prefetched else SparseKvDispatchPart.ALL
        cache_batch_idx = self._cache_batch_idx(cache_user_id, cache_layer_idx)
        storage = kvpe_cache.storage
        compact = self._kv_send(
            storage,
            self._pass2_buffer(parity),
            plan,
            part,
            self._sparse_dispatch_slot_kwargs(storage, cache_batch_idx, metadata),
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
        # Only a scheduled successor can consume a prepared workspace. The
        # first restore, last save and standalone calls stay serial.
        overlap = prepare_next and self._sliding_window_cache.overlap
        if overlap:
            prefetch = _HistoryPrefetch(
                lambda: self._sliding_window_cache.save(metadata, local_layer, prepare_next=True), prefetch
            )
        out = self._finish_sparse_chunked_attn(
            tt_q=tt_q,
            kvpe_dev=MlaKvCache(format=kvpe_cache.format, storage=compact, geometry=kvpe_cache.geometry),
            indices=plan.compact_indices,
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
        """The pre-send for the next pass-2 layer when the caller says it runs on this chunk with this layer's top-k set
        (next_step == PresendStep(layer_offset=1), indices None): a send of its bank-A rows (``plan``'s prefix, so the
        same plan it builds) from its own cache slot into the buffer this layer does not read, on the dispatch
        sub-device beside this attention, recorded in the planner's ``prefetched``. None when there is nothing to
        pre-send for."""
        if not self._pass2_presends(next_step, cache_layer_idx):
            return None
        target_layer_idx = cache_layer_idx + 1
        other = self._other_dispatch_parity(parity)
        self._dispatch.prefetched[self.layer_idx + 1] = (plan, other)
        storage = kvpe_cache.storage
        output = self._pass2_buffer(other)
        slot = self._sparse_dispatch_slot_kwargs(
            storage, self._cache_batch_idx(cache_user_id, target_layer_idx), metadata
        )
        return lambda: self._kv_send(storage, output, plan, SparseKvDispatchPart.PREFIX, slot)
