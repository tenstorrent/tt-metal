# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 loop layer attention: ttMLA plus loop pass 2's two-bank attention (A2-A6, ``tt.mla.two_bank``).

A loop layer runs pass 1 as a GLM-5.3 layer (``forward``) and pass 2 with the same weights
(``forward(..., indexer_indices=<set>, attention=partial(pass2_attention, index_set=<its number>))``):
attention over the pass-1 KVPE in its cache slot at the injected pass-1 top-k plus this pass's own KVPE in a
``config.loop_window_size`` window. The physical cache capacity includes the four-chunk ring by default.
In the opt-in shared layout the planner alone sees a two-chunk suffix beyond the physical cache.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.glm54.shared_window import SharedWindow, local_history_enabled
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import PresendStep, SparseKvDispatchPart
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import (
    TwoBankIndex,
    experimental_shared_window,
    ring_rows,
    window_kv_format,
)
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache


@dataclass(frozen=True)
class _HistoryPrefetch:
    save_and_restore: Callable
    prefix: Callable | None
    manager: ttnn.SubDeviceManagerId | None

    def __call__(self) -> None:
        # Preserve enqueue order. A dedicated history worker can run independently of PREFIX.
        self.save_and_restore()
        if self.prefix is not None:
            self.prefix()


@dataclass(frozen=True)
class _AttentionWithHistory:
    attention: Callable
    prefix: Callable
    manager: ttnn.SubDeviceManagerId


class TtGlm54LoopMLA(ttMLA):
    """A GLM-5.4 loop layer's MLA on a stage that runs loop pass 2 (one rank, or G2)."""

    def __init__(self, *args, window_factory=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._two_bank = self._build_two_bank_index()
        self._window = None
        self._history_core = None
        self._sdpa_history_manager = None
        if self._two_bank.shared:
            # A separate history per transformer, even if two stages share a mesh.
            # Standalone MLA fixtures use the mesh's serial layer group.
            if window_factory is None:
                key = (
                    "glm54_history",
                    local_history_enabled(),
                    self._two_bank,
                    self.slot_num,
                    self.config.loop_first_layer,
                    self.config.loop_last_layer,
                    self.sparse_kv_cache_format,
                )
                self._window = self.tt_ccl.get_layer_shared(key, lambda: SharedWindow(self))
            else:
                self._window = window_factory(self)
            if self._window.overlap:
                self._history_manager = self._dispatch.history_prefetch_manager()
                rows = self.indexer_indices_shape()[2]
                if self._window.layout.local_history and self._window.fuse and rows == 160:
                    # Overlap requires 12x10. Dispatch owns rows 0–2 and the
                    # 80 SDPA workers end at (7,9). Keep both grids intact.
                    core = ttnn.CoreCoord(8, 9)
                    if os.getenv("TT_GLM54_WINDOW_SDPA_HISTORY") == "1":
                        if os.getenv("TT_GLM54_WINDOW_THREE_WAY") == "1":
                            raise ValueError("Choose either SDPA history or three-way overlap")
                        self._sdpa_history_core = core
                        self._sdpa_grid = self._dispatch.grids(rows)[0]
                        self._sdpa_history_manager = self._dispatch.prefetch_manager(
                            rows, history_core=core, history_in_attention=True
                        )
                    elif os.getenv("TT_GLM54_WINDOW_THREE_WAY") == "1":
                        self._history_core = core
                        self._three_way_manager = self._dispatch.prefetch_manager(rows, history_core=core)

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
        """Pass 2's index math (two_bank.py), shared with the mesh's other pass-2 layers, and its ring placement."""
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
                f"the window lives in the KVPE cache: window format {window_format} must equal the cache format "
                f"{self.sparse_kv_cache_format}"
            )
        # Every window format is row-major, so the block's pad-zero after pass 2 (zero_pad_and_ack) writes nothing:
        # pass 2 never touches the slot's pass-1 rows.
        assert self.sparse_kv_cache_format.storage_layout == ttnn.ROW_MAJOR_LAYOUT
        shared = experimental_shared_window()
        ring_base = self.max_seq_len if shared else self.max_seq_len - ring_rows(self.active_seq_len)
        if ring_base < self.active_seq_len:
            raise ValueError(
                f"a loop pass-2 layer's cache capacity seq_len={self.max_seq_len} must hold its pass-1 positions plus "
                f"the window ring ({ring_rows(self.active_seq_len)} positions)"
            )
        _, _, query_rows, topk = self.indexer_indices_shape()
        window = int(self.config.loop_window_size)
        self._pass2_dispatch_geometry = dict(
            self._dispatch_geometry,
            distinct_rows=self._pass2_distinct_rows(),
            max_rows=self.max_seq_len + (2 * self.active_seq_len if shared else 0),
        )
        # Pass 2 runs no full layer, so the dense gather buffer is idle while it runs and holds one of its two compact
        # buffers (as GLM-5.3's shared layers do, _dispatch_parity). Safe because the layers use the buffer serially
        # (pass 1 is done before pass 2 writes it) and pass2_attention calls self._dispatch.invalidate() whenever it
        # builds an index list, which the loop's first pass-2 layer always does (start_chunk drops the held one): that
        # drops any pre-send record a pass-1 layer left for a buffer pass 2 is about to overwrite.
        # Pass 2's dispatch plan splits its rows at the ring: bank A (the slot's pass-1 rows, all written before pass 2
        # runs: by pass 1 on one rank, by the handoff on G2) is the prefix a pre-send may send one layer early; the
        # window ring rows, which this chunk's pass-2 layers write themselves, are the rest.
        self._pass2_prefix_rows = ring_base
        geometry = dict(
            ring_base=ring_base,
            window=window,
            chunk_global=self.active_seq_len,
            query_rows=query_rows,
            topk=topk,
            sp_axis=self.sp_axis,
            tp_sequence_sharded=self._needs_head_to_seq_reshard,
        )
        key = ("glm54_two_bank", shared, *sorted(geometry.items()))
        return self.tt_ccl.get_layer_shared(key, lambda: TwoBankIndex(self.mesh_device, **geometry))

    def _pass2_plan(self, joint):
        return self._dispatch.plan(
            joint,
            stripe_chunk=self._dispatch_stripe_chunk,
            max_rows=self._pass2_dispatch_geometry["max_rows"],
            chunk_start=self._pass2_prefix_rows,
            chunk_start_tensor=None,
        )

    def _kv_send(self, storage, output, plan, part, slot):
        # Pass 1 on SC1 still uses the physical cache alone.
        if self._window is not None and plan.max_rows > self.max_seq_len:
            slot = dict(slot, workspace=self._window.workspace)
        return super()._kv_send(storage, output, plan, part, slot)

    def _beside_prefetch(self, prefetch, attention):
        if isinstance(prefetch, _AttentionWithHistory):
            with self._sub_device_manager(prefetch.manager):
                out = attention(prefetch.attention)
                prefetch.prefix()
                return out
        if isinstance(prefetch, _HistoryPrefetch) and prefetch.manager is not None:
            with self._sub_device_manager(prefetch.manager):
                out = attention()
                prefetch()
                return out
        return super()._beside_prefetch(prefetch, attention)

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
        writer_metadata=None,
        window_prepared: bool = False,
        prepare_next: bool = False,
        **_,
    ):
        """Loop pass-2 attention core (A2-A6, two_bank.py; ttMLA's attention-core signature): this chunk's KV goes to
        the window (ring or shared scratch), then one sparse KV dispatch of [window ids | injected pass-1 top-k]
        and one sparse_sdpa over the sent rows. next_step == PresendStep(layer_offset=1) (the caller's word that the
        next layer runs pass 2 on this chunk with the same top-k set): beside this attention, pre-send that layer's
        bank-A rows into the other compact buffer (_pass2_presend); a layer whose rows were pre-sent receives only its
        ring rows.
        Any other next_step, the default SAME_CHUNK_NEXT_LAYER included, pre-sends nothing: the layer cannot tell
        whether the next layer shares its set. index_set: the number of the pass-1 top-k set in indices
        (pass1_index_set), which keys the chunk's held index list. The slot's pass-1 rows are read, never written. One
        path, trace-safe: the ring writes, the index list, the dispatch slot and the plan's chunk start read the chunk's metadata on device
        (an eager call uploads it)."""
        if not injected:
            raise ValueError("loop pass 2 runs no indexer: inject the pass-1 group's top-k (indexer_indices)")
        expected_shape = self.indexer_indices_shape()
        if tuple(indices.shape) != expected_shape:
            raise ValueError(f"pass-2 attention needs this chip's top-k {expected_shape}, got {tuple(indices.shape)}")
        index = self._two_bank
        # One path: an eager call builds the chunk's metadata triple and takes the trace-safe branch too.
        host_metadata = metadata is None
        if host_metadata:
            start = kv_actual_isl or 0
            end = start + seq_len_local * self.sp_factor if actual_end is None else actual_end
            metadata = [
                ttnn.from_torch(
                    torch.tensor([[[[value]]]], dtype=torch.int32),
                    device=self.mesh_device,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
                )
                for value in (cache_user_id, start, end)
            ]
        if self._window is not None:
            local_layer = self.layer_idx - self.config.loop_first_layer
            if not window_prepared:
                self._window.transfer(metadata, local_layer, ttnn.experimental.WindowTransfer.RESTORE)
            if writer_metadata is None:
                writer_metadata = index.workspace_metadata(metadata)
            self._window.write(tt_kvpe, writer_metadata, self.tp_shard_kv_axis)
        else:
            for write in index.ring_write_metadata(metadata):
                self._update_kv_cache(
                    kvpe_cache,
                    tt_kvpe,
                    cache_user_id=cache_user_id,
                    cache_layer_idx=cache_layer_idx,
                    kv_actual_isl=None,
                    metadata=write,
                    tp_axis=self.tp_shard_kv_axis,
                )
        for value in tt_kvpe if isinstance(tt_kvpe, tuple) else (tt_kvpe,):
            ttnn.deallocate(value)

        # The window part of the index list depends only on the chunk, the joint list and its dispatch plan only on the
        # chunk and the pass-1 top-k set. The loop's first layer starts the chunk (dropping the held joint list); a
        # layer whose top-k set has no held joint list builds it (and drops the planner's cached plan and any pass-1
        # pre-send record); the set's other layers reuse both (the plan through the planner's address-keyed cache).
        if self.layer_idx == self.config.loop_first_layer:
            index.start_chunk(metadata[1], metadata[2])
        joint, built = index.joint_for(index_set, indices)
        if built:
            self._dispatch.invalidate()
        # The split is a constant row, so one plan serves every chunk's replay; the joint list's contents change per
        # chunk but start_chunk rebuilds it, and a rebuild invalidates the plan.
        plan = self._pass2_plan(joint)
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
        overlap = prepare_next and self._window.overlap
        if overlap and prefetch is not None and self._sdpa_history_manager is not None and self._window.fuse:
            # The current dispatch has already compacted the KV rows. SDPA only
            # reads the compact copy, so the spare worker may reuse the workspace.
            op = partial(
                ttnn.experimental.sparse_sdpa_with_history,
                attention_grid=self._sdpa_grid,
                history_core=self._sdpa_history_core,
                workspace=self._window.workspace,
                history=self._window.history,
                slot=metadata[0],
                start=metadata[1],
                end=metadata[2],
                layer=local_layer,
                layers=self._window.layout.layers,
                slots=self._window.layout.slots,
                sp_axis=self._window.sp_axis,
            )
            prefetch = _AttentionWithHistory(op, prefetch, self._sdpa_history_manager)
        elif overlap:
            core = self._history_core if prefetch is not None and self._window.fuse else None
            manager = self._history_manager if prefetch is None else None
            if core is not None:
                manager = self._three_way_manager
            prefetch = _HistoryPrefetch(
                lambda: self._window.save(metadata, local_layer, True, local_core=core), prefetch, manager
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
        if self._window is not None and not overlap:
            self._window.save(metadata, local_layer, prepare_next)
        if host_metadata:
            for t in metadata:
                ttnn.deallocate(t)
        return out

    def _pass2_buffer(self, parity):
        """The compact buffer pass 2 reads or fills at ``parity``: None, the idle dense gather buffer (which holds pass
        2's compact buffer: _sparse_kv_gather_rows); 0, a compact buffer at pass 2's geometry, which a layer's pre-send
        fills while that layer reads the dense one (consecutive layers of a top-k set alternate the two)."""
        needed = min(self._pass2_dispatch_geometry["distinct_rows"], self._pass2_dispatch_geometry["max_rows"])
        if self._window is not None and self.max_seq_len < needed:
            # Short contexts need two virtual-sized buffers. On G2 the
            # physical gather buffer would otherwise be allocated and idle.
            return self._dispatch.compact_buffer(
                1 if parity is None else parity, self._window.workspace, **self._pass2_dispatch_geometry
            )
        dense = self._sparse_kv_gather_buffer
        if parity is None:
            assert dense.shape[2] >= needed, f"{dense.shape[2]} gather rows, pass 2 needs {needed}"
            return dense
        return self._dispatch.compact_buffer(parity, dense, **self._pass2_dispatch_geometry)

    def _pass2_presend(self, next_step, plan, parity, *, kvpe_cache, cache_user_id, cache_layer_idx, metadata):
        """The pre-send for the next pass-2 layer when the caller says it runs on this chunk with this layer's top-k set
        (next_step == PresendStep(layer_offset=1), indices None): a send of its bank-A rows (``plan``'s prefix, so the
        same plan it builds) from its own cache slot into the buffer this layer does not read, on the dispatch
        sub-device beside this attention, recorded in the planner's ``prefetched``. None when there is nothing to
        pre-send for."""
        explicit = isinstance(next_step, PresendStep) and next_step.layer_offset == 1 and next_step.indices is None
        if not explicit or not self._dispatch.presend:
            return None
        target_layer_idx = cache_layer_idx + 1
        if self.layer_num is None or target_layer_idx >= self.layer_num:
            return None
        other = self._other_dispatch_parity(parity)
        self._dispatch.prefetched[self.layer_idx + 1] = (plan, other)
        storage = kvpe_cache.storage
        output = self._pass2_buffer(other)
        slot = self._sparse_dispatch_slot_kwargs(
            storage, self._cache_batch_idx(cache_user_id, target_layer_idx), metadata
        )
        return lambda: self._kv_send(storage, output, plan, SparseKvDispatchPart.PREFIX, slot)
