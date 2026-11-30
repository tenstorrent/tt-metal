# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 loop layer attention: ttMLA plus loop pass 2's two-bank attention (A2-A6, ``tt.mla.two_bank``).

A loop layer runs pass 1 as a GLM-5.3 layer (``forward``) and pass 2 with the same weights (``forward_pass2``):
attention over the pass-1 KVPE in its cache slot at the injected pass-1 top-k plus this pass's own KVPE in a
``config.loop_window_size`` window, kept in a ring past each slot's pass-1 rows. The layer is built with ``seq_len``
= the cache capacity, pass-1 positions plus ``ring_rows(active_seq_len)``, and needs the sparse KV push.
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_push import PushStep, SparseKvPushPart
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import TwoBankIndex, ring_rows, window_kv_format
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache


class TtGlm54LoopMLA(ttMLA):
    """A GLM-5.4 loop layer's MLA on a stage that runs loop pass 2 (one rank, or G2)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._two_bank = self._build_two_bank_index()

    def forward_pass2(self, *args, **kwargs):
        """Loop pass 2 (``ttMLA.forward``'s arguments): attention over the pass-1 KVPE at the injected pass-1 top-k
        (``indexer_indices``, required) plus the window of this pass's own KVPE, which goes to the slot's window ring,
        never to its pass-1 rows."""
        return self.forward(*args, attention=self.pass2_attention, **kwargs)

    def _build_two_bank_index(self):
        """Pass 2's index math (two_bank.py), shared with the mesh's other pass-2 layers, and its ring placement."""
        if not (self._has_indexer and self.is_chunked and not self.kv_only):
            raise ValueError(f"loop pass-2 layer {self.layer_idx} must be a chunked, non-kv-only sparse layer")
        if self._push is None:
            raise ValueError(
                "loop pass 2 needs the sparse KV push (its keys reach attention through it); this mesh or cache does "
                "not support it (sparse_kv_push_supported)"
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
        ring_base = self.max_seq_len - ring_rows(self.active_seq_len)
        if ring_base < self.active_seq_len:
            raise ValueError(
                f"a loop pass-2 layer's cache capacity seq_len={self.max_seq_len} must hold its pass-1 positions plus "
                f"the window ring ({ring_rows(self.active_seq_len)} positions)"
            )
        _, _, query_rows, topk = self.indexer_indices_shape()
        window = int(self.config.loop_window_size)
        self._pass2_push_geometry = dict(
            self._push_geometry, distinct_rows=query_rows * (window + topk)  # window ids beside the top-k
        )
        # Pass 2 runs no full layer, so the dense gather buffer is idle while it runs: its push output goes there when
        # it fits (as GLM-5.3's shared layers do, _push_reuses_dense), else to a buffer of its own. Safe because the
        # layers use the buffer serially (pass 1 is done before pass 2 writes it) and pass2_attention calls
        # self._push.invalidate() whenever it builds an index list, which the loop's first pass-2 layer always does
        # (start_chunk drops the held one): that drops any pre-send record a pass-1 layer left for a buffer pass 2 is
        # about to overwrite.
        dense = self._sparse_kv_gather_buffer
        self._pass2_push_reuses_dense = (
            self._push.buffer_spec(dense, **self._pass2_push_geometry).shape[2] <= dense.shape[2]
        )
        # Pass 2's push plan splits its rows at the ring: bank A (the slot's pass-1 rows, all written before pass 2
        # runs: by pass 1 on one rank, by the handoff on G2) is the prefix a pre-send may push one layer early; the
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
        key = ("glm54_two_bank", *sorted(geometry.items()))
        return self.tt_ccl.get_layer_shared(key, lambda: TwoBankIndex(self.mesh_device, **geometry))

    def pass2_attention(
        self,
        *,
        tt_q,
        tt_kvpe,
        indices,
        kvpe_cache,
        kv_actual_isl,
        cache_layer_idx,
        cache_user_id,
        seq_len_local,
        actual_end=None,
        metadata=None,
        injected=False,
        next_step=None,
        **_,
    ):
        """Loop pass-2 attention core (A2-A6, two_bank.py; ttMLA's attention-core signature): this chunk's KV goes to
        the slot's window ring (two writes), then one sparse KV push of [window ring ids | injected pass-1 top-k] and
        one sparse_sdpa over the pushed rows. next_step == PushStep(layer_offset=1) (the caller's word that the next
        layer runs pass 2 on this chunk with the same top-k set): beside this attention, pre-send that layer's bank-A
        rows into the other push buffer (_pass2_presend); a layer whose rows were pre-sent pushes only its ring rows.
        Any other next_step, the default SAME_CHUNK_NEXT_LAYER included, pre-sends nothing: the layer cannot tell
        whether the next layer shares its set. The slot's pass-1 rows are read, never written. One path, trace-safe:
        the ring writes, the index list, the push slot and the plan's chunk start read the chunk's metadata on device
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

        # The window part of the index list depends only on the chunk, the joint list and its push plan only on the
        # chunk and the pass-1 top-k set. The loop's first layer starts the chunk (dropping the held joint list); a
        # layer whose top-k set has no held joint list builds it (and drops the planner's cached plan and any pass-1
        # pre-send record); the set's other layers reuse both (the plan through the planner's address-keyed cache).
        if self.layer_idx == self.config.loop_first_layer:
            index.start_chunk(metadata[1], metadata[2])
        joint, built = index.joint_for(indices)
        if built:
            self._push.invalidate()
        # The split is a constant row, so one plan serves every chunk's replay; the joint list's contents change per
        # chunk but start_chunk rebuilds it, and a rebuild invalidates the plan.
        plan = self._sparse_push_plan(joint, self._pass2_prefix_rows, None)
        # The previous layer pre-sent this layer's bank-A rows into a buffer iff it recorded this very plan (same set).
        entry = self._push.prefetched.pop(self.layer_idx, None)
        prefetched = entry is not None and entry[0] is plan
        parity = entry[1] if prefetched else None
        part = SparseKvPushPart.REST if prefetched else SparseKvPushPart.ALL
        cache_batch_idx = self._cache_batch_idx(cache_user_id, cache_layer_idx)
        storage = kvpe_cache.storage
        self._push.pushes[part.name] += 1
        compact = ttnn.experimental.sparse_kv_push(
            storage,
            output_tensor=self._pass2_push_output(parity),
            table=plan.table,
            stripe_chunk=plan.stripe_chunk,
            max_rows=plan.max_rows,
            part=part,
            num_links=self.ccl_num_links,
            sp_axis=self.sp_axis,
            **self._sparse_push_slot_kwargs(storage, cache_batch_idx, metadata),
            ready_semaphore=self._push.ready_semaphore,
            done_semaphore=self._push.done_semaphore,
        )
        out = self._finish_sparse_chunked_attn(
            tt_q=tt_q,
            kvpe_dev=MlaKvCache(format=kvpe_cache.format, storage=compact, geometry=kvpe_cache.geometry),
            indices=plan.compact_indices,
            kvpe_cache=kvpe_cache,
            seq_len_local=seq_len_local,
            compact=True,
            prefetch=self._pass2_presend(
                next_step,
                plan,
                parity,
                kvpe_cache=kvpe_cache,
                cache_user_id=cache_user_id,
                cache_layer_idx=cache_layer_idx,
                metadata=metadata,
            ),
        )
        if host_metadata:
            for t in metadata:
                ttnn.deallocate(t)
        return out

    def _pass2_push_output(self, parity=None):
        """Where pass 2's push writes its rows. Parity None: the idle dense gather buffer when it fits (see
        _build_two_bank_index), else a buffer of its own. Parity "presend": the second buffer, which a layer's pre-send
        fills while that layer reads the first (consecutive layers of a top-k set alternate the two)."""
        dense = self._sparse_kv_gather_buffer
        if parity is None and self._pass2_push_reuses_dense:
            return dense
        key = "loop_pass2" if parity is None else "loop_pass2_presend"
        return self._push.push_buffer(key, dense, **self._pass2_push_geometry)

    def _pass2_presend(self, next_step, plan, parity, *, kvpe_cache, cache_user_id, cache_layer_idx, metadata):
        """The pre-send for the next pass-2 layer when the caller says it runs on this chunk with this layer's top-k set
        (next_step == PushStep(layer_offset=1), indices None): a push of its bank-A rows (``plan``'s prefix, so the same
        plan it builds) from its own cache slot into the buffer this layer does not read, on the push sub-device beside
        this attention, recorded in the planner's ``prefetched``. None when there is nothing to pre-send for."""
        explicit = isinstance(next_step, PushStep) and next_step.layer_offset == 1 and next_step.indices is None
        if not explicit or self._push_prefetch_grids is None or not self._push.presend:
            return None
        target_layer_idx = cache_layer_idx + 1
        if self.layer_num is None or target_layer_idx >= self.layer_num:
            return None
        other = "presend" if parity is None else None
        self._push.prefetched[self.layer_idx + 1] = (plan, other)
        storage = kvpe_cache.storage
        output = self._pass2_push_output(other)
        slot = self._sparse_push_slot_kwargs(storage, self._cache_batch_idx(cache_user_id, target_layer_idx), metadata)
        return self._prefix_push(storage, output, plan, slot)
