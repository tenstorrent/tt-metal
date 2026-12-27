# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Transport and overlap for sparse attention using a block-cyclic SP × TP cache."""

import contextlib
from typing import Optional

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.utils import l1_if_fits
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache, declared_seq_shard_factor


class SparseKvTransport:
    """Common KV movement after index scoring.

    MLA supplies a typed KV cache. Direct MQA supplies raw row-major [V | K]
    rows from the selected slot. Both use the same trace controller, prefix
    bounds, top-k grid, gather scratch and compact dispatch planner.
    """

    # Largest sparse_sdpa output (per chip) written to L1 (K3.1 warm: 15 MiB).
    _SDPA_OUT_L1_MAX_BYTES = 16 << 20
    _sdpa_out_slot = None
    _beside_manager = None
    _trace_controller = None
    _dispatch_own_layer = False
    _dispatch_plan_slot = None

    def release_sparse_mla_overlap_manager(self) -> None:
        """Forward shared sparse-MLA overlap teardown to the model-wide TT_CCL owner."""
        self.tt_ccl.release_sparse_mla_overlap_manager()

    def set_trace_controller(self, controller) -> None:
        """Route overlap-manager boundaries through a segmented trace controller when attached."""
        self._trace_controller = controller

    @property
    def _sparse_kv_gather_buffer(self):
        """The stage's shared sparse KV gather buffer (TT_CCL allocates it on first use, at the rows its layers
        reserved); None without one."""
        if self._sparse_kv_gather_spec is None:
            return None
        return self.tt_ccl.get_mla_sparse_kv_gather_buffer(**self._sparse_kv_gather_spec)

    def _init_sparse_dispatch(self, stripe_chunk, *, full_layers_from, presend):
        """Reserve dispatch resources before capture. Only a pre-send needs a REST program."""
        self._dispatch = self.tt_ccl.get_sparse_kv_dispatch_planner(self.ccl_num_links)
        self._full_layers_from = full_layers_from
        self._dispatch_stripe_chunk = stripe_chunk
        _, _, rows, topk = self.indexer_indices_shape()
        self._dispatch_geometry = dict(distinct_rows=rows * topk, max_rows=self.max_seq_len, stripe_chunk=stripe_chunk)
        self._dispatch.dispatch_semaphores(grid_key=(False, rows))
        if presend:
            self._dispatch.dispatch_semaphores(grid_key=(True, rows))

    def _select_for_dispatch(self, selection_state):
        # Keep the overlap grid. On the whole grid 160 rows split unevenly.
        ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_LOCAL_TOPK`")
        local = self._indexer.select_local(selection_state, sub_core_grids=self._sparse_mla_overlap.topk_core_grid)
        return self._indexer.finalize_distribution(local, selection_state)

    def _sparse_kv_gather_rows(self) -> int:
        """The gather buffer rows this layer needs. A layer that gathers whole prefixes needs every cache row. With the
        dispatch, the buffer holds one compact buffer (its distinct rows), and a full layer with the dispatch cutoff
        also gathers the prefixes of chunks starting below it (every chunk dispatches from there on, eagerly and in
        the runtime's dispatching captures, _full_layer_dispatches). In whole gather slabs (one chunk)."""
        if self._dispatch is None:
            return self.max_seq_len
        rows = self._dispatch_geometry["distinct_rows"]
        if not self._dispatch_own_layer:
            if self._full_layers_from is None:
                return self.max_seq_len
            rows = max(rows, self._full_layers_from + self.active_seq_len - 1)
        return min(self.max_seq_len, -(-rows // self.active_seq_len) * self.active_seq_len)

    def _full_layer_dispatches(self, kv_actual_isl, metadata) -> bool:
        """Whether this full layer sends the rows its top-k selected into a compact buffer instead of gathering the
        prefix: eagerly for a chunk starting at or past the cutoff, and on the metadata path while the runtime runs its
        forwards with a chunk at or past it (planner.full_layers_dispatch, every chunk of those forwards). The chunk
        start is on device there, so a metadata-path caller must turn that on for every chunk at or past the cutoff: the
        gather buffer may hold too few rows for those prefixes (_sparse_kv_gather_rows)."""
        if self._full_layers_from is None:
            return False
        if metadata is None:
            return (kv_actual_isl or 0) >= self._full_layers_from
        return self._dispatch.full_layers_dispatch

    def _update_kv_cache(
        self,
        cache: MlaKvCache,
        values: ttnn.Tensor | tuple[ttnn.Tensor, ...],
        *,
        cache_user_id: int,
        cache_layer_idx: int,
        kv_actual_isl: int,
        actual_end: Optional[int] = None,
        metadata: Optional[ttnn.Tensor] = None,
        tp_axis: Optional[int] = None,
        full_mesh: bool = False,
        sub_core_grids: Optional[ttnn.CoreRangeSet] = None,
    ) -> None:
        """``actual_end`` (end of this chunk's real tokens) clamps the write to them, so a chunk padding
        past the cache end needs only its real tokens to fit. Omitted, the whole padded slab is written.
        Use full_mesh when the projection already returns one sequence window per cache owner."""
        cluster_axis = None if full_mesh else self.sp_axis
        # TP-sharded writes used to be scalar-only: the reader derived its 1/tp source window from the
        # HOST kv_actual_global, which the metadata path leaves at 0. The reader now reads that value
        # on-device from metadata[1] -- the same tensor the writer reads -- so the two cannot disagree and
        # the combination is supported. The op still validates that the tensor is present.
        # Metadata (trace-safe) path: slot_idx (metadata[0]) + kv_actual_global (metadata[1]) read
        # on-device, each its own 1-element tensor. Scalar path passes host slot/kv_actual_global.
        rope = None
        if isinstance(values, tuple):
            values, rope = values
        if metadata is not None:
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache.storage,
                values,
                metadata[0],  # slot_idx tensor
                metadata[1],  # kv_actual_global tensor
                layer_idx=cache_layer_idx,
                num_layers=self.layer_num,
                cluster_axis=cluster_axis,
                valid_global=metadata[2],  # actual_end tensor
                tp_axis=tp_axis,
                rope=rope,
                sub_core_grids=sub_core_grids,
            )
        else:
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache.storage,
                values,
                slot_idx=cache_user_id,
                layer_idx=cache_layer_idx,
                num_layers=self.layer_num,
                kv_actual_global=kv_actual_isl,
                cluster_axis=cluster_axis,
                valid_global=actual_end,
                tp_axis=tp_axis,
                rope=rope,
                sub_core_grids=sub_core_grids,
            )

    def _sparse_dispatch_slot_kwargs(self, storage, cache_batch_idx, metadata):
        """Cache slot of a dispatch. On the metadata path it is recomposed on device from the user id tensor, so a
        captured replay sends the live slot rather than the captured one."""
        if storage.shape[0] <= 1:
            return {"batch_index": 0}
        if metadata is not None:
            return dict(
                batch_index_tensor=metadata[0],
                batch_slot_num_layers=self.layer_num,
                batch_slot_layer_idx=cache_batch_idx % self.layer_num,
            )
        return {"batch_index": cache_batch_idx}

    def _sparse_dispatch_plan(self, indices, kv_actual_isl, metadata, *, record_routes=True):
        """The dispatch plan for `indices`; the planner caches it across the layers that reuse them."""
        return self._dispatch.plan(
            indices,
            stripe_chunk=self._dispatch_stripe_chunk,
            max_rows=self.max_seq_len,
            chunk_start=kv_actual_isl or 0,
            chunk_start_tensor=metadata[1] if metadata is not None else None,
            routing_slot=self._dispatch_plan_slot,
            record_routes=record_routes,
        )

    def _kv_send(self, storage, output, plan, part, slot):
        """Move the requested rows into the compact buffer on the planner's dispatch grid."""
        return self._dispatch.dispatch(
            storage,
            output,
            plan,
            part,
            query_rows=self.indexer_indices_shape()[2],
            sp_axis=self.sp_axis,
            **slot,
        )

    def _release_sdpa_out_slot(self):
        if self._sdpa_out_slot is not None:
            ttnn.deallocate(self._sdpa_out_slot)
            self._sdpa_out_slot = None

    def _sparse_attention(
        self,
        q: ttnn.Tensor,
        storage: ttnn.Tensor,
        indices: ttnn.Tensor,
        *,
        v_dim: int,
        kv_format: ttnn.transformer.SparseKVFormat,
        scale: float,
        block_cyclic_chunk_local: int,
        cache_batch_idx: Optional[int] = None,
        compact: bool = False,
        separate_kv: bool = False,
        prefetch=None,
    ) -> ttnn.Tensor:
        """Attend to selected rows with the TP split on sequence.

        MLA uses a shared latent. Direct MQA passes the explicit [V | K]
        encoding and value width. Both can consume block-cyclic or compact KV.
        Early sequence sharding keeps the output row-major for the inverse
        all-to-all. The caller owns the query, cache and original indices.
        """
        sp = self.sp_factor
        # A row-major q is already sequence-sharded over TP.
        q_seq_ready = q.layout == ttnn.ROW_MAJOR_LAYOUT
        seq_len_local = q.shape[2] * (self.tp_factor if q_seq_ready else 1)  # per-chip query rows == S / sp

        # At TP > 1 one 2D-fabric all-to-all moves the TP split from heads to sequence (reshards_heads_to_seq);
        # it is inverted after sparse_sdpa to restore the head-sharded layout the epilogue expects.
        # The indexer emits matching TP sequence shards directly. The partition fallback below also
        # accepts SP-only or globally replicated indices from callers using the older output contract.
        transpose_head_to_seq = self._needs_head_to_seq_reshard

        q_seq_sharded = q
        if transpose_head_to_seq and not q_seq_ready:
            q_seq_sharded = ttnn.experimental.all_to_all_async_generic(
                q,
                in_dim=1,
                out_dim=2,
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cluster_axis=self.tp_axis,
            )

        # The sparse kernel reads row-major queries.
        q_rm = q if q_seq_ready else ttnn.to_layout(q_seq_sharded, ttnn.ROW_MAJOR_LAYOUT)
        if q_seq_sharded is not q:
            ttnn.deallocate(q_seq_sharded)

        # Indices must match q_rm's sequence sharding. Direct TP sequence shards [1,1,S/(sp*tp),k]
        # already match after head-to-sequence redistribution. Partition legacy globally replicated
        # [1,1,S_global,k] or SP-only [1,1,S/sp,k] inputs over SP and TP as needed.
        idx = indices
        if sp > 1 and indices.shape[2] == seq_len_local * sp:
            # Replicated full-glob indices → reshard rows onto the SP axis (inverse of all_gather).
            idx = ttnn.mesh_partition(indices, dim=2, cluster_axis=self.sp_axis)
        if transpose_head_to_seq and idx.shape[2] != q_rm.shape[2]:
            idx_seq_sharded = ttnn.mesh_partition(
                idx, dim=2, cluster_axis=self.tp_axis
            )  # split seq across TP to match q
            if idx is not indices:
                ttnn.deallocate(idx)
            idx = idx_seq_sharded
        assert idx.shape[2] == q_rm.shape[2], (
            f"indexer indices carry {idx.shape[2]} query rows but q has {q_rm.shape[2]}; "
            "the indexer's output_tp_sequence_sharded must match this layer's reshard decision"
        )
        # k_chunk_size must be a multiple of 32 that divides TOPK. Each chunk ends in a flash rescale, so scaled-FP8
        # KV (staged in L1, see kv_stage in sparse_sdpa_common.hpp) takes 256-key chunks: 3-7% faster than 128 on
        # GLM-5.3. Direct [V | K] uses 128 across the gather and dispatch captures.
        wide_latent = kv_format == ttnn.transformer.SparseKVFormat.SCALED_FP8 and v_dim >= 512
        chunks = (256, 128, 64, 32) if wide_latent else (128, 64, 32)
        k_chunk = next((c for c in chunks if idx.shape[-1] % c == 0), 32)
        # A compact buffer is addressed by slot directly, with no block-cyclic remap.
        block_cyclic = (
            {}
            if compact
            else dict(
                block_cyclic_sp_axis=self.sp_axis,
                block_cyclic_chunk_local=block_cyclic_chunk_local,
                block_cyclic_cache_tp_sharded=True,
            )
        )
        # Attention reads its selected KV rows from DRAM. When the all-to-all back to heads reads its output directly
        # (early Q reshard), the output goes to L1 when it fits, so that DRAM traffic is only those reads.
        out_mem = (
            l1_if_fits((q_rm.shape[1], q_rm.shape[2], v_dim), 2, self._SDPA_OUT_L1_MAX_BYTES)
            if self._early_q_reshard
            else ttnn.DRAM_MEMORY_CONFIG
        )
        attention = lambda: ttnn.transformer.sparse_sdpa(
            q_rm,
            storage,
            idx,
            v_dim=v_dim,
            kv_format=kv_format,
            separate_kv=separate_kv,
            scale=scale,
            k_chunk_size=k_chunk,
            cache_batch_idx=cache_batch_idx,
            memory_config=out_mem,
            **block_cyclic,
        )
        if self._sdpa_out_slot is not None:
            assert out_mem.buffer_type == ttnn.BufferType.L1, "reserved an L1 output slot for a DRAM output"
            self._release_sdpa_out_slot()  # sparse_sdpa's output takes it (see _reserve_attention_l1)
        out = attention() if prefetch is None else self._beside_prefetch(prefetch, attention)
        if q_rm is not q:  # the caller owns q
            ttnn.deallocate(q_rm)
        if idx is not indices:
            ttnn.deallocate(idx)
        if self._early_q_reshard:
            # The all-to-all back to heads reads sparse_sdpa's row-major output and tilizes it on the way.
            ret = out
        else:
            ret = ttnn.to_layout(out, ttnn.TILE_LAYOUT)  # back to TILE for the downstream wkv_b2 linear
            ttnn.deallocate(out)

        return ret

    def _restore_head_shards(self, context, memory_config):
        """Return [1, H/TP, S/SP, V] and release the temporary sequence-sharded context."""
        heads = ttnn.experimental.all_to_all_async_generic(
            context,
            in_dim=2,
            out_dim=1,
            num_links=self.ccl_num_links,
            memory_config=memory_config,
            cluster_axis=self.tp_axis,
        )
        ttnn.deallocate(context)
        return heads

    def _load_sub_device_manager(self, manager_id):
        """Through the trace controller when there is one, so a capture records it."""
        if self._trace_controller is not None:
            self._trace_controller.sub_device_load(manager_id)
        else:
            self.mesh_device.load_sub_device_manager(manager_id)

    def _clear_sub_device_manager(self):
        if self._trace_controller is not None:
            self._trace_controller.sub_device_clear()
        else:
            self.mesh_device.clear_loaded_sub_device_manager()

    @contextlib.contextmanager
    def _sub_device_manager(self, manager_id):
        """Loads a sub-device manager for the block and clears it after, even on error: clearing joins every
        sub-device's work. Loaded over the beside manager (an indexer layer's _stems_beside_attention), it switches
        managers directly, which joins that manager's sub-devices as its clear would, and saves the empty trace
        segment a clear right before the load would capture; the beside manager's deferred frees then run here."""
        # (loading the same manager again would not switch, so it would join nothing)
        assert (
            self._beside_manager is None or manager_id != self._dispatch_prefetch_manager
        ), "the beside manager is already loaded"
        self._load_sub_device_manager(manager_id)
        try:
            if self._beside_manager is not None:
                self._close_beside_manager(switched=True)
            yield
        finally:
            self._clear_sub_device_manager()

    def _select_and_gather_overlapped(
        self,
        *,
        selection_state,
        kvpe_cache,
        cache_batch_idx,
        populated_global,
        seq_len_local,
        metadata=None,
    ):
        """Run the closed two-program overlap region and return joined branch outputs.

        Manager clear is the device-side join. Any exception restores the default manager and resets
        caller-owned semaphores only after draining, so an unknown residue is never reused.
        """
        resources = self._sparse_mla_overlap
        assert resources is not None
        loaded = False
        failed = False
        try:
            with self._sub_device_manager(resources.manager_id):
                loaded = True
                ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_OVERLAP_START`")
                ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_LOCAL_TOPK`")
                # Logits on NoC0: NoC1 reads here contend with the gather's fabric routers writing the KV prefix to
                # DRAM on NoC1, which costs more than sharing NoC0 with the gather's link-worker reads.
                local_indices = self._indexer.select_local(
                    selection_state,
                    subdevice_id=resources.topk_subdevice_id,
                    sub_core_grids=resources.topk_core_grid,
                    dram_read_noc=ttnn.NOC.NOC_0,
                )
                ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_KV_GATHER`")
                kvpe_dev = self._gather_kvpe_prefix(
                    kvpe_cache,
                    cache_batch_idx,
                    populated_global,
                    block_cyclic_chunk_local=seq_len_local,
                    overlap_resources=resources,
                    metadata=metadata,
                )
        except Exception:
            failed = True
            raise
        finally:
            # After the manager's clear (the with block's exit): the signpost marks the join, and the semaphores are
            # reset only once both programs drained.
            if loaded:
                ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_OVERLAP_END`")
            if failed:
                self.tt_ccl.reset_sparse_mla_overlap_semaphores()

        ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_INDEX_REDISTRIBUTION`")
        indices = self._indexer.finalize_distribution(local_indices, selection_state)
        return indices, kvpe_dev

    def _gather_kvpe_prefix(
        self,
        kvpe_cache: MlaKvCache | ttnn.Tensor,
        cache_batch_idx,
        populated_global: int,
        *,
        block_cyclic_chunk_local: int,
        metadata=None,
        overlap_resources=None,
    ) -> MlaKvCache | ttnn.Tensor:
        """On-device read-back of the chunked KVPE prefix for sparse attention, as ONE full-mesh snake
        gather. The cache is ND-sharded / block-cyclic across SP*TP in the op's format (BF16 or packed
        scaled FP8, ROW_MAJOR); sparse_sdpa consumes it replicated and remaps natural-position indices to
        physical block-cyclic pages in-kernel (invP), so the buffer is LEFT in block-cyclic order -- no
        host reorder.

        Each device holds seq_len/(sp*tp) rows in SP-major (sp_coord*tp + tp_coord) order. The snake ring
        gathers with sp_axis outermost (full_mesh_outer_axis), so it reassembles that order directly on
        either SP axis -- no TP-inner stage, no intermediate allocation, and the result lands in the
        persistent scratch rather than being transient. Same linear chip-major buffer that sparse_sdpa
        decodes with block_cyclic_cache_tp_sharded=True; each rank's rows start at rank * rows / (sp*tp),
        rows = the scratch's (_sparse_kv_gather_rows), which bounds the prefix a layer may gather.

        SLOT SELECT IN THE GATHER: the persistent cache's per-chip shape is [B, 1, seq_len_local,
        row_width], B = num_users*num_layers (user-major slots). The all-gather offsets its input pages to
        the active (user, layer) cache slot and packs only that slot's valid prefix into the model-owned
        [1, 1, rows, row_width] output scratch. It never transports the other B-1 slots, avoiding
        the ~5 GB full-cache gather at 78 layers. The gathered KV is batch-1, so sparse_sdpa needs no
        cache_batch_idx.

        The prefix is rounded to a whole block-cyclic slab; sparse SDPA only dereferences current top-k
        indices, so its unwritten suffix is never consumed."""
        raw = isinstance(kvpe_cache, ttnn.Tensor)
        storage = kvpe_cache if raw else kvpe_cache.storage
        slot_lo = cache_batch_idx if storage.shape[0] > 1 else 0
        multi_slot = storage.shape[0] > 1
        stripes = self.sp_factor * self.tp_factor
        # Block-cyclic storage is meaningful only in whole global slabs; the slab is sp-wide because
        # block_cyclic_chunk_local is the per-SP-ROW width (each chip holds 1/tp of it).
        slab_global = block_cyclic_chunk_local * self.sp_factor
        # Trace-safe extent: populated_global GROWS per chunk, so a capture would bake this chunk's value
        # into the gather's runtime args and every replay would re-gather only the captured prefix, leaving
        # later chunks attending an unpopulated tail. Hand over the chunk start instead and let the reader
        # derive the extent (and its own page partition) on-device from the same closed form the host uses.
        extent_kwargs = (
            {"gathered_prefix_tensor": metadata[1], "gathered_slab_global": slab_global}
            if metadata is not None
            else {
                "gathered_dim_size": min(
                    storage.shape[2] * stripes,
                    ((populated_global + slab_global - 1) // slab_global) * slab_global,
                )
            }
        )
        assert metadata is not None or extent_kwargs["gathered_dim_size"] > 0
        # Trace-safe slot select: hand over the 1-element slot_id (USER id) tensor instead of the host
        # scalar, and let the reader recompose user_id * layer_num + layer_idx on-device. A host
        # input_batch_index is re-patched per dispatch and a replay never re-runs that patch, so every
        # replay would gather the slot that was live at capture time -- while the KV WRITE above, being
        # metadata-driven, lands in the correct slot. Wrong-slot attention, with no error.
        # Single-slot caches keep the scalar form: there is no slot to get wrong.
        slot_meta_kwargs = (
            {
                "input_batch_index_tensor": metadata[0],
                "batch_slot_num_layers": self.layer_num,
                "batch_slot_layer_idx": cache_batch_idx % self.layer_num,
            }
            if metadata is not None and multi_slot
            else {"input_batch_index": slot_lo}
        )
        output = self._sparse_kv_gather_buffer
        assert output is not None
        # Preconditions of the full-mesh gather -- wrong here means a silently misordered gather.
        # No assert_full_mesh_stripe_order: the gather below passes full_mesh_outer_axis=sp_axis, so it orders its
        # ranks by physical coordinates (SP outermost), the stripe order on either SP axis, not by the cache's
        # row-major label.
        # A cache still declaring the legacy kv-head-on-TP layout reports too few stripes and would
        # under-gather. This is the assertion that catches an allocator which forgot tp_axis.
        assert self._declared_seq_shard_factor(storage) == stripes, (
            f"TP-deduped KVPE cache declares {self._declared_seq_shard_factor(storage)} dim-2 stripes, "
            f"expected sp*tp = {stripes} -- allocate the cache with tp_axis set"
        )
        # One snake across both mesh axes, so only Fabric2D can route it. FABRIC_1D reaches the op and
        # fails its generic neighbor proof instead, which names the symptom rather than this cause.
        fabric = ttnn.get_fabric_config(self.mesh_device)
        assert fabric in (
            ttnn.FabricConfig.FABRIC_2D,
            ttnn.FabricConfig.FABRIC_2D_TORUS_X,
            ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
            ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        ), f"full-mesh KVPE gather requires a 2D fabric config, got {fabric}"
        gather_kwargs = dict(
            dim=2,
            output_tensor=output,
            num_links=self.ccl_num_links,
            cluster_axis=None,
            # SP-major stripes: row-major on the mesh at sp_axis=0, column-major at sp_axis=1.
            full_mesh_outer_axis=self.sp_axis,
            **slot_meta_kwargs,
            **extent_kwargs,
        )
        if raw and output.shape[-1] < storage.shape[-1]:
            gather_kwargs["gather_row_prefix"] = True
        # Externally scheduled resources (#54740): when the caller is overlapping index selection with
        # this gather, the gather runs on its own sub-device core grid and signals through the two
        # semaphores instead of owning the whole compute rectangle. None = the standalone path.
        if overlap_resources is not None:
            gather_kwargs.update(
                subdevice_id=overlap_resources.gather_subdevice_id,
                sub_core_grids=overlap_resources.gather_core_grid,
                ready_semaphore=overlap_resources.ready_semaphore,
                data_valid_semaphore=overlap_resources.data_valid_semaphore,
            )
        gathered = ttnn.experimental.high_bw_all_gather(storage, **gather_kwargs)
        if raw:
            return gathered
        return MlaKvCache(
            format=kvpe_cache.format,
            storage=gathered,
            geometry=kvpe_cache.geometry,
        )

    @staticmethod
    def _declared_seq_shard_factor(t) -> int:
        """Product of mesh extents over the axes whose placement shards tensor dim 2 (mirrors the op's
        tensor_dim_shard_factor)."""
        return declared_seq_shard_factor(t)
