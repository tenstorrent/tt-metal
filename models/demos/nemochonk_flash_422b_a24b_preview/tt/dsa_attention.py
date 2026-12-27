# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Direct Flash MQA with single-owner decode pages and the shared ring indexer."""

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SparseKvDispatchPart, sparse_kv_dispatch_supported
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_transport import SparseKvTransport

from .indexer import FABRIC_LINKS, SPARSE_DISPATCH_FROM, TWO_LEVEL_FROM, FlashIndexer
from .kv_cache import KV_FORMAT, KV_GEOMETRY, AttentionCache
from .kv_layout import KV_PAD_ALIGNMENT
from .projections import output_projection
from .stage import CHUNK, DEPTH


class FlashDsa(SparseKvTransport):
    """4×4 direct queries over a single-owner decode cache. Input and output are sharded on sequence and hidden.

    Override indices only for fixed-ID tests. This bypasses the index cache update.
    """

    # The Q projection already produces 160 sequence rows per chip. SDPA
    # returns row-major context for the shared all-to-all back to heads.
    _needs_head_to_seq_reshard = True
    _early_q_reshard = True
    _direct_kv_write = True
    # Both transports stop after the FP32 scales. Only the persistent
    # cache needs the unused RoPE suffix for D-gen migration.
    _dispatch_vk_only = True

    def __init__(self, mesh, cfg, w, *, layer_idx, first_layer_idx, layer_num, seq_len, slots=1, packed=False):
        self.indexer = FlashIndexer.from_layer(
            mesh,
            cfg,
            w,
            layer_idx=layer_idx,
            first_layer_idx=first_layer_idx,
            layer_num=layer_num,
            seq_len=seq_len,
            slots=slots,
        )
        self.packed = packed
        self.layer_num = self.indexer._index_cache_layers
        self.local = self.indexer._index_layer_idx
        self.mesh = self.mesh_device = mesh
        self.tt_ccl = self.indexer.tt_ccl
        self.sp_axis, self.tp_axis = 0, 1
        self.sp_factor, self.tp_factor = tuple(mesh.shape)
        self.active_seq_len = CHUNK
        self.max_seq_len = seq_len
        self.ccl_num_links = FABRIC_LINKS
        self._indexer = self.indexer
        self.topk = cfg["index_topk"]
        self._sparse_kv_gather_spec = dict(
            seq_len=seq_len,
            row_width=KV_GEOMETRY.rope_offset_bytes,
            dtype=KV_FORMAT.storage_dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self._sparse_mla_overlap = self.tt_ccl.get_sparse_mla_overlap_resources("auto")
        self._dispatch = None
        self._full_layers_from = None
        rows = self.indexer_indices_shape()[2]
        if SPARSE_DISPATCH_FROM < seq_len and sparse_kv_dispatch_supported(mesh, rows, seq_len, FABRIC_LINKS):
            self._dispatch = self.tt_ccl.get_sparse_kv_dispatch_planner(FABRIC_LINKS)
            self._full_layers_from = SPARSE_DISPATCH_FROM
            self._dispatch_stripe_chunk = rows
            self._dispatch_geometry = dict(distinct_rows=rows * self.topk, max_rows=seq_len, stripe_chunk=rows)
            self._dispatch.dispatch_semaphores(grid_key=(False, rows))
        self.tt_ccl.reserve_mla_sparse_kv_gather_rows(**self._sparse_kv_gather_spec, rows=self._sparse_kv_gather_rows())

        def matrix(*names):
            weights = [w[f"attention.{name}.weight"] for name in names]
            weight = torch.cat(weights, 0).T.contiguous()
            return ttnn.from_torch(
                weight,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                dtype=ttnn.bfloat8_b,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 0)),
            )

        self.qkv = matrix("wq", "wv", "wk")
        self.o = ttnn.reshape(matrix("wo"), (2048, 5632))

        # Preserve the K3.1 512+64 cache row for the shared writer, dispatch and
        # migration. Only the 512 FP8 channels participate in Flash attention.
        def zero_rope(rows):
            shape = (1, 1, rows, KV_GEOMETRY.rope_dim)
            return self.tt_ccl.get_layer_shared(
                ("flash_attention_pad", shape),
                lambda: ttnn.from_torch(
                    torch.zeros(shape, dtype=torch.bfloat16),
                    device=mesh,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                ),
            )

        self.zero_rope = zero_rope(CHUNK // self.sp_factor)
        self.local_zero_rope = zero_rope(CHUNK // (self.sp_factor * self.tp_factor))

    def indexer_indices_shape(self):
        return (1, 1, CHUNK // (self.sp_factor * self.tp_factor), self.topk)

    def _project(self, x):
        return ttnn.experimental.matmul_reduce_scatter_prefill_split(
            x,
            self.qkv,
            8192,
            cluster_axis=self.tp_axis,
            scatter_dim=-2,
            topology=ttnn.Topology.Ring,
            num_links=FABRIC_LINKS,
            compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4),
            memory_config=ttnn.L1_MEMORY_CONFIG,
            split_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _clear_tail(self, cache, slot, start, end, metadata):
        # A recycled slot can hold stale data through the migration boundary,
        # including records owned by the next chip.
        if metadata is not None and (self.packed or end - start < CHUNK):
            # A packed replay can have a short lane in any position. The
            # device end makes the clear a no-op for a full aligned lane.
            ttnn.experimental.deepseek_prefill.zero_padded_kv_cache(
                cache,
                metadata[0],
                metadata[2],
                self.local,
                self.layer_num,
                CHUNK,
                0,
                pad_align=KV_PAD_ALIGNMENT,
                tp_axis=self.tp_axis,
            )
        elif end % KV_PAD_ALIGNMENT:
            ttnn.experimental.deepseek_prefill.zero_padded_kv_cache(
                cache, slot, self.local, self.layer_num, end, CHUNK, 0, pad_align=KV_PAD_ALIGNMENT, tp_axis=self.tp_axis
            )

    def write_kv(self, x, cache, slot, start, end, metadata=None):
        # Both paths return 160-row windows in SP-major, TP-minor order.
        # A rotated prefix shifts the source window.
        query, kv = self._project(x)
        direct = self._direct_kv_write and start % CHUNK == 0
        if direct:
            # Socket placeholders and embedding reshapes can label the SP axis replicated.
            # The local block and TP row scatter give exactly the cache's row-major window.
            if tuple(kv.shape) != (1, 1, CHUNK // (self.sp_factor * self.tp_factor), KV_GEOMETRY.latent_dim):
                raise ValueError("Expected one Flash KV stripe per chip")
            kv.update_tensor_topology(cache.kvpe.storage.tensor_topology())
        rows = kv if direct else ttnn.all_gather(kv, dim=2, cluster_axis=self.tp_axis)
        self._update_kv_cache(
            cache.kvpe,
            (rows, self.local_zero_rope if direct else self.zero_rope),
            cache_user_id=slot,
            cache_layer_idx=self.local,
            kv_actual_isl=start,
            actual_end=end,
            metadata=metadata,
            tp_axis=None if direct else self.tp_axis,
            full_mesh=direct,
        )
        self._clear_tail(cache.kvpe.storage, slot, start, end, metadata)
        return query

    def __call__(self, x, cache: AttentionCache, *, slot, start, end, indices=None, device_chunk=None):
        if (
            start < 0
            or start % CHUNK_START_ALIGN
            or not start < end <= min(start + 2560, DEPTH)
            or ((end + CHUNK - 1) // CHUNK) * CHUNK > cache.kvpe.storage.shape[2] * 16
        ):
            raise ValueError("Invalid DSA prefix or cache extent")
        if not 0 <= slot < cache.kvpe.storage.shape[0] // self.layer_num:
            raise ValueError("Invalid DSA slot")
        metadata = device_chunk[0] if device_chunk is not None else None
        if metadata is not None and start % CHUNK:
            raise ValueError("Device-addressed DSA requires a chunk-aligned start")
        return self._forward(
            x, cache, slot, start, end, indices, metadata, compact=self._full_layer_dispatches(start, metadata)
        )

    def warm_eager_transport(self, cache):
        """Warm rotated writes and the scalar K/V plan on the already populated first stripe."""
        x = ttnn.zeros((1, 1, 640, 1408), device=self.mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        # Traces compile the device-scalar variants. An eager tail after the
        # crossover also needs the host-scalar plan and dispatch. Send rows
        # from the real warm-up prefix without borrowing a long user slot.
        out = self._forward(x, cache, 0, CHUNK_START_ALIGN, CHUNK, None, None, compact=self._dispatch is not None)
        ttnn.deallocate(out)
        ttnn.deallocate(x)

    def _forward(self, x, cache, slot, start, end, indices, metadata, *, compact):
        # Every Flash DSA layer is full. The following DSA has independent
        # keys and queries, so a plan or IDs from this layer cannot be reused.
        if self._dispatch is not None:
            self._dispatch.invalidate()
        scores = None
        if indices is None:
            scores = self.indexer.score(
                x,
                None,
                640,
                start_pos=start,
                cache_user_id=slot,
                index_kv_cache=cache.index_key,
                # A gather capture never reads block maxima. Mixed F4 dispatch
                # still lets each lane switch search at its own populated length.
                two_level_from=TWO_LEVEL_FROM if compact else None,
                actual_end=end,
                metadata=metadata,
            )
            self._clear_tail(cache.index_key, slot, start, end, metadata)
        query = self.write_kv(x, cache, slot, start, end, metadata)
        vk = cache.kvpe.storage
        batch = slot * self.layer_num + self.local
        if compact:
            if scores is not None:
                local = self.indexer.select_local(scores, sub_core_grids=self._sparse_mla_overlap.topk_core_grid)
                indices = self.indexer.finalize_distribution(local, scores)
                del scores
            # A Flash layer selects its own rows and sends them once. TTNN
            # trace replay rebuilds the plan from the current user metadata.
            plan = self._sparse_dispatch_plan(indices, start, metadata, record_routes=False)
            prefix = self._kv_send(
                vk,
                self._sparse_kv_gather_buffer,
                plan,
                SparseKvDispatchPart.ALL,
                self._sparse_dispatch_slot_kwargs(vk, batch, metadata),
                scaled_fp8_vk=self._dispatch_vk_only,
            )
            indices = plan.compact_indices
            # This layer owns its selections. Release its plan after the only
            # send, before an eager terminal chunk can leave scratch live at
            # trace replay. The planner retains its inbox.
            self._dispatch.invalidate()
        else:
            if scores is None:
                prefix = self._gather_kvpe_prefix(
                    vk, batch, end, block_cyclic_chunk_local=CHUNK // 4, metadata=metadata
                )
            else:
                indices, prefix = self._select_and_gather_overlapped(
                    selection_state=scores,
                    kvpe_cache=vk,
                    cache_batch_idx=batch,
                    populated_global=end,
                    seq_len_local=CHUNK // 4,
                    metadata=metadata,
                )
                del scores
        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(query, num_heads=32, num_kv_heads=0, transpose_k_heads=False)
        q = ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT)
        att = self._sparse_attention(
            q,
            prefix,
            indices,
            v_dim=256,
            kv_format=ttnn.transformer.SparseKVFormat.SCALED_FP8_VK,
            scale=256**-0.5,
            block_cyclic_chunk_local=CHUNK // self.sp_factor,
            compact=compact,
        )
        head_sharded = self._restore_head_shards(att, ttnn.DRAM_MEMORY_CONFIG)
        rows = ttnn.experimental.nlp_concat_heads(head_sharded)
        return output_projection(rows, self.o, ttnn.MathFidelity.HiFi4)
