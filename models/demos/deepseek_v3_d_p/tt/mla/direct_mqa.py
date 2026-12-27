# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Direct multi-query attention with independent K/V projections and a shared sparse indexer."""

from types import SimpleNamespace

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN
from models.demos.deepseek_v3_d_p.tt.kv_ack import zero_cache_padding
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SparseKvDispatchPart, sparse_kv_dispatch_supported
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_transport import SparseKvTransport
from models.demos.deepseek_v3_d_p.tt.projections import hifi4_fp32_config, output_projection
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat
from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import weight_cache_dump_mode


class DirectIndexer(TtIndexer):
    """Fused hidden-state normalization and BF16 projections on a sequence-sharded input."""

    _sequence_sharded_keys = True
    WEIGHT_DTYPES = {**TtIndexer.WEIGHT_DTYPES, "indexer.wq_b": ttnn.bfloat16, "indexer.wk": ttnn.bfloat16}

    @classmethod
    def from_layer(cls, mesh, cfg, w, layer_idx, layout, token_slots, num_links, cache_path):
        data = {k.removeprefix("attention."): v for k, v in w.items() if k.startswith("attention.indexer.")}
        data["indexer.k_norm_bias.weight"] = data.pop("indexer.k_norm.bias")
        config = SimpleNamespace(**cfg)
        config.index_fused_query_norm = True
        config.index_rope_interleave = config.index_hadamard = False
        config.index_rope_dim = 0
        config.index_k_norm_eps = cfg["indexer_norm_eps"]
        config.q_lora_rank = None
        hi = hifi4_fp32_config(mesh)
        return cls(
            cls.extract_host_weights(data),
            config=config,
            mesh_device=mesh,
            sp_axis=0,
            tp_axis=1,
            default_compute_kernel_config=hi,
            hifi4_fp32_compute_kernel_config=hi,
            weight_cache_path=cache_path,
            layer_idx=layer_idx,
            tt_ccl=get_tt_ccl(mesh),
            ccl_num_links=num_links,
            sp_ccl_topology=ttnn.Topology.Linear,
            tp_ccl_topology=ttnn.Topology.Ring,
            seq_len=layout.padded_extent,
            active_seq_len=layout.chunk,
            slot_num=token_slots,
            layer_num=len(layout.layers),
            first_layer_idx=layout.layers[0],
            output_tp_sequence_sharded=True,
        )


class TtDirectMQA(SparseKvTransport):
    """No-RoPE sparse attention with one KV head and a full indexer on each attention layer."""

    # The Q projection already produces one sequence stripe per chip. SDPA
    # returns row-major context for the shared all-to-all back to heads.
    _needs_head_to_seq_reshard = True
    _early_q_reshard = True
    _direct_kv_write = True

    def __init__(self, mesh, cfg, w, layer, *, layout, token_slots, dispatch_from=None, num_links=2, cache_path=None):
        self.heads, self.head_dim = cfg["num_attention_heads"], cfg["head_dim"]
        self.hidden_size = cfg["hidden_size"]
        self.q_width = self.heads * self.head_dim
        if cfg["num_key_value_heads"] != 1 or cfg["v_head_dim"] != self.head_dim:
            raise ValueError("Direct MQA requires one KV head with equal key and value widths")
        if layout.cache_format != MlaKvCacheFormat.SCALED_FP8 or layout.geometry.latent_dim != self.head_dim * 2:
            raise ValueError("Direct MQA stores one scaled value and one scaled key per row")
        if (
            tuple(mesh.shape) != (layout.sp, layout.tp)
            or self.heads % layout.tp
            or layout.chunk % (layout.sp * layout.tp)
        ):
            raise ValueError("Expected whole sequence stripes and TP head groups")
        self.active_seq_len = layout.chunk
        self.logical_depth = layout.max_seq
        self.pad_alignment = layout.pad_alignment
        self.local_rows = layout.chunk // layout.sp
        self.stripe = self.local_rows // layout.tp
        # The dispatch decision uses the chunk start. The score kernel uses its populated length.
        self.two_level_from = None if dispatch_from is None else dispatch_from + self.active_seq_len
        self.indexer = DirectIndexer.from_layer(mesh, cfg, w, layer, layout, token_slots, num_links, cache_path)
        self.layer_num = self.indexer.index_cache_layers
        self.local = layout.dsa.index(layer)
        if self.local != self.indexer._index_layer_idx or self.layer_num != len(layout.dsa):
            raise ValueError("Indexer cache stride does not match stage ownership")
        seq_len = layout.padded_extent
        self.geometry = layout.geometry
        self.mesh = self.mesh_device = mesh
        self.tt_ccl = self.indexer.tt_ccl
        self.sp_axis, self.tp_axis = 0, 1
        self.sp_factor, self.tp_factor = tuple(mesh.shape)
        self.max_seq_len = seq_len
        self.ccl_num_links = num_links
        self._indexer = self.indexer
        self.topk = cfg["index_topk"]
        self._sparse_kv_gather_spec = dict(
            seq_len=seq_len,
            row_width=self.geometry.rope_offset_bytes,
            dtype=layout.cache_format.storage_dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self._sparse_mla_overlap = self.tt_ccl.get_sparse_mla_overlap_resources()
        self._dispatch = None
        self._full_layers_from = None
        rows = self.indexer_indices_shape()[2]
        if (
            dispatch_from is not None
            and dispatch_from < seq_len
            and sparse_kv_dispatch_supported(mesh, rows, seq_len, num_links)
        ):
            self._init_sparse_dispatch(rows, full_layers_from=dispatch_from, presend=False)
        self.tt_ccl.reserve_mla_sparse_kv_gather_rows(**self._sparse_kv_gather_spec, rows=self._sparse_kv_gather_rows())

        def matrix(key, *names):
            weights = [w[f"attention.{name}.weight"] for name in names]
            return ttnn.as_tensor(
                weights[0],
                preprocess=lambda _: torch.cat(weights, 0).T.contiguous(),
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                dtype=ttnn.bfloat8_b,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_file_name=cache_path / f"layer_{layer}.direct_mqa_{key}" if cache_path else None,
                cache_dump_mode=weight_cache_dump_mode(),
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 0)),
            )

        self.qkv = matrix("qvk", "wq", "wv", "wk")
        self.o = ttnn.reshape(matrix("out", "wo"), (self.q_width // self.tp_factor, self.hidden_size))

        # Reuse the scaled-FP8 writer, dispatch and migration row. The unused RoPE field is zero.
        def zero_rope(rows):
            shape = (1, 1, rows, self.geometry.rope_dim)
            return self.tt_ccl.get_layer_shared(
                ("direct_mqa_pad", shape),
                lambda: ttnn.from_torch(
                    torch.zeros(shape, dtype=torch.bfloat16),
                    device=mesh,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                ),
            )

        self.zero_rope = zero_rope(self.local_rows)
        self.local_zero_rope = zero_rope(self.stripe)

    def indexer_indices_shape(self):
        return (1, 1, self.stripe, self.topk)

    def _project(self, x):
        return ttnn.experimental.matmul_reduce_scatter_prefill_split(
            x,
            self.qkv,
            self.q_width,
            cluster_axis=self.tp_axis,
            scatter_dim=-2,
            topology=ttnn.Topology.Ring,
            num_links=self.ccl_num_links,
            compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4),
            memory_config=ttnn.L1_MEMORY_CONFIG,
            split_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _clear_tail(self, cache, slot, end, metadata):
        if metadata is not None or end % self.pad_alignment:
            zero_cache_padding(
                cache,
                self.local,
                self.layer_num,
                self.active_seq_len,
                self.sp_axis,
                self.tp_axis,
                slot=slot,
                end=end,
                metadata=metadata,
                pad_align=self.pad_alignment,
            )

    def write_kv(self, x, cache, slot, start, end, metadata=None):
        # Both paths return one stripe per device in SP-major, TP-minor order.
        # A rotated prefix shifts the source window.
        query, kv = self._project(x)
        direct = self._direct_kv_write and start % self.active_seq_len == 0
        if direct:
            # Socket placeholders and embedding reshapes can label the SP axis replicated.
            # The local block and TP row scatter give exactly the cache's row-major window.
            if tuple(kv.shape) != (1, 1, self.stripe, self.geometry.latent_dim):
                raise ValueError("Expected one KV stripe per chip")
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
        self._clear_tail(cache.kvpe.storage, slot, end, metadata)
        return query

    def __call__(self, x, cache: MlaKvCaches, *, slot, start, end, device_chunk=None):
        if (
            start < 0
            or start % CHUNK_START_ALIGN
            or not start < end <= min(start + self.active_seq_len, self.logical_depth)
            or ((end + self.active_seq_len - 1) // self.active_seq_len) * self.active_seq_len
            > cache.kvpe.storage.shape[2] * self.sp_factor * self.tp_factor
        ):
            raise ValueError("Invalid DSA prefix or cache extent")
        if not 0 <= slot < cache.kvpe.storage.shape[0] // self.layer_num:
            raise ValueError("Invalid DSA slot")
        metadata = device_chunk[0] if device_chunk is not None else None
        if metadata is not None and start % self.active_seq_len:
            raise ValueError("Device-addressed DSA requires a chunk-aligned start")
        return self._forward(x, cache, slot, start, end, metadata, compact=self._full_layer_dispatches(start, metadata))

    def warm_eager_transport(self, cache):
        """Warm rotated writes and the scalar K/V plan on the already populated first stripe."""
        x = ttnn.zeros(
            (1, 1, self.local_rows, self.hidden_size // self.tp_factor),
            device=self.mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        # An unaligned end also warms both host-scalar cache clears. Use
        # the existing first stripe for dispatch without borrowing a long slot.
        out = self._forward(
            x, cache, 0, CHUNK_START_ALIGN, self.active_seq_len - 1, None, compact=self._dispatch is not None
        )
        ttnn.deallocate(out)
        ttnn.deallocate(x)

    def _forward(self, x, cache, slot, start, end, metadata, *, compact):
        # Every layer selects its own keys. A previous layer's plan cannot be reused.
        if self._dispatch is not None:
            self._dispatch.invalidate()
        scores = self.indexer.score(
            x,
            None,
            self.local_rows,
            start_pos=start,
            cache_user_id=slot,
            index_kv_cache=cache.index,
            # A gather capture never reads block maxima. Mixed F4 dispatch
            # still lets each lane switch search at its own populated length.
            two_level_from=self.two_level_from if compact else None,
            actual_end=end,
            metadata=metadata,
        )
        self._clear_tail(cache.index, slot, end, metadata)
        query = self.write_kv(x, cache, slot, start, end, metadata)
        vk = cache.kvpe.storage
        batch = slot * self.layer_num + self.local
        if compact:
            indices = self._select_for_dispatch(scores)
            del scores
            # A full layer selects its own rows and sends them once. TTNN
            # trace replay rebuilds the plan from the current user metadata.
            plan = self._sparse_dispatch_plan(indices, start, metadata, record_routes=False)
            prefix = self._kv_send(
                vk,
                self._sparse_kv_gather_buffer,
                plan,
                SparseKvDispatchPart.ALL,
                self._sparse_dispatch_slot_kwargs(vk, batch, metadata),
            )
            indices = plan.compact_indices
            # This layer owns its selections. Release its plan after the only
            # send, before an eager terminal chunk can leave scratch live at
            # trace replay. The planner retains its inbox.
            self._dispatch.invalidate()
        else:
            indices, prefix = self._select_and_gather_overlapped(
                selection_state=scores,
                kvpe_cache=vk,
                cache_batch_idx=batch,
                populated_global=end,
                seq_len_local=self.local_rows,
                metadata=metadata,
            )
            del scores
        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            query, num_heads=self.heads, num_kv_heads=0, transpose_k_heads=False
        )
        q = ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT)
        att = self._sparse_attention(
            q,
            prefix,
            indices,
            v_dim=self.head_dim,
            kv_format=cache.kvpe.format.sparse_sdpa_format,
            separate_kv=True,
            scale=self.head_dim**-0.5,
            block_cyclic_chunk_local=self.local_rows,
            compact=compact,
        )
        head_sharded = self._restore_head_shards(att, ttnn.DRAM_MEMORY_CONFIG)
        rows = ttnn.experimental.nlp_concat_heads(head_sharded)
        return output_projection(rows, self.o, ttnn.MathFidelity.HiFi4, num_links=self.ccl_num_links)
