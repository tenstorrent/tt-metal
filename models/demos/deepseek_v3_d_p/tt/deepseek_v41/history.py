# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Device-selected slot history and pair selection shared by adjacent Flash blocks."""

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import CHUNK

from .bfp4 import bfp4_round_trip
from .compression import HistoryProjection
from .index_query import TtV41IndexQuery
from .slot_storage import SLAB_ROWS, history_buffer, history_shard, history_stride, uint32_buffer


def gather_projection(src, rows, width):
    """Gather one current projection in token order. Chip columns vary fastest."""
    if tuple(src.shape) != (1, 1, rows, width):
        raise ValueError("Expected the local history projection for this source")
    # Remove tile padding before gathering the pair owners' 80 logical rows.
    row = ttnn.all_gather(ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT), dim=2, cluster_axis=1)
    return ttnn.all_gather(row, dim=2, cluster_axis=0)


class HistoryScratch:
    """One serial stage owns these buffers from the owner through its final attention reader."""

    def __init__(self, storage):
        mesh = storage.mesh
        self.capacity = storage.max_seq_len // 2
        self.stride = history_stride(self.capacity)
        self.prefix = uint32_buffer(mesh, 1, 1, 1, 1)
        self.kv_shard = history_shard(mesh, 1, self.stride, 512)
        self.key_shard = history_shard(mesh, 1, self.stride, 128)
        self.kv_gather = history_buffer(mesh, self.stride * 32, 512)
        self.key_gather = history_buffer(mesh, self.stride * 32, 128)
        self.kv = history_buffer(mesh, self.capacity, 512)
        self.keys = history_buffer(mesh, self.capacity + CHUNK, 128)  # Mask guard for indexer_score_dsa.

    def gather(self, metadata, shard, gathered, active):
        # The kernel writes max(committed pairs - one slab, 0) on every replay.
        # The collective adds one slab, rounding up within each chip's fixed stride.
        ttnn.experimental.high_bw_all_gather(
            shard,
            dim=2,
            output_tensor=gathered,
            num_links=2,
            cluster_axis=None,
            full_mesh_outer_axis=0,
            gathered_prefix_tensor=self.prefix,
            gathered_slab_global=SLAB_ROWS,
        )
        return ttnn.experimental.deepseek_prefill.restore_flash_history(metadata, gathered, active)


class History:
    """Private slot shards are persistent. Active projections are borrowed until the next pair owner."""

    def __init__(self, storage, layer, scratch):
        self.slots = storage.slots
        self.capacity = scratch.capacity
        self.stride = scratch.stride
        self.kv, self.keys = storage.history(layer)
        self.scratch = scratch
        self.active_kv = scratch.kv
        self.active_keys = scratch.key_shard

    def write(self, kv, keys, metadata):
        # A 32-token resume shifts the first pair by 16 rows. Gather just the
        # incoming projections before routing by absolute pair ID on device.
        def stage(src, dst, shard):
            gathered = gather_projection(src, 80, dst.shape[-1])
            ttnn.experimental.deepseek_prefill.stage_flash_history(
                metadata, gathered, dst, shard, self.scratch.prefix, self.capacity
            )
            return gathered

        stage(kv, self.kv, self.scratch.kv_shard)
        current_keys = stage(keys, self.keys, self.active_keys)
        self.scratch.gather(metadata, self.scratch.kv_shard, self.scratch.kv_gather, self.active_kv)
        return current_keys

    def gather_keys(self, metadata):
        return self.scratch.gather(metadata, self.active_keys, self.scratch.key_gather, self.scratch.keys)


def select_pairs(metadata, scores, positions, indices, slots):
    # Top-k ranks the same absolute positions consumed by RoPE. Keep extra
    # candidates to resolve ties at rank 512 in increasing position order.
    ranked = ttnn.experimental.topk_large_indices(scores, k=1024, query_positions=positions, key_compression_ratio=2)
    return ttnn.experimental.deepseek_prefill.compose_flash_indices(metadata, scores, ranked, indices, slots)


class PairSource:
    """Each owner projects its own keys once and publishes 512 positions for its readers."""

    def __init__(self, mesh, checkpoint, role, config, served, scratch):
        if not role.runs_indexer or role.compress_ratio != 2:
            raise ValueError("Expected a Flash ratio-two index source")
        self.projection = HistoryProjection(mesh, checkpoint, role, config)
        prefix = f"layers.{role.layer_id}.attn.indexer."
        a, b = prefix + "wq_b.weight", prefix + "weights_proj.weight"
        weights = checkpoint.load(a, b)
        self.query = TtV41IndexQuery(mesh, wq_b=weights[a], weights_proj=weights[b])
        self.history = History(served.storage, role.layer_id, scratch)
        self.served = served
        self.layer = role.layer_id
        self.selected = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 160, 640]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def update(self, norm, latent, rope, metadata, angles, positions):
        kv, keys = self.projection(norm, angles, positions)
        gathered = self.history.write(bfp4_round_trip(kv), keys, metadata)
        self.served.history(self.layer, metadata, self.history.active_kv, gathered)
        q, weights = self.query(latent, norm, rope)
        keys = self.history.gather_keys(metadata)
        keys = ttnn.to_layout(keys, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat4_b)
        capacity = self.history.capacity
        # The score op only supports ratios 1 and 4 in its built-in mask. Start at
        # the guard so all real scores are present. Shared top-k
        # applies the ratio-two causal bound from the actual device record.
        scores = ttnn.experimental.indexer_score_dsa(
            q, keys, weights, chunk_start_idx=capacity, key_compression_ratio=1
        )
        select_pairs(metadata, scores, positions, self.selected, self.history.slots)
