# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Device-selected slot history and pair selection shared by adjacent Flash blocks."""

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import CHUNK

from .bfp4 import bfp4_round_trip
from .compression import HistoryProjection
from .index_query import TtV41IndexQuery
from .slot_storage import history_buffer


def gather_projection(src, rows, width):
    """Gather one current projection in token order. Chip columns vary fastest."""
    if tuple(src.shape) != (1, 1, rows, width):
        raise ValueError("Expected the local history projection for this source")
    # Remove tile padding before gathering the pair owners' 80 logical rows.
    row = ttnn.all_gather(ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT), dim=2, cluster_axis=1)
    return ttnn.all_gather(row, dim=2, cluster_axis=0)


class History:
    """Only pair owners retain KV and index prefixes for attention.

    One staging buffer holds the active slot for a serial forward. Only the
    prefix through the capped end is defined. The scorer gets a guard region
    so its built-in token mask never hides a legitimate compressed position.
    """

    def __init__(self, storage, layer):
        self.slots = storage.slots
        self.capacity = storage.max_seq_len // 2
        self.kv, self.keys = storage.history(layer)
        self.active_kv = history_buffer(storage.mesh, self.capacity, 512)
        self.active_keys = history_buffer(storage.mesh, self.capacity + CHUNK, 128)

    def write(self, kv, keys, metadata):
        current_keys = None
        for src, dst, live in ((kv, self.kv, self.active_kv), (keys, self.keys, self.active_keys)):
            gathered = gather_projection(src, 80, dst.shape[-1])
            if dst is self.keys:
                current_keys = gathered
            ttnn.experimental.deepseek_prefill.stage_flash_history(metadata, gathered, dst, live)
        return current_keys


def rank_pairs(
    scores,
    positions,
    *,
    block_max=None,
    two_level_cutover=0,
    subdevice_id=None,
    sub_core_grids=None,
    dram_read_noc=None,
):
    """Rank causal pairs, optionally beside a KV gather on another subdevice.

    The cutover counts compressed keys. The two-level path selects 2048 blocks
    and ranks 2048 candidates. Both paths supply at least 1024 sorted ranks
    for the same 512-way position-stable selection.
    """
    return ttnn.experimental.topk_large_indices(
        scores,
        k=1024 if block_max is None else 2048,
        query_positions=positions,
        key_compression_ratio=2,
        block_max_tensor=block_max,
        two_level_cutover=two_level_cutover,
        subdevice_id=subdevice_id,
        sub_core_grids=sub_core_grids,
        dram_read_noc=dram_read_noc,
    )


def select_pairs(metadata, scores, positions, indices, slots, *, block_max=None, two_level_cutover=0):
    ranked = rank_pairs(scores, positions, block_max=block_max, two_level_cutover=two_level_cutover)
    return ttnn.experimental.deepseek_prefill.compose_flash_indices(metadata, scores, ranked, indices, slots)


class PairSource:
    """Each owner projects its own keys once and publishes 512 positions for its readers."""

    def __init__(self, mesh, checkpoint, role, config, served):
        if not role.runs_indexer or role.compress_ratio != 2:
            raise ValueError("Expected a Flash ratio-two index source")
        self.projection = HistoryProjection(mesh, checkpoint, role, config)
        prefix = f"layers.{role.layer_id}.attn.indexer."
        a, b = prefix + "wq_b.weight", prefix + "weights_proj.weight"
        weights = checkpoint.load(a, b)
        self.query = TtV41IndexQuery(mesh, wq_b=weights[a], weights_proj=weights[b])
        self.history = History(served.storage, role.layer_id)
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
        keys = ttnn.to_layout(self.history.active_keys, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat4_b)
        capacity = self.history.capacity
        # The score op only supports ratios 1 and 4 in its built-in mask. Start at
        # the guard so all real scores are present. Shared top-k
        # applies the ratio-two causal bound from the actual device record.
        scores = ttnn.experimental.indexer_score_dsa(
            q, keys, weights, chunk_start_idx=capacity, key_compression_ratio=1
        )
        select_pairs(metadata, scores, positions, self.selected, self.history.slots)
