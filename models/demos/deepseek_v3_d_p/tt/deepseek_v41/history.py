# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Device-selected slot history and pair selection shared by adjacent Flash blocks."""

import ttnn

from .attention import DEPTH, run_workers
from .bfp4 import bfp4_round_trip
from .compression import HistoryProjection
from .index_query import TtV41IndexQuery


class History:
    """Replicated correctness path. Each slot has separate KV and index storage.

    One staging buffer holds the active slot for a serial forward. Only the
    prefix through the capped end is defined. The scorer gets a guard region
    so its built-in token mask never hides a legitimate compressed position.
    """

    def __init__(self, mesh, slots, max_seq_len, ratio):
        if ratio not in (1, 2) or max_seq_len % 512 or slots < 1:
            raise ValueError("Expected one or more slots with a multiple of 512 token positions")
        self.slots, self.ratio, self.capacity = slots, ratio, max_seq_len // ratio

        def alloc(rows, width):
            return ttnn.zeros((1, 1, rows, width), dtype=ttnn.bfloat16, device=mesh, layout=ttnn.ROW_MAJOR_LAYOUT)

        self.kv = alloc(slots * self.capacity, 512)
        self.keys = alloc(slots * self.capacity, 128)
        self.active_kv = alloc(self.capacity, 512)
        self.active_keys = alloc(self.capacity + (5120 if ratio == 2 else 0), 128)

    def write(self, kv, keys, metadata):
        current_keys = None
        for src, dst, live in ((kv, self.kv, self.active_kv), (keys, self.keys, self.active_keys)):
            if tuple(src.shape) != (1, 1, 160 // self.ratio, dst.shape[-1]):
                raise ValueError("Expected the local history projection for this source")
            # Ratio-two owners have 80 logical rows, so remove tile padding
            # before gathering. Chip columns vary fastest.
            row = ttnn.all_gather(ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT), dim=2, cluster_axis=1)
            gathered = ttnn.all_gather(row, dim=2, cluster_axis=0)
            if dst is self.keys:
                current_keys = gathered
            run_workers(
                "history.cpp",
                [metadata, gathered, dst, live],
                [self.slots, self.capacity, self.ratio, 2 * dst.shape[-1]],
                16448,
            )
        return current_keys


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
        self.history = History(mesh, served.slots, served.max_seq_len, 2)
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
        # Main only supports ratios 1 and 4 in its built-in mask. Start at
        # the guard so all real scores are present. The selection kernel
        # applies the ratio-two causal bound from the actual device record.
        scores = ttnn.experimental.indexer_score_dsa(
            q, keys, weights, chunk_start_idx=capacity, key_compression_ratio=1
        )
        if (
            tuple(scores.shape) != (1, 1, 160, capacity + 5120)
            or scores.layout != ttnn.ROW_MAJOR_LAYOUT
            or scores.dtype != ttnn.bfloat16
        ):
            raise ValueError("Expected row-major BF16 pair scores for all 160 local queries")
        run_workers(
            "select_pairs.cpp",
            [metadata, scores, self.selected],
            [capacity, self.history.slots * DEPTH],
            2 * capacity + 3648,
        )

    def extend(self, table):
        return ttnn.concat([table, self.history.active_kv], dim=2), self.selected
