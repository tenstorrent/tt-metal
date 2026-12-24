# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Score the active slot's striped key cache in absolute pair order."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl

from .projection import projection_compute_config
from .slot_storage import STRIPE_ROWS

TWO_LEVEL_FROM_KEYS = 262144


class RingScore:
    def __init__(self, mesh, *, q_chunk_size=32, k_chunk_size=32, num_links=2):
        self.ccl = get_tt_ccl(mesh)
        self.num_links = num_links
        self.compute = projection_compute_config(ttnn.MathFidelity.HiFi2)
        self.program = ttnn.IndexerScoreProgramConfig(q_chunk_size=q_chunk_size, k_chunk_size=k_chunk_size)

    def __call__(self, q, keys, weights, metadata, *, block_max=None):
        # History.write staged the served E4M3 values rounded onto BFP8. Stripes
        # are whole tiles, so encoding before transport preserves those groups.
        local = ttnn.to_layout(keys, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
        gathered = self.ccl.get_indexer_ring_k_buffer(local_k=local, sp_axis=None)
        start = ttnn.slice(metadata, [0, 0, 0, 1], [1, 1, 1, 2])
        end = ttnn.slice(metadata, [0, 0, 0, 2], [1, 1, 1, 3])
        return ttnn.experimental.ring_indexer_score_dsa(
            q,
            gathered,
            weights,
            local,
            self.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=None),
            cluster_axis=None,
            topology=ttnn.Topology.Linear if q.dtype == ttnn.bfloat4_b else ttnn.Topology.Ring,
            num_links=self.num_links,
            program_config=self.program,
            compute_kernel_config=self.compute if q.dtype == ttnn.bfloat4_b else None,
            chunk_start_idx_tensor=start,
            valid_end_tensor=end,
            key_compression_ratio=2,
            block_cyclic_chunk_local=2 * STRIPE_ROWS,
            full_mesh_outer_axis=0,
            block_max_output=block_max,
            block_max_from_length=TWO_LEVEL_FROM_KEYS if block_max is not None else 0,
        )
