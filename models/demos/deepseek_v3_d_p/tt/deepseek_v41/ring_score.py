# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Score the active slot's striped key cache in absolute pair order."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl

from .slot_storage import STRIPE_ROWS


class RingScore:
    def __init__(self, mesh, stride, *, q_chunk_size=32, k_chunk_size=320, num_links=2):
        self.width = stride * mesh.get_num_devices()
        self.ccl = get_tt_ccl(mesh)
        self.num_links = num_links
        self.program = ttnn.IndexerScoreProgramConfig(q_chunk_size=q_chunk_size, k_chunk_size=k_chunk_size)

    def __call__(self, q, keys, weights, metadata, *, block_max=None, two_level_cutover=0):
        # History.write already selected the slot from the same record. Stripes
        # are whole tiles, so encoding before transport preserves BFP4 groups.
        local = ttnn.to_layout(keys, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat4_b)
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
            topology=ttnn.Topology.Ring,
            num_links=self.num_links,
            program_config=self.program,
            chunk_start_idx_tensor=start,
            valid_end_tensor=end,
            key_compression_ratio=2,
            block_cyclic_chunk_local=2 * STRIPE_ROWS,
            full_mesh_outer_axis=0,
            block_max_output=block_max,
            block_max_from_length=two_level_cutover,
        )
