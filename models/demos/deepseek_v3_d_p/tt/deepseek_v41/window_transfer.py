# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Gather the 32 window projections in token order into one borrowed row-major staging buffer."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl


class WindowTransfer:
    def __init__(self, mesh):
        rows, cols = mesh.shape
        if (rows, cols) != (8, 4):
            raise ValueError("Flash window transfer requires an 8 by 4 mesh")
        self.topology = ttnn.TensorTopology(
            ttnn.MeshShape(rows, cols),
            [ttnn.PlacementShard(2), ttnn.PlacementShard(2)],
            [ttnn.MeshCoordinate(r, c) for r in range(rows) for c in range(cols)],
        )
        self.staging = ttnn.empty(
            (1, 1, 5120, 512),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.ready, self.valid = get_tt_ccl(mesh).get_mla_high_bw_gather_semaphores()

    def gather(self, kv):
        # Each chip emits its own 160 contiguous queries in row-major chip order.
        # Indexed RoPE can inherit a flattened or replicated topology from its projection.
        kv.update_tensor_topology(self.topology)
        return ttnn.experimental.high_bw_all_gather(
            kv,
            dim=2,
            output_tensor=self.staging,
            cluster_axis=None,
            full_mesh_outer_axis=0,
            num_links=2,
            ready_semaphore=self.ready,
            data_valid_semaphore=self.valid,
        )

    def land(self, kv, metadata, ring, indices):
        kv.update_tensor_topology(self.topology)
        ttnn.experimental.gather_flash_window(kv, metadata, ring, indices, self.ready, self.valid)
