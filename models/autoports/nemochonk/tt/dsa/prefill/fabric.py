# SPDX-License-Identifier: Apache-2.0
"""TP4 index sharing using one ring sender per chip."""

import ttnn

from ...dense import ring
from . import KERNELS


class Exchange:
    _add_sender = ring.DecodeBoundary._add_sender
    _neighbor = ring.DecodeBoundary._neighbor
    cluster_axis = 1
    ring = 4
    fwd_hops = 2
    bwd_hops = 1

    def __init__(self, mesh, core, peers):
        self.mesh_device = mesh
        self.core = core
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        phys = mesh.worker_core_from_logical_core(core)
        self.xy = (phys.x << 16) | phys.y
        self.peers = peers
        self.ready = ttnn.create_global_semaphore(mesh, self.cores, 0)
        self.chunk = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 2048 * 2048
        assert self.chunk >= 2048

    def program(self, ct, build, projected=None, dense_groups=False):
        result = ttnn.MeshProgramDescriptor()
        for rank in range(self.ring):
            coord = ttnn.MeshCoordinate(0, rank)
            desc = build(rank)
            rt = ttnn.RuntimeArgs()
            rt[self.core.x][self.core.y] = [
                rank,
                ttnn.get_global_semaphore_address(self.ready),
                self.xy,
                *self.peers,
                *([projected.buffer_address()] if projected is not None else []),
            ]
            sender = ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / ("query_sender.cpp" if projected is not None else "sender.cpp")),
                defines=([("OWN_QUERIES", "1")] if projected is not None else [])
                + ([("DENSE_GROUPS", "1")] if dense_groups else []),
                core_ranges=self.cores,
                compile_time_args=ct if projected is not None else [*ct[:11], self.chunk],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            )
            self._add_sender(coord, desc, sender)
            result[ttnn.MeshCoordinateRange(coord, coord)] = desc
        return result
