# SPDX-License-Identifier: Apache-2.0
"""TP4 index sharing using one or two ring senders per chip."""

import ttnn

from ...dense import ring
from . import KERNELS


class Port:
    _add_sender = ring.DecodeBoundary._add_sender
    _neighbor = ring.DecodeBoundary._neighbor
    cluster_axis = 1
    ring = 4
    fwd_hops = 2
    bwd_hops = 1

    def __init__(self, mesh, core):
        self.mesh_device = mesh
        self.core = core
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        phys = mesh.worker_core_from_logical_core(core)
        self.xy = (phys.x << 16) | phys.y


class Exchange:
    drain = None

    def __init__(self, mesh, core, peers, second=None):
        self.ports = [Port(mesh, core)]
        self.cores = self.ports[0].cores
        if second is not None:
            self.ports.append(Port(mesh, second))
            self.cores = self.cores.merge(self.ports[1].cores)
        self.peers = peers
        self.ready = ttnn.create_global_semaphore(mesh, self.cores, 0)
        self.chunk = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 2048 * 2048
        assert self.chunk >= 2048

    def sender_xy(self, worker):
        return self.ports[worker % len(self.ports)].xy

    def program(self, ct, build, projected=None, dense_groups=False):
        result = ttnn.MeshProgramDescriptor()
        for rank in range(Port.ring):
            coord = ttnn.MeshCoordinate(0, rank)
            desc = build(rank)
            for link, port in enumerate(self.ports):
                rt = ttnn.RuntimeArgs()
                rt[port.core.x][port.core.y] = [
                    rank,
                    ttnn.get_global_semaphore_address(self.ready),
                    port.xy,
                    *self.peers,
                    *([projected.buffer_address()] if projected is not None else []),
                    *([self.drain[0]] if self.drain else []),
                ]
                sender = ttnn.KernelDescriptor(
                    kernel_source=str(KERNELS / ("query_sender.cpp" if projected is not None else "sender.cpp")),
                    defines=([("OWN_QUERIES", "1")] if projected is not None else [])
                    + ([("DENSE_GROUPS", "1")] if dense_groups else [])
                    + ([("NEMO_DSA_LINK", str(link))] if len(self.ports) == 2 else [])
                    + ([("DSA_DRAIN", str(len(ct)))] if self.drain else []),
                    core_ranges=port.cores,
                    compile_time_args=(
                        [*ct, *self.drain[1]]
                        if self.drain
                        else (ct if projected is not None else [*ct[:11], self.chunk])
                    ),
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                )
                port._add_sender(coord, desc, sender, link)
            result[ttnn.MeshCoordinateRange(coord, coord)] = desc
        return result
