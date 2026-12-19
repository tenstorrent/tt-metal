# SPDX-License-Identifier: Apache-2.0
"""Exchange the four shortlists within the single decode program."""

import ttnn

from ..dense import ring
from . import KERNELS


class Exchange:
    batch_return = 0
    _add_sender = ring.DecodeBoundary._add_sender
    _neighbor = ring.DecodeBoundary._neighbor
    cluster_axis = 1
    ring = 4
    fwd_hops = 2
    bwd_hops = 1

    def __init__(self, mesh, core, peers, *, owners=False, returns=(), batch=1, packets=0):
        self.owners = owners
        self.packets = packets
        self.returns = returns
        self.batch = batch
        self.mesh_device = mesh
        self.core = core
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        phys = mesh.worker_core_from_logical_core(core)
        self.xy = (phys.x << 16) | phys.y
        self.peers = peers
        self.ready = ttnn.create_global_semaphore(mesh, self.cores, 0)

    def attach(self, coord, program):
        rt = ttnn.RuntimeArgs()
        rt[self.core.x][self.core.y] = [
            int(coord[1]),
            ttnn.get_global_semaphore_address(self.ready),
            self.xy,
            *self.peers,
            *self.returns,
        ]
        defines = [("OWNER_INDEX", "1")] if self.owners else []
        if self.packets:
            assert self.packets in (1, 2) and not self.owners and not self.returns and self.batch == 1
            defines.append(("NEMO_TP_PACKETS", str(self.packets)))
        if self.returns:
            defines = [("PARALLEL_USERS", "1")] if self.batch == 16 else []
        if self.batch_return:
            assert self.batch == 16 and self.owners and len(self.returns) == (19 if self.batch_return & 4 else 3)
            defines.append(("NEMO_BATCH_RETURN", str(self.batch_return)))
        sender = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / ("head_sender.cpp" if self.returns else "exchange.cpp")),
            core_ranges=self.cores,
            compile_time_args=[self.batch] if self.returns else [],
            defines=defines,
            runtime_args=rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        # The residual reduction sender uses link 0.
        self._add_sender(coord, program, sender, link=1)
        return program

    def program(self, build=None, *, existing=None):
        # setup_fabric_connection picks the first free semaphore on the
        # sender. Attach after the residual's reserved semaphore zero.
        # MeshProgramDescriptor.__setitem__ appends instead of replacing.
        result = ttnn.MeshProgramDescriptor()
        for rank in range(self.ring):
            coord = ttnn.MeshCoordinate(0, rank)
            key = ttnn.MeshCoordinateRange(coord, coord)
            result[key] = self.attach(coord, existing[key] if existing is not None else build())
        return result
