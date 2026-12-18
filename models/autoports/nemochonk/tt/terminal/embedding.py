# SPDX-License-Identifier: Apache-2.0
"""Device token slots to three identical wide-residual streams."""

import math
from pathlib import Path

import ttnn

from ..dense import BF16, HIDDEN, args, ring

HERE = Path(__file__).resolve().parent


class Embedding:
    """Replicate the table or exchange hidden shards on a TP4 ring at lookup time."""

    _add_sender = ring.DecodeBoundary._add_sender
    _neighbor = ring.DecodeBoundary._neighbor
    cluster_axis = 1
    ring = 4
    fwd_hops = 2
    bwd_hops = 1

    def __init__(self, mesh, ckpt, tp=False):
        self.mesh_device = mesh
        self.core = ttnn.CoreCoord(*ring.BOUNDARY_CORE)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        self.tp = tp
        if tp:
            if tuple(mesh.shape) != (1, 4):
                raise ValueError("Sharded embeddings require a TP4 ring")
            size = mesh.compute_with_storage_grid_size()
            all_cores = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(size.x - 1, size.y - 1))]
            )
            self.sems = [ttnn.create_global_semaphore(mesh, all_cores, 0) for _ in range(2)]
            xy = mesh.worker_core_from_logical_core(self.core)
            self.xy = (xy.x, xy.y)
        # Avoid single multi-GiB mesh uploads. The high four token bits select a segment.
        self.weights = []
        for part in ckpt.raw("tok_embeddings.weight").chunk(16):
            host = ttnn.from_torch(
                part,
                dtype=BF16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=(
                    ttnn.ShardTensor2dMesh(mesh, mesh.shape, dims=(None, 1)) if tp else ttnn.ReplicateTensorToMesh(mesh)
                ),
            )
            self.weights.append(ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG))

    def bind(self, tokens, res, batch=1):
        if not 1 <= batch <= 16 or list(res.shape) != ring.flat_shape(HIDDEN, 9 * batch):
            raise ValueError("Use a contiguous flat residual with 9 pages per row, 1 to 16 rows")
        if (
            tokens.layout != ttnn.ROW_MAJOR_LAYOUT
            or tokens.dtype != ttnn.uint32
            or tokens.shape[-1] != 32
            or math.prod(tokens.shape) != 32
        ):
            raise ValueError("Expected one 128-byte UINT32 page of token slots")
        ct = [batch, int(self.tp)]
        for t in (tokens, self.weights[0]):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rt = [tokens.buffer_address(), res.buffer_address()]
        weights = [t.buffer_address() for t in self.weights]
        sems = [ttnn.get_global_semaphore_address(s) for s in self.sems] if self.tp else []

        def build(rank):
            read = ttnn.KernelDescriptor(
                kernel_source=str(HERE / "lookup.cpp"),
                core_ranges=self.cores,
                compile_time_args=ct,
                runtime_args=args(self.core, [*rt, rank, sems[1] if self.tp else 0, *weights]),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                ),
            )
            cb = ttnn.CBDescriptor(
                total_size=128,
                core_ranges=self.cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=128)],
            )
            sem = [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, self.cores, 0)] if self.tp else []
            return ttnn.ProgramDescriptor(kernels=[read], semaphores=sem, cbs=[cb])

        if self.tp:
            program = ttnn.MeshProgramDescriptor()
            for rank in range(4):
                coord = ttnn.MeshCoordinate(0, rank)
                descriptor = build(rank)
                sender = ttnn.KernelDescriptor(
                    kernel_source=str(HERE / "gather.cpp"),
                    core_ranges=self.cores,
                    compile_time_args=[batch],
                    runtime_args=args(self.core, [res.buffer_address() + rank * 1536, *self.xy, *sems]),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                    ),
                )
                self._add_sender(coord, descriptor, sender)
                program[ttnn.MeshCoordinateRange(coord, coord)] = descriptor
        else:
            program = build(0)

        def run():
            ttnn.generic_op([tokens, *self.weights, res], program)
            return res

        return run
