# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The tied vocabulary projection of a 32-row decode batch, one 64 x 17 tile block per worker core.

The weight is the transposed token embedding, padded and split over the two chips of the mesh and over the
cores of each, and it stays in L1. Each core reads the whole activation, multiplies its own 17 output tiles and
writes them back, so a projection costs one program and no weight traffic.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

from ..trajectory import VOCAB

DIM = 2048  # hidden size
SHARD = 64256  # vocabulary columns per chip: VOCAB padded to a tile and halved
WIDTH = 544  # columns per core
TILES = 17  # output tiles per core


class VocabProjection:
    def __init__(self, mesh, weight):
        if tuple(mesh.shape) != (1, 2) or tuple(weight.shape) != (VOCAB, DIM):
            raise ValueError("Expected a 1 by 2 mesh and a tied vocabulary embedding")
        self.mesh = mesh
        grid = mesh.compute_with_storage_grid_size()
        self.nx = grid.x
        self.n = grid.x * grid.y
        if self.n * WIDTH < SHARD:
            raise ValueError(f"Expected at least {-(-SHARD // WIDTH)} worker cores")
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        shard = ttnn.ShardSpec(self.cores, (DIM, WIDTH), ttnn.ShardOrientation.ROW_MAJOR)
        config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard)
        w = F.pad(weight.T, (0, 2 * SHARD - VOCAB)).reshape(DIM, 2, SHARD)
        w = F.pad(w, (0, self.n * WIDTH - SHARD)).reshape(DIM, -1).float()
        self.weight = ttnn.from_torch(
            w,
            device=mesh,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.shard_tensor_to_mesh_mapper(mesh, 1),
            memory_config=config,
        )
        assert self.weight.memory_config().buffer_type == ttnn.BufferType.L1
        self.out = ttnn.from_torch(
            torch.zeros(32, SHARD, dtype=torch.bfloat16),
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.replicate_tensor_to_mesh_mapper(mesh),
        )

    def __call__(self, x):
        def cb(idx, count):
            fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)
            return ttnn.CBDescriptor(total_size=2048 * count, core_ranges=self.cores, format_descriptors=[fmt])

        def dm(file, buf, proc, noc):
            args = ttnn.RuntimeArgs()
            for i in range(self.n):
                args[i % self.nx][i // self.nx] = [buf.buffer_address(), i * TILES]
            return ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).with_name(file)),
                core_ranges=self.cores,
                compile_time_args=ttnn.TensorAccessorArgs(buf).get_compile_time_args(),
                runtime_args=args,
                config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc),
            )

        read = dm("proj_read.cpp", x, ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1)
        write = dm("proj_write.cpp", self.out, ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0)
        math = ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).with_name("proj_math.cpp")),
            core_ranges=self.cores,
            config=ttnn.ComputeConfigDescriptor(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2, dst_full_sync_en=True
            ),
        )
        program = ttnn.ProgramDescriptor(
            kernels=[read, write, math],
            semaphores=[],
            cbs=[cb(0, 64), ttnn.cb_descriptor_from_sharded_tensor(1, self.weight), cb(16, 4)],
        )
        ttnn.generic_op([x, self.weight, self.out], program)
        return self.out
