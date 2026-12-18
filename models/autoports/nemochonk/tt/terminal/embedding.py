# SPDX-License-Identifier: Apache-2.0
"""Device token slots to three identical wide-residual streams."""

import math
from pathlib import Path

import ttnn

from ..dense import BF16, HIDDEN, args, ring

HERE = Path(__file__).resolve().parent


class Embedding:
    def __init__(self, mesh, ckpt):
        self.mesh = mesh
        self.core = ttnn.CoreCoord(*ring.BOUNDARY_CORE)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        host = ttnn.from_torch(
            ckpt.raw("tok_embeddings.weight"),
            dtype=BF16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.weights = ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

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
        ct = [batch]
        for t in (tokens, self.weights):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        tensors = [tokens, self.weights, res]
        read = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "lookup.cpp"),
            core_ranges=self.cores,
            compile_time_args=ct,
            runtime_args=args(self.core, [t.buffer_address() for t in tensors]),
            config=ttnn.ReaderConfigDescriptor(),
        )
        cb = ttnn.CBDescriptor(
            total_size=128,
            core_ranges=self.cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=128)],
        )
        program = ttnn.ProgramDescriptor(kernels=[read], semaphores=[], cbs=[cb])
        return lambda: ttnn.generic_op(tensors, program)
