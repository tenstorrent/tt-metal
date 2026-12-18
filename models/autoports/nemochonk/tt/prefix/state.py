# SPDX-License-Identifier: Apache-2.0
"""One TP4 data-movement program to save or restore every GDP layer on CQ0."""

from pathlib import Path

import ttnn

from ..gdp.prefill_op import cb, core_set


class StateStore:
    def __init__(self, mesh, cache, capacity):
        assert 1 <= capacity <= 32
        self.capacity = capacity
        self.live = [(t[0], t[1]) for t in cache.values() if len(t) == 2]
        assert len(self.live) == 32
        for history, state in self.live:
            assert history.shape[-1] == 2112 and state.shape[-1] == 1024
            assert history.dtype == ttnn.bfloat16 and state.dtype == ttnn.float32

        def allocate(rows, width, dtype):
            return ttnn.empty(
                [rows, width],
                dtype=dtype,
                device=mesh,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.history = allocate(capacity * 32 * 6, 2112, ttnn.bfloat16)
        self.state = allocate(capacity * 32 * 6 * 8, 1024, ttnn.float32)
        self.tensors = [self.history, self.state, *(tensor for pair in self.live for tensor in pair)]
        grid = mesh.compute_with_storage_grid_size()
        self.workers = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)][:96]
        assert len(self.workers) == 96
        self.cores = core_set(self.workers)
        self.cbs = [cb(self.cores, [0], 19)]
        self.compile_args = ttnn.TensorAccessorArgs(self.history).get_compile_time_args()
        self.bases = [(history.buffer_address(), state.buffer_address()) for history, state in self.live]
        # Materialize the generic-op cache entry before any trace starts.
        # Lane and direction are runtime arguments. No key is published.
        self.copy(0, 0, save=True)

    def copy(self, lane, slot, *, save):
        assert 0 <= slot < self.capacity
        args = ttnn.RuntimeArgs()
        common = [self.history.buffer_address(), self.state.buffer_address(), lane, slot, int(save)]
        for i, core in enumerate(self.workers):
            args[core.x][core.y] = [*self.bases[i // 3], i, *common]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).with_name("copy.cpp")),
            core_ranges=self.cores,
            compile_time_args=self.compile_args,
            runtime_args=args,
            config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op(self.tensors, ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=self.cbs))
