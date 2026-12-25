# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mean chip clock over an interval. The clock falls under load (power limit), so times of long runs are only comparable in cycles."""

import time

import ttnn


class Clock:
    """The wall clock counter of one core, which counts the chip's clock: ticks per host time = mean clock of an interval."""

    SRC = """#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    p[0] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    p[1] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_H);
}"""

    def __init__(self, dev):
        self.dev = dev
        self.core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        self.t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, 16]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            dev,
            ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(self.core, [1, 16], ttnn.ShardOrientation.ROW_MAJOR),
            ),
        )
        self()

    def __call__(self):
        """-> (host seconds, chip ticks)"""
        k = ttnn.KernelDescriptor(
            kernel_source=self.SRC,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.core,
            compile_time_args=[],
            runtime_args=[(ttnn.CoreCoord(0, 0), [self.t.buffer_address()])],
            config=ttnn.WriterConfigDescriptor(),
        )
        ttnn.generic_op([self.t, self.t], ttnn.ProgramDescriptor(kernels=[k], cbs=[], semaphores=[]))
        ttnn.synchronize_device(self.dev)
        now = time.perf_counter()
        v = ttnn.to_torch(self.t).view(-1).long() & 0xFFFFFFFF
        return now, int(v[0]) + (int(v[1]) << 32)
