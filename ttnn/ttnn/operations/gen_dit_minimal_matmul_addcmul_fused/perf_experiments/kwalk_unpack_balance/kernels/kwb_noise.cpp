// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// kwalk_unpack_balance bench: concurrent NoC writes into this core's L1 while the compute walk runs (the op's
// multicast payload landing). Loopback writes of CHUNK bytes (scratch half 0 -> half 1), one every PERIOD cycles,
// until the compute kernel raises the flag (first word of the scratch shard).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t scratch = get_compile_time_arg_val(0);  // byte address of the scratch shard (flag at +0)
    constexpr uint32_t chunk = get_compile_time_arg_val(1);
    constexpr uint32_t period = get_compile_time_arg_val(2);
    constexpr uint32_t half = get_compile_time_arg_val(3);  // bytes per half
    volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    *flag = 0;
    const uint32_t src = scratch + 64;
    const uint32_t dst_l1 = scratch + 64 + half;
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t next = clk[0];
    uint32_t off = 0;
    while (*flag == 0) {
        const uint64_t dst = get_noc_addr(my_x[noc_index], my_y[noc_index], dst_l1 + off);
        noc_async_write(src + off, dst, chunk);
        off += chunk;
        if (off + chunk > half) {
            off = 0;
        }
        next += period;
        while ((int32_t)(clk[0] - next) < 0) {
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
