// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// One local timestamp per chip. Only subtract timestamps from the same chip.
void kernel_main() {
    const auto out = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0), 64);
    const uint32_t ptr = (get_write_ptr(0) + 63) & ~63u;
    auto stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ptr);
    uint32_t hi, lo;
    do {
        hi = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_H);
        lo = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    } while (hi != reg_read(RISCV_DEBUG_REG_WALL_CLOCK_H));
    stamp[0] = lo;
    stamp[1] = hi;
    noc_async_write(ptr, out.get_noc_addr(get_arg_val<uint32_t>(1)), 8);
    noc_async_write_barrier();
}
