// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A real L1 ECC halt while NCRISC writes on BRISC's NOC (SHARED_DISJOINT_TRAFFIC), through the command buffer the halt
// handler's PMM message uses. NCRISC counts at count_addr and writes the 16 bytes there to dst_addr on core
// (dst_x, dst_y) without end, with stateful writes that keep the destination coordinate in the command buffer. After
// issuing each write it stores the count at count_addr + 16, so a write that never reaches the destination shows. Once
// NCRISC has written min_writes times, BRISC raises IRQ 3 through the watchdog's software interrupt.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t count_addr = get_arg(args::count_addr);
    volatile tt_l1_ptr uint32_t* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count_addr);
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t dst_x = get_arg(args::dst_x);
    constexpr uint32_t dst_y = get_arg(args::dst_y);
    constexpr uint32_t dst_addr = get_arg(args::dst_addr);
    volatile tt_l1_ptr uint32_t* issued = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count_addr + 16);
    noc_async_write_one_packet_set_state(get_noc_addr(dst_x, dst_y, dst_addr), 16);
    for (uint32_t n = 1;; n++) {
        *count = n;
        noc_async_write_one_packet_with_state(count_addr, dst_addr);
        *issued = n;
    }
#else
    constexpr uint32_t min_writes = get_arg(args::min_writes);
    do {
        invalidate_l1_cache();
    } while (*count < min_writes);
    *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WDT_CNTL) = 1u << 2;
    volatile uint32_t keep_spinning = 1;
    while (keep_spinning != 0) {
    }
#endif
}
