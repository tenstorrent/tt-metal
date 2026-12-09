// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_gather regime B select on the TRISCs (Refinement 3). Not compute: the UNPACK and PACK TRISCs
// run the same RISC-V integer select as the reader and writer (select_slots, a pure L1 load/store
// copy) on their own slot range of every row group. The unpacker, packer, FPU and SFPU are never
// touched (no hw startup, no tile_regs, no unpack/pack), so fp32 and NaN bits pass unchanged.
// The MATH TRISC has no CB interfaces (firmware skips them), so it stays idle.
//
// Hand-over (all counters are the CB stream registers, which firmware resets at launch):
//   reader  -> TRISC  : cb_select_go received count = groups landed (reader pushes after its barrier)
//   TRISC t -> writer : cb_select_done + t received count = groups this TRISC selected; the writer
//                       waits/pops it before storing the TRISC's slots and freeing the page.
// Group g sits in page g % x_rows_depth of cb_x / cb_index (every push is one page).

#include <cstdint>
#include "api/compute/common.h"
#include "gen_gather_common.hpp"

using namespace g6;

void kernel_main() {
#if defined(UCK_CHLKC_UNPACK) || defined(UCK_CHLKC_PACK)
#if defined(UCK_CHLKC_UNPACK)
    constexpr uint32_t t = 0;
#else
    constexpr uint32_t t = 1;
#endif
    constexpr uint32_t s0 = reader_select_slots + t * trisc_select_slots;
    constexpr uint32_t s1 = s0 + trisc_select_slots;
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);

    // CB base byte addresses (TRISC interfaces hold 16 B units; limit - size is the base).
    const auto& x_cb = get_local_cb_interface(cb_x);
    const auto& idx_cb = get_local_cb_interface(cb_index);
    const uint32_t x_base = (x_cb.fifo_limit - x_cb.fifo_size) << cb_addr_shift;
    const uint32_t idx_base = (idx_cb.fifo_limit - idx_cb.fifo_size) << cb_addr_shift;
    volatile uint32_t* landed = get_cb_tiles_received_ptr(cb_select_go);
    volatile uint32_t* done = get_cb_tiles_received_ptr(cb_select_done + t);

    const uint32_t row_first = unit_start * Q;
    const uint32_t row_end = (unit_start + num_units) * Q;
    uint32_t g = 0;
    uint32_t page = 0;
    for (uint32_t row = row_first; row < row_end; ++g) {
        const uint32_t rows = group_rows(row, row_end, row_first);
        while (static_cast<uint16_t>(*landed - g) == 0) {
        }
        invalidate_l1_cache();
        compiler_fence();
        select_slots(x_base + page * x_page_bytes, idx_base + page * idx_page_bytes, rows, s0, s1);
        asm volatile("fence" ::: "memory");  // the out stores reach L1 before the writer is told
        *done = *done + 1;
        page = page + 1 == x_rows_depth ? 0 : page + 1;
        row += rows;
    }
#endif
}
