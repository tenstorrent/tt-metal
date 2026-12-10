// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prefix down matmul split over K (fused_sp_down.py): reader (NCRISC, NOC0). Streams this core's weight tiles (one
// contiguous block in one DRAM bank: column 2i over the group's k range, then column 2i + 1) into a ring of RING reads
// of UNIT tiles, DEPTH reads in flight (transaction ids 1..4: trid 0 barriers never return).
// Compile-time args: UNIT, RING, DEPTH. Runtime args: w_addr, bank, byte offset in the bank, number of reads
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t UNIT = get_compile_time_arg_val(0);
    constexpr uint32_t RING = get_compile_time_arg_val(1);
    constexpr uint32_t DEPTH = get_compile_time_arg_val(2);
    constexpr uint32_t cb_w = 1;
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t w_off = get_arg_val<uint32_t>(2);
    const uint32_t total = get_arg_val<uint32_t>(3);
    const uint32_t ub = UNIT * get_tile_size(cb_w);
    const uint32_t ring_bytes = RING * ub;
    const uint32_t base = get_write_ptr(cb_w);

    uint32_t pushed = 0, off = 0;
    for (uint32_t i = 0; i < total; ++i) {
        cb_reserve_back(cb_w, (i - pushed + 1) * UNIT);
        noc_async_read_set_trid(1 + (i & 3));
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, w_addr + w_off + i * ub), base + off, ub);
        off = off + ub == ring_bytes ? 0 : off + ub;
        if (i + 1 - pushed >= DEPTH) {
            noc_async_read_barrier_with_trid(1 + (pushed & 3));
            cb_push_back(cb_w, UNIT);
            ++pushed;
        }
    }
    while (pushed < total) {
        noc_async_read_barrier_with_trid(1 + (pushed & 3));
        cb_push_back(cb_w, UNIT);
        ++pushed;
    }
    noc_async_read_set_trid(0);
}
