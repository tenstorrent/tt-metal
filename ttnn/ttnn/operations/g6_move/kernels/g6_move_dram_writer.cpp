// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_move — DRAM same-spec move, writer half (BRISC). Same walk as the reader (identical CT/RT
// args), so slot k holds item k; writes it to the destination and frees the slot once the write
// has left L1. See g6_move_dram_reader.cpp for the ordering argument.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "g6_move_walk.hpp"

void kernel_main() {
    constexpr uint32_t region_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t align = get_compile_time_arg_val(1);
    constexpr uint32_t segments_max = get_compile_time_arg_val(2);
    constexpr uint32_t min_seg = get_compile_time_arg_val(3);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(5);

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(0);
    const uint32_t seg_idx = get_arg_val<uint32_t>(1);

    g6_move::BankWalk walk(src_addr, dst_addr, region_bytes, align, segments_max, seg_idx, min_seg, slot_bytes);
    uint32_t lo, len;
    DeviceZoneScopedN("G6_MOVE_DRAM_WRITE");
    while (walk.next(lo, len)) {
        cb_wait_front(cb_stage, 1);
        const uint32_t l1 = get_read_ptr(cb_stage);
        noc_async_write(l1, get_noc_addr_from_bank_id<true>(bank_id, dst_addr + lo), len);
        noc_async_writes_flushed();
        cb_pop_front(cb_stage, 1);
    }
    noc_async_write_barrier();
}
