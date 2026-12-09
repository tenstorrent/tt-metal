// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_move — staged same-spec move, writer half (BRISC). Same walk as the reader (identical CT/RT
// args), so slot k holds item k; writes it to the destination and frees the slot once the write
// has left L1. See gen_move_stage_reader.cpp for the ordering argument.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "gen_move_zone.hpp"
#include "gen_move_walk.hpp"

void kernel_main() {
    constexpr uint32_t region_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t align = get_compile_time_arg_val(1);
    constexpr uint32_t segments_max = get_compile_time_arg_val(2);
    constexpr uint32_t min_seg = get_compile_time_arg_val(3);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(5);
    constexpr uint32_t is_dram = get_compile_time_arg_val(6);
    constexpr uint32_t residue_chunk = get_compile_time_arg_val(8);  // RESIDUE_CHUNK_BYTES knob

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(0);
    const uint32_t seg_idx = get_arg_val<uint32_t>(1);

    gen_move::BankWalk walk(
        src_addr,
        dst_addr,
        region_bytes,
        align,
        segments_max,
        seg_idx,
        min_seg,
        residue_chunk,
        /*staged=*/true,
        slot_bytes);
    uint32_t lo, len;
    G6_ZONE("G6_MOVE_STAGE_WRITE");
    while (walk.next(lo, len)) {
        cb_wait_front(cb_stage, 1);
        uint64_t dst_noc;
        if constexpr (is_dram) {
            dst_noc = get_noc_addr_from_bank_id<true>(bank_id, dst_addr + lo);
        } else {
            dst_noc = get_noc_addr(dst_addr + lo);
        }
        noc_async_write(get_read_ptr(cb_stage), dst_noc, len);
        noc_async_writes_flushed();
        cb_pop_front(cb_stage, 1);
    }
    noc_async_write_barrier();
}
