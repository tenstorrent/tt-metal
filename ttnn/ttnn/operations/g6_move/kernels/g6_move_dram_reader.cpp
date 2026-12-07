// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_move — DRAM same-spec move, reader half (NCRISC).
//
// A DRAM buffer cannot be moved by a self-aimed read (data lives in a DRAM bank, not in this
// core's L1), so each bank's region [src, src + B) -> [dst, dst + B) is staged through a small
// L1 ring (cb_stage): this kernel reads one walk item into a slot, the writer kernel writes it to
// the destination. The walk (g6_move_walk.hpp) is the same hazard-ordered memmove as the L1
// path: this mover owns slice `seg_idx` of bank `bank_id`'s residues and nobody else touches
// them. Ordering: item k is pushed only after its read completed, and the writer writes item
// k + 1 (which covers item k's source) only after item k + 1 was pushed -> no write precedes
// the read of the bytes it covers. Reads never touch a pending write's destination (the
// destination of item k is the source of an item already read).
//
// Bank addressing is raw (get_noc_addr_from_bank_id), not TensorAccessor pages: the move is a
// byte copy of the whole per-bank region, page boundaries are irrelevant (and every page of the
// bank lies inside the region).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "g6_move_walk.hpp"

void kernel_main() {
    constexpr uint32_t region_bytes = get_compile_time_arg_val(0);  // B
    constexpr uint32_t align = get_compile_time_arg_val(1);         // DRAM alignment
    constexpr uint32_t segments_max = get_compile_time_arg_val(2);  // movers per bank
    constexpr uint32_t min_seg = get_compile_time_arg_val(3);       // MIN_SEG_BYTES knob
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(4);    // STAGE_SLOT_BYTES knob
    constexpr uint32_t cb_stage = get_compile_time_arg_val(5);

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(0);
    const uint32_t seg_idx = get_arg_val<uint32_t>(1);

    g6_move::BankWalk walk(src_addr, dst_addr, region_bytes, align, segments_max, seg_idx, min_seg, slot_bytes);
    uint32_t lo, len;
    DeviceZoneScopedN("G6_MOVE_DRAM_READ");
    while (walk.next(lo, len)) {
        cb_reserve_back(cb_stage, 1);
        const uint32_t l1 = get_write_ptr(cb_stage);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, src_addr + lo), l1, len);
        noc_async_read_barrier();
        cb_push_back(cb_stage, 1);
    }
}
