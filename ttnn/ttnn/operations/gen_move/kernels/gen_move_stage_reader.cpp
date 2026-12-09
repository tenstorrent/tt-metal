// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_move — staged same-spec move, reader half (NCRISC).
//
// Each bank's region [src, src + B) -> [dst, dst + B) is memmoved through a small L1 ring
// (cb_stage): this kernel reads walk items into slots, the writer kernel writes them out.
//   IS_DRAM = 1: a DRAM bank (`bank_id`), any worker core (dram_stage plan).
//   IS_DRAM = 0: this core's own L1 bank (l1_stage plan; the host only picks it when the ring
//                lies below both the released source and the destination).
// The walk (gen_move_walk.hpp) is the hazard-ordered memmove: this mover owns slice `seg_idx`
// of the bank's residues (or, alone on its bank, the whole region in copy order with chunks of
// a full slot). Ordering: an item is pushed only after its read completed, and the writer
// writes item k + 1 (which may cover item k's source) only after it was pushed, so after item
// k's read -> no write precedes the read of the bytes it covers. Reads run ahead of writes in
// batches of READ_BATCH slots: a pending write only ever covers bytes already read.
//
// Bank addressing is raw (get_noc_addr_from_bank_id / own L1), not TensorAccessor pages: the
// move is a byte copy of the whole per-bank region, page boundaries are irrelevant (every page
// of the bank lies inside the region).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "gen_move_zone.hpp"
#include "gen_move_walk.hpp"

void kernel_main() {
    constexpr uint32_t region_bytes = get_compile_time_arg_val(0);  // B
    constexpr uint32_t align = get_compile_time_arg_val(1);         // buffer alignment
    constexpr uint32_t segments_max = get_compile_time_arg_val(2);  // movers per bank
    constexpr uint32_t min_seg = get_compile_time_arg_val(3);       // MIN_SEG_BYTES knob
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(4);    // STAGE_SLOT_BYTES knob
    constexpr uint32_t cb_stage = get_compile_time_arg_val(5);
    constexpr uint32_t is_dram = get_compile_time_arg_val(6);
    constexpr uint32_t residue_chunk = get_compile_time_arg_val(8);  // RESIDUE_CHUNK_BYTES knob
    constexpr uint32_t read_batch = get_compile_time_arg_val(7);     // slots read per barrier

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
    G6_ZONE("G6_MOVE_STAGE_READ");
    bool more = walk.next(lo, len);
    while (more) {
        cb_reserve_back(cb_stage, read_batch);
        uint32_t l1 = get_write_ptr(cb_stage);
        uint32_t n = 0;
        while (more && n < read_batch) {
            uint64_t src_noc;
            if constexpr (is_dram) {
                src_noc = get_noc_addr_from_bank_id<true>(bank_id, src_addr + lo);
            } else {
                src_noc = get_noc_addr(src_addr + lo);
            }
            noc_async_read(src_noc, l1, len);
            l1 += slot_bytes;
            ++n;
            more = walk.next(lo, len);
        }
        noc_async_read_barrier();
        cb_push_back(cb_stage, n);  // only the walk's last batch is short
    }
}
