// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Compressed weights (flat_options::compressed_weights): a core's table of its weight blocks.
//
// With compressed weights every weight tile is bfp4, bfp2 or zero (no bfp8: a block never outgrows its bfp4 size, so
// the weight rings keep their bfp4-sized slots) and the tiles are packed back to back in DRAM, zero tiles taking no
// bytes. Each gate/up and down core has a table, written by the host (compressed_flat_weights.py) for the blocks that
// core reads, in the weight_tables DRAM tensor where the plan places it (FlatRoutedExpertPlan::gate_up_table_offset /
// down_table_offset); the core's weight reader copies it into its arena (flat_options::weight_table_offset, one
// address on every core) at the start of a call (load_table), before it reads a block - so the compute, which reads
// the formats once a block has landed, finds it there:
//
//   word                              | contents
//   ----------------------------------+------------------------------------------------------------------------------
//   b                        (b < n)  | block b's byte offset in its DRAM bank, from the weights tensor's address
//   n + b                    (b < n)  | block b's bytes: a multiple of 64 (DRAM alignment); 0 when every tile is zero
//   2 n + b x meta_words .. (b < n)   | block b's per-tile formats: compressed_custom_mm's metadata (3 bits a tile,
//                                     | 10 tiles a word, the block's tiles row-major [K tile][column])
//
// n = local experts x the role's blocks per expert, block b = local expert x blocks per expert + K block (the order of
// flat_weight_regions); a gate/up block is in the core's weight-slot bank, down block b in the bank of entry
// b % banks of the core's bank pattern (as the bfp4 layout). meta_words = tiles / 10 + 1: the LLK reads one word past
// a block of a multiple of 10 tiles.
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#include "flat_options.hpp"
#endif

namespace compressed_tables {

constexpr uint32_t meta_words(uint32_t block_tiles) { return block_tiles / 10 + 1; }

template <uint32_t blocks, uint32_t block_tiles>
struct Table {
    uint32_t base = 0;  // L1 byte address

    uint32_t offset(uint32_t block) const { return reinterpret_cast<volatile uint32_t*>(base)[block]; }
    uint32_t bytes(uint32_t block) const { return reinterpret_cast<volatile uint32_t*>(base)[blocks + block]; }
    // the L1 byte address of block `block`'s per-tile metadata
    uint32_t meta(uint32_t block) const {
        return base + (2 * blocks + block * meta_words(block_tiles)) * sizeof(uint32_t);
    }
    static_assert((2 * blocks + blocks * meta_words(block_tiles)) * sizeof(uint32_t) <= 0x100000, "table size");
};

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
// The weight reader's (NCRISC's) copy of its core's table from DRAM (bank `bank`, bank-local byte address `src`) to
// `dst` (L1), first thing in the call, complete on return; then the local semaphore flat_options::weight_table_sem
// (zero at launch) set. The compute reads the table with no wait of its own (its math thread waits on no CB), so the
// schedule's publisher (BRISC) waits for the semaphore (wait_table) before the compute gets the schedule page.
inline void load_table(uint32_t bank, uint32_t src, uint32_t dst, uint32_t bytes) {
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::weight_table_sem)) = 1;
}

// The schedule publisher's (BRISC's) wait for this core's table (load_table), before it publishes the schedule page.
inline void wait_table() {
    volatile tt_l1_ptr uint32_t* ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::weight_table_sem));
    while (*ready == 0) {
        invalidate_l1_cache();
    }
}
#endif

}  // namespace compressed_tables
