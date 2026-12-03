// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_block_walk.hpp"

// bfp8 conditioning of a block's live rows in the row stage (packer_tilize), shared by the row reader
// (NCRISC) and, when the rows are split between the two data-movement RISCs, the tile writer (BRISC).
//
// Each bf16 datum whose 7 mantissa bits are all ones is lowered by one ulp toward zero (the bfp8 packer
// would round it up into the next binade and requantize its group; the host saturates it, which is
// exactly the lowered value), and with W % 16 != 0 the bytes after a row's last live datum up to its
// 16-datum group end are zeroed.
//
// Cost model (measured on Blackhole NCRISC, bfp8_condition_dm_fast/micro): with the RISC data cache off a
// word load costs ~3.9 cycles whatever the schedule (batched or software-pipelined loads measured slower);
// the 8-word unroll below runs 6.4 cycles per word over a flat range, 7.5 when called once per 64-B row,
// and 5.9 with the 4-line data cache on for the loop. So the conditioning runs over each tile-row's live
// rows as one flat range whenever the rows are back to back in the stage (the block spans its rows' whole
// live segment) and with the data cache on (BFP8DM_DCACHE).

namespace g6_to_layout::bfp8 {

// Bit 7 of each half of a bf16 pair set where that datum's 7 mantissa bits are all ones; XOR-ing the mask
// >> 7 lowers those datums to the next value toward zero.
FORCE_INLINE uint32_t all_ones_mantissas(uint32_t pair) { return ((pair & 0x007F007Fu) + 0x00010001u) & 0x00800080u; }

// Words per test: one OR-reduced test skips the common case (no all-ones mantissa) without a store.
constexpr uint32_t CONDITION_UNROLL = 8;

FORCE_INLINE void lower_saturating_mantissas(tt_l1_ptr uint32_t* words, uint32_t count) {
    uint32_t k = 0;
    for (; k + CONDITION_UNROLL <= count; k += CONDITION_UNROLL) {
        uint32_t pairs[CONDITION_UNROLL];
        uint32_t any = 0;
#pragma GCC unroll 8
        for (uint32_t u = 0; u < CONDITION_UNROLL; ++u) {
            pairs[u] = words[k + u];
            any |= all_ones_mantissas(pairs[u]);
        }
        if (any == 0) {
            continue;
        }
#pragma GCC unroll 8
        for (uint32_t u = 0; u < CONDITION_UNROLL; ++u) {
            words[k + u] = pairs[u] ^ (all_ones_mantissas(pairs[u]) >> 7);
        }
    }
    for (; k < count; ++k) {
        words[k] ^= all_ones_mantissas(words[k]) >> 7;
    }
}

constexpr uint32_t GROUP_BYTES = FACE_ROW_BYTES;

// Live rows of the block (numbered across its tile-rows).
FORCE_INLINE uint32_t block_live_rows(const Block& block) {
    uint32_t live = 0;
    for (uint32_t i = 0; i < block.rows; ++i) {
        live += live_rows_of(block.tile_row + i);
    }
    return live;
}

// Conditions live rows [f_begin, f_end) of the block at `stage`.
template <bool zero_group_tails>
FORCE_INLINE void condition_rows(const Block& block, uint32_t stage, uint32_t f_begin, uint32_t f_end) {
    const uint32_t segment_bytes = row_segment_bytes(block);
    const uint32_t segment_words = (segment_bytes + sizeof(uint32_t) - 1) / sizeof(uint32_t);
    const bool zero_tail = zero_group_tails && block.col + block.cols == Geometry::tensor_cols_tiles;
    const uint32_t group_end = (segment_bytes + GROUP_BYTES - 1) / GROUP_BYTES * GROUP_BYTES;
    // Back-to-back rows: the segment fills the stage row (then W % 16 == 0 there, so no tail to zero).
#if defined(BFP8DM_FLAT)
    const bool contiguous = segment_bytes == Geometry::stage_row_bytes && !zero_tail;
#else
    const bool contiguous = false;
#endif
#if defined(BFP8DM_DCACHE)
    set_l1_data_cache<true>();
#endif
    uint32_t f = 0;
    for (uint32_t i = 0; i < block.rows && f < f_end; ++i) {
        const uint32_t live = live_rows_of(block.tile_row + i);
        const uint32_t a = f_begin > f ? f_begin - f : 0;
        const uint32_t b = f_end < f + live ? f_end - f : live;
        if (a < b) {
            uint32_t row = stage + i * Geometry::stage_tile_row_bytes + a * Geometry::stage_row_bytes;
            if (contiguous) {
                lower_saturating_mantissas(
                    reinterpret_cast<tt_l1_ptr uint32_t*>(row), (b - a) * (Geometry::stage_row_bytes / 4));
            } else {
                for (uint32_t r = a; r < b; ++r) {
                    lower_saturating_mantissas(reinterpret_cast<tt_l1_ptr uint32_t*>(row), segment_words);
                    if (zero_tail) {
                        tt_l1_ptr uint16_t* datums = reinterpret_cast<tt_l1_ptr uint16_t*>(row);
                        for (uint32_t c = segment_bytes; c < group_end; c += DATUM_BYTES) {
                            datums[c / DATUM_BYTES] = 0;
                        }
                    }
                    row += Geometry::stage_row_bytes;
                }
            }
        }
        f += live;
    }
#if defined(BFP8DM_DCACHE)
    set_l1_data_cache<false>();
#endif
}

// NCRISC <-> BRISC split of one block's conditioning (BFP8DM_SPLIT). Three words in L1 (program
// semaphores, same address on both RISCs): the stage address of the block being conditioned, the
// count of blocks whose stage the reader has handed over (go) and the count the writer has finished
// (done). The reader takes live rows [0, mid), the writer [mid, live).
constexpr uint32_t SEM_STAGE = 0;
constexpr uint32_t SEM_GO = 1;
constexpr uint32_t SEM_DONE = 2;
// Row helpers (BFP8DM_HELPERS): on a tilizing core, the count of helper parts written into its stage; on
// a helper core, the tilizing core's ready count (its kernel runs).
constexpr uint32_t SEM_PARTS = 3;
constexpr uint32_t SEM_READY = 4;
// BFP8DM_PART_FLAGS: instead of an acknowledged write and an atomic increment, each helper part writes
// its rows and then a flag word (slot k, 16 B apart) into the tilizing core's cb_part_flags with two
// unicast writes on the same NoC and VC, which arrive in order (the same assumption as the conv / matmul
// "data multicast then flag multicast" pattern); the tilizing core clears its slots before it signals
// the helpers and waits for every slot.
constexpr uint32_t CB_PART_FLAGS = 7;
constexpr uint32_t FLAG_SLOT_BYTES = 16;

// Blocks with fewer live rows are conditioned by the reader alone (no handshake): both RISCs decide this
// from the same block walk.
constexpr uint32_t SPLIT_MIN_ROWS = 8;
FORCE_INLINE bool split_block(uint32_t live) { return live >= SPLIT_MIN_ROWS; }

FORCE_INLINE uint32_t split_mid(uint32_t live) {
#if defined(BFP8DM_NC_SIXTEENTHS)
    return live * BFP8DM_NC_SIXTEENTHS / 16;
#else
    return live / 2;
#endif
}

FORCE_INLINE volatile tt_l1_ptr uint32_t* sem_ptr(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}

FORCE_INLINE void fence() { asm volatile("fence" ::: "memory"); }

}  // namespace g6_to_layout::bfp8
