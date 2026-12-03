// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Bring-up fork (deepseek_v41_flash_d_p DS41-151, re-based on main's LLK in P1.6c): the segment-result move of the
// split segmented body for K' 512 as well as 2048. Main's LLK (topk_xl.h ->
// llk_math_eltwise_unary_sfpu_topk_large_indices_move_segment_result_at_split) is hard-wired to K = 2048; K = 2048
// calls it unchanged, K = 512 runs the same routine with the result size taken from K. Everything else of the op's
// LLK is main's own (tt_metal/hw/inc/api/compute/experimental/topk_xl.h, tt-llk ckernel_sfpu_topk_xl*.h).

#include <cstdint>
#include "api/compute/experimental/topk_xl.h"

namespace ckernel {

#ifdef TRISC_PACK
#ifdef ARCH_BLACKHOLE
namespace sfpu {
// A segment's unfused result (values and indices, two sequences) to the tiles right after it, raw words: K = 2048
// tiles 0 to 3 to 4 to 7, K = 512 tiles 0 and 1 to 2 and 3. The body of main's
// _topk_large_indices_move_segment_result_ (ckernel_sfpu_topk_xl.h) with result_tiles = 2 * ceil(K / 1024):
// ADDR_MOD_7 is the zero-advance invariant, ADDR_MOD_0 steps two rows (set by the split_indices global init).
template <std::uint32_t K>
inline void _fork_topk_large_indices_move_segment_result_() {
    constexpr std::uint32_t rows_per_tile = 64;
    constexpr std::uint32_t result_tiles = 2 * ((K + 1023) / 1024);
    constexpr std::uint32_t rows_per_access = 2;
    constexpr std::uint32_t iterations = result_tiles * rows_per_tile / rows_per_access;
    constexpr std::uint32_t destination_offset = result_tiles * rows_per_tile;
    for (std::uint32_t i = 0; i < iterations; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, destination_offset);
    }
}
}  // namespace sfpu

template <std::uint32_t K>
inline void llk_fork_topk_large_indices_move_segment_result_at_split() {
    static_assert(K == 512, "K = 2048 takes main's routine");
    // As main's K = 2048 wrapper: row offset 0 (the accumulator sits at the base of Dst), then leave the Dst RWC
    // where the next SFPU body expects it.
    ckernel::sfpu::_topk_xl_split_begin_(0);
    ckernel::sfpu::_fork_topk_large_indices_move_segment_result_<K>();
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_D);
}
#endif
#endif

// Called from inside a pack_row epilogue, which is compiled on every thread, so it self-dispatches to PACK.
template <std::uint32_t K>
ALWI void fork_topk_large_indices_move_segment_result_at_split() {
    static_assert(K == 512 || K == 2048, "the segment-result move is K = 512's and 2048's");
    if constexpr (K == 2048) {
        topk_large_indices_move_segment_result_at_split<K>();
    } else {
        PACK((llk_fork_topk_large_indices_move_segment_result_at_split<K>()));
    }
}

}  // namespace ckernel
