// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "cmath_common.h"

// Math of the DSA indexer's multi-query QK: one K tile in SrcA against [16, 32] Q tiles in SrcB, each holding a query
// pair (rows 0..7 one query's eight heads, rows 8..15 the other's). The eight MVMULs of a pair do the arithmetic of two
// [8, 32] passes, so each query matches a one-query run bit for bit. With two pairs in SrcB (rows 0..31 and 32..63),
// pair 1 lands in DEST rows 32..63. Math thread only.

namespace ckernel
{

// ADDR_MOD_1 and ADDR_MOD_2 for one pair per K tile: the pair's DEST blocks at rows 0, 16, 0, 16, 8, 24, 8, 24. Each
// block's last MVMUL comes six before its first in the next K tile.
inline void _llk_math_indexer_qk_addrmod_one_pair_()
{
    addr_mod_t {.srca = {.incr = 48}, .srcb = {.incr = 16}, .dest = {.incr = 1008}}.set(ADDR_MOD_1);
    // After the first query's group: SrcA 48 -> 0, SrcB 16 -> 8 (wraps at 64), DEST 16 -> 8 (wraps at 1024).
    addr_mod_t {.srca = {.incr = 0, .clr = 1}, .srcb = {.incr = 56}, .dest = {.incr = 1016}}.set(ADDR_MOD_2);
}

// ADDR_MOD_1 and ADDR_MOD_2 for two or four pairs per K tile: the pair's DEST blocks at rows 0, 16, 8, 24, 0, 16, 8,
// 24. An MVMUL that accumulates onto a block written in the last five cycles stalls the thread, so each block's second
// MVMUL comes four after its first rather than two; the other pairs come between a block's last MVMUL and its first in
// the next K tile.
inline void _llk_math_indexer_qk_addrmod_several_pairs_()
{
    // To the other query at positions 0..15 again: SrcA back 32 (wraps at 64), SrcB +8, DEST back 8 (wraps at 1024).
    addr_mod_t {.srca = {.incr = 32}, .srcb = {.incr = 8}, .dest = {.incr = 1016}}.set(ADDR_MOD_1);
    // From the second query's last block to the first query's next 16 head-dimension columns: SrcA 32 -> 16, SrcB
    // 8 -> 16, DEST 24 -> 0.
    addr_mod_t {.srca = {.incr = 48}, .srcb = {.incr = 8}, .dest = {.incr = 1000}}.set(ADDR_MOD_2);
}

// ADDR_MOD_0..3 for one pair per K tile; ADDR_MOD_3 releases nothing itself and resets every counter.
inline void _llk_math_indexer_qk_addrmod_init_()
{
    addr_mod_t {.srca = {.incr = 32}, .srcb = {.incr = 0}, .dest = {.incr = 16}}.set(ADDR_MOD_0);
    _llk_math_indexer_qk_addrmod_one_pair_();
    addr_mod_t {.srca = {.incr = 0, .clr = 1}, .srcb = {.incr = 0, .clr = 1}, .dest = {.incr = 0, .clr = 1}}.set(ADDR_MOD_3);
}

// One query pair's eight MVMULs against one K tile, into the DEST blocks that the one-pair or several-pairs address
// modes give; either way each block takes the K tile's two 16-column halves of the head dimension in order, as the
// one-query matmul does. The last one decides where the next MVMUL starts: CLR_AB with ADDR_MOD_3 releases SrcA and
// SrcB and resets every counter for the next K tile; a first pair of two keeps both sources and steps to the second
// pair's rows.
template <std::uint32_t last_clear, std::uint32_t last_addr_mod>
inline __attribute__((always_inline)) void _llk_math_indexer_qk_pair_mvmuls_()
{
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(last_clear, 0, last_addr_mod, 0);
}

// One pair against KT K tiles along the index head dimension, into zeroed DEST faces 0 and 1.
template <std::uint32_t KT>
inline void _llk_math_indexer_qk_one_pair_()
{
    math::reset_counters(p_setrwc::SET_ABD_F);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base());
    TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, 0);
    TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, 1);
    for (std::uint32_t kt = 0; kt < KT; ++kt)
    {
        _llk_math_indexer_qk_pair_mvmuls_<p_setrwc::CLR_AB, ADDR_MOD_3>();
    }
}

// _llk_math_indexer_qk_one_pair_ for one query of the pair, `row` (0 or 1): per K tile, the four MVMULs of that row,
// the last releasing the sources. Row 1 starts at SrcB and DEST row 8, as the pair's fifth MVMUL does. The other
// query's DEST rows keep the clear's zeros.
template <std::uint32_t KT>
inline void _llk_math_indexer_qk_one_row_(std::uint32_t row)
{
    math::reset_counters(p_setrwc::SET_ABD_F);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base());
    TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, 0);
    TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, 1);
    for (std::uint32_t kt = 0; kt < KT; ++kt)
    {
        if (row != 0)
        {
            TTI_INCRWC(0, 8, 8, 0);
        }
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
    }
}

// Takes pair 0's last MVMUL from its last rows (SrcB 24, DEST 24) to pair 1's first (SrcB 32, DEST 32). Slot 5 is
// shared with the weighted head sum (weighted_reduce_addrmod_init programs it for SrcA + 16), so the two-pair entry
// points below program it on entry instead of relying on init.
inline void _llk_math_indexer_qk_pair_transition_addrmod_()
{
    addr_mod_t {.srca = {.incr = 0, .clr = 1}, .srcb = {.incr = 8}, .dest = {.incr = 8}}.set(ADDR_MOD_5);
}

// Two pairs against KT K tiles, into zeroed DEST faces 0..3. Runs with the several-pairs ADDR_MOD_1 and ADDR_MOD_2.
template <std::uint32_t KT>
inline void _llk_math_indexer_qk_two_pairs_()
{
    _llk_math_indexer_qk_pair_transition_addrmod_();
    math::reset_counters(p_setrwc::SET_ABD_F);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base());
    TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, 0);
    TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, 1);
    TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, 2);
    TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, 3);
    for (std::uint32_t kt = 0; kt < KT; ++kt)
    {
        _llk_math_indexer_qk_pair_mvmuls_<p_setrwc::CLR_NONE, ADDR_MOD_5>();
        _llk_math_indexer_qk_pair_mvmuls_<p_setrwc::CLR_AB, ADDR_MOD_3>();
    }
}

// The Q-resident QK's DEST: a K batch of `chunks` chunks fills one half, chunk c's pair p at rows 64c + 32p. Zeroes
// the batch's rows and resets the counters before the first pass.
inline void _llk_math_indexer_qk_resident_dest_begin_(const std::uint32_t chunks)
{
    _llk_math_indexer_qk_pair_transition_addrmod_();
    math::reset_counters(p_setrwc::SET_ABD_F);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base());
#pragma GCC unroll 1
    for (std::uint32_t face = 0; face < 4 * chunks; ++face)
    {
        TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, face);
    }
}

// One pass of the Q-resident QK: each chunk's two pairs against its K tile, the Q staying in SrcB. A chunk's last
// MVMUL releases only SrcA, and ADDR_MOD_5 takes it (SrcB 56, DEST 64c + 56) to the next chunk's first (SrcB 0,
// wrapping at 64; DEST 64c + 64); the pass's last chunk releases both and clears the counters for the next K tile.
inline void _llk_math_indexer_qk_resident_pass_(const std::uint32_t chunks)
{
#pragma GCC unroll 1
    for (std::uint32_t c = 1; c < chunks; ++c)
    {
        _llk_math_indexer_qk_pair_mvmuls_<p_setrwc::CLR_NONE, ADDR_MOD_5>();
        _llk_math_indexer_qk_pair_mvmuls_<p_setrwc::CLR_A, ADDR_MOD_5>();
    }
    _llk_math_indexer_qk_pair_mvmuls_<p_setrwc::CLR_NONE, ADDR_MOD_5>();
    _llk_math_indexer_qk_pair_mvmuls_<p_setrwc::CLR_AB, ADDR_MOD_3>();
}

} // namespace ckernel
