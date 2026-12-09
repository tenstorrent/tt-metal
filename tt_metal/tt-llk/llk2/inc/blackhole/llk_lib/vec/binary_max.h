// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: max of two Dest tiles into a third (ext.vec_binary_family, vec_max). Moved instruction for
// instruction from tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_binary_max_min.h
// (calculate_binary_max_min<IS_MAX_OP = true, 8> and binary_max_min_init<true>): SFPSWAP's VEC_MIN_MAX, the
// sign-magnitude order -NaN < -inf < ... < -0 < +0 < ... < +inf < +NaN; the larger operand's bit pattern is stored.
//
// Two forms, as 1.0 (vec_has_loadmacro, llk_lib/vec/common.h):
//   plain      (DISABLE_SFPLOADMACRO, the ttsim build) per iteration: SFPLOAD a, SFPLOAD b, SFPSWAP, SFPSTORE of the
//              max with the stepping address modifier (Dest on by two rows)
//   LOADMACRO  (silicon) per iteration: a LOADMACRO of a (sequence 0: the SWAP against b one instruction later, then
//              a SHFT2 by 0 into the staging register three later), a plain load of b, a LOADMACRO of out (sequence
//              1: the store from the staging register two later); three SFPNOPs after the last iteration drain the
//              schedule. a alternates between L0 and L1, b is L2, the out LOADMACRO loads into L3.
// The operands' addresses are Dest rows (the instruction's address field), as 1.0's (dst_index * 32) << 1.

#pragma once

#include <cstdint>

#include "llk_lib/math_common.h" // set_addr_mod, counter_step
#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

// 1.0's macro programming, as the encoders (llk_lib/vec/common.h) write it.
/// Sequence 0, the LOADMACRO of a: the SWAP (macro instruction 0, installed at L12) on the simple unit one instruction
/// later with the loaded register as VB, and the SHFT2 by 0 (macro instruction 1, at L13) on the round unit three
/// later, into the staging register.
inline constexpr vec_macro_sequence vec_binary_max_sequence_a {
    .simple = {.instruction = vec_macro_programmable(0), .delay = 1, .loaded_is_vb = true},
    .round  = {.instruction = vec_macro_programmable(1), .delay = 3, .loaded_is_vb = true, .staging = true},
};
/// Sequence 1, the LOADMACRO of out: the store from the staging register two instructions later.
inline constexpr vec_macro_sequence vec_binary_max_sequence_out {
    .store = {.instruction = vec_macro_store, .delay = 2, .staging = true},
};
/// Control: the simple and multiply-add units count instructions; sequences 0 and 1 store in the LOADMACRO's format.
inline constexpr vec_macro_control vec_binary_max_control {
    .store_takes_load_format = (1u << 0) | (1u << 1), .delay_counts_instructions = vec_macro_simple_unit | vec_macro_multiply_add_unit};
static_assert(vec_macro_sequence_bits(vec_binary_max_sequence_a) == ((((0x80u | 0x40u | (3u << 3) | 5u)) << 16) | (0x80u | (1u << 3) | 4u)), "1.0's sequence 0");
static_assert(vec_macro_sequence_bits(vec_binary_max_sequence_out) == ((0x40u | (2u << 3) | 3u) << 24), "1.0's sequence 1");
static_assert(vec_macro_control_bits(vec_binary_max_control) == 0x330, "1.0's control word");

/// max's init: the stepping address modifier the plain store names; with SFPLOADMACRO, the macro instructions,
/// sequences 0 and 1 and the control word.
inline void vec_binary_max_init()
{
    set_addr_mod<vec_addr_mod_step, counter_stay, counter_stay, counter_step {.incr = vec_rows_per_iteration_step}>();
    if constexpr (vec_has_loadmacro)
    {
        constexpr std::uint32_t b = p_sfpu::LREG2;
        // Macro instruction 0 (L12): SWAP with VD = max, VC = min (mod1 9).
        TTI_SFPSWAP(0, b, vec_macro_install_lreg(0), 9);
        // Macro instruction 1 (L13): SHFT2 by an immediate 0, a move.
        TTI_SFPSHFT2(0, 0, vec_macro_install_lreg(1), sfpi::SFPSHFT2_MOD1_SHFT_IMM);
        vec_set_macro_sequence<0, vec_binary_max_sequence_a>();
        vec_set_macro_sequence<1, vec_binary_max_sequence_out>();
        vec_set_macro_control<vec_binary_max_control>();
    }
}

/// out = max(a, b) on Iterations iterations from the Dest row counter on; a, b and out are Dest rows of the operands'
/// current tiles.
template <int Iterations>
inline void vec_binary_max_iterations(const std::uint32_t a, const std::uint32_t b, const std::uint32_t out)
{
    if constexpr (!vec_has_loadmacro)
    {
#pragma GCC unroll 0
        for (int d = 0; d < Iterations; d++)
        {
            TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, addr_mod_hold, a);
            TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, addr_mod_hold, b);
            TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            TT_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, vec_addr_mod_step, out);
        }
    }
    else
    {
        constexpr int lb = p_sfpu::LREG2;
        constexpr int lc = p_sfpu::LREG3;
#pragma GCC unroll 8
        for (int i = 0; i < Iterations; ++i)
        {
            const int la = i & 1; // L0, L1 alternately
            TT_SFPLOADMACRO((0 << 2) | (la & 3), InstrModLoadStore::DEFAULT, addr_mod_hold, a | (la >> 2));
            TT_SFPLOAD(lb, InstrModLoadStore::DEFAULT, addr_mod_hold, b);
            TT_SFPLOADMACRO((1 << 2) | (lc & 3), InstrModLoadStore::DEFAULT, vec_addr_mod_step, out | (lc >> 2));
        }
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD
