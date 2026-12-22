// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sigmoid_appx.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"

namespace ckernel {
namespace sfpu {

// Two sigmoid implementations: the TTI SFPNONLINEAR sequence and the SFPI body `_sfpu_sigmoid_` (used by
// `clamped_silu_glu` / ttnn swiglu_sfpu). Not bit-equivalent. The TTI sequence has two copies:
// `_calculate_sigmoid_group_` (`calculate_sigmoid` / `_calculate_sigmoid_`, up to four row pairs interleaved) and
// `_calculate_silu_group_` (ckernel_sfpu_silu.h, inlined into silu). With DISABLE_SFPLOADMACRO keep the op sequences of
// the `#else` branch here and of `_calculate_silu_group_` in sync; with SFPLOADMACRO keep the macro branch here,
// `_calculate_silu_macro_group_` and `sigmoid_silu_macro_init` in sync.

#ifndef DISABLE_SFPLOADMACRO
// Sequence 0 of every pair: SFPLOADMACRO loads x into VD, then the MAD slot runs VD = -1*x and the SIMPLE slot
// VD = EXP(VD); an op with delay d issues d+1 cycles after its load. Programmed by sigmoid_silu_macro_init.
constexpr std::uint32_t SIGMOID_MACRO_SEQ_ID = 0;
constexpr std::uint32_t SIGMOID_MACRO_EXP_DELAY = 2;
constexpr std::uint32_t SIGMOID_MACRO_MAD_DELAY = 0;
constexpr std::uint32_t SIGMOID_MACRO_EXP_TEMPLATE = 4;
constexpr std::uint32_t SIGMOID_MACRO_MAD_TEMPLATE = 5;
constexpr std::uint32_t SIGMOID_MACRO_VB_IS_VD = 0x80;
#endif

// Runs one pipeline stage: f(j) issues the stage op of row pair j, j = 0..N-1, unrolled in the instruction stream.
template <int N, typename F>
inline void _for_each_pair_(F f) {
#pragma GCC unroll 4
    for (int j = 0; j < N; j++) {
        f(j);
    }
}

#ifndef DISABLE_SFPLOADMACRO
// Issues the N sequence-0 SFPLOADMACROs of a group: pair j loads its x into LREG(j), the macro leaves exp(-x) there.
// Shared by the sigmoid and silu macro groups.
template <int N>
inline void _issue_sigmoid_macros_() {
    _for_each_pair_<N>([&](int j) {
        TT_SFPLOADMACRO(
            SIGMOID_MACRO_SEQ_ID,
            j,
            p_sfpu::sfpmem::DEFAULT,
            ADDR_MOD_7,
            0 /*done*/,
            (j * ckernel::math::SFP_ROWS) >> 1,
            0 /*lreg_ind_hi*/);
    });
}
#endif

// Stage-ordered group of N row-pairs. With DISABLE_SFPLOADMACRO the ops are those of _calculate_silu_group_ (negate
// with SFPMOV); with SFPLOADMACRO the macro negates with SFPMAD instead. Pair j uses LREG(j) and LREG(4+j) with
// SFPLOADMACRO, LREG(2j) and LREG(2j+1) without.
template <int N>
inline void _calculate_sigmoid_group_() {
    static_assert(N >= 1 && N <= 4, "group size limited by LREG file (2 regs per pair)");
#ifndef DISABLE_SFPLOADMACRO
    // Pair j: the macro leaves exp(-x) in LREG(j); the sum goes to LREG(4+j), the result back to LREG(j).
    _issue_sigmoid_macros_<N>();
    // No thread op on the sub-unit of a firing macro slot (MAD slots fire in cycles 1..N, EXP slots in 3..N+2). The
    // NOPs hold SFPADD j until after the last MAD slot (cycle N + MAD delay) and after EXP j (cycle j + 1 + EXP delay):
    // they fill cycles N .. max(N + MAD delay, 1 + EXP delay), which is 3, 2, 1, 1 NOPs for N = 1..4.
    constexpr int nop_end = (N + SIGMOID_MACRO_MAD_DELAY > 1 + SIGMOID_MACRO_EXP_DELAY ? N + SIGMOID_MACRO_MAD_DELAY
                                                                                       : 1 + SIGMOID_MACRO_EXP_DELAY) +
                            1;
    static_assert(nop_end - N == (N == 4 ? 1 : 4 - N), "the NOP count follows the schedule: 3, 2, 1, 1 for N = 1..4");
#pragma GCC unroll 4
    for (int j = N; j < nop_end; j++) {
        TTI_SFPNOP(0, 0, 0);
    }
    _for_each_pair_<N>([&](int j) {
        TT_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0 + j, p_sfpu::LCONST_1, p_sfpu::LREG4 + j, 0 /*instr_mod1*/);
    });
    _for_each_pair_<N>([&](int j) {
        TT_SFPNONLINEAR(p_sfpu::LREG4 + j, p_sfpu::LREG0 + j, p_sfpnonlinear::RECIP_MODE);
    });
    _for_each_pair_<N>([&](int j) {
        TT_SFPSTORE(p_sfpu::LREG0 + j, 0, ADDR_MOD_7, 0 /*done*/, j * ckernel::math::SFP_ROWS);
    });
    ckernel::math::_incr_counters_<0x0, 0x0, N * ckernel::math::SFP_ROWS, 0x0>();  // one advance per group
#else
    _for_each_pair_<N>([&](int j) {
        TT_SFPLOAD(
            p_sfpu::LREG0 + (2 * j), p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, j * ckernel::math::SFP_ROWS);
    });
    _for_each_pair_<N>([&](int j) { TT_SFPMOV(p_sfpu::LREG0 + (2 * j), p_sfpu::LREG1 + (2 * j), 1 /*instr_mod1*/); });
    _for_each_pair_<N>(
        [&](int j) { TT_SFPNONLINEAR(p_sfpu::LREG1 + (2 * j), p_sfpu::LREG0 + (2 * j), p_sfpnonlinear::EXP_MODE); });
    _for_each_pair_<N>([&](int j) {
        TT_SFPADD(
            p_sfpu::LCONST_1, p_sfpu::LREG0 + (2 * j), p_sfpu::LCONST_1, p_sfpu::LREG1 + (2 * j), 0 /*instr_mod1*/);
    });
    _for_each_pair_<N>(
        [&](int j) { TT_SFPNONLINEAR(p_sfpu::LREG1 + (2 * j), p_sfpu::LREG0 + (2 * j), p_sfpnonlinear::RECIP_MODE); });
    _for_each_pair_<N>(
        [&](int j) { TT_SFPSTORE(p_sfpu::LREG0 + (2 * j), 0, ADDR_MOD_7, 0 /*done*/, j * ckernel::math::SFP_ROWS); });
    ckernel::math::_incr_counters_<0x0, 0x0, N * ckernel::math::SFP_ROWS, 0x0>();  // one advance per group
#endif
}

template <int ITERATIONS = SFPU_ITERATIONS>
inline void _calculate_sigmoid_() {
    constexpr int GROUP = 4;
#pragma GCC unroll 2
    for (int d = 0; d < (ITERATIONS / GROUP); d++) {
        _calculate_sigmoid_group_<GROUP>();
    }
    if constexpr ((ITERATIONS % GROUP) != 0) {
        _calculate_sigmoid_group_<ITERATIONS % GROUP>();
    }
}

// SFPI sigmoid body used by clamped_silu_glu and ttnn's minimal_matmul swiglu_sfpu.
// See the file-top comment for how this relates to calculate_sigmoid / _calculate_sigmoid_.
template <bool is_fp32_acc_to_dest_mode = true>
sfpi_inline sfpi::vFloat _sfpu_sigmoid_(sfpi::vFloat x) {
    // Compute sigmoid as:
    // sigmoid(x) = 1 / (1 + exp(-x))

    sfpi::vFloat exp_neg_x;
    // If fp32 then use higher accuracy exp function
    // Otherwise, use exp_21f (~1 ULP on bfloat16)
    if constexpr (is_fp32_acc_to_dest_mode) {
        exp_neg_x = _sfpu_exp_accurate_<true>(-x);
    } else {
        exp_neg_x = _sfpu_exp_21f_bf16_<true>(-x);
    }

    sfpi::vFloat denominator = 1.0f + exp_neg_x;

    sfpi::vFloat result;
    if constexpr (is_fp32_acc_to_dest_mode) {
        result = _sfpu_reciprocal_<2>(denominator);
    } else {
        result = _sfpu_reciprocal_<1>(denominator);
    }

    return result;
}

// Programs the SFPLOADMACRO sequence the sigmoid and silu group bodies use. Run by both
// llk_math_eltwise_unary_sfpu_init<sigmoid|silu> overloads; sigmoid_tile_init/silu_tile_init take the bare one.
inline void sigmoid_silu_macro_init() {
#ifndef DISABLE_SFPLOADMACRO
    // Template 4 = EXP (VC = VD), template 5 = MAD -1*x+0 (VB = VD, bit 7 of the slot byte).
    TTI_SFPNONLINEAR(p_sfpu::LREG0 /*VC = VD*/, p_sfpu::MACRO_CAPTURE_INSTR4, p_sfpnonlinear::EXP_MODE);
    TTI_SFPMAD(p_sfpu::LCONST_neg1, p_sfpu::LREG0 /*VB = VD*/, p_sfpu::LCONST_0, p_sfpu::MACRO_CAPTURE_INSTR5, 0);
    constexpr std::uint32_t simple_bits = (SIGMOID_MACRO_EXP_DELAY << 3) | SIGMOID_MACRO_EXP_TEMPLATE;
    constexpr std::uint32_t mad_bits =
        SIGMOID_MACRO_VB_IS_VD | (SIGMOID_MACRO_MAD_DELAY << 3) | SIGMOID_MACRO_MAD_TEMPLATE;
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0);
    TTI_SFPCONFIG(0, p_sfpconfig::MACRO_SEQ0 + SIGMOID_MACRO_SEQ_ID, 0);
    TTI_SFPNOP(0, 0, 0);  // SFPCONFIG hazard: nothing may issue the cycle after SFPCONFIG
    // [5:4] = 3: store format of the macro sequences, unused here (seq 0 has no store slot, seq 1 is not programmed).
    // [9:8] = 3: WaitForElapsedInstructions, so a stall cannot let a later macro overtake an earlier one.
    constexpr std::uint32_t macro_ctrl = (0x3 << 4) | (0x3 << 8);
    TTI_SFPCONFIG(macro_ctrl, p_sfpconfig::MACRO_CTRL, 1);
    TTI_SFPNOP(0, 0, 0);  // SFPCONFIG hazard: nothing may issue the cycle after SFPCONFIG
#endif
}

template <bool APPROXIMATION_MODE>
inline void sigmoid_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    if constexpr (!APPROXIMATION_MODE) {
        _init_reciprocal_<false>();
    } else {
        sigmoid_appx_init();
    }
}

// Needs llk_math_eltwise_unary_sfpu_init<sigmoid> (either overload) for macro seq 0; sigmoid_init does not set it.
template <int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_sigmoid() {
    _calculate_sigmoid_<ITERATIONS>();
}

}  // namespace sfpu
}  // namespace ckernel
