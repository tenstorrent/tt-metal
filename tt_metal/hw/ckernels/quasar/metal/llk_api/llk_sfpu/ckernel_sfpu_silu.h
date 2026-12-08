// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Issues N independent silu row pairs stage by stage. Pair j uses LREG(3j) as x, LREG(3j+1) as work and LREG(3j+2) as
// the sigmoid result, so a group of N clobbers LREG0 to LREG(3N-1) (LREG0-5 for N = 2). Row offsets sit in the
// SFPLOAD/SFPSTORE immediate, one counter advance per group. The per-element op sequence is _calculate_sigmoid_group_'s
// plus SFPMUL, hence bit-identical; keep the two in sync.
template <int N>
inline void _calculate_silu_group_() {
    constexpr int REGS_PER_PAIR = 3;
    static_assert(N >= 1 && N * REGS_PER_PAIR <= 8, "group size limited by the 8 general LREGs");
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPLOAD(
            p_sfpu::LREG0 + REGS_PER_PAIR * j,
            p_sfpu::sfpmem::DEFAULT,
            ADDR_MOD_7,
            0 /*done*/,
            j * ckernel::math::SFP_ROWS);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPMOV(p_sfpu::LREG0 + REGS_PER_PAIR * j, p_sfpu::LREG1 + REGS_PER_PAIR * j, 1 /*instr_mod1*/);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPNONLINEAR(p_sfpu::LREG1 + REGS_PER_PAIR * j, p_sfpu::LREG2 + REGS_PER_PAIR * j, p_sfpnonlinear::EXP_MODE);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPADD(
            p_sfpu::LCONST_1,
            p_sfpu::LREG2 + REGS_PER_PAIR * j,
            p_sfpu::LCONST_1,
            p_sfpu::LREG1 + REGS_PER_PAIR * j,
            0 /*instr_mod1*/);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPNONLINEAR(
            p_sfpu::LREG1 + REGS_PER_PAIR * j, p_sfpu::LREG2 + REGS_PER_PAIR * j, p_sfpnonlinear::RECIP_MODE);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPMUL(
            p_sfpu::LREG0 + REGS_PER_PAIR * j,
            p_sfpu::LREG2 + REGS_PER_PAIR * j,
            p_sfpu::LCONST_0,
            p_sfpu::LREG1 + REGS_PER_PAIR * j,
            0 /*instr_mod1*/);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPSTORE(
            p_sfpu::LREG1 + REGS_PER_PAIR * j, 0 /*instr_mod0*/, ADDR_MOD_7, 0 /*done*/, j * ckernel::math::SFP_ROWS);
    }
    ckernel::math::_incr_counters_<0x0, 0x0, N * ckernel::math::SFP_ROWS, 0x0>();  // one advance per group
}

/** @brief SiLU math policy, x * sigmoid(x) on @ref SigmoidMath; shared by Dest and SrcS. */
struct SiluMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) { return in * SigmoidMath::apply(in); }
};

/** @brief Math of op::Silu on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Silu, LAYOUT> {
    using type = SiluMath;
};

// SiLU of a Dest span in place.
template <int ITERATIONS = SFPU_ITERATIONS>
inline void _calculate_silu_() {
    constexpr int GROUP = 2;
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS / GROUP; d++) {
        _calculate_silu_group_<GROUP>();
    }
    if constexpr (ITERATIONS % GROUP != 0) {
        _calculate_silu_group_<1>();
    }
}

// The compute-API entry of _calculate_silu_.
template <int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_silu() {
    _calculate_silu_<ITERATIONS>();
}

}  // namespace sfpu
}  // namespace ckernel
