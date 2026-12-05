// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"

namespace ckernel {
namespace sfpu {

// Calculates SILU for number of rows of output SFPU ops (Quasar = 2 rows)
inline void _calculate_silu_sfp_rows_() {
    TTI_SFPLOAD(
        p_sfpu::LREG0,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0,
        0);  // load from dest into lreg[0], uses ADDR_MOD_7 (set to all zeroes)

    // Calculate sigmoid using lreg[0] as src, lreg[1] as work register, and lreg[2] as dest (since we need the original
    // value for the final multiply)
    _calculate_sigmoid_regs_(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG2);
    TTI_SFPMUL(
        p_sfpu::LREG0,
        p_sfpu::LREG2,
        p_sfpu::LCONST_0,
        p_sfpu::LREG1,
        0);  // Multiply lreg[0] * lreg[2], store result in lreg[1]

    TTI_SFPSTORE(p_sfpu::LREG1, 0, ADDR_MOD_7, 0, 0);  // store from lreg[1] into dest register
}

// Issues N independent silu row-pairs stage by stage. Pair j uses LREG(3j) as x, LREG(3j+1) as work, LREG(3j+2) as the
// sigmoid result, so N <= 2 fills the 8 general LREGs. Row offsets sit in the SFPLOAD/SFPSTORE immediate, one counter
// advance per group; per-element op sequence matches _calculate_sigmoid_regs_ + SFPMUL, hence bit-identical.
template <int N>
inline void _calculate_silu_group_() {
    static_assert(N >= 1 && N <= 2, "group size limited by LREG file (3 regs per pair)");
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPLOAD(3 * j, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, j * ckernel::math::SFP_ROWS);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPMOV(3 * j, 3 * j + 1, 1);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPNONLINEAR(3 * j + 1, 3 * j + 2, p_sfpnonlinear::EXP_MODE);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPADD(p_sfpu::LCONST_1, 3 * j + 2, p_sfpu::LCONST_1, 3 * j + 1, 0);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPNONLINEAR(3 * j + 1, 3 * j + 2, p_sfpnonlinear::RECIP_MODE);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPMUL(3 * j, 3 * j + 2, p_sfpu::LCONST_0, 3 * j + 1, 0);
    }
#pragma GCC unroll 2
    for (int j = 0; j < N; j++) {
        TT_SFPSTORE(3 * j + 1, 0, ADDR_MOD_7, 0, j * ckernel::math::SFP_ROWS);
    }
    ckernel::math::_incr_counters_<0x0, 0x0, N * ckernel::math::SFP_ROWS, 0x0>();
}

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

template <int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_silu() {
    _calculate_silu_<ITERATIONS>();
}

}  // namespace sfpu
}  // namespace ckernel
