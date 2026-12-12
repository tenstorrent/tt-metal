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

/**
 * @brief SiLU of ROWS Dest rows in place, issued stage by stage, then one Dest advance.
 *
 * Same per-row sequence as @ref SiluMath::apply; see @ref _sigmoid_rows_ for why the stages are interleaved.
 */
template <int ROWS, sfpi::DataLayout LAYOUT>
sfpi_inline void _silu_rows_() {
    static_assert(ROWS >= 1 && ROWS <= 4, "two LREGs per row: x and the sigmoid work value");
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const Operand io{};
    sfpi::vFloat x[ROWS];
    sfpi::vFloat v[ROWS];
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; r++) {
        x[r] = io.load(r);
    }
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; r++) {
        v[r] = -x[r];
    }
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; r++) {
        v[r] = sfpi::approx_exp(v[r]);
    }
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; r++) {
        v[r] = v[r] + 1.0f;
    }
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; r++) {
        v[r] = sfpi::approx_recip(v[r]);
    }
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; r++) {
        v[r] = x[r] * v[r];
    }
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; r++) {
        io.store_noinc(r, v[r]);
    }
    _advance_dest_rows_<ROWS>();
}

/** @brief Dest SiLU op type: @ref SiluMath four rows at a time (@ref _silu_rows_), then the leftover rows. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SiluMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<SiluMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate() {
        constexpr int GROUP = 4;
#pragma GCC unroll 2
        for (int d = 0; d < ITERATIONS / GROUP; d++) {
            _silu_rows_<GROUP, LAYOUT>();
        }
        if constexpr (ITERATIONS % GROUP != 0) {
            _silu_rows_<ITERATIONS % GROUP, LAYOUT>();
        }
    }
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
