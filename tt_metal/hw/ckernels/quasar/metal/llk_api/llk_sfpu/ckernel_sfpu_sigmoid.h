// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sigmoid_appx.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Two sigmoid implementations: the TTI SFPNONLINEAR sequence and the SFPI body `_sfpu_sigmoid_` (used by
// `clamped_silu_glu` / ttnn swiglu_sfpu). Not bit-equivalent. The TTI sequence has two copies:
// `_calculate_sigmoid_group_` (`calculate_sigmoid` / `_calculate_sigmoid_`, up to four row pairs interleaved) and
// `_calculate_silu_group_` (ckernel_sfpu_silu.h, inlined into silu); keep their op sequences in sync.

// Stage-ordered group of N row-pairs, pair j on LREG(2j)/LREG(2j+1); same sigmoid ops as _calculate_silu_group_.
template <int N>
inline void _calculate_sigmoid_group_() {
    static_assert(N >= 1 && N <= 4, "group size limited by LREG file (2 regs per pair)");
#pragma GCC unroll 4
    for (int j = 0; j < N; j++) {
        TT_SFPLOAD(p_sfpu::LREG0 + 2 * j, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, j * ckernel::math::SFP_ROWS);
    }
#pragma GCC unroll 4
    for (int j = 0; j < N; j++) {
        TT_SFPMOV(p_sfpu::LREG0 + 2 * j, p_sfpu::LREG1 + 2 * j, 1 /*instr_mod1*/);
    }
#pragma GCC unroll 4
    for (int j = 0; j < N; j++) {
        TT_SFPNONLINEAR(p_sfpu::LREG1 + 2 * j, p_sfpu::LREG0 + 2 * j, p_sfpnonlinear::EXP_MODE);
    }
#pragma GCC unroll 4
    for (int j = 0; j < N; j++) {
        TT_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0 + 2 * j, p_sfpu::LCONST_1, p_sfpu::LREG1 + 2 * j, 0 /*instr_mod1*/);
    }
#pragma GCC unroll 4
    for (int j = 0; j < N; j++) {
        TT_SFPNONLINEAR(p_sfpu::LREG1 + 2 * j, p_sfpu::LREG0 + 2 * j, p_sfpnonlinear::RECIP_MODE);
    }
#pragma GCC unroll 4
    for (int j = 0; j < N; j++) {
        TT_SFPSTORE(p_sfpu::LREG0 + 2 * j, 0, ADDR_MOD_7, 0 /*done*/, j * ckernel::math::SFP_ROWS);
    }
    ckernel::math::_incr_counters_<0x0, 0x0, N * ckernel::math::SFP_ROWS, 0x0>();  // one advance per group
}

/** @brief Sigmoid math policy, 1 / (1 + exp(-x)) on SFPNONLINEAR's EXP and RECIP modes; shared by Dest and SrcS. */
struct SigmoidMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) { return sfpi::approx_recip(sfpi::approx_exp(-in) + 1.0f); }
};

/** @brief Math of op::Sigmoid on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Sigmoid, LAYOUT> {
    using type = SigmoidMath;
};

/**
 * @brief Sigmoid of ROWS Dest rows in place, issued stage by stage; the stores advance Dest (ADDR_MOD_6).
 *
 * Same per-row sequence as @ref SigmoidMath::apply. Rows are independent, so each stage runs for every row before
 * the next stage starts: a row's SFPNONLINEAR / SFPADD result is not read by the instruction that follows it.
 */
template <int ROWS, sfpi::DataLayout LAYOUT, typename... ROW>
sfpi_inline void _sigmoid_rows_(ROW... v) {
    static_assert(ROWS >= 1 && ROWS <= 4, "one LREG per row plus its exp input");
    if constexpr (sizeof...(ROW) < ROWS) {
        // Load the next row; the rows are function arguments, since an array of SFPU registers is not always
        // kept out of memory.
        const SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>> in{};
        _sigmoid_rows_<ROWS, LAYOUT>(v..., in.load(sizeof...(ROW)));
    } else {
        const SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>> out{};
        ((v = -v), ...);
        ((v = sfpi::approx_exp(v)), ...);
        ((v = v + 1.0f), ...);
        ((v = sfpi::approx_recip(v)), ...);
        (out.store(0, v), ...);  // each store steps Dest to the next row
    }
}

/** @brief Dest sigmoid op type: @ref SigmoidMath four rows at a time (@ref _sigmoid_rows_), then the leftover rows. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SigmoidMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<SigmoidMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate() {
        constexpr int GROUP = 4;
#pragma GCC unroll 2
        for (int d = 0; d < ITERATIONS / GROUP; d++) {
            _sigmoid_rows_<GROUP, LAYOUT>();
        }
        if constexpr (ITERATIONS % GROUP != 0) {
            _sigmoid_rows_<ITERATIONS % GROUP, LAYOUT>();
        }
    }
};

// Sigmoid of a Dest span in place.
template <int ITERATIONS = SFPU_ITERATIONS>
inline void _calculate_sigmoid_() {
    constexpr int GROUP = 4;
#pragma GCC unroll 2
    for (int d = 0; d < ITERATIONS / GROUP; d++) {
        _calculate_sigmoid_group_<GROUP>();
    }
    if constexpr (ITERATIONS % GROUP != 0) {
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

template <bool APPROXIMATION_MODE>
inline void sigmoid_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    if constexpr (!APPROXIMATION_MODE) {
        _init_reciprocal_<false>();
    } else {
        sigmoid_appx_init();
    }
}

// The compute-API entry of _calculate_sigmoid_.
template <int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_sigmoid() {
    _calculate_sigmoid_<ITERATIONS>();
}

}  // namespace sfpu
}  // namespace ckernel
