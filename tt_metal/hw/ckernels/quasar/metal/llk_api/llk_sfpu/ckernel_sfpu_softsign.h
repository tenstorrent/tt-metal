// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// SFPARECIP returns 0 for inputs >= 2^126, so the denominator is scaled by this power of two
// and the result scaled back. The last multiply is by the scale so that small v do not flush.
constexpr float SOFTSIGN_SCALE = 0x1p-64f;

// Reciprocal of two softsign denominators in lockstep: out = 1 / in for in = (|v| + 1) * SOFTSIGN_SCALE.
//
// The reciprocal is _sfpu_reciprocal_<max_iter> from ckernel_sfpu_recip.h (same seed and
// Newton-Raphson steps, same NaN check; keep the two in sync) with the two rows' chains interleaved
// statement by statement. Each chain is strictly serial and the compiler does not interleave
// independent rows on its own, so the second chain fills the first chain's dependency stalls.
template <int max_iter>
sfpi_inline void _softsign_x2_(sfpi::vFloat& out0, sfpi::vFloat& out1, sfpi::vFloat in0, sfpi::vFloat in1) {
    static_assert(max_iter == 0 || max_iter == 2, "max_iter must be 0 (LUT seed only) or 2 (two Newton steps)");
    sfpi::vFloat y0 = sfpi::approx_recip(in0);
    sfpi::vFloat y1 = sfpi::approx_recip(in1);
    if constexpr (max_iter > 0) {
        // t = -(2 - in*y); t >= 0 (NaN included) marks the exceptional in = 0 / inf lanes.
        sfpi::vFloat t0 = in0 * y0 - sfpi::vConstFloatPrgm0;
        sfpi::vFloat t1 = in1 * y1 - sfpi::vConstFloatPrgm0;
        sfpi::vFloat y0_1 = y0 * -t0 - 0.0f;
        sfpi::vFloat y1_1 = y1 * -t1 - 0.0f;
        v_if(t0 < 0) {
            t0 = in0 * y0_1 - sfpi::vConstFloatPrgm0;
            y0 = y0_1 * -t0 - 0.0f;
        }
        v_endif
        v_if(t1 < 0) {
            t1 = in1 * y1_1 - sfpi::vConstFloatPrgm0;
            y1 = y1_1 * -t1 - 0.0f;
        }
        v_endif
    }
    out0 = y0;
    out1 = y1;
}

/**
 * @brief Softsign math policy, out = x / (1 + |x|).
 *
 * @tparam APPROXIMATION_MODE: LUT-only reciprocal, no Newton steps.
 * @tparam ROWS: 2 (the Dest loop) runs two rows interleaved (_softsign_x2_); only its second store may advance Dest.
 */
template <bool APPROXIMATION_MODE, int ROWS>
struct SoftsignMath {
    static_assert(ROWS == 1 || ROWS == 2, "one row, or the row pair of the Dest loop");
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

    static void init_op() { _init_reciprocal_<APPROXIMATION_MODE>(); }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Input& input, const Output& output, const int index) {
        constexpr int max_iter = APPROXIMATION_MODE ? 0 : 2;
        if constexpr (ROWS == 2) {
            sfpi::vFloat v0 = input.load(index);
            sfpi::vFloat v1 = input.load(index + 1);
            sfpi::vFloat denominator0 = sfpi::abs(v0) + 1.0f;
            sfpi::vFloat denominator1 = sfpi::abs(v1) + 1.0f;
            sfpi::vFloat reciprocal0, reciprocal1;
            _softsign_x2_<max_iter>(reciprocal0, reciprocal1, denominator0, denominator1);
            if constexpr (!APPROXIMATION_MODE) {
                // Reload v: keeping both inputs live across the two interleaved Newton chains exceeds
                // the 8 LRegs. The LUT-only path has no chain to interleave, so v stays live there.
                v0 = input.load(index);
                v1 = input.load(index + 1);
            }
            output.store_noinc(index, v0 * reciprocal0);
            output.store(index + 1, v1 * reciprocal1);
        } else {
            sfpi::vFloat v = input.load(index);
            sfpi::vFloat denominator = sfpi::abs(v) + 1.0f;
            sfpi::vFloat reciprocal = _sfpu_reciprocal_<max_iter>(denominator);
            output.store(index, v * reciprocal);
        }
    }
};

/** @brief Math of op::Softsign on Dest and SrcS: one row per apply(). */
template <bool APPROXIMATION_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::Softsign<APPROXIMATION_MODE>, LAYOUT> {
    using type = SoftsignMath<APPROXIMATION_MODE, 1 /*ROWS*/>;
};

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_softsign() {
    static_assert(ITERATIONS % 2 == 0, "calculate_softsign processes two rows per iteration");
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[1];
        sfpi::vFloat denominator0 = sfpi::abs(v0) * sfpi::vConstFloatPrgm1 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat denominator1 = sfpi::abs(v1) * sfpi::vConstFloatPrgm1 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat reciprocal0, reciprocal1;
        _softsign_x2_<APPROXIMATION_MODE ? 0 : 2 /*max_iter*/>(reciprocal0, reciprocal1, denominator0, denominator1);
        if constexpr (!APPROXIMATION_MODE) {
            // Reload v: keeping both inputs live across the two interleaved Newton chains exceeds
            // the 8 LRegs. The LUT-only path has no chain to interleave, so v stays live there.
            v0 = sfpi::dst_reg[0];
            v1 = sfpi::dst_reg[1];
        }
        sfpi::vFloat out0 = v0 * reciprocal0;
        sfpi::vFloat out1 = v1 * reciprocal1;
        out0 = out0 * sfpi::vConstFloatPrgm1;
        out1 = out1 * sfpi::vConstFloatPrgm1;
        sfpi::dst_reg[0] = out0;
        sfpi::dst_reg[1] = out1;
        sfpi::dst_reg += 2;
    }
}

template <bool APPROXIMATION_MODE>
void init_softsign() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    _init_reciprocal_<APPROXIMATION_MODE>();
    sfpi::vConstFloatPrgm1 = SOFTSIGN_SCALE;
}

/** @brief Dest softsign op type: its own row-pair loop. */
template <bool APPROXIMATION_MODE, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SoftsignMath<APPROXIMATION_MODE, 1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<SoftsignMath<APPROXIMATION_MODE, 1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>,
          1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() {
        math::_reset_counters_<p_setrwc::SET_ABD_F>();
        SoftsignMath<APPROXIMATION_MODE, 1 /*ROWS*/>::init_op();
    }

    static void calculate() { row_loop(); }

    // The rows of one face, two per iteration. calculate() only calls it: run() takes the address of calculate(), and
    // a calculate() that holds the loop is also emitted out of line.
    static void row_loop() {
        static_assert(ITERATIONS % 2 == 0, "the Dest softsign loop processes two rows per iteration");
        using Math = SoftsignMath<APPROXIMATION_MODE, 2 /*ROWS*/>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS / 2; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg += 2;
        }
    }
};

}  // namespace ckernel::sfpu
