// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// erfc on |x| clamped to [0, 5], no division; erfc(-x) = 2 - erfc(x):
//   |x| <= 1.4: 1 + |x| * p(x^2), degree-9 odd minimax polynomial
//   |x| >  1.4: exp(T0 + T1 |x| + T2 x^2), a quadratic fit to ln(erfc), via the HW-LUT approx_exp;
//               relative error reaches 0.16 at |x| = 5
// Max abs error vs fp64 on ttsim: 1.5e-4 (fp32 Dest), 7.9e-3 (bf16 Dest).

constexpr float ERFC_SPLIT = 1.4f;
constexpr float ERFC_CLAMP = 5.0f;

// erfc(x) ≈ 1 + x * (C0 + x^2 * (C1 + x^2 * (C2 + x^2 * (C3 + x^2 * C4)))) on [0, 1.4]
constexpr float ERFC_C0 = -1.1280402370751552e+00f;
constexpr float ERFC_C1 = 3.7371973777666340e-01f;
constexpr float ERFC_C2 = -1.0721786642531614e-01f;
constexpr float ERFC_C3 = 2.0880786378242314e-02f;
constexpr float ERFC_C4 = -2.0322072947901400e-03f;

// exp(T0 + T1 * x + T2 * x^2) ≈ erfc(x) on [1.4, 5]
constexpr float ERFC_T0 = -2.4799106784473000e-01f;
constexpr float ERFC_T1 = -6.8908792206731810e-01f;
constexpr float ERFC_T2 = -9.3445399060121030e-01f;

// Whether BF16 DEST runs the generated erfc kernel as one call over the whole tile.
inline constexpr bool erfc_bf16_whole_tile = false;

/** @brief Erfc math policy, shared by Dest and SrcS. */
struct ErfcMath {
    using value_type = sfpi::vFloat;

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        // Clamp |x| to 5.0 before evaluation (avoids extrapolation)
        sfpi::vFloat ax = sfpi::min(sfpi::abs(x), ERFC_CLAMP);
        sfpi::vFloat x2 = ax * ax;
        sfpi::vFloat p = ERFC_C4;
        p = p * x2 + ERFC_C3;
        p = p * x2 + ERFC_C2;
        p = p * x2 + ERFC_C1;
        p = p * x2 + ERFC_C0;
        sfpi::vFloat r = ax * p + 1.0f;
        sfpi::vFloat t = (ERFC_T2 * ax + ERFC_T1) * ax + ERFC_T0;
        // Strict > (a float >= is unreliable at the boundary on Quasar, issue #50208); the polynomial
        // is accurate at the split point itself.
        v_if(ax > ERFC_SPLIT) { r = sfpi::approx_exp(t); }
        v_endif;
        // erfc(-x) = 2 - erfc(x)
        v_if(x < 0.0f) { r = 2.0f - r; }
        v_endif;
        return r;
    }
};

/** @brief Math of op::Erfc on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Erfc, LAYOUT> {
    using type = ErfcMath;
};

template <int ITERATIONS = 8, bool is_fp32_dest_acc_en = true>
inline void calculate_erfc() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        // Clamp |x| to 5.0 before evaluation (avoids extrapolation)
        sfpi::vFloat ax = sfpi::min(sfpi::abs(x), ERFC_CLAMP);
        sfpi::vFloat x2 = ax * ax;
        sfpi::vFloat p = ERFC_C4;
        p = p * x2 + ERFC_C3;
        p = p * x2 + ERFC_C2;
        p = p * x2 + ERFC_C1;
        p = p * x2 + ERFC_C0;
        sfpi::vFloat r = ax * p + 1.0f;
        sfpi::vFloat t = (ERFC_T2 * ax + ERFC_T1) * ax + ERFC_T0;
        // Strict > (a float >= is unreliable at the boundary on Quasar, issue #50208); the polynomial
        // is accurate at the split point itself.
        v_if(ax > ERFC_SPLIT) { r = sfpi::approx_exp(t); }
        v_endif;
        // erfc(-x) = 2 - erfc(x)
        v_if(x < 0.0f) { r = 2.0f - r; }
        v_endif;
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

/** @brief Dest erfc op type: its own row loop, which is not unrolled. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<ErfcMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<ErfcMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<ErfcMath, 1 /*ITERATIONS*/>(math_setup<ErfcMath>(), Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

template <bool APPROXIMATION_MODE>
void erfc_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
}

}  // namespace ckernel::sfpu
