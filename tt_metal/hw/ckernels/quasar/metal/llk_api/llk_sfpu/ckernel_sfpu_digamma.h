// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_recip.h"

#include "ckernel_sfpu_piecewise_rational.h"
#include "cmath_common.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

// LUT-based digamma via piecewise rational P(x)/Q(x) on [0.01, 102.0]: BF16 n6/d5, 1 segment; FP32 n10/d9, 2 segments.

#ifdef INP_FLOAT32
constexpr std::uint32_t DIGAMMA_NUM_DEGREE = 10;
constexpr std::uint32_t DIGAMMA_DEN_DEGREE = 9;
constexpr std::uint32_t DIGAMMA_NUM_SEGMENTS = 2;
constexpr std::uint32_t DIGAMMA_LUT_SIZE = 45;
constexpr std::array<float, 45> DIGAMMA_LUT = {
    {1.0000000000e-02f,  5.1005000000e+01f, 1.0200000000e+02f, -4.2596286535e-01f, -1.2459139824e+00f,
     -7.0374596119e-01f, 3.5418295860e-01f, 3.9686101675e-01f, 1.0760356486e-01f,  1.1159370653e-02f,
     4.5299832709e-04f,  6.4513715188e-06f, 2.3348954770e-08f, 3.3629592167e-12f,  -6.3762914866e-08f,
     4.2596703768e-01f,  1.0000000000e+00f, 8.2736301422e-01f, 3.0081826448e-01f,  4.9985647202e-02f,
     3.7117889151e-03f,  1.1463041301e-04f, 1.2610012732e-06f, 3.3732798776e-09f,  1.3856337913e+05f,
     -2.7915017828e+05f, 5.5189096727e+04f, 2.6230285816e+04f, 2.0102400217e+03f,  5.4774037756e+01f,
     6.1410588531e-01f,  2.8495312547e-03f, 4.9248967852e-06f, 2.2963254970e-09f,  3.8530168912e-14f,
     -1.6724299601e+05f, 1.0000000000e+00f, 6.3677231206e+04f, 1.1013851737e+04f,  5.9383811201e+02f,
     1.2890647910e+01f,  1.2061770104e-01f, 4.7490052009e-04f, 6.9240316615e-07f,  2.5925175628e-10f}};

#else

constexpr std::uint32_t DIGAMMA_NUM_DEGREE = 6;
constexpr std::uint32_t DIGAMMA_DEN_DEGREE = 5;
constexpr std::uint32_t DIGAMMA_NUM_SEGMENTS = 1;
constexpr std::uint32_t DIGAMMA_LUT_SIZE = 15;
// Layout: [range_lo, range_hi], then num coeffs a0..a6 (ascending degree), then den coeffs b0..b5.
constexpr std::array<float, 15> DIGAMMA_LUT = {
    {1.0000000000e-02f,
     1.0200000000e+02f,
     -3.3767190625e+05f,
     -6.0287050000e+05f,
     2.1532992188e+05f,
     2.1398454688e+05f,
     1.9496867188e+04f,
     2.4847094727e+02f,
     8.7151519954e-02f,
     1.0000000000e+00f,
     3.3760150000e+05f,
     4.0892268750e+05f,
     9.9775718750e+04f,
     5.1246479492e+03f,
     4.1351390839e+01f}};

#endif

/** @brief Digamma math policy, shared by Dest and SrcS. */
struct DigammaMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        // The reciprocal's Newton seed takes vConstFloatPrgm0/1/2; all three stay reserved for it.
        _init_reciprocal_<false /*APPROXIMATION_MODE*/>();
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        // Piecewise-rational LUT, fit on [0.01, 102].
        sfpi::vFloat result =
            piecewise_rational_eval<DIGAMMA_NUM_DEGREE, DIGAMMA_DEN_DEGREE, DIGAMMA_NUM_SEGMENTS, DIGAMMA_LUT_SIZE>(
                DIGAMMA_LUT, x);

        // Large-x asymptotic (Bernoulli series). Above the LUT fit range the rational
        // extrapolates poorly (issue #45520: "behaves bad for x>1000"); the asymptotic
        // digamma(x) = ln(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - ... is ~exact for large x
        // (truncation error ~8e-11 at x=102), restoring the (1, inf) support the pre-LUT
        // composite op provided. Crossover at the LUT's upper bound 102 is seamless.
        // NOTE: uses the register-free (bf16-grade) log body, so large-x fp32 is only
        // bf16-accurate. #45520 targets bf16 ULP; an fp32-accurate log here would collide
        // with the reciprocal's vConstFloatPrgm0, so fp32 large-x is intentionally left as-is.
        v_if(x > 102.0f) {
            sfpi::vFloat inv_x = _sfpu_reciprocal_<2>(x);
            sfpi::vFloat inv_x2 = inv_x * inv_x;
            // ln(x) - inv_x*0.5 - inv_x2*(1/12 - inv_x2/120). 1/12 and 1/120 are literals:
            // the reciprocal owns vConstFloatPrgm0/1/2 for its Newton seed, so digamma has no
            // free program-constant registers to hold them.
            sfpi::vFloat bern = sfpi::vFloat(0.0833333333f) - inv_x2 * sfpi::vFloat(0.0083333333f);
            result = _calculate_log_body_no_init_(x) - inv_x * sfpi::vFloat(0.5f) - inv_x2 * bern;
            // digamma(+inf) = +inf; the log approximation clamps inf to a finite value, so
            // restore it explicitly.
            // Quasar: sfpi::is_inf spelled out. SFPI lowers its nearby() compare to a CC-only SFPIADD into
            // read-only LREG8, which leaves the lane mask unchanged on Quasar.
            v_if(sfpi::exexp(x, sfpi::ExponentMode::Biased) >= 255 && sfpi::exman(x) == 0) {
                result = std::numeric_limits<float>::infinity();
            }
            v_endif;
        }
        v_endif;

        return result;
    }
};

/** @brief Math of op::Digamma on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Digamma, LAYOUT> {
    using type = DigammaMath;
};

// Digamma of a Dest span in place; call digamma_init first. Own loop: it is not unrolled, the shared Dest loop is.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_digamma() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<DigammaMath, 1 /*ITERATIONS*/>(math_setup<DigammaMath>(), Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief Dest digamma op type: the loop of @ref calculate_digamma, which is not unrolled. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<DigammaMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<DigammaMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { DigammaMath::init_op(); }
    static void calculate() { calculate_digamma<false /*APPROXIMATION_MODE*/, ITERATIONS, LAYOUT>(); }
};

// Reset the counters and program the reciprocal constants.
template <bool APPROXIMATION_MODE>
void digamma_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    DigammaMath::init_op();
}

}  // namespace ckernel::sfpu
