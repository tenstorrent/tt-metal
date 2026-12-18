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

namespace ckernel::sfpu {

// ======================================================================
// LUT-based digamma via piecewise rational P(x)/Q(x)
//
// BF16: n6/d5, 1 segment, range [0.01, 102.0]
// FP32: seg 0 n10/d9 on [0.01, 51.005); seg 1 n3/d2 on [51.005, 102.0] in t = (x - 76.5025) / 25.4975.
//       The tail is smooth, so a low-degree fit already sits at fp32 rounding level there.
// ======================================================================

#ifdef INP_FLOAT32
constexpr uint32_t DIGAMMA_NUM_DEGREE = 10;
constexpr uint32_t DIGAMMA_DEN_DEGREE = 9;
// Layout: num coeffs a0..a10 (ascending degree), then den coeffs b0..b9.
constexpr std::array<float, 21> DIGAMMA_LUT = {
    {-4.2596286535e-01f, -1.2459139824e+00f, -7.0374596119e-01f, 3.5418295860e-01f, 3.9686101675e-01f,
     1.0760356486e-01f,  1.1159370653e-02f,  4.5299832709e-04f,  6.4513715188e-06f, 2.3348954770e-08f,
     3.3629592167e-12f,  -6.3762914866e-08f, 4.2596703768e-01f,  1.0000000000e+00f, 8.2736301422e-01f,
     3.0081826448e-01f,  4.9985647202e-02f,  3.7117889151e-03f,  1.1463041301e-04f, 1.2610012732e-06f,
     3.3732798776e-09f}};
// Tail segment: num a0..a3, then den b0..b2.
constexpr uint32_t DIGAMMA_TAIL_NUM_DEGREE = 3;
constexpr uint32_t DIGAMMA_TAIL_DEN_DEGREE = 2;
constexpr float DIGAMMA_TAIL_LO = 5.1005000000e+01f;
constexpr float DIGAMMA_TAIL_SCALE = 3.921953216e-02f;  // 1 / 25.4975
constexpr float DIGAMMA_TAIL_SHIFT = 3.000392199e+00f;  // 76.5025 / 25.4975
constexpr std::array<float, 7> DIGAMMA_TAIL_LUT = {
    {4.330773354e+00f,
     2.110103130e+00f,
     2.341991961e-01f,
     1.376053784e-03f,
     1.000000000e+00f,
     4.097709358e-01f,
     3.532879800e-02f}};
static_assert(DIGAMMA_TAIL_LUT.size() == DIGAMMA_TAIL_NUM_DEGREE + DIGAMMA_TAIL_DEN_DEGREE + 2);

#else

constexpr uint32_t DIGAMMA_NUM_DEGREE = 6;
constexpr uint32_t DIGAMMA_DEN_DEGREE = 5;
// Layout: num coeffs a0..a6 (ascending degree), then den coeffs b0..b5.
constexpr std::array<float, 13> DIGAMMA_LUT = {
    {-3.3767190625e+05f,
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
        // Programs vConstFloatPrgm0 = 2.0f, the Newton-Raphson constant of the reciprocal.
        _init_reciprocal_<false /*APPROXIMATION_MODE*/>();
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        // Rational fit on [0.01, 102]. One Newton step suffices for the bf16-grade n6/d5 fit (on a 32-bit Dest its max
        // relative error on [0.5, 50] matches two steps); the INP_FLOAT32 table needs two.
        sfpi::vFloat numer, denom;
        piecewise_rational_eval_numer_denom<DIGAMMA_NUM_DEGREE, DIGAMMA_DEN_DEGREE>(
            &DIGAMMA_LUT[0], &DIGAMMA_LUT[DIGAMMA_NUM_DEGREE + 1], x, numer, denom);
#ifdef INP_FLOAT32
        v_if(x >= DIGAMMA_TAIL_LO) {
            sfpi::vFloat t = x * DIGAMMA_TAIL_SCALE - DIGAMMA_TAIL_SHIFT;
            piecewise_rational_eval_numer_denom<DIGAMMA_TAIL_NUM_DEGREE, DIGAMMA_TAIL_DEN_DEGREE>(
                &DIGAMMA_TAIL_LUT[0], &DIGAMMA_TAIL_LUT[DIGAMMA_TAIL_NUM_DEGREE + 1], t, numer, denom);
        }
        v_endif;
        sfpi::vFloat result = numer * _sfpu_reciprocal_<2>(denom);
#else
        sfpi::vFloat result = numer * _sfpu_reciprocal_<1>(denom);
#endif

        // Large-x asymptotic (Bernoulli series). Above the LUT fit range the rational
        // extrapolates poorly (issue #45520: "behaves bad for x>1000"); the asymptotic
        // digamma(x) = ln(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - ... is ~exact for large x
        // (truncation error ~8e-11 at x=102), restoring the (1, inf) support the pre-LUT
        // composite op provided. Crossover at the LUT's upper bound 102 is seamless.
        // NOTE: uses the register-free (bf16-grade) log body, so large-x fp32 is only
        // bf16-accurate. #45520 targets bf16 ULP; an fp32-accurate log here would collide
        // with the reciprocal's vConstFloatPrgm0, so fp32 large-x is intentionally left as-is.
        v_if(x > 102.0f) {
            // x > 102 here: never 0, so the log needs no ln(0) fix-up.
            sfpi::vFloat log_x = _calculate_log_body_no_init_<false /*HANDLE_ZERO*/>(x);
#ifdef INP_FLOAT32
            sfpi::vFloat inv_x = _sfpu_reciprocal_<1>(x);
            sfpi::vFloat inv_x2 = inv_x * inv_x;
            // ln(x) - inv_x*0.5 - inv_x2*(1/12 - inv_x2/120). 1/12 and 1/120 are literals:
            // the reciprocal owns vConstFloatPrgm0/1/2 for its Newton seed, so digamma has no
            // free program-constant registers to hold them.
            sfpi::vFloat bern = sfpi::vFloat(0.0833333333f) - inv_x2 * sfpi::vFloat(0.0083333333f);
            result = log_x - inv_x * sfpi::vFloat(0.5f) - inv_x2 * bern;
#else
            // Without INP_FLOAT32 (bf16 table): the LUT reciprocal (7 bits) and dropping the O(1/x^2) terms
            // (<= 8e-6 here, far below half a bf16 ulp of ln(x) >= 4.6) leave the rounded result unchanged.
            result = log_x - sfpi::approx_recip(x) * 0.5f;
#endif
            // The log polynomial is finite at +inf. Returning x for exponent 128 keeps +inf, and keeps NaN
            // should a +NaN pass the x > 102 compare.
            v_if(sfpi::exexp(x) >= 128) { result = x; }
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

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_digamma() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        // Rational fit on [0.01, 102]. One Newton step suffices for the bf16-grade n6/d5 fit (on a 32-bit Dest its max
        // relative error on [0.5, 50] matches two steps); the INP_FLOAT32 table needs two.
        sfpi::vFloat numer, denom;
        piecewise_rational_eval_numer_denom<DIGAMMA_NUM_DEGREE, DIGAMMA_DEN_DEGREE>(
            &DIGAMMA_LUT[0], &DIGAMMA_LUT[DIGAMMA_NUM_DEGREE + 1], x, numer, denom);
#ifdef INP_FLOAT32
        v_if(x >= DIGAMMA_TAIL_LO) {
            sfpi::vFloat t = x * DIGAMMA_TAIL_SCALE - DIGAMMA_TAIL_SHIFT;
            piecewise_rational_eval_numer_denom<DIGAMMA_TAIL_NUM_DEGREE, DIGAMMA_TAIL_DEN_DEGREE>(
                &DIGAMMA_TAIL_LUT[0], &DIGAMMA_TAIL_LUT[DIGAMMA_TAIL_NUM_DEGREE + 1], t, numer, denom);
        }
        v_endif;
        sfpi::vFloat result = numer * _sfpu_reciprocal_<2>(denom);
#else
        sfpi::vFloat result = numer * _sfpu_reciprocal_<1>(denom);
#endif

        // Large-x asymptotic (Bernoulli series). Above the LUT fit range the rational
        // extrapolates poorly (issue #45520: "behaves bad for x>1000"); the asymptotic
        // digamma(x) = ln(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - ... is ~exact for large x
        // (truncation error ~8e-11 at x=102), restoring the (1, inf) support the pre-LUT
        // composite op provided. Crossover at the LUT's upper bound 102 is seamless.
        // NOTE: uses the register-free (bf16-grade) log body, so large-x fp32 is only
        // bf16-accurate. #45520 targets bf16 ULP; an fp32-accurate log here would collide
        // with the reciprocal's vConstFloatPrgm0, so fp32 large-x is intentionally left as-is.
        v_if(x > 102.0f) {
            // x > 102 here: never 0, so the log needs no ln(0) fix-up.
            sfpi::vFloat log_x = _calculate_log_body_no_init_<false /*HANDLE_ZERO*/>(x);
#ifdef INP_FLOAT32
            sfpi::vFloat inv_x = _sfpu_reciprocal_<1>(x);
            sfpi::vFloat inv_x2 = inv_x * inv_x;
            // ln(x) - inv_x*0.5 - inv_x2*(1/12 - inv_x2/120). 1/12 and 1/120 are literals:
            // the reciprocal owns vConstFloatPrgm0/1/2 for its Newton seed, so digamma has no
            // free program-constant registers to hold them.
            sfpi::vFloat bern = sfpi::vFloat(0.0833333333f) - inv_x2 * sfpi::vFloat(0.0083333333f);
            result = log_x - inv_x * sfpi::vFloat(0.5f) - inv_x2 * bern;
#else
            // Without INP_FLOAT32 (bf16 table): the LUT reciprocal (7 bits) and dropping the O(1/x^2) terms
            // (<= 8e-6 here, far below half a bf16 ulp of ln(x) >= 4.6) leave the rounded result unchanged.
            result = log_x - sfpi::approx_recip(x) * 0.5f;
#endif
            // The log polynomial is finite at +inf. Returning x for exponent 128 keeps +inf, and keeps NaN
            // should a +NaN pass the x > 102 compare.
            v_if(sfpi::exexp(x) >= 128) { result = x; }
            v_endif;
        }
        v_endif;

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

/** @brief Dest digamma op type: its own row loop, which is not unrolled; the shared Dest loop is. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<DigammaMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<DigammaMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { DigammaMath::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<DigammaMath, 1 /*ITERATIONS*/>(math_setup<DigammaMath>(), Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

template <bool APPROXIMATION_MODE>
void digamma_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // sfpu_reciprocal_init programs vConstFloatPrgm0/1/2 with the reciprocal's Newton seed;
    // all three stay reserved for it, so digamma must not repurpose Prgm1/Prgm2.
    _init_reciprocal_<false>();
}

}  // namespace ckernel::sfpu
