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
#include "cmath_common.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

#include <array>
#include <limits>

namespace ckernel::sfpu {

// ======================================================================
// LUT-based digamma via rational P(x)/Q(x)
//
// BF16: n6/d5 on [0.01, 102.0]; x > 102: ln(x - 1/2).
// FP32: n10/d9 on [0.01, 51.005); x >= 51.005: the asymptotic series with the fp32 log body.
// ======================================================================

#ifdef INP_FLOAT32
constexpr uint32_t DIGAMMA_NUM_DEGREE = 10;
constexpr uint32_t DIGAMMA_DEN_DEGREE = 9;
// Layout: num coeffs a0..a10 (ascending degree), then den coeffs b0..b9. a0, a1, b0, a10 also sit in
// vConstFloatPrgm0-3 (digamma_init), so a pass loads none of them.
constexpr std::array<float, 21> DIGAMMA_LUT = {
    {-4.2596286535e-01f, -1.2459139824e+00f, -7.0374596119e-01f, 3.5418295860e-01f, 3.9686101675e-01f,
     1.0760356486e-01f,  1.1159370653e-02f,  4.5299832709e-04f,  6.4513715188e-06f, 2.3348954770e-08f,
     3.3629592167e-12f,  -6.3762914866e-08f, 4.2596703768e-01f,  1.0000000000e+00f, 8.2736301422e-01f,
     3.0081826448e-01f,  4.9985647202e-02f,  3.7117889151e-03f,  1.1463041301e-04f, 1.2610012732e-06f,
     3.3732798776e-09f}};
constexpr float DIGAMMA_ASYMPTOTIC_LO = 5.1005000000e+01f;

// ln(a) for finite a > 1: calculate_log_body's fp32 polynomial without its special cases, its program constants as
// literals (vConstFloatPrgm0-3 hold rational coefficients here).
sfpi_inline sfpi::vFloat digamma_log_fp32(sfpi::vFloat a) {
    sfpi::vFloat three_quarters = 0.75f;
    sfpi::vInt e = sfpi::as<sfpi::vInt>(a) - sfpi::as<sfpi::vInt>(three_quarters);
    e = sfpi::as<sfpi::vInt>(sfpi::setman(sfpi::as<sfpi::vFloat>(e), 0));
    sfpi::vFloat e_float = sfpi::convert<sfpi::vFloat>(sfpi::convert<sfpi::vSMag>(e), sfpi::RoundMode::Nearest);
    sfpi::vFloat m = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) - e) - 1.0f;
    sfpi::vFloat s = m * m;
    sfpi::vFloat r = -0x1.92cp-5f;
    r = r * m + 0x1.b84p-4f;
    r = r * m + -0x1.0c4p-3f;
    r = r * m + 0x1.274p-3f;
    r = r * m + -0x1.55p-3f;
    r = r * m + 0x1.998p-3f;
    r = r * m + -0x1.00001ap-2f;
    r = r * m + 0x1.555572p-2f;
    sfpi::vFloat neg_half = -0.5f;
    r = __builtin_rvtt_sfpmad(r.get(), m.get(), neg_half.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    r = r * s + m;
    return e_float * (0.693147182f * 1.19209290e-7f) + r;
}

#else

// n6/d5 on [0.01, 102]: P = a0 + ... + a6 x^6, Q = 1 + ... + b5 x^5. a1, a2, b1 sit in vConstFloatPrgm0-2, a0, a3,
// b3 in registers. {32-bit, 16-bit Dest}: the 16-bit a4..a6, b4, b5 are fp16-exact; a0 is re-solved to keep P's root
// at 1.4616321.
constexpr float DIGAMMA_LN2_FP16 = 6.9335937500e-01f;  // ln 2 rounded to fp16: one SFPLOADI
constexpr int DIGAMMA_EXP_BIAS = 127;
constexpr float DIGAMMA_A1 = -6.0287050000e+05f;
constexpr float DIGAMMA_A2 = 2.1532992188e+05f;
constexpr float DIGAMMA_A3 = 2.1398454688e+05f;
constexpr float DIGAMMA_B1 = 3.3760150000e+05f;
constexpr float DIGAMMA_B2 = 4.0892268750e+05f;
constexpr float DIGAMMA_B3 = 9.9775718750e+04f;
constexpr float DIGAMMA_A0[2] = {-3.3767190625e+05f, -3.3771031250e+05f};
constexpr float DIGAMMA_A4[2] = {1.9496867188e+04f, 1.9504000000e+04f};
constexpr float DIGAMMA_A5[2] = {2.4847094727e+02f, 2.4850000000e+02f};
constexpr float DIGAMMA_A6[2] = {8.7151519954e-02f, 8.7158203125e-02f};
constexpr float DIGAMMA_B4[2] = {5.1246479492e+03f, 5.1240000000e+03f};
constexpr float DIGAMMA_B5[2] = {4.1351390839e+01f, 4.1343750000e+01f};

#endif

/**
 * @brief Digamma math policy, shared by Dest and SrcS: the row of calculate_digamma.
 *
 * @tparam IS_FP32: without INP_FLOAT32, false takes the fp16-exact coefficients and the cubic log of a 16-bit result.
 */
template <bool IS_FP32>
struct DigammaMath {
    using value_type = sfpi::vFloat;

    // The coefficients the row reads from the program registers.
    static void init_op() {
#ifdef INP_FLOAT32
        sfpi::vConstFloatPrgm0 = DIGAMMA_LUT[0];
        sfpi::vConstFloatPrgm1 = DIGAMMA_LUT[1];
        sfpi::vConstFloatPrgm2 = DIGAMMA_LUT[DIGAMMA_NUM_DEGREE + 1];
        sfpi::vConstFloatPrgm3 = DIGAMMA_LUT[DIGAMMA_NUM_DEGREE];
#else
        sfpi::vConstFloatPrgm0 = DIGAMMA_A1;
        sfpi::vConstFloatPrgm1 = DIGAMMA_A2;
        sfpi::vConstFloatPrgm2 = DIGAMMA_B1;
#endif
    }

#ifdef INP_FLOAT32
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        // Rational fit on [0.01, 51.005); the last steps add a1, a0, b0 from the program constants.
        sfpi::vFloat numer = sfpi::vConstFloatPrgm3 * x + DIGAMMA_LUT[DIGAMMA_NUM_DEGREE - 1];  // Prgm3 = a10
        sfpi::vFloat denom = DIGAMMA_LUT[DIGAMMA_NUM_DEGREE + 1 + DIGAMMA_DEN_DEGREE];
#pragma GCC unroll 8
        for (int i = DIGAMMA_DEN_DEGREE - 1; i >= 2; i--) {
            numer = numer * x + DIGAMMA_LUT[i];
            denom = denom * x + DIGAMMA_LUT[DIGAMMA_NUM_DEGREE + 1 + i];
        }
        denom = denom * x + DIGAMMA_LUT[DIGAMMA_NUM_DEGREE + 2];
        numer = numer * x + sfpi::vConstFloatPrgm1;
        denom = denom * x + sfpi::vConstFloatPrgm2;
        numer = numer * x + sfpi::vConstFloatPrgm0;
        // numer / denom: the LUT reciprocal, one Newton step, and a second folded into the product.
        sfpi::vFloat y = sfpi::approx_recip(denom);
        y = y * (1.0f - denom * y) + y;
        sfpi::vFloat q = numer * y;
        sfpi::vFloat result = q * (1.0f - denom * y) + q;

        // Large x: digamma(x) = ln(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - ..., truncation 2e-13 at
        // 51.005, with an fp32 log.
        v_if(x >= DIGAMMA_ASYMPTOTIC_LO) {
            sfpi::vFloat log_x = digamma_log_fp32(x);
            sfpi::vFloat inv_x = sfpi::approx_recip(x);
            inv_x = inv_x * (1.0f - x * inv_x) + inv_x;
            sfpi::vFloat inv_x2 = inv_x * inv_x;
            sfpi::vFloat bern = sfpi::vFloat(0.0833333333f) - inv_x2 * sfpi::vFloat(0.0083333333f);
            result = log_x - inv_x * sfpi::vFloat(0.5f) - inv_x2 * bern;
            // The log polynomial is finite at +inf: return x for exponent 128 (+inf, or a +NaN that passes the
            // compare).
            v_if(sfpi::exexp(x) >= 128) { result = x; }
            v_endif;
        }
        v_endif;

        return result;
    }
#else
    static constexpr int W = IS_FP32 ? 0 : 1;

    // a0, a3 and b3, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat a0;
        sfpi::vFloat a3;
        sfpi::vFloat b3;
    };

    sfpi_inline static Setup setup() { return {DIGAMMA_A0[W], DIGAMMA_A3, DIGAMMA_B3}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat x) {
        // Horner; the last denominator step goes first so the reciprocal does not wait on it.
        sfpi::vFloat numer = DIGAMMA_A6[W];
        sfpi::vFloat denom = DIGAMMA_B5[W];
        numer = numer * x + DIGAMMA_A5[W];
        denom = denom * x + DIGAMMA_B4[W];
        numer = numer * x + DIGAMMA_A4[W];
        denom = denom * x + setup.b3;
        numer = numer * x + setup.a3;
        denom = denom * x + DIGAMMA_B2;
        numer = numer * x + sfpi::vConstFloatPrgm1;
        denom = denom * x + sfpi::vConstFloatPrgm2;
        numer = numer * x + sfpi::vConstFloatPrgm0;
        denom = denom * x + 1.0f;
        numer = numer * x + setup.a0;
        // numer / denom with one Newton step folded into the product: q + q * (1 - denom * y), y the LUT reciprocal.
        // denom >= 1 on [0, 102]; lanes above 102 are overwritten below, so the step needs no NaN guard.
        sfpi::vFloat y = sfpi::approx_recip(denom);
        sfpi::vFloat q = numer * y;
        sfpi::vFloat result = q * (1.0f - denom * y) + q;

        // Large x: digamma(x) = ln(x - 1/2) + 1/(24x^2) - ..., 4e-6 at x = 102, far below half a bf16
        // ulp of ln(x) >= 4.6.
        v_if(x > 102.0f) {
            sfpi::vFloat xs = x - 0.5f;
            if constexpr (IS_FP32) {
                result = _calculate_log_body_no_init_<false /*HANDLE_ZERO*/>(xs);
            } else {
                // The shared log body's cubic with fp16-exact coefficients (one SFPLOADI each).
                sfpi::vFloat m = sfpi::setexp(xs, DIGAMMA_EXP_BIAS);
                sfpi::vFloat series =
                    m * (m * (m * 1.4172363281e-01f - 8.6914062500e-01f) + 2.3105468750e+00f) - 1.5830078125e+00f;
                sfpi::vFloat e =
                    sfpi::convert<sfpi::vFloat>(sfpi::convert<sfpi::vSMag>(sfpi::exexp(xs)), sfpi::RoundMode::Nearest);
                result = e * DIGAMMA_LN2_FP16 + series;
            }
            // The log is finite at +inf: return xs (+inf).
            v_if(xs >= std::numeric_limits<float>::infinity()) { result = xs; }
            v_endif;
        }
        v_endif;

        return result;
    }
#endif
};

/** @brief Math of op::Digamma on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Digamma, LAYOUT> {
    using type = DigammaMath<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, int ITERATIONS = 8, bool is_fp32_dest_acc_en = true>
inline void calculate_digamma() {
#ifdef INP_FLOAT32
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        // Rational fit on [0.01, 51.005); the last steps add a1, a0, b0 from the program constants.
        sfpi::vFloat numer = sfpi::vConstFloatPrgm3 * x + DIGAMMA_LUT[DIGAMMA_NUM_DEGREE - 1];  // Prgm3 = a10
        sfpi::vFloat denom = DIGAMMA_LUT[DIGAMMA_NUM_DEGREE + 1 + DIGAMMA_DEN_DEGREE];
#pragma GCC unroll 8
        for (int i = DIGAMMA_DEN_DEGREE - 1; i >= 2; i--) {
            numer = numer * x + DIGAMMA_LUT[i];
            denom = denom * x + DIGAMMA_LUT[DIGAMMA_NUM_DEGREE + 1 + i];
        }
        denom = denom * x + DIGAMMA_LUT[DIGAMMA_NUM_DEGREE + 2];
        numer = numer * x + sfpi::vConstFloatPrgm1;
        denom = denom * x + sfpi::vConstFloatPrgm2;
        numer = numer * x + sfpi::vConstFloatPrgm0;
        // numer / denom: the LUT reciprocal, one Newton step, and a second folded into the product.
        sfpi::vFloat y = sfpi::approx_recip(denom);
        y = y * (1.0f - denom * y) + y;
        sfpi::vFloat q = numer * y;
        sfpi::vFloat result = q * (1.0f - denom * y) + q;

        // Large x: digamma(x) = ln(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - ..., truncation 2e-13 at
        // 51.005, with an fp32 log.
        v_if(x >= DIGAMMA_ASYMPTOTIC_LO) {
            sfpi::vFloat log_x = digamma_log_fp32(x);
            sfpi::vFloat inv_x = sfpi::approx_recip(x);
            inv_x = inv_x * (1.0f - x * inv_x) + inv_x;
            sfpi::vFloat inv_x2 = inv_x * inv_x;
            sfpi::vFloat bern = sfpi::vFloat(0.0833333333f) - inv_x2 * sfpi::vFloat(0.0083333333f);
            result = log_x - inv_x * sfpi::vFloat(0.5f) - inv_x2 * bern;
            // The log polynomial is finite at +inf: return x for exponent 128 (+inf, or a +NaN that passes the
            // compare).
            v_if(sfpi::exexp(x) >= 128) { result = x; }
            v_endif
        }
        v_endif

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
#else
    constexpr int W = is_fp32_dest_acc_en ? 0 : 1;
    const sfpi::vFloat a0 = DIGAMMA_A0[W];
    const sfpi::vFloat a3 = DIGAMMA_A3;
    const sfpi::vFloat b3 = DIGAMMA_B3;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        // Horner; the last denominator step goes first so the reciprocal does not wait on it.
        sfpi::vFloat numer = DIGAMMA_A6[W];
        sfpi::vFloat denom = DIGAMMA_B5[W];
        numer = numer * x + DIGAMMA_A5[W];
        denom = denom * x + DIGAMMA_B4[W];
        numer = numer * x + DIGAMMA_A4[W];
        denom = denom * x + b3;
        numer = numer * x + a3;
        denom = denom * x + DIGAMMA_B2;
        numer = numer * x + sfpi::vConstFloatPrgm1;
        denom = denom * x + sfpi::vConstFloatPrgm2;
        numer = numer * x + sfpi::vConstFloatPrgm0;
        denom = denom * x + 1.0f;
        numer = numer * x + a0;
        // numer / denom with one Newton step folded into the product: q + q * (1 - denom * y), y the LUT reciprocal.
        // denom >= 1 on [0, 102]; lanes above 102 are overwritten below, so the step needs no NaN guard.
        sfpi::vFloat y = sfpi::approx_recip(denom);
        sfpi::vFloat q = numer * y;
        sfpi::vFloat result = q * (1.0f - denom * y) + q;

        // Large x: digamma(x) = ln(x - 1/2) + 1/(24x^2) - ..., 4e-6 at x = 102, far below half a bf16
        // ulp of ln(x) >= 4.6.
        v_if(x > 102.0f) {
            sfpi::vFloat xs = x - 0.5f;
            if constexpr (is_fp32_dest_acc_en) {
                result = _calculate_log_body_no_init_<false /*HANDLE_ZERO*/>(xs);
            } else {
                // The shared log body's cubic with fp16-exact coefficients (one SFPLOADI each).
                sfpi::vFloat m = sfpi::setexp(xs, DIGAMMA_EXP_BIAS);
                sfpi::vFloat series =
                    m * (m * (m * 1.4172363281e-01f - 8.6914062500e-01f) + 2.3105468750e+00f) - 1.5830078125e+00f;
                sfpi::vFloat e =
                    sfpi::convert<sfpi::vFloat>(sfpi::convert<sfpi::vSMag>(sfpi::exexp(xs)), sfpi::RoundMode::Nearest);
                result = e * DIGAMMA_LN2_FP16 + series;
            }
            // The log is finite at +inf: return xs (+inf).
            v_if(xs >= std::numeric_limits<float>::infinity()) { result = xs; }
            v_endif
        }
        v_endif

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
#endif
}

/** @brief Dest digamma op type: its own row loop, which is not unrolled; the shared Dest loop is. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<DigammaMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<DigammaMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { DigammaMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = DigammaMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

template <bool APPROXIMATION_MODE>
void digamma_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
#ifdef INP_FLOAT32
    sfpi::vConstFloatPrgm0 = DIGAMMA_LUT[0];
    sfpi::vConstFloatPrgm1 = DIGAMMA_LUT[1];
    sfpi::vConstFloatPrgm2 = DIGAMMA_LUT[DIGAMMA_NUM_DEGREE + 1];
    sfpi::vConstFloatPrgm3 = DIGAMMA_LUT[DIGAMMA_NUM_DEGREE];
#else
    sfpi::vConstFloatPrgm0 = DIGAMMA_A1;
    sfpi::vConstFloatPrgm1 = DIGAMMA_A2;
    sfpi::vConstFloatPrgm2 = DIGAMMA_B1;
#endif
}

}  // namespace ckernel::sfpu
