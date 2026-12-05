// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// PROVENANCE: verbatim copy of origin/main 4ce3c493b43 qwen38_flash_next fused/kernels/source_softplus.h
#pragma once
// The source model's softplus, kept local to this model: it preserves the SFPI 7.74 rounding boundaries under the
// current compiler. All coefficients, branches, iterations and fused +1/polynomial terms are kept.
#include "api/compute/eltwise_unary/softplus.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {

// ======================================================================
// Softplus via abs(x) symmetry + residual function
//
// Uses the identity: softplus(-x) = softplus(x) - x
// Defining f(a) = ln(1 + exp(-a)) for a >= 0:
//   softplus(t) = t + f(t)   for t >= 0
//   softplus(t) = f(-t)      for t < 0
//
// FP32: degree-8 polynomial for f(a) on [0, 5] + inline exp + 3-term Taylor tail
// BF16: degree-6 polynomial (bf16-accurate, <0.28 ULP) + tail clamped to 0
//       (residual < exp(-5) = 0.0067 for a > 5, below bf16 rounding vs the t>0 term,
//        so the expensive exp tail is unnecessary at bf16 precision)
// ======================================================================

constexpr float qwen38_softplus_polynomial_domain_end = 5.0f;

// FP32 residual polynomial: f(a) = ln(1+exp(-a)) on [0, 5], degree 8
constexpr float qwen38_softplus_fp32_residual_c0 = 6.9310557842e-01f;
constexpr float qwen38_softplus_fp32_residual_c1 = -4.9926245213e-01f;
constexpr float qwen38_softplus_fp32_residual_c2 = 1.2186349183e-01f;
constexpr float qwen38_softplus_fp32_residual_c3 = 5.6753782555e-03f;
constexpr float qwen38_softplus_fp32_residual_c4 = -1.0528374463e-02f;
constexpr float qwen38_softplus_fp32_residual_c5 = 2.7290175203e-03f;
constexpr float qwen38_softplus_fp32_residual_c6 = -3.4358495031e-04f;
constexpr float qwen38_softplus_fp32_residual_c7 = 2.1285692128e-05f;
constexpr float qwen38_softplus_fp32_residual_c8 = -4.8245715334e-07f;

// BF16 residual polynomial: f(a) = ln(1+exp(-a)) on [0, 5], degree 6
// (ULP-weighted minimax fit; max error < 0.28 bf16 ULP over the domain)
constexpr float qwen38_softplus_bf16_residual_c0 = 6.9423984729e-01f;
constexpr float qwen38_softplus_bf16_residual_c1 = -5.0932420424e-01f;
constexpr float qwen38_softplus_bf16_residual_c2 = 1.4279095486e-01f;
constexpr float qwen38_softplus_bf16_residual_c3 = -1.3000584069e-02f;
constexpr float qwen38_softplus_bf16_residual_c4 = -1.8627923291e-03f;
constexpr float qwen38_softplus_bf16_residual_c5 = 5.0152968088e-04f;
constexpr float qwen38_softplus_bf16_residual_c6 = -3.1273466851e-05f;

// ======================================================================
// Lightweight inline exp(x) for negative x (tail region).
// Adapted from gelu's x_times_exp_negative_tail (ckernel_sfpu_gelu.h).
// Uses Cody-Waite range reduction + Taylor polynomial.
// BF16: degree 5 (~15 ops), FP32: degree 7 (~19 ops).
// ======================================================================
sfpi_inline sfpi::vFloat qwen38_softplus_exp_negative(sfpi::vFloat x) {
    constexpr float inverse_ln2 = 1.4426950408889634f;
    constexpr float ln2_high = -0.6931152343750000f;
    constexpr float ln2_low = -3.19461832987e-05f;

    // Range reduction: x = k*ln(2) + r
    sfpi::vFloat z = x * inverse_ln2;
    sfpi::vInt k_int;
    // Source 7.74 rounds the range product before the immediate bias add.
    const sfpi::vFloat bias = Converter::as_float(0x4B400000U);
    sfpi::vFloat rounded = __builtin_rvtt_sfpaddi(ckernel::instrn_buffer, z.get(), 0x4b40, 0, 0, 0);
    sfpi::vFloat k = rounded - bias;
    k_int = sfpi::as<sfpi::vInt>(rounded) - sfpi::as<sfpi::vInt>(bias);

    // Cody-Waite: r = x - k*ln(2) in extended precision
    sfpi::vFloat r = k * ln2_high + x;
    r = k * ln2_low + r;

    // exp(r) via Taylor polynomial, |r| < 0.5
#ifdef INP_FLOAT32
    // FP32: degree 7 for < 1 ULP
    sfpi::vFloat upper =
        PolynomialEvaluator::eval(r, 0.166666667f, 0.0416666667f, 0.00833333333f, 0.00138888889f, 0.000198412698f);
    sfpi::vFloat product = r * upper;
    // Source emits SFPMUL then SFPADDI +0.5; the +1 terms remain fused.
    sfpi::vFloat poly = __builtin_rvtt_sfpaddi(ckernel::instrn_buffer, product.get(), 0x3f00, 0, 0, 0);
    poly = 1.0f + r * poly;
    poly = 1.0f + r * poly;
#else
    // BF16: degree 5 sufficient
    sfpi::vFloat poly = PolynomialEvaluator::eval(r, 1.0f, 1.0f, 0.5f, 0.166666667f, 0.0416666667f, 0.00833333333f);
#endif

    // Scale by 2^k via exponent manipulation
    sfpi::vInt p_exp = sfpi::exexp(poly, sfpi::ExponentMode::Biased);
    sfpi::vInt new_exp = p_exp + k_int;

    // FTZ: if exponent underflows, result is 0
    sfpi::vFloat result = 0.0f;
    v_if(new_exp > 0) { result = sfpi::setexp(poly, new_exp); }
    v_endif;

    return result;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void qwen38_calculate_softplus_body(const float beta, const float beta_reciprocal, const float threshold) {
    sfpi::vFloat val = sfpi::dst_reg[0];
    sfpi::vFloat t = beta * val;

    v_if(t <= threshold) {
        // a = |t| via setsgn (clear sign bit, no branch)
        sfpi::vFloat a = sfpi::setsgn(t, 0);

#ifdef INP_FLOAT32
        // FP32: f(a) via degree-8 Horner on [0, 5]
        sfpi::vFloat residual = PolynomialEvaluator::eval(
            a,
            qwen38_softplus_fp32_residual_c0,
            qwen38_softplus_fp32_residual_c1,
            qwen38_softplus_fp32_residual_c2,
            qwen38_softplus_fp32_residual_c3,
            qwen38_softplus_fp32_residual_c4,
            qwen38_softplus_fp32_residual_c5,
            qwen38_softplus_fp32_residual_c6,
            qwen38_softplus_fp32_residual_c7,
            qwen38_softplus_fp32_residual_c8);

        // Tail: f(a) ≈ exp(-a) for a > 5, via inline Cody-Waite exp +
        // 3-term Taylor ln(1+e) = e*(1 + e*(-1/2 + e/3))
        sfpi::vFloat neg_a = sfpi::setsgn(a, 1);
        v_if(a > qwen38_softplus_polynomial_domain_end) {
            sfpi::vFloat e = qwen38_softplus_exp_negative(neg_a);
            sfpi::vFloat tail_product = e * 0.333333343f;
            sfpi::vFloat tail = __builtin_rvtt_sfpaddi(ckernel::instrn_buffer, tail_product.get(), 0xbf00, 0, 0, 0);
            residual = e * (1.0f + e * tail);
        }
        v_endif;
#else
        // BF16: f(a) via degree-6 Horner on [0, 5]
        sfpi::vFloat residual = PolynomialEvaluator::eval(
            a,
            qwen38_softplus_bf16_residual_c0,
            qwen38_softplus_bf16_residual_c1,
            qwen38_softplus_bf16_residual_c2,
            qwen38_softplus_bf16_residual_c3,
            qwen38_softplus_bf16_residual_c4,
            qwen38_softplus_bf16_residual_c5,
            qwen38_softplus_bf16_residual_c6);

        // Tail: the degree-6 poly diverges past its [0, 5] fit domain, while the true
        // residual < exp(-5) = 0.0067 there. Clamping to 0 keeps softplus(t>0) = t within
        // bf16 rounding and avoids the ~8-op exp tail on every element.
        v_if(a > qwen38_softplus_polynomial_domain_end) { residual = 0.0f; }
        v_endif;
#endif

        // Reconstruct softplus(t):
        //   t >= 0: softplus(t) = t + f(t) = max(0,t) + residual
        //   t < 0:  softplus(t) = f(|t|) = 0 + residual
        t = sfpi::max(t, 0.0f);
        sfpi::vFloat sp = t + residual;

        // Round-to-nearest for bf16 destination (SFPSTORE defaults to truncation)
        sfpi::vFloat result = beta_reciprocal * sp;
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
    }
    v_endif;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void qwen38_calculate_softplus(std::uint32_t param0, std::uint32_t param1, std::uint32_t param2) {
    const float beta = Converter::as_float(param0);
    const float beta_reciprocal = Converter::as_float(param1);
    const float threshold = Converter::as_float(param2);
    for (int d = 0; d < ITERATIONS; d++) {
        qwen38_calculate_softplus_body<APPROXIMATION_MODE, is_fp32_dest_acc_en>(beta, beta_reciprocal, threshold);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu

#endif

namespace ckernel {
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void qwen38_softplus_tile(uint32_t idst, uint32_t beta, uint32_t beta_reciprocal, uint32_t threshold) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        qwen38_calculate_softplus,
        (APPROX, is_fp32_dest_acc_en),
        idst,
        VectorMode::RC,
        beta,
        beta_reciprocal,
        threshold));
}
}  // namespace ckernel
