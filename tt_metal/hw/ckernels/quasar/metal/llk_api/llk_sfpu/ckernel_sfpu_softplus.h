// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_polyval.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// Softplus via abs(x) symmetry: with f(a) = ln(1+exp(-a)), softplus(t) = t + f(t) for t >= 0 and f(-t) for t < 0.
// is_fp32_dest_acc_en selects f = e * g(e), e = exp(-a) (32-bit Dest) vs the bf16 evaluation in u = exp(-a)
// (16-bit Dest, ported from Blackhole). The bf16 path runs two Dest rows per pass (softplus_bf16_two_rows), like
// Wormhole's and Blackhole's two-vector interleave.

// FP32: f(a) = ln(1 + e) = e * g(e), e = exp(-a) = 2^-k * exp(-r), k = round(a * log2(e)), r = a - k * ln2 in
// [-ln2/2, ln2/2]. exp(-r) is a degree-5 polynomial and g(e) = ln(1 + e) / e on [0, 1] a degree-7 one, both pinned to 1
// at 0 (relative errors 1.2e-7 and 2.4e-7). r takes two fused multiply-adds: LN2_HI has 8 significant bits, so
// k * LN2_HI is exact for k <= 126 and the cancellation against a loses nothing. a is clamped to 87.5, so k <= 126 and
// the biased exponent of e, exexp(p, ExponentMode::Biased) - k, never goes negative: for a > 87.34 it is 0, a denormal
// the SFPU reads as zero, so f = 0 there. LOG2E, LN2_LO and G1 live in vConstFloatPrgm0/1/2
// (softplus_init); P4, P5 and G4..G7 are fp16-exact.
constexpr float SOFTPLUS_FP32_CLAMP = 87.5f;
constexpr float SOFTPLUS_FP32_LOG2E = 1.442695022e+00f;
constexpr float SOFTPLUS_FP32_LN2_HI = 6.914062500e-01f;  // bf16
constexpr float SOFTPLUS_FP32_LN2_LO = 1.740930602e-03f;  // ln2 - LN2_HI
constexpr float SOFTPLUS_FP32_P2 = 4.999915659e-01f;
constexpr float SOFTPLUS_FP32_P3 = -1.666711718e-01f;
constexpr float SOFTPLUS_FP32_P4 = 4.190063477e-02f;
constexpr float SOFTPLUS_FP32_P5 = -8.316040039e-03f;
constexpr float SOFTPLUS_FP32_G1 = -4.999823570e-01f;
constexpr float SOFTPLUS_FP32_G2 = 3.328446448e-01f;
constexpr float SOFTPLUS_FP32_G3 = -2.453747541e-01f;
constexpr float SOFTPLUS_FP32_G4 = 1.784667969e-01f;
constexpr float SOFTPLUS_FP32_G5 = -1.090087891e-01f;
constexpr float SOFTPLUS_FP32_G6 = 4.498291016e-02f;
constexpr float SOFTPLUS_FP32_G7 = -8.781433105e-03f;

// f(a) for a >= 0.
sfpi_inline sfpi::vFloat softplus_fp32_residual(sfpi::vFloat a) {
    a = sfpi::min(a, SOFTPLUS_FP32_CLAMP);
    sfpi::vSMag16 k = sfpi::convert<sfpi::vSMag16>(a * sfpi::vConstFloatPrgm0, sfpi::RoundMode::Nearest);
    sfpi::vFloat kf = sfpi::convert<sfpi::vFloat>(k, sfpi::RoundMode::Nearest);
    sfpi::vFloat r = kf * -SOFTPLUS_FP32_LN2_HI + a;
    r = kf * -sfpi::vConstFloatPrgm1 + r;
    sfpi::vFloat p = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
        r, 1.0f, -1.0f, SOFTPLUS_FP32_P2, SOFTPLUS_FP32_P3, SOFTPLUS_FP32_P4, SOFTPLUS_FP32_P5);
    sfpi::vFloat e = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(p) - (sfpi::as<sfpi::vInt>(k) << 23));
    sfpi::vFloat g = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
        e,
        1.0f,
        sfpi::vConstFloatPrgm2,
        SOFTPLUS_FP32_G2,
        SOFTPLUS_FP32_G3,
        SOFTPLUS_FP32_G4,
        SOFTPLUS_FP32_G5,
        SOFTPLUS_FP32_G6,
        SOFTPLUS_FP32_G7);
    return g * e;
}

// BF16: Wormhole coefficients. Blackhole has its own P2 and a degree-3 h. -1/ln2, P1 and H1 live in the
// programmable constant registers (loaded by softplus_init); the rest are fp16-exact.
// EXP_BIAS is the fp32 exponent bias y is offset by so k = trunc(y) is the biased exponent of u.
// p(f) ~ 2^f on [0, 1) is pinned to p(0) = 1 and p(1) = 2 - 2^-16 so it stays in [1, 2).
// h(u) = (ln(1+u)/u - 1)/u on [0, 1], degree 4, h(0) = -1/2 pinned.
constexpr float SOFTPLUS_BF16_NEG_ONE_LN2 = -1.4426950216293334961f;
constexpr float SOFTPLUS_BF16_EXP_BIAS = 127.0f;
constexpr float SOFTPLUS_BF16_P0 = 1.0f;
constexpr float SOFTPLUS_BF16_P1 = 0.6954193115234375f;
constexpr float SOFTPLUS_BF16_P2 = 0.2264404296875f;  // 1855 * 2^-13
constexpr float SOFTPLUS_BF16_P3 = 0.078125f;         // 5 * 2^-6
constexpr float SOFTPLUS_BF16_H0 = -0.5f;
constexpr float SOFTPLUS_BF16_H1 = 0.33147416f;
constexpr float SOFTPLUS_BF16_H2 = -0.229736328125f;    // -941 * 2^-12
constexpr float SOFTPLUS_BF16_H3 = 0.12548828125f;      // 257 * 2^-11
constexpr float SOFTPLUS_BF16_H4 = -0.03411865234375f;  // -559 * 2^-14
constexpr std::uint32_t SOFTPLUS_ONE_BITS = 0x3F800000u;

// BF16: u = 2^(y-127), y = max(127 - a/ln2, 0), i.e. exp(-a) for a >= 0.
// k = trunc(y), f = y - k in [0, 1), p(f) ~ 2^f in [1, 2), u = setexp(p(f), k).
// RoundMode::Zero on fp32->uint16 is SFPSTOCHRND rnd_mode=2, which the Quasar
// simulator rejects. y is in [0, 127], so nearest-even plus a fixup is trunc:
// a rounded-up k leaves f in [-0.5, 0). The max(y, 0) in softplus_bf16_eval is
// what sends y < 0 to k = 0: the conversion takes the magnitude, so an unclamped
// negative y comes back as a positive k.
// a > 88 clamps to y = 0: k = 0 and p(0) = 1 has a zero mantissa, so setexp yields exactly
// +0; 0 < y < 1 just above gives a denormal the SFPU flushes. Both are the right bf16 answer.
sfpi_inline sfpi::vFloat softplus_exp2_bf16(sfpi::vFloat y) {
    sfpi::vUInt16 ku = sfpi::convert<sfpi::vUInt16>(y, sfpi::RoundMode::Nearest);
    sfpi::vInt k = sfpi::vInt(ku);
    sfpi::vFloat f = y - sfpi::convert<sfpi::vFloat>(ku, sfpi::RoundMode::Nearest);
    v_if(f < 0.0f) {
        k = k - 1;
        f = f + 1.0f;
    }
    v_endif
    sfpi::vFloat p =
        PolynomialEvaluator::eval(f, SOFTPLUS_BF16_P0, sfpi::vConstFloatPrgm1, SOFTPLUS_BF16_P2, SOFTPLUS_BF16_P3);
    return sfpi::setexp(p, k);
}

// f(a) = ln(1+u) = u * (1 + u*h(u)), u = exp(-a), a = |t|. No tail branch: the residual
// tends to u as u -> 0, so the negative tail stays accurate down to the bf16 normal floor
// instead of being clamped to 0. Returns beta_reciprocal * softplus(t), rounded to bf16.
sfpi_inline sfpi::vFloat softplus_bf16_eval(sfpi::vFloat t, const float beta_reciprocal) {
    sfpi::vFloat a = sfpi::setsgn(t, 0);
    sfpi::vFloat y = a * sfpi::vConstFloatPrgm0 + SOFTPLUS_BF16_EXP_BIAS;
    sfpi::vFloat sp = sfpi::max(t, 0.0f);
    y = sfpi::max(y, 0.0f);
    sfpi::vFloat u = softplus_exp2_bf16(y);
    sfpi::vFloat h = PolynomialEvaluator::eval(
        u, SOFTPLUS_BF16_H0, sfpi::vConstFloatPrgm2, SOFTPLUS_BF16_H2, SOFTPLUS_BF16_H3, SOFTPLUS_BF16_H4);
    sfpi::vFloat q = u * h + 1.0f;
    sp = u * q + sp;
    // SFPSTORE defaults to truncation.
    return sfpi::convert<sfpi::vFloat16b>(beta_reciprocal * sp, sfpi::RoundMode::Nearest);
}

/**
 * @brief Softplus math policy, out = 1/beta * ln(1 + exp(beta * x)), and x where beta * x > threshold.
 *
 * @tparam IS_FP32: true takes f = e * g(e) (softplus_fp32_residual), false the bf16 evaluation.
 * @tparam IN_PLACE: the lanes above the threshold already hold x and are not stored.
 */
template <bool IS_FP32, bool IN_PLACE>
struct SoftplusMath {
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

    // beta, 1 / beta and the threshold; the rows take them as immediates.
    struct Setup {
        float beta;
        float beta_reciprocal;
        float threshold;
    };

    // Loads vConstFloatPrgm0/1/2 for either path.
    static void init_op() {
        if constexpr (IS_FP32) {
            sfpi::vConstFloatPrgm0 = SOFTPLUS_FP32_LOG2E;
            sfpi::vConstFloatPrgm1 = SOFTPLUS_FP32_LN2_LO;
            sfpi::vConstFloatPrgm2 = SOFTPLUS_FP32_G1;
        } else {
            sfpi::vConstFloatPrgm0 = SOFTPLUS_BF16_NEG_ONE_LN2;
            sfpi::vConstFloatPrgm1 = SOFTPLUS_BF16_P1;
            sfpi::vConstFloatPrgm2 = SOFTPLUS_BF16_H1;
        }
    }

    // beta / beta_reciprocal / threshold: fp32 bit patterns.
    sfpi_inline static Setup setup(
        const std::uint32_t beta, const std::uint32_t beta_reciprocal, const std::uint32_t threshold) {
        return {Converter::as_float(beta), Converter::as_float(beta_reciprocal), Converter::as_float(threshold)};
    }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        sfpi::vFloat val = input.load(index);
        if constexpr (!IN_PLACE) {
            output.store_noinc(index, val);
        }
        sfpi::vFloat t = setup.beta * val;

        // `t <= threshold` relies on vConstNeg1/LREG11 == -1.0 (re-established per launch by _init_sfpu_config_reg_).
        v_if(t <= setup.threshold) {
            if constexpr (IS_FP32) {
                sfpi::vFloat residual = softplus_fp32_residual(sfpi::setsgn(t, 0));
                output.store(index, setup.beta_reciprocal * (residual + sfpi::max(t, 0.0f)));
            } else {
                // Tail-preserving bf16 path. Rounding to bf16 is inside the helper.
                output.store(index, softplus_bf16_eval(t, setup.beta_reciprocal));
            }
        }
        v_endif;
    }
};

/** @brief Math of op::Softplus (output apart from the input); values: beta, 1 / beta, threshold as fp32 bits. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Softplus, LAYOUT> {
    using type = SoftplusMath<LAYOUT == sfpi::DataLayout::F32, false /*IN_PLACE*/>;
};

// softplus_bf16_eval on two Dest rows per pass (16-bit Dest), the same arithmetic per row (same SFPMAD
// sequence and constants, so bit-identical output). The two rows' chains alternate, so no SFPMAD waits on its
// predecessor and each coefficient load serves both rows. Every lane is evaluated and only lanes with
// t <= threshold are stored, so the floor fixup is not nested in the threshold v_if (no CC push/pop);
// the other lanes (t > threshold, NaN) keep x.
template <bool UNIT_BETA>
sfpi_inline void softplus_bf16_two_rows(const float beta, const float beta_reciprocal, const float threshold) {
    // UNIT_BETA (beta == 1 and 1/beta == 1, the default) drops the two products by 1 and their runtime SFPLOADIs,
    // which TRISC1 builds per use. Same values, except that t keeps a subnormal x that the SFPMUL would flush:
    // y and sp are unchanged (the SFPMADs flush it), and the threshold compare can differ only for a threshold
    // between 0 and that x.
    const auto mul = [&](const float s, const sfpi::vFloat v) -> sfpi::vFloat {
        if constexpr (UNIT_BETA) {
            return v;
        } else {
            return s * v;
        }
    };
    sfpi::vFloat y[2], p[2];
    sfpi::vInt k[2];
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        sfpi::vFloat x = sfpi::dst_reg[i];
        y[i] = mul(beta, x);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        y[i] = sfpi::setsgn(y[i], 0) * sfpi::vConstFloatPrgm0 + SOFTPLUS_BF16_EXP_BIAS;
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        y[i] = sfpi::max(y[i], 0.0f);
    }
    // softplus_exp2_bf16: k = trunc(y) as nearest-even plus a fixup, f = y - k in [0, 1) (left in y).
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        sfpi::vUInt16 ku = sfpi::convert<sfpi::vUInt16>(y[i], sfpi::RoundMode::Nearest);
        k[i] = sfpi::vInt(ku);
        y[i] = y[i] - sfpi::convert<sfpi::vFloat>(ku, sfpi::RoundMode::Nearest);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        v_if(y[i] < 0.0f) {
            k[i] = k[i] - 1;
            y[i] = y[i] + 1.0f;
        }
        v_endif
    }
    // p(f) = 1 + f * (P1 + f * (P2 + f * P3)), u = setexp(p, k) (left in p).
    {
        const sfpi::vFloat c3 = SOFTPLUS_BF16_P3;
        const sfpi::vFloat c2 = SOFTPLUS_BF16_P2;
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            p[i] = y[i] * c3 + c2;
        }
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        p[i] = y[i] * p[i] + sfpi::vConstFloatPrgm1;
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        p[i] = y[i] * p[i] + SOFTPLUS_BF16_P0;
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        p[i] = sfpi::setexp(p[i], k[i]);
    }
    // h(u) = H0 + u * (H1 + u * (H2 + u * (H3 + u * H4))) (in y), q = u * h + 1, sp = u * q + max(t, 0).
    {
        const sfpi::vFloat c4 = SOFTPLUS_BF16_H4;
        const sfpi::vFloat c3 = SOFTPLUS_BF16_H3;
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            y[i] = p[i] * c4 + c3;
        }
    }
    {
        const sfpi::vFloat c2 = SOFTPLUS_BF16_H2;
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            y[i] = p[i] * y[i] + c2;
        }
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        y[i] = p[i] * y[i] + sfpi::vConstFloatPrgm2;
    }
    {
        const sfpi::vFloat c0 = SOFTPLUS_BF16_H0;
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            y[i] = p[i] * y[i] + c0;
        }
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        y[i] = p[i] * y[i] + 1.0f;
    }
    // t = beta * x again (the same product) rather than holding it live across the chains.
    sfpi::vFloat t[2];
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        sfpi::vFloat x = sfpi::dst_reg[i];
        t[i] = mul(beta, x);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        p[i] = p[i] * y[i] + sfpi::max(t[i], 0.0f);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        // SFPSTORE defaults to truncation.
        p[i] = sfpi::convert<sfpi::vFloat16b>(mul(beta_reciprocal, p[i]), sfpi::RoundMode::Nearest);
    }
    // `t <= threshold` relies on vConstNeg1/LREG11 == -1.0 (re-established per launch by _init_sfpu_config_reg_).
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        v_if(t[i] <= threshold) { sfpi::dst_reg[i] = p[i]; }
        v_endif
    }
}

template <bool is_fp32_dest_acc_en>
sfpi_inline void _calculate_softplus_body_(const float beta, const float beta_reciprocal, const float threshold) {
    sfpi::vFloat val = sfpi::dst_reg[0];
    sfpi::vFloat t = beta * val;

    // `t <= threshold` relies on vConstNeg1/LREG11 == -1.0 (re-established per launch by _init_sfpu_config_reg_).
    v_if(t <= threshold) {
        if constexpr (is_fp32_dest_acc_en) {
            sfpi::vFloat residual = softplus_fp32_residual(sfpi::setsgn(t, 0));
            sfpi::dst_reg[0] = beta_reciprocal * (residual + sfpi::max(t, 0.0f));
        } else {
            // Tail-preserving bf16 path. Rounding to bf16 is inside the helper.
            sfpi::dst_reg[0] = softplus_bf16_eval(t, beta_reciprocal);
        }
    }
    v_endif

    sfpi::dst_reg++;
}

// Loads vConstFloatPrgm0/1/2 for either path. Wired from softplus_tile_init via
// SFPU_UNARY_INIT_FN, so it runs once per init rather than on every face. Call again
// after another SFPU init overwrites them.
template <bool is_fp32_dest_acc_en>
inline void softplus_init() {
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vConstFloatPrgm0 = SOFTPLUS_FP32_LOG2E;
        sfpi::vConstFloatPrgm1 = SOFTPLUS_FP32_LN2_LO;
        sfpi::vConstFloatPrgm2 = SOFTPLUS_FP32_G1;
    } else {
        sfpi::vConstFloatPrgm0 = SOFTPLUS_BF16_NEG_ONE_LN2;
        sfpi::vConstFloatPrgm1 = SOFTPLUS_BF16_P1;
        sfpi::vConstFloatPrgm2 = SOFTPLUS_BF16_H1;
    }
}

/**
 * @brief Compute softplus (1/beta * ln(1 + exp(beta * x))) in-place over a Dest tile.
 *
 * Uses the abs(x) symmetry: with f(a) = ln(1 + exp(-a)) and t = beta * x,
 * softplus(x) = 1/beta * (t + f(t)) for t >= 0 and 1/beta * f(-t) for t < 0. Above `threshold` the op
 * is linear (returns x). is_fp32_dest_acc_en selects f = e * g(e), e = exp(-|t|), with polynomial
 * exp and g (32-bit Dest) or the bf16 evaluation in u = exp(-|t|) (16-bit Dest), which keeps the
 * negative tail instead of clamping it to 0. APPROXIMATION_MODE is accepted for ABI parity but
 * ignored (softplus is exact).
 *
 * @tparam APPROXIMATION_MODE: Accepted for ABI parity; ignored (softplus has no approximate variant).
 * @tparam is_fp32_dest_acc_en: Select the fp32 (e * g(e)) vs bf16 (u = exp(-|t|)) path.
 * @tparam ITERATIONS: Number of SFPU loop iterations over the Dest tile.
 * @param beta: Sharpness parameter beta, as an fp32 bit pattern.
 * @param beta_reciprocal: 1/beta, as an fp32 bit pattern.
 * @param threshold: Linear-region threshold on beta*x above which softplus(x) = x, as an fp32 bit pattern.
 * @note The `t <= threshold` compare relies on vConstNeg1/LREG11 == -1.0, re-established per launch by
 *       @ref _init_sfpu_config_reg_. Both paths read vConstFloatPrgm0/1/2, loaded by @ref softplus_init.
 *       Call that init first, and again after another SFPU init overwrites them.
 */
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = SFPU_ITERATIONS>
sfpi_inline void calculate_softplus(std::uint32_t beta, std::uint32_t beta_reciprocal, std::uint32_t threshold) {
    const float beta_f = Converter::as_float(beta);
    const float beta_reciprocal_f = Converter::as_float(beta_reciprocal);
    const float threshold_f = Converter::as_float(threshold);
    if constexpr (is_fp32_dest_acc_en) {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            _calculate_softplus_body_<is_fp32_dest_acc_en>(beta_f, beta_reciprocal_f, threshold_f);
        }
    } else {
        if (beta == SOFTPLUS_ONE_BITS && beta_reciprocal == SOFTPLUS_ONE_BITS) {
#pragma GCC unroll 4
            for (int d = 0; d < ITERATIONS / 2; d++) {
                softplus_bf16_two_rows<true /*UNIT_BETA*/>(beta_f, beta_reciprocal_f, threshold_f);
                sfpi::dst_reg += 2;
            }
        } else {
#pragma GCC unroll 4
            for (int d = 0; d < ITERATIONS / 2; d++) {
                softplus_bf16_two_rows<false /*UNIT_BETA*/>(beta_f, beta_reciprocal_f, threshold_f);
                sfpi::dst_reg += 2;
            }
        }
        if constexpr (ITERATIONS % 2) {
            _calculate_softplus_body_<is_fp32_dest_acc_en>(beta_f, beta_reciprocal_f, threshold_f);
        }
    }
}

// One value per row of a two-row pass. Two members, not an array: at -O2 (the metal JIT's level) GCC keeps an array
// of SFPU objects in memory, and the first assignment to an element fails ("cannot read SFPU object from memory").
template <typename T>
struct RowPair {
    T r0, r1;
    sfpi_inline T& operator[](const int i) { return i ? r1 : r0; }
};

/**
 * @brief Softplus on two rows per apply() for 16-bit results, in place: the operand form of softplus_bf16_two_rows.
 *        Rows index and index + 1; lanes above the threshold (and NaN) keep x.
 *
 * @tparam UNIT_BETA: beta == 1 and 1 / beta == 1, which drops the two products by 1.
 */
template <bool UNIT_BETA>
struct SoftplusTwoRowsMath {
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;
    using Setup = SoftplusMath<false /*IS_FP32*/, true /*IN_PLACE*/>::Setup;

    static void init_op() { SoftplusMath<false /*IS_FP32*/, true /*IN_PLACE*/>::init_op(); }

    // beta / beta_reciprocal / threshold: fp32 bit patterns.
    sfpi_inline static Setup setup(
        const std::uint32_t beta, const std::uint32_t beta_reciprocal, const std::uint32_t threshold) {
        return SoftplusMath<false /*IS_FP32*/, true /*IN_PLACE*/>::setup(beta, beta_reciprocal, threshold);
    }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        // UNIT_BETA (beta == 1 and 1/beta == 1, the default) drops the two products by 1 and their runtime SFPLOADIs,
        // which TRISC1 builds per use. Same values, except that t keeps a subnormal x that the SFPMUL would flush:
        // y and sp are unchanged (the SFPMADs flush it), and the threshold compare can differ only for a threshold
        // between 0 and that x.
        const auto mul = [&](const float s, const sfpi::vFloat v) -> sfpi::vFloat {
            if constexpr (UNIT_BETA) {
                return v;
            } else {
                return s * v;
            }
        };
        RowPair<sfpi::vFloat> y, p;
        RowPair<sfpi::vInt> k;
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            sfpi::vFloat x = input.load(index + i);
            y[i] = mul(setup.beta, x);
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            y[i] = sfpi::setsgn(y[i], 0) * sfpi::vConstFloatPrgm0 + SOFTPLUS_BF16_EXP_BIAS;
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            y[i] = sfpi::max(y[i], 0.0f);
        }
        // softplus_exp2_bf16: k = trunc(y) as nearest-even plus a fixup, f = y - k in [0, 1) (left in y).
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            sfpi::vUInt16 ku = sfpi::convert<sfpi::vUInt16>(y[i], sfpi::RoundMode::Nearest);
            k[i] = sfpi::vInt(ku);
            y[i] = y[i] - sfpi::convert<sfpi::vFloat>(ku, sfpi::RoundMode::Nearest);
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            v_if(y[i] < 0.0f) {
                k[i] = k[i] - 1;
                y[i] = y[i] + 1.0f;
            }
            v_endif;
        }
        // p(f) = 1 + f * (P1 + f * (P2 + f * P3)), u = setexp(p, k) (left in p).
        {
            const sfpi::vFloat c3 = SOFTPLUS_BF16_P3;
            const sfpi::vFloat c2 = SOFTPLUS_BF16_P2;
#pragma GCC unroll 2
            for (int i = 0; i < 2; i++) {
                p[i] = y[i] * c3 + c2;
            }
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            p[i] = y[i] * p[i] + sfpi::vConstFloatPrgm1;
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            p[i] = y[i] * p[i] + SOFTPLUS_BF16_P0;
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            p[i] = sfpi::setexp(p[i], k[i]);
        }
        // h(u) = H0 + u * (H1 + u * (H2 + u * (H3 + u * H4))) (in y), q = u * h + 1, sp = u * q + max(t, 0).
        {
            const sfpi::vFloat c4 = SOFTPLUS_BF16_H4;
            const sfpi::vFloat c3 = SOFTPLUS_BF16_H3;
#pragma GCC unroll 2
            for (int i = 0; i < 2; i++) {
                y[i] = p[i] * c4 + c3;
            }
        }
        {
            const sfpi::vFloat c2 = SOFTPLUS_BF16_H2;
#pragma GCC unroll 2
            for (int i = 0; i < 2; i++) {
                y[i] = p[i] * y[i] + c2;
            }
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            y[i] = p[i] * y[i] + sfpi::vConstFloatPrgm2;
        }
        {
            const sfpi::vFloat c0 = SOFTPLUS_BF16_H0;
#pragma GCC unroll 2
            for (int i = 0; i < 2; i++) {
                y[i] = p[i] * y[i] + c0;
            }
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            y[i] = p[i] * y[i] + 1.0f;
        }
        // t = beta * x again (the same product) rather than holding it live across the chains.
        RowPair<sfpi::vFloat> t;
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            sfpi::vFloat x = input.load(index + i);
            t[i] = mul(setup.beta, x);
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            p[i] = p[i] * y[i] + sfpi::max(t[i], 0.0f);
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            // SFPSTORE defaults to truncation.
            p[i] = sfpi::convert<sfpi::vFloat16b>(mul(setup.beta_reciprocal, p[i]), sfpi::RoundMode::Nearest);
        }
        // `t <= threshold` relies on vConstNeg1/LREG11 == -1.0 (re-established per launch by _init_sfpu_config_reg_).
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) {
            v_if(t[i] <= setup.threshold) {
                if (i == 0) {
                    output.store_noinc(index + i, p[i]);
                } else {
                    output.store(index + i, p[i]);
                }
            }
            v_endif;
        }
    }
};

/**
 * @brief Dest softplus op type of op::Softplus: a Dest tile is computed in place, so it runs the IN_PLACE math.
 *        A 16-bit Dest takes two rows per pass, like calculate_softplus.
 */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SoftplusMath<IS_FP32, false /*IN_PLACE*/>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<SoftplusMath<IS_FP32, false /*IN_PLACE*/>, LAYOUT, ITERATIONS, TILE_SHAPE>,
          1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { SoftplusMath<IS_FP32, true /*IN_PLACE*/>::init_op(); }
    sfpi_inline static void calculate(
        const std::uint32_t beta, const std::uint32_t beta_reciprocal, const std::uint32_t threshold) {
        if constexpr (IS_FP32) {
            SfpuDestOp<SoftplusMath<IS_FP32, true /*IN_PLACE*/>, LAYOUT, ITERATIONS>::calculate(
                beta, beta_reciprocal, threshold);
        } else {
            using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
            if (beta == SOFTPLUS_ONE_BITS && beta_reciprocal == SOFTPLUS_ONE_BITS) {
                row_pairs<true /*UNIT_BETA*/>(beta, beta_reciprocal, threshold);
            } else {
                row_pairs<false /*UNIT_BETA*/>(beta, beta_reciprocal, threshold);
            }
            if constexpr (ITERATIONS % 2) {
                using Math = SoftplusMath<IS_FP32, true /*IN_PLACE*/>;
                calculate_operands<Math, 1 /*ITERATIONS*/>(
                    math_setup<Math>(beta, beta_reciprocal, threshold), Operand{}, Operand{});
                sfpi::dst_reg++;
            }
        }
    }

    // The row pairs of one face.
    template <bool UNIT_BETA>
    sfpi_inline static void row_pairs(
        const std::uint32_t beta, const std::uint32_t beta_reciprocal, const std::uint32_t threshold) {
        using Math = SoftplusTwoRowsMath<UNIT_BETA>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>(beta, beta_reciprocal, threshold);
#pragma GCC unroll 4
        for (int d = 0; d < ITERATIONS / 2; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg += 2;
        }
    }
};

}  // namespace ckernel::sfpu
