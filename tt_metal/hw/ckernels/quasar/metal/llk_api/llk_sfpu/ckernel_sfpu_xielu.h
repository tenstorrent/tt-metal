// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

sfpi_inline sfpi::vFloat _sfpu_neg_exp_f32_(sfpi::vFloat val) {
    sfpi::vFloat result = 0.0f;

    constexpr float UNDERFLOW_THRESHOLD = -126.5f;

    // Step 1: Compute k = round(x / ln(2))
    // z = x / ln(2) = x * (1/ln(2))
    sfpi::vFloat z = val * sfpi::vConstFloatPrgm0;

    // Clamp z to -126.5: exp(x) underflows to 0 for large negative x
    z = sfpi::max(z, UNDERFLOW_THRESHOLD);

    // Round z to nearest integer using round-to-nearest
    sfpi::vInt k_int;
    sfpi::vFloat k = _sfpu_round_to_nearest_int32_(z, k_int);

    // Step 2: Cody-Waite range reduction
    // Compute r = x - k*ln(2) in extended precision
    // r = x - k*LN2_HI - k*LN2_LO
    // This provides better accuracy than simple r = x - k*ln(2)
    // Cody-Waite constants: ln(2) split into high and low parts for extended precision.
    // LN2_HI is chosen so that k*LN2_HI can be computed exactly for integer k in the valid range.
    // LN2_LO contains the remainder: LN2_HI + LN2_LO ≈ -ln(2)

    // We want to do:
    // 1) r_hi = val - k * LN2_HI
    // 2) r = r_hi - k * LN2_LO
    // On Wormhole, we can only do VD = VA * VB + VC, so we need to transform the expressions to
    // ensure optimization to a single SFPMAD instruction.
    // On Blackhole, SFFPMAD has SFPMAD_MOD1_NEGATE_VA and SFPMAD_MOD1_NEGATE_VC for this purpose.
    // However, negating constants maintains consistency with Wormhole, and ensures higher chance
    // of optimization to a single SFPMAD instruction.
    // The transformation is as follows:
    // 1) r_hi = val + k * (-LN2_HI)
    // 2) r = r_hi + k * (-LN2_LO)
    // Where LN2_HI and LN2_LO are negated.
    // This way, compiler can more easily optimize this expression to a single SFPMAD instruction.
    constexpr float LN2_HI = -0.6931152343750000f;  // High bits of ln(2)
    constexpr float LN2_LO = -3.19461832987e-05f;   // Low bits of ln(2)

    // First subtract k * LN2_HI
    sfpi::vFloat r_hi = k * LN2_HI + val;

    // Then subtract k * LN2_LO
    sfpi::vFloat r = k * LN2_LO + r_hi;

    // Step 3: Polynomial approximation for exp(r) using Taylor series
    // exp(r) ~= 1 + r + r²/2! + r³/3! + r⁴/4! + r⁵/5! + r⁶/6! + r⁷/7!
    // Use 7th order polynomial (Taylor series coefficients) for < 1 ULP accuracy
    // Coefficients in ascending order of powers: c0, c1, c2, c3, c4, c5, c6, c7
    sfpi::vFloat p = PolynomialEvaluator::eval(
        r,
        1.0f,           // c0 = 1
        1.0f,           // c1 = 1
        0.5f,           // c2 = 1/2!
        1.0f / 6.0f,    // c3 = 1/3!
        1.0f / 24.0f,   // c4 = 1/4!
        1.0f / 120.0f,  // c5 = 1/5!
        1.0f / 720.0f,  // c6 = 1/6!
        1.0f / 5040.0f  // c7 = 1/7!
    );

    // Step 4: Scale by 2^k using exponent manipulation
    // ldexp(p, k_int) = p * 2^k
    // We do this by adding k_int to the exponent of p
    // Get the biased exponent of p
    sfpi::vInt p_exp = sfpi::exexp(p, sfpi::ExponentMode::Biased);
    // Add k_int to get the new exponent
    sfpi::vInt new_exp = p_exp + k_int;

    // Set the new exponent.
    //
    // Guard against exponent underflow.  The clamp on z above stops the Cody-Waite
    // range reduction short for very negative inputs, so p keeps a small exponent
    // while k_int stays pinned near the clamp, which leaves new_exp <= 0.  setexp
    // writes only the low bits of new_exp into the exponent field, so a negative
    // new_exp wraps to a large positive exponent and this helper returns a huge
    // value or Inf where the true result underflows to zero.  result is already
    // initialised to 0.0f, which is the correct underflow answer.
    //
    // This mirrors the guard in _sfpu_exp_fp32_accurate_ (ckernel_sfpu_exp.h).
    // Only the underflow half is needed here: this helper is called exclusively
    // with negative inputs, so exp(val) < 1 and the exponent cannot overflow.
    v_if(new_exp >= 1) { result = sfpi::setexp(p, new_exp); }
    v_endif

    return result;
}

// xIELU math policy (https://arxiv.org/abs/2411.13010), beta = 0.5: x > 0: alpha_p * x * x + beta * x;
// x < 0: alpha_n * (expm1(minimum(x, eps)) - x) + beta * x. IS_FP32 false rounds the result to bfloat16.
template <bool IS_FP32>
struct XieluMath {
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

    // Quasar deviation: alpha_p, alpha_n and beta * x are materialised in each branch rather than held
    // across the loop. Held live beside the _sfpu_neg_exp_f32_ temporaries they exceed the LReg file at
    // -O2 (the metal JIT's level; -O3 happened to fit), a hard "too few lregs" compile error.
    struct Setup {
        std::uint32_t param0;
        std::uint32_t param1;
    };

    // The constants _sfpu_neg_exp_f32_ and the branch tests read.
    static void init_op() {
        sfpi::vConstFloatPrgm0 = 1.4426950408889634f;   // 1/ln(2)
        sfpi::vConstFloatPrgm1 = -1e-6f;                // eps value
        sfpi::vConstFloatPrgm2 = -0.0000009999995427f;  // expm1(eps)
    }

    // param0 / param1: alpha_p and alpha_n as fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t param0, const std::uint32_t param1) { return {param0, param1}; }

    // mul_a * mul_b + addend in one SFPMAD, rounded to bfloat16 unless IS_FP32.
    sfpi_inline static sfpi::vFloat mad(sfpi::vFloat mul_a, sfpi::vFloat mul_b, sfpi::vFloat addend) {
        sfpi::vFloat result = mul_a * mul_b + addend;
        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }

    // Operand form: each of the four branches stores its own result.
    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        sfpi::vFloat x = input.load(index);
        v_if(x > 0.0f) {  // positive
            sfpi::vFloat alpha_p = Converter::as_float(setup.param0);
            output.store_noinc(index, mad(alpha_p * x, x, 0.5f * x));
        }
        v_elseif(x >= sfpi::vConstFloatPrgm1) {  // very small negative
            sfpi::vFloat exp_term = sfpi::vConstFloatPrgm2 - x;
            output.store_noinc(index, mad(Converter::as_float(setup.param1), exp_term, 0.5f * x));
        }
        v_elseif(x > -0.5f) {  // moderate negative region
            // For small x >- 0.5: use Taylor series to avoid cancellation
            // Use a polynomial approximation around 0 to avoid catastrophic cancellation
            // Polynomial coefficients found using Sollya with the following commands:
            // > fpminimax(exp(x)-1, [|1,2,3,4,5,6,7|], [|single...|], [-0.5; -2^(-40)] + [2^(-40); 0.5], relative);
            // expm1(x) = 0 + x + c2*x^2 + c3*x^3 + ... + c7*x^7
            // Hence, expm1(x)-x = c2*x^2 + ... + c7*x^7 = x^2 * (c2 + c3*x + c4*x^2 + ... + c7*x^5)
            sfpi::vFloat exp_term = x * x *
                                    PolynomialEvaluator::eval(
                                        x,
                                        0.500000059604644775390625f,
                                        0.16666667163372039794921875f,
                                        4.16650883853435516357421875e-2f,
                                        8.333188481628894805908203125e-3f,
                                        1.400390756316483020782470703125e-3f,
                                        1.99588379473425447940826416015625e-4f);
            output.store_noinc(index, mad(Converter::as_float(setup.param1), exp_term, 0.5f * x));
        }
        v_else {  // large negative
            sfpi::vFloat exp_term = _sfpu_neg_exp_f32_(x) - 1.0f - x;
            output.store(index, mad(Converter::as_float(setup.param1), exp_term, 0.5f * x));
        }
        v_endif;
    }
};

/** @brief Math of op::Xielu on Dest and SrcS; values: alpha_p, alpha_n as fp32 bit patterns. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Xielu, LAYOUT> {
    using type = XieluMath<LAYOUT == sfpi::DataLayout::F32>;
};

// mul_a * mul_b + addend (MAD)
template <bool is_fp32_dest_acc_en>
sfpi_inline void _xielu_mad_(sfpi::vFloat mul_a, sfpi::vFloat mul_b, sfpi::vFloat addend) {
    sfpi::vFloat result = mul_a * mul_b + addend;
    if constexpr (!is_fp32_dest_acc_en) {
        result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
    }
    sfpi::dst_reg[0] = result;
}

// The param0 the generated xielu kernel is fitted for, as FP32 bits; any other param0 runs the stock kernel.
inline constexpr std::uint32_t xielu_bf16_param0_bits = 0x3f4ccccdu;
// The param1 the generated xielu kernel is fitted for, as FP32 bits; any other param1 runs the stock kernel.
inline constexpr std::uint32_t xielu_bf16_param1_bits = 0x3f4ccccdu;
// Whether BF16 DEST runs the generated xielu kernel as one call over the whole tile.
inline constexpr bool xielu_bf16_whole_tile = false;

/*
 * This function implements the xIELU (Expanded Integral of ELU) activation function,
 * a trainable piecewise function with learnable alpha_p and alpha_n parameters.
 * based on "Deriving Activation Functions Using Integration"
 *
 * @see "Deriving Activation Functions Using Integration" (https://arxiv.org/abs/2411.13010)
 *
 * @param x : The input tensor
 * @param alpha_p : The positive alpha parameter
 * @param alpha_n : The negative alpha parameter
 *
 * Positive input
 * if x > 0 :  alpha_p * x * x + beta * x
 * Negative input
 * if x < 0 : alpha_n * expm1(minimum(x, eps)) - alpha_n * x + beta * x
 *        --> alpha_n * (expm1(minimum(x, eps)) - x) + beta * x
 */
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_xielu(const uint32_t param0, const uint32_t param1) {
    // Quasar deviation: alpha_p, alpha_n and beta * x are materialised in each branch rather than held
    // across the loop. Held live beside the _sfpu_neg_exp_f32_ temporaries they exceed the LReg file at
    // -O2 (the metal JIT's level; -O3 happened to fit), a hard "too few lregs" compile error.
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        v_if(x > 0.0f) {  // positive
            sfpi::vFloat alpha_p = Converter::as_float(param0);
            _xielu_mad_<is_fp32_dest_acc_en>(alpha_p * x, x, 0.5f * x);
        }
        v_elseif(x >= sfpi::vConstFloatPrgm1) {  // very small negative
            sfpi::vFloat exp_term = sfpi::vConstFloatPrgm2 - x;
            _xielu_mad_<is_fp32_dest_acc_en>(Converter::as_float(param1), exp_term, 0.5f * x);
        }
        v_elseif(x > -0.5f) {  // moderate negative region
            // For small x >- 0.5: use Taylor series to avoid cancellation
            // Use a polynomial approximation around 0 to avoid catastrophic cancellation
            // Polynomial coefficients found using Sollya with the following commands:
            // > fpminimax(exp(x)-1, [|1,2,3,4,5,6,7|], [|single...|], [-0.5; -2^(-40)] + [2^(-40); 0.5], relative);
            // expm1(x) = 0 + x + c2*x^2 + c3*x^3 + ... + c7*x^7
            // Hence, expm1(x)-x = c2*x^2 + ... + c7*x^7 = x^2 * (c2 + c3*x + c4*x^2 + ... + c7*x^5)
            sfpi::vFloat exp_term = x * x *
                                    PolynomialEvaluator::eval(
                                        x,
                                        0.500000059604644775390625f,
                                        0.16666667163372039794921875f,
                                        4.16650883853435516357421875e-2f,
                                        8.333188481628894805908203125e-3f,
                                        1.400390756316483020782470703125e-3f,
                                        1.99588379473425447940826416015625e-4f);
            _xielu_mad_<is_fp32_dest_acc_en>(Converter::as_float(param1), exp_term, 0.5f * x);
        }
        v_else {  // large negative
            sfpi::vFloat exp_term = _sfpu_neg_exp_f32_(x) - 1.0f - x;
            _xielu_mad_<is_fp32_dest_acc_en>(Converter::as_float(param1), exp_term, 0.5f * x);
        }
        v_endif
        sfpi::dst_reg++;
    }
}

/** @brief Dest xIELU op type: the row loop is not unrolled. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<XieluMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<XieluMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { XieluMath<IS_FP32>::init_op(); }

    // xIELU of a Dest span in place; param0 / param1 are alpha_p / alpha_n as fp32 bit patterns. Call init() first.
    static void calculate(const std::uint32_t param0, const std::uint32_t param1) {
        using Math = XieluMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>(param0, param1);
        // Own loop: the row is long and the shared Dest loop would unroll it.
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

template <bool APPROXIMATION_MODE>
void xielu_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    sfpi::vConstFloatPrgm0 = 1.4426950408889634f;   // 1/ln(2)
    sfpi::vConstFloatPrgm1 = -1e-6f;                // eps value
    sfpi::vConstFloatPrgm2 = -0.0000009999995427f;  // expm1(eps)
}

}  // namespace ckernel::sfpu
