// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "cmath_common.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sigmoid.h"

// Clamped SwiGLU (DeepSeek-V4), a fused binary SFPU op:
//
//   result = silu(min(gate, limit)) * clamp(up, -limit, limit)
//
// gate and up are pinned in dst simultaneously, so the activation runs in one pass with no
// intermediate materialized to L1/DRAM. See api/compute/clamped_silu_glu.h for the kernel-facing API.
//
// silu comes from _sfpu_silu_bf16_ and _sfpu_silu_fp32_ below. Both take their reciprocal from _sfpu_reciprocal_,
// which requires vConstFloatPrgm0 to hold 2.0f. Nothing on the binary SFPU init path programs it, so
// clamped_silu_glu_init is used.
//
// The result flushes to 0 only where the product silu(gate) * up is below the smallest normal float. silu(gate)
// alone is subnormal below gate = -91.86, but the product with up = 10 is normal down to gate = -94.18. The
// helpers return silu(gate) at a power-of-two scale, and the kernel removes the scale after it multiplies by up.

namespace ckernel::sfpu {

// silu(x) = x * sigmoid(x). Below x = -87.34, sigmoid(x) is subnormal, so the SFPU flushes it to 0.
// But x * sigmoid(x) is still a normal float until x = -91.9. We scale t = e^-|x| by a power of two
// so that no intermediate value leaves the normal range. The bf16 arm scales by 2^32. The fp32 arm
// scales by 2^49 and its clamp value is -122.
constexpr int SILU_BF16_SHIFT = 32;
constexpr float SILU_BF16_UNSCALE = __builtin_ldexpf(1.0f, -SILU_BF16_SHIFT);  // 2^-32
constexpr int SILU_FP32_SHIFT = 49;
constexpr float SILU_FP32_UNSCALE = __builtin_ldexpf(1.0f, -SILU_FP32_SHIFT);  // 2^-49
constexpr float SILU_FP32_CLAMP = -122.0f;
constexpr float SILU_BF16_ONE_K = __builtin_ldexpf(1.0f, SILU_BF16_SHIFT);  // 2^32, 1.0 at the scale of tk
constexpr float SILU_FP32_ONE_K = __builtin_ldexpf(1.0f, SILU_FP32_SHIFT);  // 2^49, 1.0 at the scale of tk
constexpr float SILU_ONE_LN2 = 1.442695f;
constexpr int SILU_EXP_BIAS = 127;  // float32 exponent bias

static_assert(
    SILU_FP32_CLAMP * SILU_ONE_LN2 + SILU_FP32_SHIFT + SILU_EXP_BIAS > -0.5f &&
        SILU_FP32_CLAMP * SILU_ONE_LN2 + SILU_FP32_SHIFT + SILU_EXP_BIAS < 0.5f,
    "P must be 0 at the clamp");

// A constant that the loop reads in every iteration. When COND is true, it is a vFloat that the kernel loads once
// before the loop and keeps in an LReg. Otherwise it is a float which sfpi loads again where it is used.
template <bool COND>
using HoistedIf = std::conditional_t<COND, sfpi::vFloat, float>;

// The 2^f polynomial of the bf16 arm: p(f) = 1 + c1 f + c2 f^2 + c3 f^3 for f in [0, 1). It is the minimax fit
// with p(0) = 1 and p(f) < 2, so setexp is valid. Its relative error is 8.6e-5. A tiny gate gives f = 0 and p = 1.
// The arm evaluates it at the mantissa integer m = f * 2^23, so ck is the coefficient of f^k times 2^(-23 k).
constexpr float SILU_CUBIC_C1 = __builtin_ldexpf(0.695117065f, -23);
constexpr float SILU_CUBIC_C2 = __builtin_ldexpf(0.227644173f, -46);
constexpr float SILU_CUBIC_C3 = __builtin_ldexpf(0.0770675986f, -69);

// t = e^-|x| is in (0, 1] and does not overflow.
//   silu(x) = x / (1 + t)         for x >= 0
//   silu(x) = (x * t) / (1 + t)   for x < 0
// tk = t * 2^32 is a normal float until |x| = 109.5. So x * t = (x * tk) * 2^-32 is a normal float
// wherever silu(x) is one and 0 elsewhere.
// The exp_21f construction of _sfpu_exp_21f_bf16_ gives tk. Its bias is 127 + 32 and its
// xlog2 clamps at 0.
//
// The result is silu(x) * 2^32 and the caller removes the 2^-32. For x >= 0 the numerator is x * 2^32, so every
// lane carries the same scale. A caller that multiplies by a factor before it removes the scale keeps a result
// that is normal even when silu(x) alone is subnormal.
// c1, c2 and c3 are SILU_CUBIC_C1..C3, as floats or as vFloats that the kernel loaded before its loop.
template <typename C1, typename C2, typename C3>
sfpi_inline sfpi::vFloat _sfpu_silu_bf16_(sfpi::vFloat x, C1 c1, C2 c2, C3 c3) {
    sfpi::vFloat na = sfpi::setsgn(x, 1 /*sgn*/);  // -|x|
    sfpi::vFloat xlog2 = sfpi::max(na * SILU_ONE_LN2 + static_cast<float>(SILU_EXP_BIAS + SILU_BF16_SHIFT), 0.0f);
    sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
    sfpi::vInt e = sfpi::exexp(z, sfpi::ExponentMode::Biased);
    sfpi::vMag m = sfpi::exman(z);
    sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest);
    frac = PolynomialEvaluator::eval(frac, 1.0f /*c0*/, c1, c2, c3);
    sfpi::vFloat tk = sfpi::setexp(frac, e);
    sfpi::vFloat d = tk * SILU_BF16_UNSCALE + 1.0f;  // 1 + t, in [1, 2]
    sfpi::vFloat y = _sfpu_reciprocal_</*max_iter=*/1>(d);
    v_if(x >= 0.0f) { tk = SILU_BF16_ONE_K; }
    v_endif;
    return (x * tk) * y;
}

// t = e^-|x| is in (0, 1] and does not overflow.
//
// Below x = -87.34, the product x * t is still normal until x = -91.9. To keep it, the kernel works with
// tk = t * 2^49 and removes the 2^49 after the multiplication by x. The steps are:
//   1. -|x| is clamped at -122. For |x| > 122, j = round(-122/ln2) = -176 (j is defined in step 2). Reduction stays
//      valid (f is tiny).
//   2. j = round(-|x|/ln2) and
//      f = -|x| - j * ln2 (Cody-Waite)
//      _sfpu_exp_fp32_split_ does this reduction and returns r = exp(f). It sets i = j. It is the first half of
//      _sfpu_exp_fp32_accurate_.
//   3. tk = r * P where P = 2^(j + 49)
//      P is built from its exponent field j + 176, which is 0 when j = -176. When |x| > 122, tk = 0.
//      So -inf gives x * tk = -inf * 0 = NaN and +inf gives denominator d = 1 + t = 1.
//      For x >= -91.9 (j >= -133) the field is at least 43 and P is a normal float.
//   4. t = tk * 2^-49. When 2^j is subnormal, t flushes to 0 and d = 1 + t = 1.
//   5. For x < 0, the numerator is x * tk, which is 2^49 times larger than x * t. For x >= 0, the numerator is x *
//   2^49.
//   6. 1/d is _sfpu_reciprocal_<2>.
//
// The result is silu(x) * 2^49 and the caller removes the 2^-49. A caller that multiplies by a factor before it
// removes the scale keeps a result that is normal even when silu(x) is subnormal.
sfpi_inline sfpi::vFloat _sfpu_silu_fp32_(sfpi::vFloat x) {
    sfpi::vFloat na = sfpi::setsgn(x, 1 /*sgn*/);  // -|x|
    sfpi::vFloat nc = sfpi::max(na, SILU_FP32_CLAMP);
    sfpi::vInt i;
    sfpi::vFloat r = _sfpu_exp_fp32_split_(nc, i);

    sfpi::vFloat one = 1.0f;
    sfpi::vFloat p = sfpi::setexp(one, i + (SILU_FP32_SHIFT + SILU_EXP_BIAS));
    sfpi::vFloat tk = r * p;
    sfpi::vFloat d = tk * SILU_FP32_UNSCALE + 1.0f;  // 1 + t
    sfpi::vFloat y = _sfpu_reciprocal_</*max_iter=*/2>(d);
    v_if(x >= 0.0f) { tk = SILU_FP32_ONE_K; }
    v_endif;
    return (x * tk) * y;
}

// Distinct from ckernel::sfpu::calculate_swiglu (moe_gpt/device/kernels/swiglu_sfpu.h), the
// gpt-oss / MiniMax-M3 activation reached as RoutedExpertActivation::SwiGluOai: that one shifts
// the up half by +1 and scales the sigmoid argument by alpha=1.702. Here the gate half is a plain
// SiLU, which is what the name says and what a Config of that op could not express -- its `up +
// 1.0f` is hardcoded outside the Config.
//
// calculate_clamped_silu_gate / calculate_clamped in experimental/llk_sfpu/ckernel_sfpu_clamped_silu.h
// are these two halves as unary ops over dst_reg[0]; reusing them costs three passes over dst, not one.
//
// The limit is compile-time so the kernel never loads it from an LReg. V4 Pro and V4 Flash share
// one value (swiglu_limit = 10.0 in the DeepSeek-V4 HF config -- not the gpt-oss swiglu_limit,
// which is 7.0), so one config covers both; other models add a config beside this one.
struct ClampedSiluGluConfigDsV4 {
    static constexpr float limit = 10.0f;
};

/** @brief Clamped SwiGLU math policy (inputs: gate, up), shared by Dest and SrcS. */
template <bool IS_FP32, class Config = ClampedSiluGluConfigDsV4>
struct ClampedSiluGluMath {
    using value_type = sfpi::vFloat;
    static constexpr int arity = 2;

    struct Setup {
        HoistedIf<!IS_FP32> c1, c2, c3;
    };

    // sigmoid_init programs the Prgm0 constant noted above.
    static void init_op() { sigmoid_init<false /*APPROXIMATION_MODE*/>(); }

    sfpi_inline static Setup setup() { return {SILU_CUBIC_C1, SILU_CUBIC_C2, SILU_CUBIC_C3}; }

    template <typename Gate, typename Up, typename Output>
    sfpi_inline static void apply(
        const Setup& setup, const Gate& gate_in, const Up& up_in, const Output& output, const int index) {
        constexpr float limit = Config::limit;

        // The gate half clamps only the top, the up half clamps both ends. The asymmetry is
        // the model's (DeepseekV4Experts._apply_gate for the routed experts this kernel serves,
        // and DeepseekV4MLP.forward for the dense/shared one), not a saturation bound.
        sfpi::vFloat gate = sfpi::min(gate_in.load(index), limit);

        // V4's alpha is 1, so the gate half is a plain SiLU over the clamped value. It keeps its scale until the
        // multiplication by up, as in calculate_clamped_silu_glu.
        sfpi::vFloat result;
        if constexpr (IS_FP32) {
            result = _sfpu_silu_fp32_(gate);
        } else {
            result = _sfpu_silu_bf16_(gate, setup.c1, setup.c2, setup.c3);
        }
        sfpi::vFloat up = sfpi::clamp(up_in.load(index), -limit, limit);
        result = result * up;
        result = result * (IS_FP32 ? SILU_FP32_UNSCALE : SILU_BF16_UNSCALE);
        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        output.store(index, result);
    }
};

/** @brief Math of op::ClampedSiluGlu on Dest and SrcS; a 16-bit layout rounds the result to bf16. */
template <class Config, sfpi::DataLayout LAYOUT>
struct math_for<op::ClampedSiluGlu<Config>, LAYOUT> {
    using type = ClampedSiluGluMath<LAYOUT == sfpi::DataLayout::F32, Config>;
};

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8, class Config = ClampedSiluGluConfigDsV4>
inline void calculate_clamped_silu_glu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr float limit = Config::limit;
    constexpr uint dst_tile_size = 32;  // 32 rows per tile in SFPU addressing
    constexpr float unscale = is_fp32_dest_acc_en ? SILU_FP32_UNSCALE : SILU_BF16_UNSCALE;

    HoistedIf<!is_fp32_dest_acc_en> c1 = SILU_CUBIC_C1, c2 = SILU_CUBIC_C2, c3 = SILU_CUBIC_C3;

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];

        // The gate half clamps only the top, the up half clamps both ends. The asymmetry is
        // the model's (DeepseekV4Experts._apply_gate for the routed experts this kernel serves,
        // and DeepseekV4MLP.forward for the dense/shared one), not a saturation bound.
        gate = sfpi::min(gate, limit);

        // V4's alpha is 1, so the gate half is a plain SiLU over the clamped value.
        sfpi::vFloat silu;
        if constexpr (is_fp32_dest_acc_en) {
            silu = _sfpu_silu_fp32_(gate);
        } else {
            silu = _sfpu_silu_bf16_(gate, c1, c2, c3);
        }

        sfpi::vFloat up = sfpi::dst_reg[up_tile_idx * dst_tile_size];
        up = sfpi::clamp(up, -limit, limit);

        sfpi::vFloat result = silu * up;
        result = result * unscale;
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[out_tile_idx * dst_tile_size] = result;
        sfpi::dst_reg++;
    }
}

/** @brief Dest clamped SwiGLU op type: the row loop is not unrolled. */
template <bool IS_FP32, class Config, sfpi::DataLayout LAYOUT, int ITERATIONS>
struct SfpuDestOp<ClampedSiluGluMath<IS_FP32, Config>, LAYOUT, ITERATIONS, trisc::DstTileShape::Tile32x32>
    : SfpuDestOpBase<
          SfpuDestOp<ClampedSiluGluMath<IS_FP32, Config>, LAYOUT, ITERATIONS, trisc::DstTileShape::Tile32x32>,
          2 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");
    static constexpr trisc::DstTileShape tile_shape = trisc::DstTileShape::Tile32x32;
    static void init_op() { ClampedSiluGluMath<IS_FP32, Config>::init_op(); }

    // Clamped SwiGLU over the gate and up Dest tiles into a result tile; call init() first.
    static void calculate(
        const std::uint32_t gate_tile_idx, const std::uint32_t up_tile_idx, const std::uint32_t out_tile_idx) {
        constexpr std::uint32_t dst_tile_size = 32;  // 32 rows per tile in SFPU addressing
        using Math = ClampedSiluGluMath<IS_FP32, Config>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const Operand gate{static_cast<int>(gate_tile_idx * dst_tile_size)};
        const Operand up{static_cast<int>(up_tile_idx * dst_tile_size)};
        const Operand out{static_cast<int>(out_tile_idx * dst_tile_size)};
        const auto setup = math_setup<Math>();

        // Not unrolled, unlike the shared Dest loop.
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, out, gate, up);
            sfpi::dst_reg++;
        }
    }
};

inline void clamped_silu_glu_init() {
    // sigmoid_init programs the Prgm0 constant noted above.
    sigmoid_init</*APPROXIMATION_MODE=*/false>();
}

}  // namespace ckernel::sfpu
