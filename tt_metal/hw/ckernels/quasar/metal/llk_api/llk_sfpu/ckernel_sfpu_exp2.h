// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

#include "ckernel_sfpu_exp.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

sfpi_inline sfpi::vFloat _sfpu_exp2_fp32_accurate_(sfpi::vFloat x) {
    sfpi::vFloat f, j, r, y, abs_x;
    sfpi::vInt i;
    sfpi::vSMag16 sm;

    // Convert x to sign-magnitude 16-bit integer (round to nearest with ties
    // away from zero), and convert back to floating point.
    sm = sfpi::convert<sfpi::vSMag16>(x, sfpi::RoundMode::Nearest);
    j = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);

    // Range reduced value in [-0.5, 0.5].
    f = x - j;

    // Minimax polynomial approximation for exp2(f), f in [-0.5, 0.5].
    // The first three coefficients are rounded to fp16 (one sfploadi per coefficient).
    // The subsequent three coefficients are fp32 values stored in constant registers.
    // Interleaved with conversion of sign-magnitude integer in [-32767, 32767] to two's complement.
    // Interleaved with calculation of the overflow case y = y * inf, giving inf or NaN.
    // Interleaved with calculation of abs_x = abs(x), which is >= 0.0 unless x is -NaN.
    r = 0x1.41cp-13f;
    r = r * f + 0x1.5f4p-10f;
    r = r * f + 0x1.3b4p-7f;
    // Quasar: the Blackhole abs + copysgn pair relies on Blackhole's sign-magnitude integer behaviour.
    // j is an integer-valued float in [-32767, 32767], so take i from j instead.
    _sfpu_round_to_nearest_int32_(j, i);
    y = r * f + sfpi::vConstFloatPrgm2;
    r = y * f + sfpi::vConstFloatPrgm1;
    y *= std::numeric_limits<float>::infinity();
    r = r * f + sfpi::vConstFloatPrgm0;
    abs_x = sfpi::abs(x);
    r = r * f + 1.0f;

    // Exclude -NaN: abs(-NaN) remains negative.
    v_if(abs_x >= 0.0f) {
        sfpi::vInt e = sfpi::exexp(r, sfpi::ExponentMode::Biased);
        e += i;
        // Quasar: plain compares, not sfpi::nearby(). SFPI lowers a nearby() compare to a CC-only SFPIADD into
        // read-only LREG8, which leaves the lane mask unchanged on Quasar.
        v_if(e < 255) {
            y = sfpi::setexp(r, e);
            v_if(e < 1) {
                // Underflow, including subnormals.
                y = 0.0f;
            }
            v_endif;
        }
        v_endif;
    }
    v_endif;

    return y;
}

// BF16 path: branch-free saturation using the mantissa-as-fractional-part trick
// from the production `_sfpu_exp_21f_bf16_` kernel — but specialised for exp2 by
// skipping the `* (1/ln2)` multiply (we are already in base-2). vec_min_max clamps
// xlog2 to [0, 255], so the natural saturation of setexp + the final bf16 round
// give the correct overflow → +inf and underflow → 0 boundary encodings for free.
//
// NaN: ttnn.bfloat16 host-side packing already collapses NaN → +inf before the
// tensor ever reaches the SFPU (see the "NaN is packed as inf for ttnn.bfloat16"
// xfails on fmod / remainder / where / rdiv), so a device-side NaN guard here
// would be dead code.
//
// The overload taking c0, c1 and c2 is for a caller that evaluates it once per element
// (logaddexp2): as with _sfpu_exp_21f_bf16_unsafe_, it can load the fractional-part
// coefficients once, before its loop, and pass the registers. Each may be a float or a
// vFloat, so the one-argument form below, which passes floats, compiles as before.
template <typename C0, typename C1, typename C2>
sfpi_inline sfpi::vFloat _sfpu_exp2_bf16_(sfpi::vFloat x, C0 c0, C1 c1, C2 c2) {
    // Map x → xlog2 such that 2^x has biased exponent floor(xlog2) and the
    // fractional mantissa supplies the (xlog2 - floor) refinement.
    sfpi::vFloat xlog2 = x + 127.f;

    // Clamp to [0, 255]. Boundary inputs land on the +inf / +0 encodings after
    // setexp + bf16 round.
    xlog2 = sfpi::clamp(xlog2, 0.0f, 255.0f);

    // Decompose xlog2 in [0, 255] into:
    //   exponential_part = floor(xlog2)             (integer in [0, 255])
    //   fractional_part  = (xlog2 - floor) * 2^23   (integer in [0, 2^23))
    sfpi::vInt z = _float_to_int32_for_exp_21f_(xlog2);

    sfpi::vInt exponential_part = sfpi::exexp(sfpi::as<sfpi::vFloat>(z), sfpi::ExponentMode::Biased);
    sfpi::vMag fractional_part = sfpi::exman(sfpi::as<sfpi::vFloat>(z));

    sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);

    // Refine 2^x_f on x_f to [0, 2^23). Same minimax coefficients as the
    // production exp_21f kernel (≤ 3 fp32 ULP, well under 1 bf16 ULP).
    frac = PolynomialEvaluator::eval(frac, c0, c1, c2);

    // Recombine: 2^x = (1.frac_mantissa) * 2^(exponential_part - 127).
    sfpi::vFloat y = sfpi::setexp(frac, exponential_part);
    // Quasar: saturated inputs leave exponent field 255 under a nonzero mantissa, i.e. a NaN rather than
    // +inf. Blackhole's final bf16 rounding (SFPSTOCHRND) turns that NaN into +inf; Quasar's SFP_STOCH_RND
    // keeps the NaN, so saturate explicitly.
    v_if(exponential_part >= 255) { y = std::numeric_limits<float>::infinity(); }
    v_endif;

    // SFPSTORE truncates fp32→bf16; round explicitly so the bf16 result matches
    // a faithful nearest-even rounding of the fp32 mathematical value, and so
    // that the saturation tricks above (overflow → +inf, underflow → 0) land
    // on the correct bf16 encoding.
    return sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
}

sfpi_inline sfpi::vFloat _sfpu_exp2_bf16_(sfpi::vFloat x) {
    return _sfpu_exp2_bf16_(x, EXP_21F_BF16_C0, EXP_21F_BF16_C1, EXP_21F_BF16_C2);
}

// Whether BF16 DEST runs the generated exp2 kernel as one call over the whole tile.
inline constexpr bool exp2_bf16_whole_tile = false;

/** @brief Exp2 (2^x) math policy, shared by Dest and SrcS. IS_FP32: 32-bit register; false rounds to bfloat16. */
template <bool IS_FP32>
struct Exp2Math {
    using value_type = sfpi::vFloat;

    static void init_op() {
        if constexpr (IS_FP32) {
            // Coefficients for minimax polynomial.
            sfpi::vConstFloatPrgm0 = 0x1.62e42ep-1f;
            sfpi::vConstFloatPrgm1 = 0x1.ebfba0p-3f;
            sfpi::vConstFloatPrgm2 = 0x1.c6afd8p-5f;
        }
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat v) {
        if constexpr (IS_FP32) {
            return _sfpu_exp2_fp32_accurate_(v);
        } else {
            return _sfpu_exp2_bf16_(v);
        }
    }
};

/** @brief Math of op::Exp2 on Dest and SrcS: fp32-accurate on F32, the bf16 kernel on a 16-bit layout. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Exp2, LAYOUT> {
    using type = Exp2Math<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_exp2() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];

        if constexpr (is_fp32_dest_acc_en) {
            sfpi::dst_reg[0] = _sfpu_exp2_fp32_accurate_(v);
        } else {
            sfpi::dst_reg[0] = _sfpu_exp2_bf16_(v);
        }

        sfpi::dst_reg++;
    }
}

/** @brief Dest exp2 op type: its own row loop, which is not unrolled. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<Exp2Math<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<Exp2Math<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { Exp2Math<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = Exp2Math<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void exp2_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    if constexpr (is_fp32_dest_acc_en) {
        // Coefficients for minimax polynomial.
        sfpi::vConstFloatPrgm0 = 0x1.62e42ep-1f;
        sfpi::vConstFloatPrgm1 = 0x1.ebfba0p-3f;
        sfpi::vConstFloatPrgm2 = 0x1.c6afd8p-5f;
    }
}

}  // namespace ckernel::sfpu
