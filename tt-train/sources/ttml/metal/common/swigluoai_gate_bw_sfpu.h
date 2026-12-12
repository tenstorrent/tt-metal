// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// One SFPU pass for both gradients of the swigluoai activation, from three BF16 DEST tiles: gate at idst, dL/dh at
// idst + 1 and up at idst + 2. It overwrites gate with dL/d(gate) and dL/dh with dL/d(up). With
//   h = (u + 1) * a(g),   g = min(gate, limit),   u = clamp(up, -limit, limit),   a(x) = x * s(alpha * x)
// the gradients are
//   dL/d(gate) = dL/dh * (u + 1) * a'(g)   where gate <= limit, else 0
//   a'(x)      = s(alpha x) * (1 + alpha x s(-alpha x))
//   dL/d(up)   = dL/dh * a(g)              where -limit <= up <= limit, else 0
// It is swiglu_gate_bw_sfpu.h's pass with the two clamps, alpha and the + 1: s(alpha g) and s(-alpha g) come from the
// same exp and reciprocal, with alpha folded into the exp's constant; both gradients are evaluated in fp32 registers
// and rounded to BF16 once.
//
// `Constants` gives the activation's two numbers as `static constexpr float alpha` (positive) and
// `static constexpr float limit` (positive, a BF16 value).
//
// Where alpha * gate is below -131.75, exp(alpha * gate) * 2^64 is below the smallest normal and both gradients are
// zero, as in swiglu_gate_bw_sfpu.h for gate below -131.75.
// Infinite inputs give what PyTorch autograd gives: gate = +inf and up = +-inf are clamped (no gradient for the
// clamped one); gate = -inf gives a NaN dL/d(gate), and a NaN dL/d(up) where up is not clamped. A NaN gate gives
// the same as gate = -inf. A NaN up gives a NaN dL/d(gate) and a zero dL/d(up). PyTorch differs for NaN inputs
// only in dL/d(gate): zero for a NaN gate, and for a NaN up next to a clamped gate.
//
// KERNEL-SIDE ONLY: include this from a compute kernel .cpp.

#pragma once

#include <cstdint>
#include <limits>

#include "api/compute/common_globals.h"

#ifdef TRISC_MATH
#include "llk_assert.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#endif

namespace ttml::metal::sfpu {

#ifdef TRISC_MATH

template <class Constants, int ITERATIONS = 32>
inline void calculate_swigluoai_gate_bw() {
    using namespace sfpi;
    constexpr int kTile = 32;  // SFPU rows per 32x32 tile
    constexpr float limit = Constants::limit;
    constexpr float alpha = Constants::alpha;
    // From this gate down both products are formed at 2^64 times their value (see below). The switch point is a
    // whole number, so it loads in one instruction, with alpha * |it| near 64: far below 87, where exp(-x) leaves
    // fp32.
    constexpr float scaled_from = static_cast<float>(static_cast<int>(-64.0f / Constants::alpha));
    // Below this gate s(alpha x) is zero (alpha * |it| is near 192, past the 131.75 above), so x can stop there in
    // a'(x): alpha * x then stays inside fp32 for the largest BF16 gate too.
    constexpr float zero_below = static_cast<float>(static_cast<int>(-192.0f / Constants::alpha));
    // The SFPU has few LRegs: gate, dL/dh and up are read from DEST where they are used rather than held.
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        // es = exp(-alpha * |g|) * 2^64, from 2^t with t = -alpha * |g| / ln 2 split into an integer and a polynomial
        // in the rest.
        vFloat es;
        {
            vFloat a = setsgn(sfpi::min(vFloat(dst_reg[d]), limit), 0);
            vFloat core_t = (-a) * vConstFloatPrgm0;  // alpha * log2(e); core_t <= 0
            v_if(core_t < -191.0f) {
                core_t = -191.0f;
            }
            v_endif;
            vFloat core_f = core_t + 12582912.0f;
            vFloat core_n = core_f - 12582912.0f;
            vInt core_k = as<vInt>(core_f) - 1262485504;
            vFloat core_r = core_t - core_n;
            vFloat core = vConstFloatPrgm1 * core_r + vConstFloatPrgm2;
            core = core * core_r + 0.24024108052253723f;
            core = core * core_r + 0.6931241750717163f;
            core = core * core_r + 1.0f;
            vInt core_e = exexp(core, ExponentMode::Biased) + core_k + 64;
            v_if(core_e <= 0) {
                core = 0.0f;
            }
            v_else {
                core = setexp(core, core_e);
            }
            v_endif;
            es = core;
        }

        // P = 1 / (1 + e), e = exp(-alpha * |g|): the hardware's 7-bit reciprocal and two Newton steps.
        // s(alpha g) and s(-alpha g) are P and N = e * P in the order of g's sign.
        vFloat P;
        vFloat N;
        {
            vFloat e = es * 5.421010862427522e-20f;
            vFloat denominator = e + 1.0f;
            P = approx_recip(denominator);
            P = P * (-denominator * P + 2.0f);
            P = P * (-denominator * P + 2.0f);
            N = e * P;
        }

        vFloat x = sfpi::min(vFloat(dst_reg[d]), limit);
        vFloat S = P;
        vFloat T = N;
        v_if(x < 0.0f) {
            S = N;
            T = P;
            // For x <= scaled_from, s(alpha x) is below 2^-90 and falls out of fp32 as x goes on down: both
            // products are formed with s at 2^64 times its value, so they stay in range near the bottom of fp32,
            // rounded to BF16 there and scaled back below. s * 2^64 is below 2^-26, so they cannot overflow.
            v_if(x <= scaled_from) {
                S = es * P;
            }
            v_endif;
        }
        v_endif;

        // dL/d(up) = dL/dh * a(x). For |x| >= 1, x * s is normal; for |x| < 1 it can fall below the smallest normal,
        // and dL/dh * x cannot overflow, so dL/dh * x is formed first.
        vFloat dh = dst_reg[kTile + d];
        vFloat dup = dh * (x * S);
        v_if(setsgn(x, 0) < 1.0f) {
            dup = (dh * x) * S;
        }
        v_endif;

        // dL/d(gate) = dL/dh * ((u + 1) * a'(x)). u + 1 is exact in fp32 and lies in {0} or [2^-8, limit + 1], so
        // (u + 1) * a'(x) cannot overflow; where it underflows while u + 1 is not zero, dL/dh * a'(x) lies between
        // dL/d(gate) and dL/dh in magnitude and is formed first.
        vFloat g = S * (1.0f + (T * sfpi::max(x, zero_below)) * alpha);
        vFloat up1 = sfpi::clamp(vFloat(dst_reg[2 * kTile + d]), -limit, limit) + 1.0f;
        vFloat first = up1 * g;
        vFloat second = dh;
        v_if(exexp(first, ExponentMode::Biased) == 0 && exexp(up1, ExponentMode::Biased) != 0) {
            first = dh * g;
            second = up1;
        }
        v_endif;
        vFloat dgate = first * second;

        x = dst_reg[d];
        v_if(x <= scaled_from) {
            dgate = convert<vFloat16b>(dgate, RoundMode::Nearest) * 5.421010862427522e-20f;
            dup = convert<vFloat16b>(dup, RoundMode::Nearest) * 5.421010862427522e-20f;
        }
        v_endif;
        dgate = convert<vFloat16b>(dgate, RoundMode::Nearest);
        dup = convert<vFloat16b>(dup, RoundMode::Nearest);

        // No gradient through a clamped value. A value exactly at the limit is not clamped.
        v_if(x > limit) {
            dgate = 0.0f;
        }
        v_endif;

        // DEST holds a value as BF16 bits: exponent 7:0, mantissa 14:8, sign 15. An all-ones exponent is an infinity
        // or a NaN. A NaN gate and gate = -inf give NaN for both gradients (-inf * 0), ahead of up's clamp, which
        // zeroes dL/d(up) for them too; a NaN up gives a NaN dL/d(gate) and no gradient for up.
        vUInt raw_gate = dst_reg[d].mode<::sfpi::DataLayout::U16>();
        v_if((raw_gate & 0x00ff) == 0x00ff) {
            v_if((raw_gate & 0xff00) != 0) {
                dgate = std::numeric_limits<float>::quiet_NaN();
                dup = std::numeric_limits<float>::quiet_NaN();
            }
            v_endif;
        }
        v_endif;
        vFloat up = dst_reg[2 * kTile + d];
        v_if(up > limit) {
            dup = 0.0f;
        }
        v_endif;
        v_if(up < -limit) {
            dup = 0.0f;
        }
        v_endif;
        vUInt raw_up = dst_reg[2 * kTile + d].mode<::sfpi::DataLayout::U16>();
        v_if((raw_up & 0x00ff) == 0x00ff) {
            v_if((raw_up & 0x7f00) != 0) {
                dgate = std::numeric_limits<float>::quiet_NaN();
                dup = 0.0f;
            }
            v_endif;
        }
        v_endif;

        dst_reg[d] = dgate;
        dst_reg[kTile + d] = dup;
    }
}

// Three constants of calculate_swigluoai_gate_bw that are neither BF16 nor FP16, which would take two loads each.
template <class Constants>
inline void swigluoai_gate_bw_init() {
    sfpi::vConstFloatPrgm0 = Constants::alpha * 1.4426950216293335f;  // alpha * log2(e)
    sfpi::vConstFloatPrgm1 = 0.00958237424492836f;  // the two highest coefficients of 2^r on [-0.5, 0.5]
    sfpi::vConstFloatPrgm2 = 0.05590646713972092f;
}

#endif  // TRISC_MATH

}  // namespace ttml::metal::sfpu

namespace ckernel {

#ifdef TRISC_MATH
namespace sfpu {

// SFPU_UNARY_CALL resolves its functor as ::ckernel::sfpu::FN, hence this forwarder.
template <class Constants, int ITERATIONS>
inline void _calculate_swigluoai_gate_bw_() {
    ttml::metal::sfpu::calculate_swigluoai_gate_bw<Constants, ITERATIONS>();
}

}  // namespace sfpu
#endif  // TRISC_MATH

MATH(static_assert(!DST_ACCUM_MODE, "swigluoai_gate_bw_tile evaluates BF16 DEST"));

/**
 * Initializes swigluoai_gate_bw_tile. Must be called before swigluoai_gate_bw_tile, with the same Constants.
 */
template <class Constants>
ALWI void swigluoai_gate_bw_tile_init() {
    MATH(SFPU_UNARY_INIT(unused));
    MATH(ttml::metal::sfpu::swigluoai_gate_bw_init<Constants>());
}

/**
 * Both gradients of the swigluoai activation of one tile: DEST tiles idst, idst + 1 and idst + 2 hold gate, dL/dh
 * and up; dL/d(gate) replaces gate and dL/d(up) replaces dL/dh.
 */
template <class Constants>
ALWI void swigluoai_gate_bw_tile(uint32_t idst) {
    MATH(LLK_ASSERT(
        (idst + 3 <= get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>()),
        "swigluoai_gate_bw_tile needs DEST tiles idst to idst + 2"));
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_swigluoai_gate_bw_, (Constants, 32), idst, VectorMode::None));
}

}  // namespace ckernel
