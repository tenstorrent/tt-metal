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
// same exp and reciprocal (sigmoid_core_sfpu.h), with alpha folded into the exp's constant; both gradients are
// evaluated in fp32 registers and rounded to BF16 once.
//
// `Constants` gives the activation's two numbers as `static constexpr float alpha` (in [kSwigluOaiMinAlpha,
// kSwigluOaiMaxAlpha], see glu_activation_common.hpp) and `static constexpr float limit` (positive, at most
// kSwigluOaiMaxLimit; the bounds on up + 1 in the comments below are those of a BF16 limit).
//
// Where alpha * gate is below -190 ln 2 (-131.698), exp(alpha * gate) * 2^64 is below the smallest normal and both
// gradients are zero. swiglu_gate_bw_sfpu.h gives the same cut-off as gate below -131.75: the BF16 gates next to it
// are whole numbers.
// Infinite inputs give what PyTorch autograd gives: gate = +inf and up = +-inf are clamped (no gradient for the
// clamped one); gate = -inf gives a NaN dL/d(gate), and a NaN dL/d(up) where up is not clamped. A NaN gate gives
// the same as gate = -inf. A NaN up gives a NaN dL/d(gate) and a zero dL/d(up). PyTorch differs for NaN inputs
// only in dL/d(gate): zero for a NaN gate, and for a NaN up next to a clamped gate.
// An infinite or NaN dL/dh is a factor like any other: a gradient is NaN where the rest of its product is zero (below
// the cut-off too) and zero through a clamped value. For an infinite dL/dh PyTorch also gives a NaN dL/d(gate) at
// every gate at or below zero, where the two terms of its chain rule cancel.
//
// KERNEL-SIDE ONLY: include this from a compute kernel .cpp.

#pragma once

#include <cstdint>
#include <limits>

#include "api/compute/common_globals.h"
#include "tt-train/sources/ttml/metal/common/glu/glu_activation_common.hpp"
#include "tt-train/sources/ttml/metal/common/glu/sigmoid_core_sfpu.h"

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
    static_assert(
        Constants::alpha >= kSwigluOaiMinAlpha && Constants::alpha <= kSwigluOaiMaxAlpha,
        "swigluoai: alpha is outside the range the routine's 2^64-scaled products are built for");
    static_assert(
        Constants::limit > 0.0f && Constants::limit <= kSwigluOaiMaxLimit,
        "swigluoai: limit is outside the range the routine's 2^64-scaled products are built for");
    constexpr int kTile = 32;  // SFPU rows per 32x32 tile
    constexpr float limit = Constants::limit;
    constexpr float alpha = Constants::alpha;
    // From this gate down both products are formed at 2^64 times their value (see below). The switch point is a
    // whole number, so it loads in one instruction, with alpha * |it| between 56.9 (alpha just above 64 / 9) and 64:
    // far below 87, where exp(-x) leaves fp32.
    constexpr float scaled_from = static_cast<float>(static_cast<int>(-64.0f / Constants::alpha));
    // Below this gate s(alpha x) is zero (alpha * |it| is at least 184, past the 131.698 above), so x can stop there in
    // a'(x): alpha * x then stays inside fp32 for the largest BF16 gate too.
    constexpr float zero_below = static_cast<float>(static_cast<int>(-192.0f / Constants::alpha));
    // The SFPU has few LRegs: gate, dL/dh and up are read from DEST where they are used rather than held.
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        // es = exp(-alpha * |g|) * 2^64 and, for e = exp(-alpha * |g|), P = 1 / (1 + e) and N = e * P
        // (sigmoid_core_sfpu.h). s(alpha g) and s(-alpha g) are P and N in the order of g's sign.
        vFloat es;
        vFloat P;
        vFloat N;
        sigmoid_core(setsgn(sfpi::min(vFloat(dst_reg[d]), limit), 0), es, P, N);

        vFloat x = sfpi::min(vFloat(dst_reg[d]), limit);
        vFloat S = P;
        vFloat T = N;
        v_if(x < 0.0f) {
            S = N;
            T = P;
            // For x <= scaled_from, s(alpha x) is below 2^-82 for every alpha in the range (2^-90 at 1.702) and
            // falls out of fp32 as x goes on down: both products are formed with s at 2^64 times its value, so they
            // stay in range near the bottom of fp32, rounded to BF16 there and scaled back below. s * 2^64 is below
            // 2^-18, so with up + 1 at most kSwigluOaiMaxLimit + 1 they cannot overflow (glu_activation_common.hpp).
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

// The constants of sigmoid_core, for a sigmoid of alpha * g.
template <class Constants>
inline void swigluoai_gate_bw_init() {
    sigmoid_core_init(Constants::alpha);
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
