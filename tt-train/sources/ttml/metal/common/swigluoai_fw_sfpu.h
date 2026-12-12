// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// One SFPU pass for the swigluoai activation, from two BF16 DEST tiles: gate at idst and up at idst + 1.
// It overwrites gate with the result:
//   h = (clamp(up, -limit, limit) + 1) * g * s(alpha * g),   g = min(gate, limit),   s(x) = 1 / (1 + exp(-x))
// s comes from one exp and one reciprocal, the core that swiglu_gate_bw_sfpu.h uses, with alpha folded into the
// exp's constant. The product is evaluated in fp32 registers and rounded to BF16 once.
//
// `Constants` gives the activation's two numbers as `static constexpr float alpha` (positive) and
// `static constexpr float limit` (positive, a BF16 value).
//
// A NaN gate or up gives NaN. gate = -inf gives NaN, as -inf * 0 does; gate = +inf and up = +-inf are clamped.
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
inline void calculate_swigluoai_fw() {
    using namespace sfpi;
    constexpr int kTile = 32;  // SFPU rows per 32x32 tile
    constexpr float limit = Constants::limit;
    // From this gate down the product is formed at 2^64 times its value (see below). The switch point is a whole
    // number, so it loads in one instruction, with alpha * |it| near 64: far below 87, where exp(-x) leaves fp32.
    constexpr float scaled_from = static_cast<float>(static_cast<int>(-64.0f / Constants::alpha));
    // The SFPU has few LRegs: gate and up are read from DEST where they are used rather than held.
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
        // s(alpha * g) is P for g >= 0 and e * P for g < 0.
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

        vFloat g = sfpi::min(vFloat(dst_reg[d]), limit);
        vFloat S = P;
        v_if(g < 0.0f) {
            S = N;
            // For g <= scaled_from, s(alpha * g) is below 2^-90 and falls out of fp32 as g goes on down while
            // g * s is still a BF16 value: the product is formed with s at 2^64 times its value, rounded to BF16
            // there and scaled back below. s * 2^64 is below 2^-26 and shrinks faster than g grows, so the
            // product cannot overflow.
            v_if(g <= scaled_from) {
                S = es * P;
            }
            v_endif;
        }
        v_endif;

        // up + 1 is exact in fp32 and lies in {0} or [2^-8, limit + 1].
        vFloat up1 = sfpi::clamp(vFloat(dst_reg[kTile + d]), -limit, limit) + 1.0f;

        // For |g| >= 1, g * s is normal wherever h is. For |g| < 1 it can fall below the smallest normal while h does
        // not, and (up + 1) * g cannot overflow, so (up + 1) * g is formed first.
        vFloat h = up1 * (g * S);
        v_if(setsgn(g, 0) < 1.0f) {
            h = (up1 * g) * S;
        }
        v_endif;

        v_if(g <= scaled_from) {
            h = convert<vFloat16b>(h, RoundMode::Nearest) * 5.421010862427522e-20f;
        }
        v_endif;
        h = convert<vFloat16b>(h, RoundMode::Nearest);

        // DEST holds a value as BF16 bits: exponent 7:0, mantissa 14:8, sign 15. An all-ones exponent is an infinity
        // or a NaN. For gate only +inf (no mantissa bit, no sign) has a result; for up both infinities have one.
        vUInt raw_gate = dst_reg[d].mode<::sfpi::DataLayout::U16>();
        v_if((raw_gate & 0x00ff) == 0x00ff) {
            v_if((raw_gate & 0xff00) != 0) {
                h = std::numeric_limits<float>::quiet_NaN();
            }
            v_endif;
        }
        v_endif;
        vUInt raw_up = dst_reg[kTile + d].mode<::sfpi::DataLayout::U16>();
        v_if((raw_up & 0x00ff) == 0x00ff) {
            v_if((raw_up & 0x7f00) != 0) {
                h = std::numeric_limits<float>::quiet_NaN();
            }
            v_endif;
        }
        v_endif;

        dst_reg[d] = h;
    }
}

// Three constants of calculate_swigluoai_fw that are neither BF16 nor FP16, which would take two loads each.
template <class Constants>
inline void swigluoai_fw_init() {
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
inline void _calculate_swigluoai_fw_() {
    ttml::metal::sfpu::calculate_swigluoai_fw<Constants, ITERATIONS>();
}

}  // namespace sfpu
#endif  // TRISC_MATH

MATH(static_assert(!DST_ACCUM_MODE, "swigluoai_fw_tile evaluates BF16 DEST"));

/**
 * Initializes swigluoai_fw_tile. Must be called before swigluoai_fw_tile, with the same Constants.
 */
template <class Constants>
ALWI void swigluoai_fw_tile_init() {
    MATH(SFPU_UNARY_INIT(unused));
    MATH(ttml::metal::sfpu::swigluoai_fw_init<Constants>());
}

/**
 * The swigluoai activation of one tile: DEST tiles idst and idst + 1 hold gate and up; the result replaces gate.
 */
template <class Constants>
ALWI void swigluoai_fw_tile(uint32_t idst) {
    MATH(LLK_ASSERT(
        (idst + 2 <= get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>()),
        "swigluoai_fw_tile needs DEST tiles idst and idst + 1"));
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_swigluoai_fw_, (Constants, 32), idst, VectorMode::None));
}

}  // namespace ckernel
