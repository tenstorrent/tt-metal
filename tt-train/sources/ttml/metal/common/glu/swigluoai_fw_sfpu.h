// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// One SFPU pass for the swigluoai activation, from two BF16 DEST tiles: gate at idst and up at idst + 1.
// It overwrites gate with the result:
//   h = (clamp(up, -limit, limit) + 1) * g * s(alpha * g),   g = min(gate, limit),   s(x) = 1 / (1 + exp(-x))
// s comes from one exp and one reciprocal, the core that swiglu_gate_bw_sfpu.h uses (sigmoid_core_sfpu.h), with alpha
// folded into the exp's constant. The product is evaluated in fp32 registers and rounded to BF16 once.
//
// `Constants` gives the activation's two numbers as `static constexpr float alpha` (in [kSwigluOaiMinAlpha,
// kSwigluOaiMaxAlpha], see glu_activation_common.hpp) and `static constexpr float limit` (positive, at most
// kSwigluOaiMaxLimit; the bounds on up + 1 in the comments below are those of a BF16 limit).
//
// A NaN gate or up gives NaN. gate = -inf gives NaN, as -inf * 0 does; gate = +inf and up = +-inf are clamped.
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
inline void calculate_swigluoai_fw() {
    using namespace sfpi;
    static_assert(
        Constants::alpha >= kSwigluOaiMinAlpha && Constants::alpha <= kSwigluOaiMaxAlpha,
        "swigluoai: alpha is outside the range the routine's 2^64-scaled products are built for");
    static_assert(
        Constants::limit > 0.0f && Constants::limit <= kSwigluOaiMaxLimit,
        "swigluoai: limit is outside the range the routine's 2^64-scaled products are built for");
    constexpr int kTile = 32;  // SFPU rows per 32x32 tile
    constexpr float limit = Constants::limit;
    // From this gate down the product is formed at 2^64 times its value (see below). The switch point is a whole
    // number, so it loads in one instruction, with alpha * |it| between 56.9 (alpha just above 64 / 9) and 64: far
    // below 87, where exp(-x) leaves fp32.
    constexpr float scaled_from = static_cast<float>(static_cast<int>(-64.0f / Constants::alpha));
    // The SFPU has few LRegs: gate and up are read from DEST where they are used rather than held.
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        // es = exp(-alpha * |g|) * 2^64 and, for e = exp(-alpha * |g|), P = 1 / (1 + e) and N = e * P
        // (sigmoid_core_sfpu.h). s(alpha * g) is P for g >= 0 and N for g < 0.
        vFloat es;
        vFloat P;
        vFloat N;
        sigmoid_core(setsgn(sfpi::min(vFloat(dst_reg[d]), limit), 0), es, P, N);

        vFloat g = sfpi::min(vFloat(dst_reg[d]), limit);
        vFloat S = P;
        v_if(g < 0.0f) {
            S = N;
            // For g <= scaled_from, s(alpha * g) is below 2^-82 for every alpha in the range (2^-90 at 1.702) and
            // falls out of fp32 as g goes on down while g * s is still a BF16 value: the product is formed with s
            // at 2^64 times its value, rounded to BF16 there and scaled back below. s * 2^64 is below 2^-18 and
            // shrinks faster than g grows, so the product cannot overflow.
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

// The constants of sigmoid_core, for a sigmoid of alpha * g.
template <class Constants>
inline void swigluoai_fw_init() {
    sigmoid_core_init(Constants::alpha);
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
