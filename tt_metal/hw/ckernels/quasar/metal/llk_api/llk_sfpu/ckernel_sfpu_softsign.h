// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// SFPARECIP returns 0 for inputs >= 2^126, so the denominator is scaled by this power of two
// and the result scaled back. The last multiply is by the scale so that small v do not flush.
constexpr float SOFTSIGN_SCALE = 0x1p-64f;

// Reciprocal of two softsign denominators in lockstep: out = 1 / in for in = (|v| + 1) * SOFTSIGN_SCALE.
//
// The reciprocal is _sfpu_reciprocal_<max_iter> from ckernel_sfpu_recip.h (same seed and
// Newton-Raphson steps, same NaN check; keep the two in sync) with the two rows' chains interleaved
// statement by statement. Each chain is strictly serial and the compiler does not interleave
// independent rows on its own, so the second chain fills the first chain's dependency stalls.
// The Newton steps add +0 where _sfpu_reciprocal_ adds -0, so they use the zero constant register
// instead of loading -0 each time. The two differ only for a zero product, which cannot occur
// here: in >= SOFTSIGN_SCALE > 0, so y and -t are positive whenever the step result is used.
template <int max_iter>
sfpi_inline void _softsign_x2_(sfpi::vFloat& out0, sfpi::vFloat& out1, sfpi::vFloat in0, sfpi::vFloat in1) {
    static_assert(max_iter == 0 || max_iter == 2, "max_iter must be 0 (LUT seed only) or 2 (two Newton steps)");
    sfpi::vFloat y0 = sfpi::approx_recip(in0);
    sfpi::vFloat y1 = sfpi::approx_recip(in1);
    if constexpr (max_iter > 0) {
        // t = -(2 - in*y); t >= 0 (NaN included) marks the exceptional in = 0 / inf lanes.
        sfpi::vFloat t0 = in0 * y0 - sfpi::vConstFloatPrgm0;
        sfpi::vFloat t1 = in1 * y1 - sfpi::vConstFloatPrgm0;
        sfpi::vFloat y0_1 = y0 * -t0 + 0.0f;
        sfpi::vFloat y1_1 = y1 * -t1 + 0.0f;
        v_if(t0 < 0) {
            t0 = in0 * y0_1 - sfpi::vConstFloatPrgm0;
            y0 = y0_1 * -t0 + 0.0f;
        }
        v_endif
        v_if(t1 < 0) {
            t1 = in1 * y1_1 - sfpi::vConstFloatPrgm0;
            y1 = y1_1 * -t1 + 0.0f;
        }
        v_endif
    }
    out0 = y0;
    out1 = y1;
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_softsign() {
    static_assert(ITERATIONS % 2 == 0, "calculate_softsign processes two rows per iteration");
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[1];
        sfpi::vFloat denominator0 = sfpi::abs(v0) * sfpi::vConstFloatPrgm1 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat denominator1 = sfpi::abs(v1) * sfpi::vConstFloatPrgm1 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat reciprocal0, reciprocal1;
        _softsign_x2_<APPROXIMATION_MODE ? 0 : 2 /*max_iter*/>(reciprocal0, reciprocal1, denominator0, denominator1);
        if constexpr (!APPROXIMATION_MODE) {
            // Reload v: keeping both inputs live across the two interleaved Newton chains exceeds
            // the 8 LRegs. The LUT-only path has no chain to interleave, so v stays live there.
            v0 = sfpi::dst_reg[0];
            v1 = sfpi::dst_reg[1];
        }
        sfpi::vFloat out0 = v0 * reciprocal0;
        sfpi::vFloat out1 = v1 * reciprocal1;
        out0 = out0 * sfpi::vConstFloatPrgm1;
        out1 = out1 * sfpi::vConstFloatPrgm1;
        sfpi::dst_reg[0] = out0;
        // ADDR_MOD_6 (init_softsign) advances Dest by the two rows on this store, in place of a TTINCRWC.
        sfpi::dst_reg[1].mode(ADDR_MOD_6) = out1;
    }
}

template <bool APPROXIMATION_MODE>
void init_softsign() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * SFP_DESTREG_STRIDE}}.set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    _init_reciprocal_<APPROXIMATION_MODE>();
    sfpi::vConstFloatPrgm1 = SOFTSIGN_SCALE;
}

}  // namespace ckernel::sfpu
