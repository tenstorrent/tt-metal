// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Full-precision reciprocal square root for a 32-bit Dest: the hardware estimate
// y = approx_recip(approx_sqrt(x)) (about 7 bits) refined by two Newton steps, on two Dest rows at a
// time, statement by statement, so that no SFPMAD result is read by the very next instruction:
//   yn = y (x y^2 - 3) / 2 = -y1,   r = 1 - x y1^2,   y2 = y1 + y1 r / 2 = -(yn + r yn / 2).
// For x = 0, +inf, x < 0 or NaN the estimate is already the answer (inf, 0, NaN) and x * y is NaN, so
// yn is +NaN and the yn < 0 test keeps it. A subnormal x = m 2^-149 (the SFPU flushes it as an
// operand) runs as x' = 2m, an exact integer to float conversion, and the result is scaled by 2^75;
// a negative x takes the same path and stays negative, so its estimate stays NaN.
// Relies on vConstFloatPrgm0 = 3.0f and vConstIntPrgm1 = 0x800000, the smallest normal (_init_rsqrt_).
sfpi_inline void _sfpu_rsqrt_fp32_rows_(sfpi::vFloat& x0, sfpi::vFloat& x1) {
    v_if(sfpi::as<sfpi::vInt>(x0) < sfpi::vConstIntPrgm1) {
        x0 = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(x0), sfpi::RoundMode::Nearest);
        x0 = x0 + x0;
    }
    v_endif;
    v_if(sfpi::as<sfpi::vInt>(x1) < sfpi::vConstIntPrgm1) {
        x1 = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(x1), sfpi::RoundMode::Nearest);
        x1 = x1 + x1;
    }
    v_endif;
    sfpi::vFloat y0 = sfpi::approx_recip(sfpi::approx_sqrt(x0));
    sfpi::vFloat y1 = sfpi::approx_recip(sfpi::approx_sqrt(x1));
    sfpi::vFloat t0 = x0 * y0;
    sfpi::vFloat t1 = x1 * y1;
    t0 = t0 * y0 - sfpi::vConstFloatPrgm0;
    t1 = t1 * y1 - sfpi::vConstFloatPrgm0;
    t0 = y0 * t0;
    t1 = y1 * t1;
    sfpi::vFloat yn0 = sfpi::addexp(t0, -1);
    sfpi::vFloat yn1 = sfpi::addexp(t1, -1);
    x0 = x0 * yn0;
    x1 = x1 * yn1;
    x0 = 1.0f - x0 * yn0;
    x1 = 1.0f - x1 * yn1;
    t0 = sfpi::addexp(yn0, -1);
    t1 = sfpi::addexp(yn1, -1);
    v_if(yn0 < 0.0f) { y0 = -x0 * t0 - yn0; }
    v_endif;
    v_if(yn1 < 0.0f) { y1 = -x1 * t1 - yn1; }
    v_endif;
    x0 = y0;
    x1 = y1;
}

// A subnormal x runs as x' = x 2^150 (_sfpu_rsqrt_fp32_rows_), so rsqrt(x) = rsqrt(x') 2^75.
constexpr int RSQRT_SUBNORMAL_RESCALE_EXP = 75;

// Stores Dest row ROW, scaling the result of a subnormal input by 2^RSQRT_SUBNORMAL_RESCALE_EXP. The
// other inputs below the threshold (x <= 0, negative NaN) have an inf or NaN result, which addexp keeps.
template <int ROW>
sfpi_inline void _sfpu_rsqrt_fp32_store_(sfpi::vFloat y) {
    sfpi::vFloat x = sfpi::dst_reg[ROW];
    v_if(sfpi::as<sfpi::vInt>(x) < sfpi::vConstIntPrgm1) { y = sfpi::addexp(y, RSQRT_SUBNORMAL_RESCALE_EXP); }
    v_endif;
    sfpi::dst_reg[ROW] = y;
}

template <bool APPROXIMATION_MODE>
inline void _init_rsqrt_() {
    if constexpr (!APPROXIMATION_MODE) {
        sfpi::vConstFloatPrgm0 = 3.0f;
        sfpi::vConstIntPrgm1 = 0x800000;
    }
}

/**
 * @brief Compute the reciprocal square root (1/sqrt(x)) in-place over a Dest tile.
 *
 * Quasar exposes exactly two implementations: an approximate rsqrt from the HW nonlinear lookup
 * table (approx_recip(approx_sqrt(x))), and a full-precision fp32 result that refines it with two
 * Newton steps (@ref _sfpu_rsqrt_fp32_rows_). The LUT is already ~1 ULP once the
 * result lands in a bf16 Dest, so the accurate path only runs for a 32-bit Dest in non-approximate
 * mode; every bf16 case (and any explicit approx request) uses the LUT alone.
 *
 * Template-argument order mirrors the Blackhole/Wormhole calculate_rsqrt so the shared
 * hw/inc/api compute layer can call it without an arch fork.
 *
 * @tparam APPROXIMATION_MODE: Force the LUT-only path (skip the Newton refinement), values = <true/false>
 * @tparam ITERATIONS: Number of SFPU loop iterations over the Dest tile.
 * @tparam EN_32BIT_DEST: is_fp32_dest_acc_en; when true and not APPROXIMATION_MODE, run the
 *         full-precision Newton path for a 32-bit Dest result.
 * @tparam FAST_APPROX: ABI-parity shim; must be false (enforced by static_assert).
 * @note Call @ref rsqrt_init with matching template args first — it programs the Newton constants
 *       that @ref _sfpu_rsqrt_fp32_rows_ reads.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    bool EN_32BIT_DEST = false,
    bool FAST_APPROX /*maybe_unused*/ = false>
inline void calculate_rsqrt() {
    static_assert(!FAST_APPROX, "Non-default FAST_APPROX (true) not supported in Quasar rsqrt");
    if constexpr (!EN_32BIT_DEST || APPROXIMATION_MODE) {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::dst_reg[0] = sfpi::approx_recip(sfpi::approx_sqrt(sfpi::dst_reg[0]));
            sfpi::dst_reg++;
        }
    } else {
        // Two rows a pass: each row's Newton chain fills the other's result-latency slots.
#pragma GCC unroll 4
        for (int d = 0; d < ITERATIONS / 2; d++) {
            sfpi::vFloat y0 = sfpi::dst_reg[0], y1 = sfpi::dst_reg[1];
            _sfpu_rsqrt_fp32_rows_(y0, y1);
            _sfpu_rsqrt_fp32_store_<0>(y0);
            _sfpu_rsqrt_fp32_store_<1>(y1);
            sfpi::dst_reg += 2;
        }
        if constexpr (ITERATIONS % 2) {
            sfpi::vFloat y0 = sfpi::dst_reg[0], y1 = 1.0f;
            _sfpu_rsqrt_fp32_rows_(y0, y1);
            _sfpu_rsqrt_fp32_store_<0>(y0);
            sfpi::dst_reg++;
        }
    }
}

// Signature mirrors Blackhole/Wormhole rsqrt_init (<APPROXIMATION_MODE>); the init
// itself does not depend on the Dest width, so no fp32 template arg is threaded here.
template <bool APPROXIMATION_MODE>
void rsqrt_init() {
    llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>();
    // Program the Newton constants the full-precision rsqrt reads.
    _init_rsqrt_<APPROXIMATION_MODE>();
}

}  // namespace sfpu
}  // namespace ckernel
