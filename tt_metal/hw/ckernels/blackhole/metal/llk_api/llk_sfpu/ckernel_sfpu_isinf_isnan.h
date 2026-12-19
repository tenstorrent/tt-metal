// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel::sfpu {

/**
 * @brief Resets the RWC counters _calculate_sfpu_isinf_isnan_ starts from.
 *
 * The stores rely on ADDR_MOD_6 = {dest += 2}, the invariant _llk_math_hw_configure_ establishes.
 */
inline void isinf_isnan_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

inline void isfinite_init() { isinf_isnan_init(); }

inline void isinf_init() { isinf_isnan_init(); }

inline void isnan_init() { isinf_isnan_init(); }

inline void isneginf_init() { isinf_isnan_init(); }

inline void isposinf_init() { isinf_isnan_init(); }

/**
 * @brief Writes 1.0 where the predicate holds and 0.0 elsewhere, over ITERATIONS Dest rows.
 *
 * Each predicate is an interval test on the raw fp32 bits, read as a signed integer:
 *   isinf    <=> |v| == pos_inf_bits       isposinf <=> v == pos_inf_bits
 *   isnan    <=> |v| >  pos_inf_bits       isneginf <=> v == neg_inf_bits
 *   isfinite <=> |v| <= max_finite_bits
 * which is equivalent to the usual exponent/mantissa field test for each class. The equality tests
 * subtract the bound in one SFPIADD (only an all-bits-zero difference matches), store 0.0 first and
 * store 1.0 over it on the matching lanes. isnan and isfinite compare |v| against the bound as a
 * float (|v| has a clear sign bit, so the sign-magnitude order equals the integer order) and store
 * the lane mask ANDed with the bits of 1.0, one store per row. The final store advances Dest
 * through ADDR_MOD_6, so the row loop has no TTINCRWC.
 *
 * @tparam operation: One of isinf, isposinf, isneginf, isnan, isfinite.
 * @tparam APPROXIMATION_MODE: Unused; the predicates are exact.
 * @tparam ITERATIONS: Number of Dest rows to process.
 * @note Call @ref isinf_isnan_init first.
 */
template <SfpuType operation, bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_sfpu_isinf_isnan_() {
    static_assert(
        operation == SfpuType::isinf || operation == SfpuType::isposinf || operation == SfpuType::isneginf ||
            operation == SfpuType::isnan || operation == SfpuType::isfinite,
        "_calculate_sfpu_isinf_isnan_ supports only isinf, isposinf, isneginf, isnan and isfinite");

    constexpr std::int32_t pos_inf_bits = 0x7F800000;
    constexpr std::int32_t neg_inf_bits = static_cast<std::int32_t>(0xFF800000u);
    constexpr std::int32_t max_finite_bits = 0x7F7FFFFF;
    constexpr std::int32_t bound = operation == SfpuType::isneginf   ? neg_inf_bits
                                   : operation == SfpuType::isfinite ? max_finite_bits
                                                                     : pos_inf_bits;
    [[maybe_unused]] const sfpi::vInt bound_v = bound;
    [[maybe_unused]] const sfpi::vFloat bound_f = sfpi::as<sfpi::vFloat>(sfpi::vInt(bound));
    [[maybe_unused]] const sfpi::vUInt one_bits = sfpi::as<sfpi::vUInt>(sfpi::vFloat(1.0f));

    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];

        if constexpr (operation == SfpuType::isnan || operation == SfpuType::isfinite) {
            const sfpi::vFloat mag = sfpi::setsgn(in, 0 /*sgn*/);
            sfpi::vUInt m;
            if constexpr (operation == SfpuType::isnan) {
                m = sfpi::mask(mag > bound_f);
            } else {
                m = sfpi::mask(mag <= bound_f);
            }
            // All ones or all zeros -> the bits of 1.0 or 0.0.
            sfpi::dst_reg[0].mode(ADDR_MOD_6) = sfpi::as<sfpi::vFloat>(m & one_bits);
        } else {
            sfpi::dst_reg[0] = 0.0f;
            if constexpr (operation == SfpuType::isinf) {
                sfpi::vInt mag = sfpi::as<sfpi::vInt>(sfpi::setsgn(in, 0 /*sgn*/));
                v_if(bound_v - mag == 0) { sfpi::dst_reg[0].mode(ADDR_MOD_6) = 1.0f; }
                v_endif;
            } else {
                v_if(bound_v - sfpi::as<sfpi::vInt>(in) == 0) { sfpi::dst_reg[0].mode(ADDR_MOD_6) = 1.0f; }
                v_endif;
            }
        }
    }
}

}  // namespace ckernel::sfpu
