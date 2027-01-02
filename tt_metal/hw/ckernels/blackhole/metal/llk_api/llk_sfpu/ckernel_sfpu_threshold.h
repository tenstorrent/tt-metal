// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {

template <typename T>
constexpr bool is_supported_threshold_type_v = std::is_same_v<T, float> || std::is_same_v<T, std::uint32_t>;

inline void threshold_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

/**
 * @brief Replaces every Dest value <= threshold with value, over ITERATIONS rows from the current Dest row.
 *
 * @tparam APPROXIMATION_MODE: Unused; the kernel is exact in both modes.
 * @tparam ITERATIONS: Number of Dest rows to process; must be even.
 * @tparam T: float, or std::uint32_t holding fp32 bits.
 * @param threshold: Values at or below it are replaced.
 * @param value: The replacement.
 * @note Call @ref threshold_init first. The body programs ADDR_MOD_6 (dest.incr = 4) itself and restores the
 *       dest.incr = 2 invariant on exit.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, typename T>
inline void _calculate_threshold_(T threshold, T value) {
    static_assert(is_supported_threshold_type_v<T>, "Type T must be either float or uint32_t");
    static_assert(ITERATIONS % 2 == 0, "_calculate_threshold_ processes dest rows in pairs.");
    // The paired store advances dest through ADDR_MOD_6 past the two rows just written.
    // Writes only the dest word; the src/bias words of ADDR_MOD_6 stay 0 as programmed by hw_configure.
    TTI_SETC16(addr_mod_t::addr_mod_dest_reg_addr[ADDR_MOD_6], 4);

    sfpi::vFloat v_threshold;
    sfpi::vFloat v_value;
    if constexpr (std::is_same_v<T, float>) {
        v_threshold = threshold;
        v_value = value;
    } else if constexpr (std::is_same_v<T, std::uint32_t>) {
        v_threshold = Converter::as_float(threshold);
        v_value = Converter::as_float(value);
    }
    // Two rows per body: the second row's store advances Dest (ADDR_MOD_6).
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat in0 = sfpi::dst_reg[0];
        sfpi::vFloat in1 = sfpi::dst_reg[1];
        v_if(in0 <= v_threshold) { sfpi::dst_reg[0] = v_value; }
        v_endif;
        v_if(in1 <= v_threshold) { sfpi::dst_reg[1].mode(ADDR_MOD_6) = v_value; }
        v_endif;
    }

    // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
    TTI_SETC16(addr_mod_t::addr_mod_dest_reg_addr[ADDR_MOD_6], 2);
}

}  // namespace ckernel::sfpu
