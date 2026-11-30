// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

template <typename T>
constexpr bool is_supported_threshold_type_v = std::is_same_v<T, float> || std::is_same_v<T, std::uint32_t>;

/**
 * @brief Programs ADDR_MOD_6 = {dest.incr = 2 * SFP_ROWS}, two sfpi rows per body of @ref _calculate_threshold_.
 *
 * @note ADDR_MOD_6 is shared: call this after any other init that programs it.
 */
inline void threshold_init() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Threshold math policy, out = value where x <= threshold, else x; shared by Dest and SrcS.
 *
 * @tparam IN_PLACE: The output operand is the input operand: the lanes above the threshold already hold x and
 *         are not stored. False stores x to every lane first.
 * @tparam ROWS: Rows one apply() covers, 1 or 2. A row pair is loaded before its first compare and only its
 *         second store may advance Dest: the in-place Dest loop.
 * @note apply() is the operand form: value is stored under the condition.
 */
template <bool IN_PLACE, int ROWS>
struct ThresholdMath {
    static_assert(ROWS == 1 || (ROWS == 2 && IN_PLACE), "one row, or the in-place row pair of the Dest loop");
    using value_type = sfpi::vFloat;

    // The threshold and the replacement value, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat v_threshold;
        sfpi::vFloat v_value;
    };

    // threshold / value: fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t threshold, const std::uint32_t value) {
        return {Converter::as_float(threshold), Converter::as_float(value)};
    }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        if constexpr (ROWS == 2) {
            sfpi::vFloat in0 = input.load(index);
            sfpi::vFloat in1 = input.load(index + 1);
            v_if(in0 <= setup.v_threshold) { output.store_noinc(index, setup.v_value); }
            v_endif;
            v_if(in1 <= setup.v_threshold) { output.store(index + 1, setup.v_value); }
            v_endif;
        } else {
            sfpi::vFloat in = input.load(index);
            if constexpr (!IN_PLACE) {
                output.store_noinc(index, in);
            }
            v_if(in <= setup.v_threshold) { output.store(index, setup.v_value); }
            v_endif;
        }
    }
};

/**
 * @brief Replaces every Dest value <= threshold with value, over ITERATIONS Dest rows (must be even), in place.
 *
 * @tparam T: float, or std::uint32_t holding fp32 bits.
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @note Call @ref threshold_init first: the second store of each row pair advances Dest through ADDR_MOD_6.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, typename T, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_threshold_(T threshold, T value) {
    static_assert(is_supported_threshold_type_v<T>, "Type T must be either float or uint32_t");
    static_assert(ITERATIONS % 2 == 0, "_calculate_threshold_ processes dest rows in pairs.");

    using Math = ThresholdMath<true /*IN_PLACE*/, 2 /*ROWS*/>;
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    // ADDR_MOD_6 (threshold_init) advances Dest by the row pair on its last store, in place of a dst_reg += 2.
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;
    // The policy takes fp32 bit patterns; a float is passed as its bits.
    const auto bits = [](const T scalar) -> std::uint32_t {
        if constexpr (std::is_same_v<T, float>) {
            return __builtin_bit_cast(std::uint32_t, scalar);
        } else {
            return scalar;
        }
    };
    const auto setup = math_setup<Math>(bits(threshold), bits(value));
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS; d += 2) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Input{}, Output{});
    }
}

/** @brief SrcS threshold op type, run(num_tiles, threshold, value) as fp32 bit patterns; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using ThresholdSrcs = SrcsUnary<
    ThresholdMath<false /*IN_PLACE*/, 1 /*ROWS*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu
