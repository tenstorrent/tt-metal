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
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

template <typename T>
constexpr bool is_supported_threshold_type_v = std::is_same_v<T, float> || std::is_same_v<T, std::uint32_t>;

// Programs ADDR_MOD_6 = {dest.incr = 2 * SFP_ROWS} for _calculate_threshold_; ADDR_MOD_6 is shared, so call this last.
inline void threshold_init() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
}

// Threshold math policy, out = value where x <= threshold, else x; shared by Dest and SrcS. IN_PLACE: the output is
// the input, so only the replaced lanes are stored. ROWS = 2 is the in-place row pair of the Dest loop.
template <bool IN_PLACE, int ROWS>
struct ThresholdMath {
    static_assert(ROWS == 1 || (ROWS == 2 && IN_PLACE), "one row, or the in-place row pair of the Dest loop");
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

    // The threshold and the replacement value, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat v_threshold;
        sfpi::vFloat v_value;
    };

    // threshold / value: fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t threshold, const std::uint32_t value) {
        return {Converter::as_float(threshold), Converter::as_float(value)};
    }

    // Operand form: the value is stored under the condition; a row pair is loaded before its first compare.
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

/** @brief Math of op::Threshold on Dest and SrcS; values: threshold, value as fp32 bit patterns. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Threshold, LAYOUT> {
    using type = ThresholdMath<false /*IN_PLACE*/, 1 /*ROWS*/>;
};

// Replaces every Dest value <= threshold with value, in place, two rows per step (ITERATIONS even); T is float or
// fp32 bits. Call threshold_init first: the second store of a row pair advances Dest through ADDR_MOD_6.
template <bool APPROXIMATION_MODE, int ITERATIONS, typename T, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_threshold_(T threshold, T value) {
    static_assert(is_supported_threshold_type_v<T>, "Type T must be either float or uint32_t");
    static_assert(ITERATIONS % 2 == 0, "_calculate_threshold_ processes dest rows in pairs.");

    using Math = ThresholdMath<true /*IN_PLACE*/, 2 /*ROWS*/>;
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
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
        calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Output{}, Input{});
    }
}

/** @brief Dest threshold op type: the in-place ADDR_MOD_6 row-pair loop, see @ref _calculate_threshold_. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<ThresholdMath<false /*IN_PLACE*/, 1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<ThresholdMath<false /*IN_PLACE*/, 1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>,
          1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { threshold_init(); }
    static void calculate(const std::uint32_t threshold, const std::uint32_t value) {
        _calculate_threshold_<false /*APPROXIMATION_MODE*/, ITERATIONS, std::uint32_t, LAYOUT>(threshold, value);
    }
};

}  // namespace ckernel::sfpu
