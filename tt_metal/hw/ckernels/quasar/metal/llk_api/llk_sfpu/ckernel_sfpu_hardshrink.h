// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

// Programs ADDR_MOD_6 = {dest.incr = 2 * SFP_ROWS}, two sfpi rows per body of calculate_hardshrink. ADDR_MOD_6 is
// shared: call this after any other init that programs it.
inline void hardshrink_init() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
}

// The param0 the generated hardshrink kernel is fitted for, as FP32 bits; any other param0 runs the stock kernel.
inline constexpr std::uint32_t hardshrink_bf16_param0_bits = 0x3f000000u;
// Whether BF16 DEST runs the generated hardshrink kernel as one call over the whole tile.
inline constexpr bool hardshrink_bf16_whole_tile = false;

// Hardshrink math policy, out = x if |x| > lambda, else 0; shared by Dest and SrcS. IN_PLACE: the output operand is
// the input operand, so the lanes above lambda already hold x and are not stored; false stores x to every lane
// first. ROWS: rows one apply() covers, 1 or 2; a row pair (the in-place Dest loop) is loaded before its first
// compare and only its second store may advance Dest. apply() is the operand form: 0 is stored under the condition.
template <bool IN_PLACE, int ROWS>
struct HardshrinkMath {
    static_assert(ROWS == 1 || (ROWS == 2 && IN_PLACE), "one row, or the in-place row pair of the Dest loop");
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

    // lambda, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat lambda;
    };

    // param0 contains lambda as FP32 bits. For BF16 inputs, the host pre-rounds
    // lambda to BF16 precision (then re-expands to FP32) so that FP32→FP19b
    // truncation on SFPU preserves the BF16 value exactly. For FP32 inputs,
    // lambda is passed as full FP32, so both input and lambda undergo the same
    // FP32→FP19b truncation, keeping comparisons consistent.
    sfpi_inline static Setup setup(const std::uint32_t param0) { return {Converter::as_float(param0)}; }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        // Hardshrink(x, λ) = x if |x| > λ, else 0
        // Single comparison using abs: setsgn(v, 0) clears sign bit
        if constexpr (ROWS == 2) {
            sfpi::vFloat v0 = input.load(index);
            sfpi::vFloat v1 = input.load(index + 1);
            sfpi::vFloat abs_v0 = sfpi::setsgn(v0, 0);
            sfpi::vFloat abs_v1 = sfpi::setsgn(v1, 0);
            v_if(abs_v0 <= setup.lambda) { output.store_noinc(index, 0.0f); }
            v_endif;
            v_if(abs_v1 <= setup.lambda) { output.store(index + 1, 0.0f); }
            v_endif;
        } else {
            sfpi::vFloat v = input.load(index);
            if constexpr (!IN_PLACE) {
                output.store_noinc(index, v);
            }
            sfpi::vFloat abs_v = sfpi::setsgn(v, 0);
            v_if(abs_v <= setup.lambda) { output.store(index, 0.0f); }
            v_endif;
        }
    }
};

/** @brief Math of op::Hardshrink on Dest and SrcS, one row per apply(); value: lambda as an fp32 bit pattern. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Hardshrink, LAYOUT> {
    using type = HardshrinkMath<false /*IN_PLACE*/, 1 /*ROWS*/>;
};

// Hardshrink over ITERATIONS (even) Dest rows in place; param0 is lambda as an fp32 bit pattern. Call
// hardshrink_init first: the second store of each row pair advances Dest through ADDR_MOD_6.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    bool is_fp32_dest_acc_en = true,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_hardshrink(std::uint32_t param0) {
    static_assert(ITERATIONS % 2 == 0, "calculate_hardshrink() processes dest rows in pairs.");
    using Math = HardshrinkMath<true /*IN_PLACE*/, 2 /*ROWS*/>;
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    // ADDR_MOD_6 (hardshrink_init) advances Dest by the row pair on its last store, in place of a dst_reg += 2.
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;
    const auto setup = math_setup<Math>(param0);
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS; d += 2) {
        calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Output{}, Input{});
    }
}

/** @brief Dest hardshrink op type: the in-place row-pair ADDR_MOD_6 loop, see @ref calculate_hardshrink. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<HardshrinkMath<false /*IN_PLACE*/, 1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<HardshrinkMath<false /*IN_PLACE*/, 1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>,
          1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { hardshrink_init(); }
    static void calculate(const std::uint32_t param0) {
        calculate_hardshrink<false /*APPROXIMATION_MODE*/, ITERATIONS, true /*is_fp32_dest_acc_en*/, LAYOUT>(param0);
    }
};

}  // namespace ckernel::sfpu
