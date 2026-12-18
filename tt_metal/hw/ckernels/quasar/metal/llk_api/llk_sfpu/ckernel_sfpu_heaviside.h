// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

inline void heaviside_init() {
    // calculate_heaviside's last store steps Dest by one SFPU pass through ADDR_MOD_6.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
}

// Heaviside math policy: `value` at +-0, else 0.0 for a set sign bit (NaN and infinities included), 1.0 otherwise.
struct HeavisideMath {
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

    // `value` and -0.0, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat s;
        sfpi::vFloat neg_zero;
    };

    // value: the value returned at v == 0, as fp32 bits.
    sfpi_inline static Setup setup(const std::uint32_t value) { return {Converter::as_float(value), -0.0f}; }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        sfpi::vFloat v = input.load(index);

        output.store_noinc(index, sfpi::vFloat(1.0f));
        v_if(sfpi::as<sfpi::vInt>(v) <= 0) {  // sign bit set, or +0
            output.store_noinc(index, sfpi::vFloat(0.0f));
            v_and(v >= setup.neg_zero);  // the two zeros
            output.store(index, setup.s);
        }
        v_endif;
    }
};

/** @brief Math of op::Heaviside on Dest and SrcS; value: the result at v == 0 as an fp32 bit pattern. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Heaviside, LAYOUT> {
    using type = HeavisideMath;
};

/**
 * @brief heaviside(v) = `value` at v == 0 (either zero), 0.0 for a set sign bit, 1.0 otherwise.
 *
 * The sign is read from the raw bits, so infinities, denormals and NaN dispatch on their sign bit
 * like any other non-zero input.
 *
 * @tparam APPROXIMATION_MODE: Unused; the kernel is exact in both modes.
 * @tparam ITERATIONS: Number of SFPU passes (two Dest rows each) to process.
 * @param value: The value returned at v == 0, as fp32 bits.
 * @note Call @ref heaviside_init first: the last store advances Dest through the ADDR_MOD_6 it
 *       programs ({dest.incr = SFP_ROWS}); nothing may rewrite it in between.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_heaviside(const std::uint32_t value) {
    const sfpi::vFloat s = Converter::as_float(value);
    const sfpi::vFloat neg_zero = -0.0f;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];

        sfpi::dst_reg[0] = sfpi::vFloat(1.0f);
        v_if(sfpi::as<sfpi::vInt>(v) <= 0) {  // sign bit set, or +0
            sfpi::dst_reg[0] = sfpi::vFloat(0.0f);
            v_and(v >= neg_zero);  // the two zeros
            sfpi::dst_reg[0].mode(ADDR_MOD_6) = s;
        }
        v_endif;
    }
}

/** @brief Dest heaviside op type: its own ADDR_MOD_6 row loop. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<HeavisideMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<HeavisideMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { heaviside_init(); }
    // The row loop. value: the result at v == 0, as fp32 bits.
    static void calculate(const std::uint32_t value) {
        using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        // ADDR_MOD_6 (heaviside_init) advances Dest on the row's last store, in place of a separate dst_reg++.
        using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;
        const auto setup = math_setup<HeavisideMath>(value);

#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<HeavisideMath, 1 /*ITERATIONS*/>(setup, Output{}, Input{});
        }
    }
};

}  // namespace sfpu
}  // namespace ckernel
