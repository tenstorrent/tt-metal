// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

inline void heaviside_init() {
    // calculate_heaviside's last store steps Dest by one SFPU pass through ADDR_MOD_6.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Heaviside math policy, shared by Dest and SrcS: `value` at v == 0 (either zero), 0.0 for a set sign bit,
 *        1.0 otherwise.
 *
 * The sign is read from the raw bits, so infinities, denormals and NaN dispatch on their sign bit
 * like any other non-zero input.
 *
 * @note apply() is the operand form: it stores 1.0 to every lane, then 0.0 and `value` under their conditions.
 */
struct HeavisideMath {
    using value_type = sfpi::vFloat;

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

/**
 * @brief heaviside(v) = `value` at v == 0 (either zero), 0.0 for a set sign bit, 1.0 otherwise, of a Dest span
 *        in place.
 *
 * @tparam APPROXIMATION_MODE: Unused; the kernel is exact in both modes.
 * @tparam ITERATIONS: Number of SFPU passes (two Dest rows each) to process.
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value: The value returned at v == 0, as fp32 bits.
 * @note Call @ref heaviside_init first: the last store advances Dest through the ADDR_MOD_6 it
 *       programs ({dest.incr = SFP_ROWS}); nothing may rewrite it in between.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_heaviside(const std::uint32_t value) {
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    // ADDR_MOD_6 (heaviside_init) advances Dest on the row's last store, in place of a separate dst_reg++.
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;
    const auto setup = math_setup<HeavisideMath>(value);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<HeavisideMath, 1 /*ITERATIONS*/>(setup, Input{}, Output{});
    }
}

/** @brief SrcS heaviside op type, run(num_tiles, value) with the value at zero as fp32 bits; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using HeavisideSrcs = SrcsUnary<HeavisideMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
