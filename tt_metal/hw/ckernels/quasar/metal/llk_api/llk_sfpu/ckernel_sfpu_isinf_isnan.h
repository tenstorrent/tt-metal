// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "sfpi.h"

namespace ckernel::sfpu {

/**
 * @brief Programs ADDR_MOD_6 = {dest.incr = 2}, one SFPU row pair per store of @ref _calculate_sfpu_isinf_isnan_.
 *
 * @note ADDR_MOD_6 is shared: call this after any other init that programs it.
 */
inline void isinf_isnan_init() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_6);
}

/**
 * @brief isinf / isposinf / isneginf / isnan / isfinite math policy, shared by Dest and SrcS: 1.0 where the
 *        predicate holds and 0.0 elsewhere.
 *
 * Each predicate compares the fp32 bits against one bound: |v| == +inf (isinf), |v| > +inf (isnan),
 * |v| <= max finite (isfinite), v == +inf / -inf (isposinf / isneginf).
 *
 * @tparam operation: One of isinf, isposinf, isneginf, isnan, isfinite.
 * @note apply() is the operand form: it stores 0.0 to every lane, then 1.0 under the predicate.
 */
template <SfpuType operation>
struct IsinfIsnanMath {
    static_assert(
        operation == SfpuType::isinf || operation == SfpuType::isposinf || operation == SfpuType::isneginf ||
            operation == SfpuType::isnan || operation == SfpuType::isfinite,
        "_calculate_sfpu_isinf_isnan_ supports only isinf, isposinf, isneginf, isnan and isfinite");
    using value_type = sfpi::vFloat;

    // The bound the fp32 bits are compared against, kept in a register across the rows.
    struct Setup {
        sfpi::vInt bound_v;
    };

    sfpi_inline static Setup setup() {
        constexpr std::int32_t pos_inf_bits = 0x7F800000;
        constexpr std::int32_t neg_inf_bits = static_cast<std::int32_t>(0xFF800000u);
        constexpr std::int32_t max_finite_bits = 0x7F7FFFFF;
        constexpr std::int32_t bound = operation == SfpuType::isneginf   ? neg_inf_bits
                                       : operation == SfpuType::isfinite ? max_finite_bits
                                                                         : pos_inf_bits;
        return {bound};
    }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        const sfpi::vFloat in = input.load(index);
        output.store_noinc(index, 0.0f);

        if constexpr (operation == SfpuType::isposinf || operation == SfpuType::isneginf) {
            v_if(sfpi::as<sfpi::vInt>(in) == setup.bound_v) { output.store(index, 1.0f); }
            v_endif;
        } else {
            const sfpi::vInt mag = sfpi::as<sfpi::vInt>(sfpi::setsgn(in, 0 /*sgn*/));
            if constexpr (operation == SfpuType::isinf) {
                v_if(mag == setup.bound_v) { output.store(index, 1.0f); }
                v_endif;
            } else if constexpr (operation == SfpuType::isnan) {
                // Integer order: the NaNs are the bit patterns above +inf.
                v_if(setup.bound_v < mag) { output.store(index, 1.0f); }
                v_endif;
            } else {
                v_if(setup.bound_v >= mag) { output.store(index, 1.0f); }
                v_endif;
            }
        }
    }
};

/**
 * @brief Writes 1.0 where the predicate holds and 0.0 elsewhere, over ITERATIONS Dest row pairs.
 *
 * @tparam operation: One of isinf, isposinf, isneginf, isnan, isfinite.
 * @tparam APPROXIMATION_MODE: Unused; the predicates are exact.
 * @tparam ITERATIONS: Number of Dest row pairs to process.
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @note Call @ref isinf_isnan_init first; the store of 1.0 advances Dest through ADDR_MOD_6.
 */
template <
    SfpuType operation,
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_sfpu_isinf_isnan_() {
    using Math = IsinfIsnanMath<operation>;
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    // ADDR_MOD_6 (isinf_isnan_init) advances Dest on the row's last store, the store of 1.0.
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;
    const auto setup = math_setup<Math>();

    // SFPU microcode
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Input{}, Output{});
    }
}

/** @brief SrcS isinf / isposinf / isneginf / isnan / isfinite op type; Sfpi only. */
template <SfpuType operation, sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using IsinfIsnanSrcs = SrcsUnary<IsinfIsnanMath<operation>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu
