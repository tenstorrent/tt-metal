// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

inline void logical_not_unary_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief Logical NOT math policy, out = (x == 0) ? 1 : 0 in the type of x; shared by Dest and SrcS.
 *
 * @tparam VALUE: sfpi::vFloat, sfpi::vInt (I32 layout) or sfpi::vUInt (U16 layout).
 * @tparam SIGN_MAGNITUDE_FORMAT: The operand is sign-magnitude; cast to 2's complement before the zero test. The
 *         result, 0 or 1, is the same word in both encodings. Int32 only.
 * @note apply() is the operand form: it stores 0 to every lane, then 1 to the lanes that hold zero.
 */
template <typename VALUE, bool SIGN_MAGNITUDE_FORMAT = false>
struct LogicalNotMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;

    // 0 and 1 in the type of x, kept in registers across the rows.
    struct Setup {
        VALUE zero;
        VALUE one;
    };

    sfpi_inline static Setup setup() { return {0, 1}; }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        VALUE v = input.load(index);
        if constexpr (std::is_same_v<VALUE, sfpi::vFloat>) {
            // v == 0 tests all 32 bits, so -0.0 (0x80000000) needs its sign cleared to count as zero.
            v = sfpi::setsgn(v, 0 /* sgn */);
        }
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            // The cast turns -0 (0x80000000) into the word 0 that v == 0 tests.
            v = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(v));
        }
        output.store_noinc(index, setup.zero);
        v_if(v == 0) { output.store(index, setup.one); }
        v_endif;
    }
};

/**
 * @brief Logical NOT of a Dest span in place: out = (x == 0) ? 1 : 0, float, Int32 or UInt16 by INSTRUCTION_MODE.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config. Float
 *         (INSTRUCTION_MODE DEFAULT) only.
 */
template <
    bool APPROXIMATION_MODE,
    InstrModLoadStore INSTRUCTION_MODE,
    int ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_logical_not() {
    static_assert(
        INSTRUCTION_MODE == InstrModLoadStore::DEFAULT || INSTRUCTION_MODE == InstrModLoadStore::UINT16 ||
            INSTRUCTION_MODE == InstrModLoadStore::INT32,
        "INSTRUCTION_MODE must be one of: DEFAULT, UINT16, INT32.");
    static_assert(
        LAYOUT == sfpi::DataLayout::Default || INSTRUCTION_MODE == InstrModLoadStore::DEFAULT,
        "LAYOUT applies to the float form (INSTRUCTION_MODE DEFAULT) only.");

    constexpr sfpi::DataLayout layout = (INSTRUCTION_MODE == InstrModLoadStore::UINT16)  ? sfpi::DataLayout::U16
                                        : (INSTRUCTION_MODE == InstrModLoadStore::INT32) ? sfpi::DataLayout::I32
                                                                                         : LAYOUT;
    using vType = std::conditional_t<
        INSTRUCTION_MODE == InstrModLoadStore::UINT16,
        sfpi::vUInt,
        std::conditional_t<INSTRUCTION_MODE == InstrModLoadStore::INT32, sfpi::vInt, sfpi::vFloat>>;

    using Math = LogicalNotMath<vType>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, vType>>;
    const auto setup = math_setup<Math>();
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS logical NOT op type (float or Int32 by LAYOUT); SrcS holds sign-magnitude Int32. Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using LogicalNotSrcs = SrcsUnary<
    LogicalNotMath<typename SrcsLayout<LAYOUT>::value_type, LAYOUT == sfpi::DataLayout::I32 /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu
