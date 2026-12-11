// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

inline void logical_not_unary_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// Logical NOT math: out = (x == 0) ? 1 : 0 in the type of x. SIGN_MAGNITUDE_FORMAT casts to 2's complement first.
template <typename VALUE, bool SIGN_MAGNITUDE_FORMAT = false>
struct LogicalNotMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;
    static constexpr int arity = 1;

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

// Math of op::LogicalNot on Dest and SrcS: float layouts, I32 (two's complement), SM32 (sign-magnitude) and U16.
template <sfpi::DataLayout LAYOUT>
struct math_for<op::LogicalNot, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        LogicalNotMath<sfpi::vInt, LAYOUT == sfpi::DataLayout::SM32>,
        std::conditional_t<
            LAYOUT == sfpi::DataLayout::U16,
            LogicalNotMath<sfpi::vUInt>,
            std::conditional_t<
                std::is_same_v<layout_value_t<LAYOUT>, sfpi::vFloat>,
                LogicalNotMath<sfpi::vFloat>,
                NoMath>>>;
};

// Logical NOT of a Dest span in place: float, Int32 or UInt16 by INSTRUCTION_MODE. Own loop: it is not unrolled.
// LAYOUT: the layout of a float tile.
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
        calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief Dest logical NOT op type: the loop that is not unrolled, see @ref calculate_logical_not. */
template <typename VALUE, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<LogicalNotMath<VALUE>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<LogicalNotMath<VALUE>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<VALUE, layout_value_t<LAYOUT>> && LAYOUT != sfpi::DataLayout::U8,
        "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate() {
        constexpr InstrModLoadStore instruction_mode =
            LAYOUT == sfpi::DataLayout::U16
                ? InstrModLoadStore::UINT16
                : (LAYOUT == sfpi::DataLayout::I32 ? InstrModLoadStore::INT32 : InstrModLoadStore::DEFAULT);
        calculate_logical_not<false /*APPROXIMATION_MODE*/, instruction_mode, ITERATIONS, LAYOUT>();
    }
};

}  // namespace ckernel::sfpu
