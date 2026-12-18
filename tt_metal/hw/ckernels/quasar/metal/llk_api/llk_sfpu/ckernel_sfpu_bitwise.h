// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_ops.h"

namespace ckernel {
namespace sfpu {

template <UnaryBitwiseOp BITWISE_OP, typename Vec>
inline Vec compute_unary_bitwise(Vec v, Vec scalar) {
    if constexpr (BITWISE_OP == UnaryBitwiseOp::AND) {
        return v & scalar;
    } else if constexpr (BITWISE_OP == UnaryBitwiseOp::OR) {
        return v | scalar;
    } else {
        static_assert(BITWISE_OP == UnaryBitwiseOp::XOR, "Unsupported bitwise op");
        return v ^ scalar;
    }
}

// ADDR_MOD_6 advances Dest by one SFPU pass; the store in calculate_sfpu_unary_bitwise walks Dest
// through it. Run by the bare unary init for bitwise_and / or / xor (bitwise_*_tile_init).
inline void bitwise_init() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = math::SFP_ROWS},
    }
        .set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
}

inline void bitwise_and_init() { bitwise_init(); }

inline void bitwise_or_init() { bitwise_init(); }

inline void bitwise_xor_init() { bitwise_init(); }

/** @brief Bitwise AND, OR or XOR with a scalar math policy on vInt or vUInt; sign-magnitude Int32 is cast around it. */
template <UnaryBitwiseOp BITWISE_OP, typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct UnaryBitwiseMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;

    // The scalar broadcast to every lane, kept in a register across the rows.
    struct Setup {
        VALUE scalar;
    };

    // value: the scalar's bits. The bitwise op is per lane, so the broadcast has the type of the loaded value.
    sfpi_inline static Setup setup(const std::uint32_t value) {
        if constexpr (std::is_same_v<VALUE, sfpi::vUInt>) {
            return {static_cast<unsigned>(value)};
        } else {
            return {static_cast<int>(value)};
        }
    }

    sfpi_inline static VALUE apply(const Setup& setup, VALUE v) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            v = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(v));
        }
        VALUE result = compute_unary_bitwise<BITWISE_OP>(v, setup.scalar);
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

/** @brief Math of op::UnaryBitwise on Dest and SrcS: I32 (two's complement), SM32 (sign-magnitude) and U16. */
template <UnaryBitwiseOp BITWISE_OP, sfpi::DataLayout LAYOUT>
struct math_for<op::UnaryBitwise<BITWISE_OP>, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        UnaryBitwiseMath<BITWISE_OP, sfpi::vInt, LAYOUT == sfpi::DataLayout::SM32>,
        std::conditional_t<LAYOUT == sfpi::DataLayout::U16, UnaryBitwiseMath<BITWISE_OP, sfpi::vUInt>, NoMath>>;
};

template <
    bool APPROXIMATION_MODE,
    UnaryBitwiseOp BITWISE_OP,
    DataFormat DATA_FORMAT = DataFormat::Int32,
    int ITERATIONS = 8>
inline void calculate_sfpu_unary_bitwise(const uint value) {
    // Quasar has no UInt32 data format, so only Int32 and UInt16 remain.
    static_assert(
        DATA_FORMAT == DataFormat::Int32 || DATA_FORMAT == DataFormat::UInt16,
        "Unsupported data format for bitwise operation. Supported data formats are: Int32, UInt16");
    if constexpr (DATA_FORMAT == DataFormat::UInt16) {
        // Bitwise op is per-lane (v & scalar), so `scalar` must be a vector broadcast of `value`
        // whose type matches the loaded `v` (vUInt for the U16 layout).
        const sfpi::vUInt scalar = static_cast<unsigned>(value);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vUInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>();
            // The store advances Dest to the next pass through ADDR_MOD_6 (bitwise_init).
            sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>(ADDR_MOD_6) = compute_unary_bitwise<BITWISE_OP>(v, scalar);
        }
    } else {
        // I32 layout loads vInt, so `scalar` must be vInt to match `v`.
        const sfpi::vInt scalar = static_cast<int>(value);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            // As above: the store advances Dest through ADDR_MOD_6.
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = compute_unary_bitwise<BITWISE_OP>(v, scalar);
        }
    }
}

/** @brief Dest bitwise-with-scalar op type for two's-complement Int32 and UInt16: an ADDR_MOD_6 store walks Dest. */
template <
    UnaryBitwiseOp BITWISE_OP,
    typename VALUE,
    sfpi::DataLayout LAYOUT,
    int ITERATIONS,
    trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<UnaryBitwiseMath<BITWISE_OP, VALUE, false /*SIGN_MAGNITUDE_FORMAT*/>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<
              UnaryBitwiseMath<BITWISE_OP, VALUE, false /*SIGN_MAGNITUDE_FORMAT*/>,
              LAYOUT,
              ITERATIONS,
              TILE_SHAPE>,
          1 /*ARITY*/> {
    static_assert(
        std::is_same_v<VALUE, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;
    static void init_op() { bitwise_init(); }
    static void calculate(const std::uint32_t value) {
        // U16 tiles load and store as U16, tiles of every other layout as I32.
        constexpr sfpi::DataLayout layout =
            (LAYOUT == sfpi::DataLayout::U16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
        using vType = std::conditional_t<layout == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;
        using Math = UnaryBitwiseMath<BITWISE_OP, vType>;
        using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, vType>>;
        // The store advances Dest to the next pass through ADDR_MOD_6 (bitwise_init).
        using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, vType, ADDR_MOD_6>>;
        const auto setup = math_setup<Math>(value);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Output{}, Input{});
        }
    }
};

}  // namespace sfpu
}  // namespace ckernel
