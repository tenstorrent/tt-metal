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
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

enum class UnaryBitwiseOp : std::uint8_t {
    AND = 0,
    OR = 1,
    XOR = 2,
};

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

/**
 * @brief Bitwise AND, OR or XOR with a scalar math policy, shared by Dest and SrcS.
 *
 * @tparam VALUE: sfpi::vInt for the I32 layout, sfpi::vUInt for U16.
 * @tparam SIGN_MAGNITUDE_FORMAT: The operand and the result are sign-magnitude; cast to 2's complement around the
 *         bitwise op. The scalar stays 2's complement. Int32 only.
 */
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

template <
    bool APPROXIMATION_MODE,
    UnaryBitwiseOp BITWISE_OP,
    DataFormat DATA_FORMAT = DataFormat::Int32,
    int ITERATIONS = 8>
inline void calculate_sfpu_unary_bitwise(const std::uint32_t value) {
    // Quasar has no UInt32 data format, so only Int32 and UInt16 remain.
    static_assert(
        DATA_FORMAT == DataFormat::Int32 || DATA_FORMAT == DataFormat::UInt16,
        "Unsupported data format for bitwise operation. Supported data formats are: Int32, UInt16");
    // The U16 layout loads vUInt, the I32 layout vInt.
    constexpr sfpi::DataLayout layout =
        (DATA_FORMAT == DataFormat::UInt16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    using vType = std::conditional_t<layout == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;
    using Math = UnaryBitwiseMath<BITWISE_OP, vType>;
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, vType>>;
    // The store advances Dest to the next pass through ADDR_MOD_6 (bitwise_init).
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, vType, ADDR_MOD_6>>;
    const auto setup = math_setup<Math>(value);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Input{}, Output{});
    }
}

/**
 * @brief SrcS Int32 bitwise AND, OR or XOR with a scalar op type, run(num_tiles, value) with the scalar's 2's
 *        complement bits; SrcS holds sign-magnitude Int32. Sfpi only.
 */
template <UnaryBitwiseOp BITWISE_OP, sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using UnaryBitwiseSrcs = SrcsUnary<
    UnaryBitwiseMath<BITWISE_OP, sfpi::vInt, true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
