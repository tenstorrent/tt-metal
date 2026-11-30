// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

enum class BinaryBitwiseOp : std::uint8_t {
    AND = 0,
    OR = 1,
    XOR = 2,
};

// ADDR_MOD_6 advances Dest by one SFPU pass; the store in calculate_sfpu_binary_bitwise walks Dest
// through it. Run by binary_bitwise_tile_init.
inline void binary_bitwise_init() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = ckernel::math::SFP_ROWS},
    }
        .set(ADDR_MOD_6);
}

/**
 * @brief Bitwise AND, OR or XOR math policy (two tiles), shared by Dest and SrcS.
 *
 * @tparam VALUE: sfpi::vInt for the I32 layout, sfpi::vUInt for U16.
 * @tparam SIGN_MAGNITUDE_FORMAT: Operands and result are sign-magnitude; cast to 2's complement around the bitwise
 *         op. Int32 only.
 */
template <BinaryBitwiseOp BITWISE_OP, typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct BinaryBitwiseMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;
    sfpi_inline static VALUE apply(VALUE a, VALUE b) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
            b = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(b));
        }
        VALUE result;
        if constexpr (BITWISE_OP == BinaryBitwiseOp::AND) {
            result = a & b;
        } else if constexpr (BITWISE_OP == BinaryBitwiseOp::OR) {
            result = a | b;
        } else {
            result = a ^ b;
        }
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

template <
    bool APPROXIMATION_MODE,
    BinaryBitwiseOp BITWISE_OP,
    InstrModLoadStore INSTRUCTION_MODE = InstrModLoadStore::INT32,
    int ITERATIONS = 8>
inline void calculate_sfpu_binary_bitwise(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    // Bitwise AND/OR/XOR of two integer operands. `a & b` / `a | b` / `a ^ b` lower to the same
    // single SFPAND/SFPOR/SFPXOR the raw path used (no constant materialization), while the loads,
    // store and dst walk are left to the compiler.
    constexpr sfpi::DataLayout layout =
        (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    using vType = std::conditional_t<layout == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;

    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;

    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, vType>>;
    // The store advances Dest to the next pass through ADDR_MOD_6 (binary_bitwise_init).
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, vType, ADDR_MOD_6>>;
    const Input in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
    const Input in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
    const Output out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<BinaryBitwiseMath<BITWISE_OP, vType>, 1 /*ITERATIONS*/>(in0, in1, out);
    }
}

/** @brief SrcS Int32 bitwise AND, OR or XOR (two tiles) op type; SrcS holds sign-magnitude Int32. Sfpi only. */
template <BinaryBitwiseOp BITWISE_OP, sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using BinaryBitwiseSrcs = SrcsBinary<
    BinaryBitwiseMath<BITWISE_OP, sfpi::vInt, true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
