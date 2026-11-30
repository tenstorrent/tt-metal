// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

/**
 * @brief Integer reverse-subtract math policy (two tiles), in two's complement: out = b - a; shared by Dest and SrcS.
 *
 * @tparam VALUE: sfpi::vInt for the I32 layout, sfpi::vUInt for U16.
 * @tparam SIGN_MAGNITUDE_FORMAT: Operands and result are sign-magnitude; cast to 2's complement around the subtract.
 *         Int32 only.
 */
template <typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct RsubIntMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;
    sfpi_inline static VALUE apply(VALUE a, VALUE b) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
            b = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(b));
        }
        VALUE result = b - a;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

template <bool APPROXIMATION_MODE, InstrModLoadStore INSTRUCTION_MODE, int ITERATIONS>
inline void calculate_rsub_int(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    // Reverse subtract in 2's complement: out = in1 - in0 (B - A). `b - a` lowers to the same single
    // SFPIADD (2's-complement of A) the raw path used, but leaves the loads/store and dst walk to the
    // compiler. Pick the DataLayout whose load/store format byte matches the original
    // InstrModLoadStore (UINT16->U16, INT32/2S_COMP->I32; on Blackhole INT32_2S_COMP is raw int32).
    constexpr sfpi::DataLayout layout =
        (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    using vType = std::conditional_t<layout == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;

    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;

    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, vType>>;
    const Operand in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
    const Operand in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
    const Operand out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<RsubIntMath<vType>, 1 /*ITERATIONS*/>(in0, in1, out);
        sfpi::dst_reg++;
    }
}

/** @brief SrcS Int32 reverse-subtract (two tiles) op type; SrcS holds sign-magnitude Int32. Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using RsubIntSrcs = SrcsBinary<
    RsubIntMath<sfpi::vInt, true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief Int32 reverse subtract from a scalar math policy, in two's complement: out = scalar - x; Dest and SrcS.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: The operand and the result are sign-magnitude; cast to 2's complement around the
 *         subtract. The scalar stays 2's complement.
 */
template <bool SIGN_MAGNITUDE_FORMAT = false>
struct RsubScalarIntMath {
    using value_type = sfpi::vInt;

    // The scalar, kept in a register across the rows.
    struct Setup {
        sfpi::vInt s;
    };

    // scalar: int32 scalar encoded as uint32.
    sfpi_inline static Setup setup(const std::uint32_t scalar) { return {static_cast<int>(scalar)}; }

    sfpi_inline static sfpi::vInt apply(const Setup& setup, sfpi::vInt a) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
        }
        sfpi::vInt result = setup.s - a;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_rsub_scalar_int32(std::uint32_t scalar) {
    // out = scalar - dst. The scalar is materialized into a vInt once before the loop (as the raw
    // _sfpu_load_imm32_ path also did), and `s - a` lowers to the same single SFPIADD (2's-complement
    // of dst) per iteration, leaving the load/store and dst walk to the compiler.
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    const auto setup = math_setup<RsubScalarIntMath<>>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<RsubScalarIntMath<>, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/**
 * @brief SrcS Int32 reverse subtract from a scalar op type, run(num_tiles, scalar) with a 2's complement scalar; SrcS
 *        holds sign-magnitude Int32. Sfpi only.
 */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using RsubScalarIntSrcs = SrcsUnary<
    RsubScalarIntMath<true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu
