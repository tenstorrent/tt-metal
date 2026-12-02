// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_instr_params.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Int32 comparison math policy (signed), out = (in0 OP in1) ? 1 : 0, shared by Dest and SrcS. The relational ops
// reduce to LT(X, Y) with an operand swap (gt, le) and a result inversion (le, ge); ne tests X ^ Y, eq inverts it.
template <SfpuType RELATIONAL_OP, bool SIGN_MAGNITUDE_FORMAT>
struct BinaryCompIntMath {
    static_assert(
        RELATIONAL_OP == SfpuType::lt || RELATIONAL_OP == SfpuType::gt || RELATIONAL_OP == SfpuType::le ||
            RELATIONAL_OP == SfpuType::ge || RELATIONAL_OP == SfpuType::eq || RELATIONAL_OP == SfpuType::ne,
        "Supported operation types: lt, gt, le, ge, eq, ne");

    using value_type = sfpi::vInt;

    static constexpr bool is_equality = (RELATIONAL_OP == SfpuType::eq || RELATIONAL_OP == SfpuType::ne);
    static constexpr bool swap_operands = (RELATIONAL_OP == SfpuType::gt || RELATIONAL_OP == SfpuType::le);
    static constexpr bool invert_result =
        (RELATIONAL_OP == SfpuType::le || RELATIONAL_OP == SfpuType::ge || RELATIONAL_OP == SfpuType::eq);

    // The constant 1 that eq / ne and the inversion use, kept in a register across the rows; unset for lt and gt.
    struct Setup {
        sfpi::vInt one;
    };

    sfpi_inline static Setup setup() {
        if constexpr (invert_result || is_equality) {
            return {sfpi::vInt(static_cast<std::uint16_t>(0x01))};
        } else {
            return {};
        }
    }

    sfpi_inline static sfpi::vInt apply([[maybe_unused]] const Setup& setup, sfpi::vInt in0, sfpi::vInt in1) {
        sfpi::vInt x = swap_operands ? in1 : in0;
        sfpi::vInt y = swap_operands ? in0 : in1;

        if constexpr (is_equality) {
            if constexpr (SIGN_MAGNITUDE_FORMAT) {
                // Compare in two's complement so sign-magnitude -0 equals +0.
                x = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(x));
                y = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(y));
            }
            y ^= x;  // X ^ Y: zero exactly where X == Y
            // Fold bit 31 down so a sign-only difference is nonzero under a sign-magnitude zero test too.
            y |= sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(y) >> 1);
            v_if(y != 0) { y = setup.one; }  // ne: 1 where X != Y, the zero lanes stay 0
            v_endif;

            // eq inverts; 0 and 1 read the same in both encodings, so no cast back.
            if constexpr (invert_result) {
                y ^= setup.one;
            }
            return y;
        } else if constexpr (SIGN_MAGNITUDE_FORMAT) {
            x = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(x));
            y = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(y));

            // LT(X,Y): sign(X - Y); no overflow for Int8-promoted [-127,127] range.
            y = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x - y) >> 31);

            if constexpr (invert_result) {
                y ^= setup.one;
            }

            return sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(y));
        } else {
            sfpi::vUInt sign_x = sfpi::as<sfpi::vUInt>(x) >> 31;
            sfpi::vUInt sign_y = sfpi::as<sfpi::vUInt>(y) >> 31;

            sign_y ^= sign_x;

            // Same-sign path: subtract and extract sign bit.
            v_if(sign_y == 0) { y = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x - y) >> 31); }
            // Different-sign path: result = sign bit of X.
            v_else { y = sfpi::as<sfpi::vInt>(sign_x); }
            v_endif;

            if constexpr (invert_result) {
                y ^= setup.one;
            }
            return y;
        }
    }
};

/** @brief Math of op::BinaryCompInt on Dest and SrcS: I32 (two's complement) and SM32 (sign-magnitude). */
template <SfpuType RELATIONAL_OP, sfpi::DataLayout LAYOUT>
struct math_for<op::BinaryCompInt<RELATIONAL_OP>, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        BinaryCompIntMath<RELATIONAL_OP, LAYOUT == sfpi::DataLayout::SM32>,
        NoMath>;
};

// Int32 comparison over two Dest tiles into a tile of 1 / 0; SIGN_MAGNITUDE_FORMAT: Dest holds sign-magnitude Int32.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    SfpuType RELATIONAL_OP,
    bool SIGN_MAGNITUDE_FORMAT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_binary_comp_int32(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    using Math = BinaryCompIntMath<RELATIONAL_OP, SIGN_MAGNITUDE_FORMAT>;
    calculate_operands<Math, ITERATIONS>(
        math_setup<Math>(),
        Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)});
    if constexpr (ITERATIONS == 1) {
        // The caller's face walk moves Dest with a raw instruction the compiler does not see: without this INCRWC
        // (no increment) it reuses the row stored here as the next call's load of the same address.
        sfpi::dst_reg += 0;
    }
}

/** @brief Dest Int32 comparison op type: index-walked rows, see calculate_binary_comp_int32. */
template <SfpuType RELATIONAL_OP, bool SIGN_MAGNITUDE_FORMAT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<
    BinaryCompIntMath<RELATIONAL_OP, SIGN_MAGNITUDE_FORMAT>,
    sfpi::DataLayout::I32,
    ITERATIONS,
    TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<
              BinaryCompIntMath<RELATIONAL_OP, SIGN_MAGNITUDE_FORMAT>,
              sfpi::DataLayout::I32,
              ITERATIONS,
              TILE_SHAPE>,
          2 /*ARITY*/> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;
    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        calculate_binary_comp_int32<
            false /*APPROXIMATION_MODE*/,
            ITERATIONS,
            RELATIONAL_OP,
            SIGN_MAGNITUDE_FORMAT,
            TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out);
    }
};

}  // namespace sfpu
}  // namespace ckernel
