// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_instr_params.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Int32 comparison math policy (signed), out = (in0 OP in1) ? 1 : 0. lt/gt/le/ge reduce to LT with an operand swap
// and/or inversion; ne tests in0 ^ in1 != 0 and eq inverts it.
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

// Int32 binary comparison (signed), ported from BH. The relational ops reduce to LT(X, Y) with
// optional operand swap and result inversion; eq/ne test X ^ Y against zero:
//   lt(A,B) = LT(A,B)           gt(A,B) = LT(B,A)
//   ge(A,B) = NOT LT(A,B)       le(A,B) = NOT LT(B,A)
//   ne(A,B) = (A ^ B) != 0      eq(A,B) = NOT ne(A,B)
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    SfpuType RELATIONAL_OP,
    bool SIGN_MAGNITUDE_FORMAT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_binary_comp_int32(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        RELATIONAL_OP == SfpuType::lt || RELATIONAL_OP == SfpuType::gt || RELATIONAL_OP == SfpuType::le ||
            RELATIONAL_OP == SfpuType::ge || RELATIONAL_OP == SfpuType::eq || RELATIONAL_OP == SfpuType::ne,
        "Supported operation types: lt, gt, le, ge, eq, ne");

    constexpr bool is_equality = (RELATIONAL_OP == SfpuType::eq || RELATIONAL_OP == SfpuType::ne);
    constexpr bool swap_operands = (RELATIONAL_OP == SfpuType::gt || RELATIONAL_OP == SfpuType::le);
    constexpr bool invert_result =
        (RELATIONAL_OP == SfpuType::le || RELATIONAL_OP == SfpuType::ge || RELATIONAL_OP == SfpuType::eq);

    if constexpr (invert_result || is_equality) {
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_USHORT, 0x01);
    }

    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(TILE_SHAPE);
    const std::uint32_t idx_x = (swap_operands ? dst_index_in1 : dst_index_in0) * tile_stride;
    const std::uint32_t idx_y = (swap_operands ? dst_index_in0 : dst_index_in1) * tile_stride;
    const std::uint32_t out_offset = dst_index_out * tile_stride;

    for (int d = 0; d < ITERATIONS; d++) {
        TT_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0, idx_x + (d << 1));
        TT_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0, idx_y + (d << 1));

        if constexpr (is_equality) {
            if constexpr (SIGN_MAGNITUDE_FORMAT) {
                // Compare in two's complement so sign-magnitude -0 equals +0.
                TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
                TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
            }
            TTI_SFPXOR(p_sfpu::LREG0, p_sfpu::LREG1);  // X ^ Y: zero exactly where X == Y
            // Fold bit 31 down so a sign-only difference is nonzero under a sign-magnitude zero test too.
            TTI_SFPMOV(p_sfpu::LREG1, p_sfpu::LREG2, 0);
            TTI_SFPSHFT((-1) & 0xfff, p_sfpu::LREG2, p_sfpu::LREG2, 1);
            TTI_SFPOR(p_sfpu::LREG2, p_sfpu::LREG1);
            TTI_SFPSETCC(0, p_sfpu::LREG1, sfpi::SFPSETCC_MOD1_LREG_NE0);
            TTI_SFPMOV(p_sfpu::LREG7, p_sfpu::LREG1, 0);  // ne: 1 where X != Y, the zero lanes stay 0
            TTI_SFPENCC(0, 0);

            // eq inverts; 0 and 1 read the same in both encodings, so no cast back.
            if constexpr (invert_result) {
                TTI_SFPXOR(p_sfpu::LREG7, p_sfpu::LREG1);
            }
        } else if constexpr (SIGN_MAGNITUDE_FORMAT) {
            TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
            TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);

            // LT(X,Y): sign(X - Y); no overflow for Int8-promoted [-127,127] range.
            TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, 6);
            TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG1, p_sfpu::LREG1, 1);

            if constexpr (invert_result) {
                TTI_SFPXOR(p_sfpu::LREG7, p_sfpu::LREG1);
            }

            TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);
        } else {
            TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG2, 0);
            TTI_SFPMOV(p_sfpu::LREG1, p_sfpu::LREG3, 0);
            TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG2, p_sfpu::LREG2, 1);
            TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG3, p_sfpu::LREG3, 1);

            TTI_SFPXOR(p_sfpu::LREG2, p_sfpu::LREG3);

            // Same-sign path: subtract and extract sign bit.
            TTI_SFPSETCC(0, p_sfpu::LREG3, sfpi::SFPSETCC_MOD1_LREG_EQ0);
            TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, 6);
            TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG1, p_sfpu::LREG1, 1);

            // Different-sign path: result = sign bit of X.
            TTI_SFPCOMPC;
            TTI_SFPMOV(p_sfpu::LREG2, p_sfpu::LREG1, 0);
            TTI_SFPENCC(0, 0);

            if constexpr (invert_result) {
                TTI_SFPXOR(p_sfpu::LREG7, p_sfpu::LREG1);
            }
        }

        TT_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0, out_offset + (d << 1));
    }
}

/** @brief Dest Int32 comparison op type: index-walked rows. */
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
        row_loop(dst_index_in0, dst_index_in1, dst_index_out);
    }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop(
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
            // The caller's face walk moves Dest with a raw instruction the compiler does not see: without this
            // INCRWC (no increment) it reuses the row stored here as the next call's load of the same address.
            sfpi::dst_reg += 0;
        }
    }
};

}  // namespace sfpu
}  // namespace ckernel
