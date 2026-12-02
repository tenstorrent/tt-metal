// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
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
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Int32 multiply math policy, shared by Dest and SrcS: the low 32 bits of a * b from 23-bit partial products.
// sfpi::fractional_mul (SFPMUL24) multiplies the low 23 bits of each operand and returns the low or the high 23 bits of
// the 46-bit product. SIGN_MAGNITUDE_FORMAT casts to 2's complement around the multiply.
template <bool SIGN_MAGNITUDE_FORMAT>
struct MulInt32Math {
    using value_type = sfpi::vInt;

    sfpi_inline static sfpi::vInt apply(sfpi::vInt a, sfpi::vInt b) {
        // Dest layout depends on how operands reached dest:
        //   UNP_DEST / Int32 L1 with 2's-comp tiles → 2's-comp Int32
        //   copy_tile Int8 + fp32_dest_acc FPU → sign-mag Int32 (SIGN_MAGNITUDE_FORMAT=true)
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
            b = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(b));
        }
        const sfpi::vUInt a_lo = sfpi::as<sfpi::vUInt>(a);
        const sfpi::vUInt b_lo = sfpi::as<sfpi::vUInt>(b);
        const sfpi::vUInt a_hi = a_lo >> 23;
        const sfpi::vUInt b_hi = b_lo >> 23;

        const sfpi::vUInt low = sfpi::fractional_mul(a_lo, b_lo, sfpi::FractionalHalf::Low);     // low(a_lo * b_lo)
        const sfpi::vUInt high = sfpi::fractional_mul(b_lo, a_lo, sfpi::FractionalHalf::High);   // high(a_lo * b_lo)
        const sfpi::vUInt cross0 = sfpi::fractional_mul(a_hi, b_lo, sfpi::FractionalHalf::Low);  // low(a_hi * b_lo)
        const sfpi::vUInt cross1 = sfpi::fractional_mul(a_lo, b_hi, sfpi::FractionalHalf::Low);  // low(a_lo * b_hi)

        // The sum is written with the shifted part first: with `low` first the compiler copies it before the add.
        sfpi::vInt result = sfpi::as<sfpi::vInt>((((high + cross0) + cross1) << 23) + low);

        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

// Math of op::MulInt32 on Dest and SrcS: I32 multiplies two's-complement Int32, SM32 sign-magnitude Int32.
template <sfpi::DataLayout LAYOUT>
struct math_for<op::MulInt32, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        MulInt32Math<LAYOUT == sfpi::DataLayout::SM32>,
        NoMath>;
};

// Int32 multiply over Dest, out = in0 * in1, index-walked. SIGN_MAGNITUDE_FORMAT: Dest holds sign-magnitude Int32.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void _mul_int32_(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    using Math = MulInt32Math<SIGN_MAGNITUDE_FORMAT>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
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

/** @brief Dest Int32 multiply op type: index-walked rows, see @ref _mul_int32_. */
template <bool SIGN_MAGNITUDE_FORMAT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<MulInt32Math<SIGN_MAGNITUDE_FORMAT>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<MulInt32Math<SIGN_MAGNITUDE_FORMAT>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>,
          2 /*ARITY*/> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        _mul_int32_<false /*APPROXIMATION_MODE*/, ITERATIONS, SIGN_MAGNITUDE_FORMAT, TILE_SHAPE>(
            dst_index_in0, dst_index_in1, dst_index_out);
    }
};

// Int32 fixed-point multiply math policy, shared by Dest and SrcS: out = sign * ((|a| * |b|) >> 23), b a Q0.23 scale.
// It keeps the middle slice of the 46-bit product, so it is not MulInt32Math followed by a shift. Exact while each
// cross product fits in 23 bits, (|a| >> 23) * (|b| & 0x7FFFFF) < 2^23 and (|a| & 0x7FFFFF) * (|b| >> 23) < 2^23, which
// holds whenever |out| < 2^23. A zero result is +0 in either encoding. Two's-complement INT32_MIN is not supported.
template <bool SIGN_MAGNITUDE_FORMAT>
struct MulInt32SmShift23Math {
    using value_type = sfpi::vInt;

    sfpi_inline static sfpi::vInt apply(sfpi::vInt a, sfpi::vInt b) {
        sfpi::vUInt a_mag;
        sfpi::vUInt b_mag;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a_mag = sfpi::abs(sfpi::as<sfpi::vSMag>(a));
            b_mag = sfpi::abs(sfpi::as<sfpi::vSMag>(b));
        } else {
            a_mag = sfpi::abs(a);
            b_mag = sfpi::abs(b);
        }
        // Bit 31 is the sign in both encodings, so this is the result sign either way.
        const sfpi::vInt sign = a ^ b;

        sfpi::vUInt acc = sfpi::fractional_mul(b_mag, a_mag, sfpi::FractionalHalf::High);  // high23(a_lo * b_lo)

        // Both cross products come before the adds: the compiler pads an add that reads the multiply
        // right before it with an SFPNOP.
        const sfpi::vUInt a_hi = a_mag >> 23;
        const sfpi::vUInt cross0 = sfpi::fractional_mul(a_hi, b_mag, sfpi::FractionalHalf::Low);  // low23(a_hi * b_lo)
        const sfpi::vUInt b_hi = b_mag >> 23;
        const sfpi::vUInt cross1 = sfpi::fractional_mul(a_mag, b_hi, sfpi::FractionalHalf::Low);  // low23(a_lo * b_hi)
        acc += cross0;
        acc += cross1;

        // Negate in two's complement as (acc ^ m) - m, m = sign ? -1 : 0. A zero magnitude stays
        // +0; setting the sign bit and casting would hand SFPCAST a -0.
        const sfpi::vInt m = sign >> 31;
        sfpi::vInt result = (sfpi::as<sfpi::vInt>(acc) ^ m) - m;

        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

// Math of op::MulInt32SmShift23 on Dest and SrcS: I32 takes two's-complement Int32, SM32 sign-magnitude Int32.
template <sfpi::DataLayout LAYOUT>
struct math_for<op::MulInt32SmShift23, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        MulInt32SmShift23Math<LAYOUT == sfpi::DataLayout::SM32>,
        NoMath>;
};

// Int32 fixed-point multiply over Dest, out = sign * ((|in0| * |in1|) >> 23), in1 the Q0.23 scale; index-walked.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void _mul_int32_sm_shift23_(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    using Math = MulInt32SmShift23Math<SIGN_MAGNITUDE_FORMAT>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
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

/** @brief Dest Int32 fixed-point multiply op type: index-walked rows, see @ref _mul_int32_sm_shift23_. */
template <bool SIGN_MAGNITUDE_FORMAT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<MulInt32SmShift23Math<SIGN_MAGNITUDE_FORMAT>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<MulInt32SmShift23Math<SIGN_MAGNITUDE_FORMAT>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>,
          2 /*ARITY*/> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        _mul_int32_sm_shift23_<false /*APPROXIMATION_MODE*/, ITERATIONS, SIGN_MAGNITUDE_FORMAT, TILE_SHAPE>(
            dst_index_in0, dst_index_in1, dst_index_out);
    }
};

}  // namespace sfpu
}  // namespace ckernel
