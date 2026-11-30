// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_instr_params.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

/**
 * @brief Int32 multiply math policy, shared by Dest and SrcS: the low 32 bits of a * b from 23-bit partial products.
 *
 * sfpi::fractional_mul (SFPMUL24) multiplies the low 23 bits of each operand and returns the low or the high 23 bits
 * of the 46-bit product.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: Operands and result are sign-magnitude; cast to 2's complement around the multiply.
 */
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

// Int32 multiply ported from the BH DISABLE_SFPLOADMACRO path.
// Uses SFPMUL24 (24-bit partial products) + shifts to produce a full 32-bit
// result.
/**
 * @brief Int32 multiply over Dest: out = in0 * in1.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: Dest holds sign-magnitude Int32.
 * @param dst_index_in0: Dest tile index of the first operand.
 * @param dst_index_in1: Dest tile index of the second operand.
 * @param dst_index_out: Dest tile index of the result.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void _mul_int32_(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    calculate_binary_operands<MulInt32Math<SIGN_MAGNITUDE_FORMAT>, ITERATIONS>(
        Operand{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)});
    if constexpr (ITERATIONS == 1) {
        // The caller's face walk moves Dest with a raw instruction the compiler does not see: without this INCRWC
        // (no increment) it reuses the row stored here as the next call's load of the same address.
        sfpi::dst_reg += 0;
    }
}

/**
 * @brief SrcS Int32 multiply op type (LAYOUT I32); Sfpi only.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: SrcS holds sign-magnitude Int32, the encoding @ref AddSrcs takes.
 */
template <sfpi::DataLayout LAYOUT, bool SIGN_MAGNITUDE_FORMAT = true, SfpuImpl IMPL = SfpuImpl::Sfpi>
using MulInt32Srcs =
    SrcsBinary<MulInt32Math<SIGN_MAGNITUDE_FORMAT>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief Int32 fixed-point multiply math policy, shared by Dest and SrcS:
 *        out = sign * ((|a| * |b|) >> 23), with b a Q0.23 requant scale.
 *
 * It keeps the middle slice of the 46-bit product, so it is not @ref MulInt32Math followed by a shift.
 * Exact while at most one operand reaches 2^23 and each cross product below fits in 23 bits, which
 * holds whenever |out| < 2^23:
 *   (|a| >> 23) * (|b| & 0x7FFFFF) < 2^23  and  (|a| & 0x7FFFFF) * (|b| >> 23) < 2^23.
 * A zero result is +0 in either encoding. Two's-complement INT32_MIN has no 31-bit magnitude and
 * is not supported.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: Operands and result are sign-magnitude.
 */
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

/**
 * @brief Int32 fixed-point multiply over Dest: out = sign * ((|in0| * |in1|) >> 23), see @ref MulInt32SmShift23Math.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: Dest holds sign-magnitude Int32.
 * @param dst_index_in0: Dest tile index of the first operand.
 * @param dst_index_in1: Dest tile index of the second operand, the Q0.23 scale.
 * @param dst_index_out: Dest tile index of the result.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void _mul_int32_sm_shift23_(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    calculate_binary_operands<MulInt32SmShift23Math<SIGN_MAGNITUDE_FORMAT>, ITERATIONS>(
        Operand{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)});
    if constexpr (ITERATIONS == 1) {
        // The caller's face walk moves Dest with a raw instruction the compiler does not see: without this INCRWC
        // (no increment) it reuses the row stored here as the next call's load of the same address.
        sfpi::dst_reg += 0;
    }
}

/**
 * @brief SrcS Int32 fixed-point multiply op type (LAYOUT I32); Sfpi only.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: SrcS holds sign-magnitude Int32, the encoding @ref AddSrcs takes.
 */
template <sfpi::DataLayout LAYOUT, bool SIGN_MAGNITUDE_FORMAT = true, SfpuImpl IMPL = SfpuImpl::Sfpi>
using MulInt32SmShift23Srcs = SrcsBinary<
    MulInt32SmShift23Math<SIGN_MAGNITUDE_FORMAT>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
