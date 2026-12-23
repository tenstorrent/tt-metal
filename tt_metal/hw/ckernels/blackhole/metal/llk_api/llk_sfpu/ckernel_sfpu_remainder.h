// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_binary_remainder.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel {
namespace sfpu {

template <bool APPROXIMATION_MODE>
inline void init_remainder(const uint value, const uint recip) {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = Converter::as_float(value);
    sfpi::vConstFloatPrgm1 = Converter::as_float(recip);
}

// Unary uint32 remainder mirrors the tensor-tensor kernel in ckernel_sfpu_binary_remainder.h.
// The divisor is a compile-time literal, so these runtime checks fold at compile time and only take branches:
//   scalar >= 2^31 -> one conditional subtract
//   power-of-two -> bitmask
//   else (< 2^31) -> range-reduce + full helper (1/|b| hoisted). Unlike Wormhole,Blackhole's helper uses the
//   fractional_mul intrinsic, so divisor width does not change its cost. Small-b branch is not needed.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_remainder_uint32_scalar(uint scalar) {
    sfpi::vInt b = static_cast<int>(scalar);

    if (scalar >= 0x80000000u) {
        // b >= 2^31: a < 2^32 <= 2b and a % b = (a >=u b) ? a - b : a.
        // a is a signed vInt, so a < 0 means the uint32's MSB is set i.e. a >= 2^31.
        // Only a >= 2^31 can be >=u b, so low-half a keeps r = a. For low-half a and high-half b,
        // a - b overflows. Gating on `a < 0` ensures the compare only runs when both operands are in [2^31, 2^32).
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();

            sfpi::vInt r = a;
            v_if(a < 0 && sfpi::vUInt(a) >= sfpi::vUInt(b)) { r = a - b; }
            v_endif;

            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = r;
            sfpi::dst_reg++;
        }
    } else if ((scalar & (scalar - 1u)) == 0u) {
        // Power of two (non-zero: scalar == 0 is rejected by the host TT_FATAL): a % b == a & (b-1)
        sfpi::vInt mask = static_cast<int>(scalar - 1u);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = a & mask;
            sfpi::dst_reg++;
        }
    } else {
        // b < 2^31: range-reduce each a via t = (uint32)a >> 1 (< 2^31). |b| and 1/|b| depend only
        // on the divisor, so compute them once above the loop.
        sfpi::vMag b_mag = sfpi::abs(b);
        sfpi::vFloat inv_b_f = unsigned_remainder_recip(b_mag);

#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            sfpi::vInt t = sfpi::vInt(sfpi::vUInt(a) >> 1);
            sfpi::vInt rt = compute_unsigned_remainder_int32<false /* numerator_can_be_int_min */>(t, b_mag, inv_b_f);

            // Reload a from DEST instead of keeping it live across the helper
            a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            sfpi::vInt x = rt + rt + (a & 1);  // x = 2 * (t % b) + (a & 1), in [0, 2b)

            sfpi::vInt r = x;
            v_if(sfpi::vUInt(x) >= sfpi::vUInt(b)) { r = x - b; }
            v_endif;

            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = r;
            sfpi::dst_reg++;
        }
    }
}

// The last step of a row of calculate_remainder: a result of magnitude |value| is zero. `distance` is |v| - |value|.
sfpi_inline void _remainder_zero_at_divisor_(sfpi::vFloat& v, const sfpi::vFloat& distance) {
    v_if(distance == 0.0f) { v = 0.0f; }
    v_endif;
}

// One row of calculate_remainder. On return v is remainder(val, value) except for its last step
// (_remainder_zero_at_divisor_), and it is not stored yet: the next row, or the caller after the last row, finishes
// and stores it. s is |value| and recip_val is |1 / value|.
//
// The quotient val / value is computed once and truncated in place: it is kept where its exponent is 23 or more,
// set to zero where the exponent is negative, and has its fraction bits shifted out and back in between.
// Nothing follows the truncation to step the quotient down. The quotient is |val| * |1 / value|, so it is +0,
// positive, +inf or the NaN 0x7fc00000 and never has its sign bit set; truncated, it is +0, the same word, or that
// word with low mantissa bits cleared, which is never above the untruncated word in the order the float compare
// uses on Blackhole.
//
// An instruction that reads an SFPMUL/SFPADD/SFPMAD result in the very next cycle is held for one cycle; one that
// does not read it uses the cycle. So the end of the row before is interleaved with the start of this row: the
// load of val sits between |v| - s of the row before and its test, and the store of the row before behind this
// row's quotient.
// The store steps Dest to this row through ADDR_MOD_6 (dest += 2), which replaces the dst_reg++ of each row; val
// is loaded before it, from one row ahead.
template <bool FIRST_ROW>
sfpi_inline void _remainder_row_(sfpi::vFloat& v, const sfpi::vFloat& s, const sfpi::vFloat& recip_val) {
    sfpi::vFloat distance;
    if constexpr (!FIRST_ROW) {
        distance = sfpi::abs(v) - s;
    }
    sfpi::vFloat val = sfpi::dst_reg[FIRST_ROW ? 0 : 1];
    if constexpr (!FIRST_ROW) {
        _remainder_zero_at_divisor_(v, distance);
    }
    sfpi::vFloat v_abs = sfpi::abs(val);

    sfpi::vFloat quotient = v_abs * recip_val;
    if constexpr (!FIRST_ROW) {
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = v;
    }
    sfpi::vInt exp = sfpi::exexp(quotient);
    v_if(exp < 0) { quotient = 0.0f; }
    // Since fp32 has 23 mantissa bits, the LSB represents the fractional part when exp < 23.
    // We effectively round off the fractional bits to zero by right shifting using (exp - 23) and then left
    // shifting it back using (0 - (exp - 23)).
    v_elseif(exp < 23) {
        sfpi::vInt shift = exp - 23;
        quotient = sfpi::as<sfpi::vFloat>(shft((shft(sfpi::as<sfpi::vUInt>(quotient), shift)), (0 - shift)));
    }
    v_endif;

    // The magnitude gets a register of its own (the one named here, or wherever the compiler moves it): left to
    // itself the compiler computes it in the register that v has in every row, and then needs two more copies and
    // a held cycle to get the sign of value under it.
    sfpi::l_reg[sfpi::LRegs::LReg4] = v_abs - quotient * s;
    sfpi::vFloat magnitude = sfpi::l_reg[sfpi::LRegs::LReg4];

    v_if(val < 0 && magnitude != 0) { magnitude = s - magnitude; }
    v_endif;

    v_if(sfpi::vConstFloatPrgm0 < 0 && magnitude != 0) { magnitude = magnitude + sfpi::vConstFloatPrgm0; }
    v_endif;
    v = sfpi::copysgn(magnitude, sfpi::vFloat(sfpi::vConstFloatPrgm0));
    v_if(s == 0) { v = std::numeric_limits<float>::quiet_NaN(); }
    v_endif;

    constexpr auto iter = 10;
    for (int l = 0; l < iter; l++) {
        v_if(v >= s) { v = v - s; }
        v_endif;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_remainder() {
    static_assert(ITERATIONS >= 1, "calculate_remainder() handles the first row and the last store outside the loop");
    // SFPU microcode
    sfpi::vFloat s = sfpi::abs(sfpi::vConstFloatPrgm0);
    sfpi::vFloat recip_val = sfpi::abs(sfpi::vConstFloatPrgm1);

    // Rows are rotated: row d is finished and stored while row d + 1 starts, and the last row after the loop.
    sfpi::vFloat v;
    _remainder_row_<true /*FIRST_ROW*/>(v, s, recip_val);
#pragma GCC unroll 0
    for (int d = 1; d < ITERATIONS; d++) {
        _remainder_row_<false /*FIRST_ROW*/>(v, s, recip_val);
    }
    sfpi::vFloat distance = sfpi::abs(v) - s;
    _remainder_zero_at_divisor_(v, distance);
    sfpi::dst_reg[0].mode(ADDR_MOD_6) = v;
}

}  // namespace sfpu
}  // namespace ckernel
