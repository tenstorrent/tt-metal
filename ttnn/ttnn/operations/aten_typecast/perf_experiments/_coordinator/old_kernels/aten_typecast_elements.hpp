// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// aten_typecast — custom DEST-only eltwise-chain elements for the Refinement 2 and 4 recipes.
//
// Each element derives compute_kernel_lib::UnaryOp<Derived, Slot> (chain.inl, "CRTP bases"), so it composes inside one
// eltwise_chain call between CopyTile and PackTile (and after Typecast for the float -> narrow-int recipes): the chain
// owns the DEST groups, the CB lifecycle, the unpack / pack reconfig and the per-element init emission.
//
// Why custom SFPU code instead of an existing LLK API (helper-first policy):
//   - WrapInt: two's-complement narrowing. api/compute/eltwise_unary/{shift,bitwise}.h express it only as 2-3 chain
//     elements (left_shift + right_shift, or and + xor + sub), i.e. 2-3 SFPU passes over each tile; WrapInt is one pass
//     of 1-3 integer ops (and [, xor, sub]) per row. Pure integer ops, valid on every arch (no arithmetic right shift,
//     which only Blackhole's SFPU has).
//   - NonzeroFloat: torch's `x != 0` is True for NaN and False for -0.0. Nez<> / nez_tile is a float compare whose
//     NaN / -0.0 behavior is not that contract (op_design.md rejects it); this element tests the magnitude BITS as an
//     integer. It also writes Float32 1.0 / 0.0 (exact in the Float16_b holder of bool).
//   - NonzeroInt: nez_tile_int32 writes integer 1 / 0, which would need an extra i2f pass to become the bool holder's
//     1.0; this element writes Float32 1.0 / 0.0 directly from the integer test.
//   - E4m3 (Refinement 4): no LLK API rounds to the float8_e4m3fn grid (typecast.h has no Float8 target; the packer's
//     Fp8 formats are not e4m3fn and not torch's rounding). This element is torch's RNE on the fp32 bits, integer
//     arithmetic only, and keeps the result as fp32 so the bfloat16 holder's Float16_b pack is exact.
//
// Load / store formats are explicit: integer DEST values (raw Int32 bits from UnpackToDestFp32, or Typecast<*, Int32>
// output) are read and written as I32 (two's complement); float DEST values (fp32 DEST) are read and written as F32.

#include <cstdint>

#include "api/compute/common_globals.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {

// v -> the low Bits of v as a two's-complement Bits-bit integer, sign-extended (Signed) or zero-extended.
//   unsigned: v & (2^Bits - 1)
//   signed:   ((v & (2^Bits - 1)) ^ 2^(Bits-1)) - 2^(Bits-1)   (== (v << (32-Bits)) >>arith (32-Bits))
template <uint32_t Bits, bool Signed, int ITERATIONS = 8>
inline void calculate_aten_typecast_wrap_int() {
    static_assert(Bits >= 1 && Bits < 32, "WrapInt: Bits must be in [1, 31]");
    const sfpi::vInt low_mask = static_cast<int>((1u << Bits) - 1u);
    const sfpi::vInt sign_bit = static_cast<int>(1u << (Bits - 1u));
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        v = v & low_mask;
        if constexpr (Signed) {
            v = (v ^ sign_bit) - sign_bit;
        }
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = v;
        sfpi::dst_reg++;
    }
}

// float -> bool: ((bits & 0x7FFFFFFF) != 0) ? 1.0f : 0.0f, an integer test on the magnitude bits of the fp32 DEST value
// (NaN -> 1, +-inf -> 1, +-0.0 -> 0, subnormals -> 1).
template <int ITERATIONS = 8>
inline void calculate_aten_typecast_nonzero_float() {
    const sfpi::vInt magnitude_mask = 0x7FFFFFFF;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat x = sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>();
        const sfpi::vInt magnitude = sfpi::as<sfpi::vInt>(x) & magnitude_mask;
        sfpi::vFloat result = 0.0f;
        v_if(magnitude != 0) { result = 1.0f; }
        v_endif;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>() = result;
        sfpi::dst_reg++;
    }
}

// integer -> bool: (v != 0) ? 1.0f : 0.0f on the Int32 DEST value, written as fp32.
template <int ITERATIONS = 8>
inline void calculate_aten_typecast_nonzero_int() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::vFloat result = 0.0f;
        v_if(v != 0) { result = 1.0f; }
        v_endif;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>() = result;
        sfpi::dst_reg++;
    }
}

// f32 -> the float8_e4m3fn grid, round to nearest even, held as fp32 (torch's fp8e4m3fn_from_fp32_value). The result
// has at most 4 significant bits and a binade in [2^-9, 2^8], so the Float16_b pack of it is exact.
//
// Integer arithmetic on the magnitude bits a (x with its sign bit cleared) only: no float add, whose rounding depends
// on the SFPU adder mode and drops sticky bits. Rounding a at bit position p keeps the bits above p, to nearest even:
//     a = (a + (2^(p-1) - 1) + odd) >> p << p,   odd = bit p of the significand (implicit one included)
// with p the number of fp32 mantissa bits the float8 grid drops at a's binade (e = a >> 23, the biased exponent):
//   - normals (|x| >= 2^-6, e >= 121) keep 3 mantissa bits: p = 20 (the carry into the exponent is the binade step);
//   - the subnormal grid (multiples of 2^-9) keeps e - 118 bits in [2^-9, 2^-6): p = 141 - e in 21..23. At p = 23
//     the odd bit is the implicit one, so (a | 0x800000) supplies it;
//   - in (2^-10, 2^-9) (e = 117, p = 24) the same formula gives 2^-9: the round-up carries into the exponent, and
//     odd = bit 24 of a = 0 (bit 1 of e = 117). Rounding down there would leave exponent bits behind, but that only
//     happens at |x| <= 2^-10, which gives 0 directly (2^-10 is a tie, to even 0), as do the smaller binades (p > 24,
//     whatever the out-of-range shifts give);
//   - |x| > 464 (bits 0x43E80000) gives NaN, as torch (it rounds to 480 or beyond, which float8_e4m3fn lacks; inf
//     and NaN inputs too). 464 itself is a tie and goes to the even 448.
// The sign is reattached last, so a negative underflow gives -0.0 (torch too).
//
// Cost: the SFPU runs every predicated path, so the element is one straight line. The register shift amount is kept
// negated (np = -p): SFPSHFT shifts right by a negative amount, and sfpi's `>>` would negate it on every use.
template <int ITERATIONS = 8>
inline void calculate_aten_typecast_e4m3() {
    constexpr int kNormalDrop = 20;          // fp32 mantissa bits below float8's 3
    constexpr int kSubnormalDropBase = 141;  // p = 141 - e below 2^-6 (e <= 120): the grid step 2^-9
    constexpr int kTwoPowMinus10 = 0x3A800000;
    constexpr int kTie464 = 0x43E80000;  // the largest magnitude that rounds to a finite float8 (448)
    constexpr int kQuietNaN = 0x7FC00000;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat x = sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>();
        const sfpi::vUInt a = sfpi::as<sfpi::vUInt>(sfpi::setsgn(x, 0));

        // np = -p = max(e - 141, -20)
        sfpi::vInt np = sfpi::as<sfpi::vInt>(a >> 23) - kSubnormalDropBase;
        v_if(np > -kNormalDrop) { np = -kNormalDrop; }
        v_endif;
        const sfpi::vUInt right_by_p = sfpi::as<sfpi::vUInt>(np);  // a left shift by a negative amount
        const sfpi::vUInt p = sfpi::as<sfpi::vUInt>(-np);

        const sfpi::vUInt odd = ((a | 0x800000u) << right_by_p) & 1u;
        const sfpi::vUInt half_minus_one = (sfpi::vUInt(1) << (p - 1)) - 1;
        sfpi::vUInt r = a + half_minus_one + odd;
        r = (r << right_by_p) << p;

        sfpi::vInt result = sfpi::as<sfpi::vInt>(r);
        const sfpi::vInt ai = sfpi::as<sfpi::vInt>(a);
        v_if(ai <= kTwoPowMinus10) { result = 0; }
        v_elseif(ai > kTie464) { result = kQuietNaN; }
        v_endif;

        sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>() = sfpi::copysgn(sfpi::as<sfpi::vFloat>(result), x);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace aten_typecast {

using compute_kernel_lib::Dst;
using compute_kernel_lib::to_u32;
using compute_kernel_lib::UnaryOp;

// Int32 -> Int32 two's-complement narrowing to a Bits-bit integer (wrap16: <16, true>, wrap8: <8, true>,
// wrapu8: <8, false>).
template <uint32_t Bits, bool Signed, Dst Slot = Dst::D0>
struct WrapInt : UnaryOp<WrapInt<Bits, Signed, Slot>, Slot> {
    static ALWI void init() { MATH(SFPU_UNARY_INIT(unused)); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_typecast_wrap_int,
            (Bits, Signed, 8),
            to_u32(Slot) + slot_offset,
            VectorMode::RC));
    }
};

// fp32 DEST -> fp32 1.0 / 0.0 by torch's bool rule (nonzero_f).
template <Dst Slot = Dst::D0>
struct NonzeroFloat : UnaryOp<NonzeroFloat<Slot>, Slot> {
    static ALWI void init() { MATH(SFPU_UNARY_INIT(unused)); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_typecast_nonzero_float,
            (8),
            to_u32(Slot) + slot_offset,
            VectorMode::RC));
    }
};

// Int32 DEST -> fp32 1.0 / 0.0 (nonzero_i).
template <Dst Slot = Dst::D0>
struct NonzeroInt : UnaryOp<NonzeroInt<Slot>, Slot> {
    static ALWI void init() { MATH(SFPU_UNARY_INIT(unused)); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_typecast_nonzero_int,
            (8),
            to_u32(Slot) + slot_offset,
            VectorMode::RC));
    }
};

// fp32 DEST -> fp32 on the float8_e4m3fn grid, round to nearest even (e4m3).
template <Dst Slot = Dst::D0>
struct E4m3 : UnaryOp<E4m3<Slot>, Slot> {
    static ALWI void init() { MATH(SFPU_UNARY_INIT(unused)); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_typecast_e4m3,
            (8),
            to_u32(Slot) + slot_offset,
            VectorMode::RC));
    }
};

}  // namespace aten_typecast
