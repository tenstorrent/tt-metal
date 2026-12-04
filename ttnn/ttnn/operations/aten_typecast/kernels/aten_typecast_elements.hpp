// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// aten_typecast — custom sfpi DEST-only eltwise-chain elements for the Refinement 2 recipes. (The rounding recipes'
// elements, E4m3 among them since Perf 1, are SFPLOADMACRO elements in aten_typecast_lm_elements.hpp.)
//
// Each element derives compute_kernel_lib::UnaryOp<Derived, Slot> (chain.inl, "CRTP bases"), so it composes inside one
// eltwise_chain call between CopyTile and PackTile (and after TruncInt32 for the float -> narrow-int recipes): the
// chain owns the DEST groups, the CB lifecycle, the unpack / pack reconfig and the per-element init emission.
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
//
// Load / store formats are explicit: integer DEST values (raw Int32 bits from UnpackToDestFp32, or TruncInt32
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

}  // namespace aten_typecast
