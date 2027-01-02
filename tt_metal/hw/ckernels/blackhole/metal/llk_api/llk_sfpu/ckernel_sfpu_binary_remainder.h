// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_div_int32_floor.h"
#include "sfpi.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_rounding_ops.h"

namespace ckernel::sfpu {

// 2^31 as float (used for INT32 sign-magnitude conversion edge cases)
constexpr float TWO_POW_31 = 2147483648.0f;

// Computes 1/|b| for the unsigned remainder (single Newton–Raphson refinement). Split recip and
// remainder computation so that the tensor-scalar path can hoist this loop-invariant work above its
// element loop, since a scalar divisor is identical for every lane and iteration.
// Tensor callers prepare the numerator in the reciprocal's dependency slots.
// The inlined callbacks keep this arithmetic shared with the scalar path without
// delaying numerator preparation until after the reciprocal. They must perform
// only independent numerator work and leave the reciprocal operands unchanged.
template <typename PrepareNumerator>
sfpi_inline sfpi::vFloat unsigned_remainder_recip_scheduled(const sfpi::vMag& b, PrepareNumerator prepare_numerator) {
    // Convert to float; handle 2^31 edge case where sign-magnitude conversion yields negative
    sfpi::vFloat b_f = sfpi::convert<sfpi::vFloat>(b, sfpi::RoundMode::Nearest);
    v_if(b_f < 0.0f) { b_f = TWO_POW_31; }
    v_endif;

    sfpi::vFloat inv_b_f = sfpi::approx_recip(b_f);
    // One NR step: inv_b = inv_b * (2 - b * inv_b)
    sfpi::vFloat e = -inv_b_f * b_f + 1.0f;
    // Fill the refinement MAD's dependency slot with numerator magnitude preparation.
    prepare_numerator();
    return e * inv_b_f + inv_b_f;
}

// Scalar callers hoist the reciprocal and have no per-row numerator to prepare here.
sfpi_inline sfpi::vFloat unsigned_remainder_recip(const sfpi::vMag& b) {
    return unsigned_remainder_recip_scheduled(b, []() {});
}

// Core remainder calculation with numerator magnitude, repaired numerator float,
// divisor magnitude, and reciprocal precomputed.
// Use 32-bit integer division from ckernel_sfpu_div_int32_floor.h
// Returns: unsigned remainder r
// All overloads share the numerator_can_be_int_min contract: false asserts that
// the numerator magnitude is strictly below 2^31 (as in the range-reduced UINT32
// callers). This skips the numerator's sign-magnitude repair and rules out a
// positive 2^31 residual. It does not rule out a negative INT_MIN residual from
// quotient overshoot, whose magnitude conversion must remain safe independently.
// The default true also supports the magnitude 2^31 from a signed INT32_MIN.
template <bool numerator_can_be_int_min = true>
sfpi_inline sfpi::vInt compute_unsigned_remainder_int32(
    sfpi::vMag a, sfpi::vFloat a_f, sfpi::vMag b, const sfpi::vFloat& inv_b_f) {
    // Initial quotient approximation: q = a * (1/b)
    sfpi::vFloat q_f = a_f * inv_b_f + sfpi::vConstFloatPrgm0;
    sfpi::vUInt q = sfpi::exman(q_f);

    sfpi::vInt qb = sfpi::fractional_mul(q, b);
    qb <<= 10;

    // Compute initial remainder
    sfpi::vInt r = a - qb;

    // Compute correction for approximation error: correction = |r| / b.
    // abs(INT_MIN) remains INT_MIN, whose sign-magnitude conversion produces
    // -0.0 instead of the valid magnitude 2**31.
    // Keep this repair independent of the numerator bound: it also covers a
    // negative INT_MIN residual from an overshooting quotient approximation.
    // Do not drop the low bit with convert(abs(r) >> 1) + addexp: combined with
    // reciprocal error, the final adjustment can be insufficient. For example,
    // -2140947629 % -1 then returns -1 instead of 0 on Blackhole.
    sfpi::vFloat r_f = sfpi::convert<sfpi::vFloat>(sfpi::abs(r), sfpi::RoundMode::Nearest);
    v_if(r_f < 0.0f) { r_f = TWO_POW_31; }
    v_endif;
    sfpi::vFloat correction_f = r_f * inv_b_f;
    // Fill the multiply's dependency slot with the independent divisor split.
    sfpi::vMag b_high = b >> 23;
    sfpi::vMag correction = sfpi::convert<sfpi::vUInt16>(correction_f, sfpi::RoundMode::Nearest);

    // Compute correction * b (full 32-bit result from 24-bit multiplies)
    // Issue the low product last to separate the high products from their sum.
    sfpi::vInt b_hi = sfpi::fractional_mul(correction, b_high);
    sfpi::vInt tmp_hi = sfpi::fractional_mul(correction, b, sfpi::FractionalHalf::High);
    sfpi::vInt tmp_lo = sfpi::fractional_mul(correction, b);
    sfpi::vInt tmp = tmp_lo + ((tmp_hi + b_hi) << 23);

    // When q is zero, qb is also zero, so r=INT_MIN is the positive magnitude
    // 2**31. A negative residual with nonzero q instead needs a negative correction.
    if constexpr (numerator_can_be_int_min) {
        v_if(r < 0 && q != 0) { tmp = -tmp; }
        v_endif;
    } else {
        // A range-reduced unsigned numerator cannot produce the positive 2**31 residue.
        v_if(r < 0) { tmp = -tmp; }
        v_endif;
    }
    r -= tmp;

    // Final adjustment to ensure r is in [0, b). The corrected remainder
    // cannot be INT_MIN.
    // Reuse the subtraction for both the comparison and the adjusted result.
    sfpi::vInt r_minus_b = r - b;
    v_if(r < 0) { r += b; }
    v_elseif(r_minus_b >= 0) { r = r_minus_b; }
    v_endif;

    return r;
}

// Preserve the scalar entry point with a loop-invariant, precomputed reciprocal.
template <bool numerator_can_be_int_min = true>
sfpi_inline sfpi::vInt compute_unsigned_remainder_int32(
    const sfpi::vInt& a_signed, sfpi::vMag b, const sfpi::vFloat& inv_b_f) {
    sfpi::vMag a = sfpi::abs(a_signed);
    sfpi::vFloat a_f = sfpi::convert<sfpi::vFloat>(a, sfpi::RoundMode::Nearest);
    if constexpr (numerator_can_be_int_min) {
        v_if(a_f < 0.0f) { a_f = TWO_POW_31; }
        v_endif;
    }
    return compute_unsigned_remainder_int32<numerator_can_be_int_min>(a, a_f, b, inv_b_f);
}

// Computes the unsigned remainder: |a| - floor(|a| / |b|) * |b|
// Returns: unsigned remainder r
template <bool numerator_can_be_int_min = true>
sfpi_inline sfpi::vInt compute_unsigned_remainder_int32(const sfpi::vInt& a_signed, const sfpi::vInt& b_signed) {
    sfpi::vMag b = sfpi::abs(b_signed);
    sfpi::vMag a;
    sfpi::vFloat inv_b_f = unsigned_remainder_recip_scheduled(b, [&]() { a = sfpi::abs(a_signed); });
    sfpi::vFloat a_f = sfpi::convert<sfpi::vFloat>(a, sfpi::RoundMode::Nearest);
    if constexpr (numerator_can_be_int_min) {
        v_if(a_f < 0.0f) { a_f = TWO_POW_31; }
        v_endif;
    }
    return compute_unsigned_remainder_int32<numerator_can_be_int_min>(a, a_f, b, inv_b_f);
}

// Remainder = a - floor(a / b) * b
sfpi_inline void calculate_remainder_int32_body(
    const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr uint dst_tile_size_sfpi = 32;

    // Read inputs
    sfpi::vInt a_signed = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
    sfpi::vInt b_signed = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];

    // Compute unsigned remainder
    sfpi::vInt r = compute_unsigned_remainder_int32(a_signed, b_signed);

    // First form the truncating remainder, then adjust to the divisor's sign.
    sfpi::vInt sign = a_signed ^ b_signed;
    v_if(a_signed < 0) { r = -r; }
    v_endif;
    v_if(r != 0 && sign < 0) { r += b_signed; }
    v_endif;

    sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = r;
}

// Unsigned (uint32) remainder. compute_unsigned_remainder_int32() is exact only when both
// operands are in [0, 2^31) (abs() is a no-op there), so we range-reduce into that regime:
// * b <  2^31: halve a to clear the problematic top bit. With t = a >> 1 (logical) and
//              a = 2*t + (a & 1), a % b = (2*(t % b) + (a & 1)) % b. t < 2^31 for every uint32 a,
//              so the single helper call always sees operands in [0, 2^31).
// * b >= 2^31: a < 2^32 <= 2*b, so a is already in [0, 2b) and needs no helper (a % b = a or a - b).
// Both regimes yield a value x in [0, 2b), reduced by one conditional subtract: x % b =
// (x >=u b) ? x - b : x. The SFPU integer compare only tests sign(x - b), which equals the true
// unsigned x >=u b except when b >= 2^31 and x < 2^31; a second predicate corrects those lanes
// (there x < b, so the remainder is x).
sfpi_inline void calculate_remainder_uint32_body(
    const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr uint dst_tile_size_sfpi = 32;

    // Load raw 32-bit patterns (interpreted as unsigned)
    sfpi::vInt a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
    sfpi::vInt b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];

    // Call the helper unconditionally (nesting it inside predication crashes the SFPI rvtt_live
    // pass). t = (uint32)a >> 1 is always < 2^31, so the helper sees valid [0, 2^31) operands; rt
    // is only used on the b < 2^31 lanes, but every lane pays the call.
    sfpi::vInt t = sfpi::vInt(sfpi::vUInt(a) >> 1);
    sfpi::vInt rt = compute_unsigned_remainder_int32<false /* numerator_can_be_int_min */>(t, b);

    // Reload a from DEST instead of keeping it live across the helper
    a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];

    // b < 2^31 uses x = 2*rt + (a & 1); b >= 2^31 keeps x = a
    v_if(b >= 0) { a = rt + rt + (a & 1); }
    v_endif;

    // x % b = (x >=u b) ? x - b : x, valid for both regimes since x in [0, 2b)
    sfpi::vInt r = a;
    v_if(sfpi::vUInt(a) >= sfpi::vUInt(b)) { r = a - b; }
    v_endif;
    // The above compare only tests sign(x - b), matching x >=u b except when b >= 2^31 and x < 2^31
    // Then x < b, remainder = x
    v_if(b < 0 && a >= 0) { r = a; }
    v_endif;

    sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = r;
}

// One row of calculate_sfpu_binary_remainder: result = remainder(a, b), not yet stored. The row's store is issued
// by the next row, or by the caller after the last row. The order of the instructions leaves none of them waiting
// for an SFPMAD result.
//
// An instruction that reads an SFPMAD/SFPADD/SFPMUL result in the very next cycle is held for one cycle; one that
// does not read it uses the cycle. So:
//   - the reciprocal is sfpu_reciprocal_iter<2>, written out here. The store of the row before sits behind t, the
//     load of a behind y1, and the t < 0 check behind the first SFPMAD of the second Newton-Raphson step. That
//     SFPMAD is issued for every lane instead of only under t < 0: it writes a temporary that only the conditional
//     SFPMAD behind it reads, so no result changes. The first Newton-Raphson step is the helper's. The second one
//     has its negation in the first multiply-add instead of the second (P0 is vConstFloatPrgm0 = 2.0):
//       here:   neg_t2 = P0 - b * y1;   y = y1 * neg_t2 + neg_zero
//       helper: t = x * y1 - P0;        y = y1 * -t - 0.0f
//     Both give the same bits. SFPMAD rounds the magnitude of its sum once, to nearest even, so negating the
//     product and the addend negates the result exactly unless the sum is exactly zero. In the lanes where t < 0,
//     b * y is in [0, 2), so b * y1 = b * y * (2 - b * y) is at most 1 up to rounding and never 2: the sum is not
//     zero there, and the other lanes do not take y from this step. sfpi 8.7.0 emits the helper's second step as
//     the same two SFPMADs (negated VA in the first, no negation in the second);
//   - floor + 1 sits between a_rel and q, and next (which reads a_rel and floor + 1) between q and diff.
// The store steps Dest to this row through ADDR_MOD_6 (dest += 2), which replaces the dst_reg++ of each row; b is
// loaded before it, from one row ahead, and a after it.
// neg_zero is the -0.0 addend of the Newton-Raphson steps. FIRST_ROW loads it, behind the first SFPMAD, and it
// stays in its LREG for the whole call (LREG4-7: _floor_body_ uses LREG0-3).
template <bool is_fp32_dest_acc_en, bool FIRST_ROW>
sfpi_inline void _binary_remainder_row_(
    const uint off_in0, const uint off_in1, const uint off_out, sfpi::vFloat& result, sfpi::vFloat& neg_zero) {
    constexpr uint ahead = FIRST_ROW ? 0 : 1;
    sfpi::vFloat b = sfpi::dst_reg[off_in1 + ahead];
    sfpi::vFloat y = sfpi::approx_recip(b);
    // See sfpu_reciprocal_iter for the negated t and the t < 0 check (t is NaN for b = 0 or b = inf).
    sfpi::vFloat t = b * y - sfpi::vConstFloatPrgm0;
    if constexpr (FIRST_ROW) {
        neg_zero = -0.0f;
    } else {
        sfpi::dst_reg[off_out].mode(ADDR_MOD_6) = result;
    }
    sfpi::vFloat y1 = y * -t + neg_zero;
    sfpi::vFloat a = sfpi::dst_reg[off_in0];
    sfpi::vFloat neg_t2 = sfpi::vConstFloatPrgm0 - b * y1;
    v_if(t < 0) { y = y1 * neg_t2 + neg_zero; }
    v_endif;

    // remainder(a, b) = a - floor(a/b) * b, sign of b
    sfpi::vFloat div_result = a * y;
    sfpi::vFloat floor_div = _floor_body_(div_result);

    // q = (a - floor_div * b) * sign(b); SFPMAD/SFPMUL flush -0 to +0, so the q < 0
    // sign correction never fires on a zero remainder.
    sfpi::vFloat sign_b = sfpi::copysgn(sfpi::vFloat(1.0f), b);
    sfpi::vFloat b_abs = sfpi::abs(b);
    sfpi::vFloat a_rel = a * sign_b;
    // For `next` below.
    sfpi::vFloat floor_plus_1 = floor_div + 1.0f;
    sfpi::vFloat q = a_rel - floor_div * b_abs;
    // The remainder for the next quotient, see the magnitude correction.
    const sfpi::vFloat next = a_rel - floor_plus_1 * b_abs;
    // Taken before the sign correction: where that correction fires (q < 0),
    // diff is negative either way and the magnitude correction doesn't apply.
    sfpi::vFloat diff = q - b_abs;

    // Sign correction: a result of the wrong sign (or a floor one too high) gets +b.
    v_if(q < sfpi::vFloat(0.0f)) { q += b_abs; }
    v_endif;

    // Magnitude correction: a floor one too low leaves q >= |b|. With a and b of the same sign (a_rel >= 0) a correct
    // floor leaves q exact, so those lanes always correct. With opposite signs an exact multiple also gives q = |b|
    // when the reciprocal puts a/b a hair past the integer, but so can a correct floor whose q rounds up to |b|
    // (remainder(-1, 2^26) is 2^26 - 1, which rounds to 2^26). Those lanes only correct when the remainder for the next
    // quotient, computed from a, is not negative. As sign bits: diff >= 0 and (a_rel >= 0 or next >= 0); SFPMAD and
    // SFPMUL give +0, never -0, for all three.
    const sfpi::vInt gate = sfpi::as<sfpi::vInt>(diff) | (sfpi::as<sfpi::vInt>(a_rel) & sfpi::as<sfpi::vInt>(next));
    v_if(gate >= 0) { q = diff; }
    v_endif;

    result = q * sign_b;

    // Handle division by zero - return NaN
    v_if(b == sfpi::vFloat(0.0f)) { result = sfpi::vFloat(std::numeric_limits<float>::quiet_NaN()); }
    v_endif;

    if constexpr (!is_fp32_dest_acc_en) {
        result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
    }
}

// Force inlining so the scheduled reciprocal callbacks do not make SFPI outline
// this loop and lose constant tile indices at the caller.
template <bool APPROXIMATION_MODE, int ITERATIONS>
sfpi_inline void calculate_remainder_int32(
    const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
#pragma GCC unroll 2
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_remainder_int32_body(dst_index_in0, dst_index_in1, dst_index_out);
        sfpi::dst_reg++;
    }
}

// Force inlining so the scheduled reciprocal callbacks do not make SFPI outline
// this loop and lose constant tile indices at the caller.
template <bool APPROXIMATION_MODE, int ITERATIONS>
sfpi_inline void calculate_remainder_uint32(
    const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
#pragma GCC unroll 2
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_remainder_uint32_body(dst_index_in0, dst_index_in1, dst_index_out);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
inline void calculate_sfpu_binary_remainder(
    const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
    static_assert(
        ITERATIONS >= 1, "calculate_sfpu_binary_remainder handles the first row and the last store outside the loop");
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr uint dst_tile_size_sfpi = 32;
    const uint off_in0 = dst_index_in0 * dst_tile_size_sfpi;
    const uint off_in1 = dst_index_in1 * dst_tile_size_sfpi;
    const uint off_out = dst_index_out * dst_tile_size_sfpi;
    // Rows are rotated by one store: row d's result is stored while row d + 1 is computed, and the last row's
    // result after the loop.
    sfpi::vFloat result;
    sfpi::vFloat neg_zero;
    _binary_remainder_row_<is_fp32_dest_acc_en, true /*FIRST_ROW*/>(off_in0, off_in1, off_out, result, neg_zero);
    // ITERATIONS = 8 is 7 trips: sfpi 8.7.0 emits one peeled row and a 2-copy loop of 3 trips (4 row bodies in all).
#pragma GCC unroll 2
    for (int d = 1; d < ITERATIONS; d++) {
        _binary_remainder_row_<is_fp32_dest_acc_en, false /*FIRST_ROW*/>(off_in0, off_in1, off_out, result, neg_zero);
    }
    sfpi::dst_reg[off_out].mode(ADDR_MOD_6) = result;
}

template <bool APPROXIMATION_MODE>
inline void remainder_int32_init() {
    div_floor_init<APPROXIMATION_MODE>();
}

template <bool APPROXIMATION_MODE>
inline void remainder_uint32_init() {
    // Shares the int32 setup: the unsigned path reuses compute_unsigned_remainder_int32().
    div_floor_init<APPROXIMATION_MODE>();
}

template <bool APPROXIMATION_MODE>
inline void remainder_binary_init() {
    sfpi::vConstFloatPrgm0 = 2.0f;
}
}  // namespace ckernel::sfpu
