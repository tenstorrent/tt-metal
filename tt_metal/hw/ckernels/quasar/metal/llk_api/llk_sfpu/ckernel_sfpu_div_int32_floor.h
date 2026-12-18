// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

// Int32 division math policy (inputs: a, b): FLOOR rounds toward -inf, else toward zero.
template <bool FLOOR, bool SIGN_MAGNITUDE_FORMAT = false>
struct DivInt32FloorTruncMath {
    using value_type = sfpi::vInt;
    static constexpr int arity = 2;

    // The mantissa alignment factor 2.0f**(23+10) that apply() reads from vConstFloatPrgm0.
    static void init_op() { sfpi::vConstFloatPrgm0 = 8589934592.0f; }

    template <typename Input0, typename Input1, typename Output>
    sfpi_inline static void apply(const Input0& input0, const Input1& input1, const Output& output, const int index) {
        sfpi::vInt b_orig = input1.load(index);
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            b_orig = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(b_orig));
        }

        // When converting to float, the integers are treated as sign-magnitude.
        // Convert inputs to positive values to avoid conversion problems, as the
        // original inputs are two's complement integers.  Note that
        // sfpi::abs(-2**31) will return -2**31, which will give -0.0 when
        // converted to float via sfpi::convert
        sfpi::vMag b = sfpi::abs(b_orig);

        // Convert to floats, but check for the edge case mentioned above.
        sfpi::vFloat b_f = sfpi::convert<sfpi::vFloat>(b, sfpi::RoundMode::Nearest);
        v_if(b_f < 0.0f) { b_f = 0x1.0p31f; }
        v_endif;

        // Compute 1/b accurate to ~22 bits of precision via Halley's Method.
        // Since the inputs can be as large as 2**31-1, this only gives us an
        // initial approximation.
        // We interleave SFPMAD with the loading and conversion of `a`.
        sfpi::vFloat inv_b_f = sfpi::approx_recip(b_f);
        sfpi::vFloat e = -inv_b_f * b_f + 1.0f;
        sfpi::vInt a_orig = input0.load(index);
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a_orig = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a_orig));
        }
        e = e * e + e;
        sfpi::vMag a = sfpi::abs(a_orig);
        inv_b_f = e * inv_b_f + inv_b_f;
        sfpi::vFloat a_f = sfpi::convert<sfpi::vFloat>(a, sfpi::RoundMode::Nearest);
        v_if(a_f < 0.0f) { a_f = 0x1.0p31f; }
        v_endif;

        // Initial approximation q = a * 1/b.
        // We add a special mantissa alignment factor 2.0f**(23+10), which shifts
        // the mantissa so that we extract the top 22 bits of the result.
        sfpi::vFloat q_f = a_f * inv_b_f + sfpi::vConstFloatPrgm0;
        sfpi::vMag q_m = sfpi::exman(q_f);

        // Compute qb = q * b.  This tells us how close our approximation `q` is to
        // the target `a`.  We split into 23-bit chunks.
        // Since inv_b is only accurate to ~22 bits, we only care about the upper
        // 22 bits, so we can compute qb = (q1<<10 + 0) * (b1<<22 + b0)
        //                               = (q1<<10) * b0

        sfpi::vInt qb{sfpi::fractional_mul(q_m, b)};
        // Fill the multiply's dependency slot with the independent quotient shift.
        sfpi::vInt q{q_m << 10};
        qb <<= 10;

        // Compute remainder.
        sfpi::vInt r = a - qb;
        // Shift before conversion so the valid magnitude 2**31 is representable as
        // a positive sign-magnitude integer. Dropping the low bit adds at most 1/|b|
        // to the correction error, on top of reciprocal and FP rounding error.
        // The single final adjustment relies on the ~22-bit reciprocal accuracy
        // from the Halley refinement above; do not weaken it without rechecking this
        // error budget, especially for odd residuals with |b| == 1.
        // Do not assume the same budget for ckernel_sfpu_binary_remainder.h: it uses
        // a less accurate reciprocal and retains the low bit (see its Blackhole
        // counterexample).
        sfpi::vFloat r_f = sfpi::convert<sfpi::vFloat>(sfpi::abs(r) >> 1, sfpi::RoundMode::Nearest);
        r_f = sfpi::addexp(r_f, 1 /* delta */);

        // Compute correction value in float32.
        sfpi::vFloat correction_f = r_f * inv_b_f;
        // Split b while the correction multiply completes, before consuming its result.
        sfpi::vMag b_high = b >> 23;
        sfpi::vMag correction = sfpi::convert<sfpi::vUInt16>(correction_f, sfpi::RoundMode::Nearest);

        // Compute tmp = correction * b.
        sfpi::vInt b1 = sfpi::fractional_mul(correction, b_high);
        sfpi::vInt tmp_hi = sfpi::fractional_mul(correction, b, sfpi::FractionalHalf::High);
        sfpi::vInt tmp_lo = sfpi::fractional_mul(correction, b);
        tmp_hi += b1;
        tmp_hi <<= 23;
        sfpi::vInt tmp = tmp_lo + tmp_hi;

        // Apply correction and adjust remainder.
        // When q is zero, qb is also zero, so r=INT_MIN represents the valid
        // positive magnitude 2**31 rather than a negative remainder.
        // Normalize the correction's sign so q and r can be updated unconditionally.
        sfpi::vInt cor = correction;
        v_if(r < 0 && q != 0) {
            tmp = -tmp;
            cor = -cor;
        }
        v_endif;
        // Keep this operand order with the sign updates above: it avoids an extra
        // move in current Blackhole SFPI allocation. Recheck both rounding modes.
        q = cor + q;
        r -= tmp;

        // Since the correction might have been rounded, we may need to correct one
        // additional bit.  The corrected remainder cannot be INT_MIN.
        // Reuse the subtraction for both the upper comparison and adjusted remainder.
        sfpi::vInt r_minus_b = r - b;
        v_if(r < 0) {
            q -= 1;
            r += b;
        }
        v_elseif(r_minus_b >= 0) {
            q += 1;
            r = r_minus_b;
        }
        v_endif;

        sfpi::vInt result = q;

        // The sign is recomputed from the operands (both inputs are still there; the output is stored below): held
        // live through the correction sequence it exceeds the LReg file at -O2, the metal JIT's level.
        sfpi::vInt a_reload = input0.load(index);
        sfpi::vInt b_reload = input1.load(index);
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            // A sign-magnitude -0 has bit 31 set, so the sign is taken from the cast operands, not the loaded words.
            a_reload = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a_reload));
            b_reload = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(b_reload));
        }
        sfpi::vInt sign = a_reload ^ b_reload;

        // If a ^ b >= 0, then the result will be positive, otherwise negative.
        // Finally, if we expect a negative result, negate the value (two's complement).
        v_if(sign < 0) {
            result = -result;

            // Optionally, if we want "floor" rounding, check for a remainder
            // and subtract one for negative numbers, to round towards negative
            // infinity.

            if constexpr (FLOOR) {
                v_if(r != 0) { result -= 1; }
                v_endif;
            }
        }
        v_endif;

        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        output.store(index, result);
    }
};

/** @brief Math of op::DivInt32Floor on Dest and SrcS: I32 is two's complement, SM32 sign-magnitude. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::DivInt32Floor, LAYOUT> {
    using type = DivInt32FloorTruncMath<true /*FLOOR*/, LAYOUT == sfpi::DataLayout::SM32>;
};

/** @brief Math of op::DivInt32Trunc on Dest and SrcS: I32 is two's complement, SM32 sign-magnitude. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::DivInt32Trunc, LAYOUT> {
    using type = DivInt32FloorTruncMath<false /*FLOOR*/, LAYOUT == sfpi::DataLayout::SM32>;
};

// 32-bit integer division.
// Template parameter `floor` indicates whether "floor" (true) or "trunc"
// (false) rounding mode should be used.
template <bool floor>
sfpi_inline void calculate_div_int32_body(
    const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr uint dst_tile_size_sfpi = 32;

    sfpi::vInt b_orig = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];

    // When converting to float, the integers are treated as sign-magnitude.
    // Convert inputs to positive values to avoid conversion problems, as the
    // original inputs are two's complement integers.  Note that
    // sfpi::abs(-2**31) will return -2**31, which will give -0.0 when
    // converted to float via sfpi::convert
    sfpi::vMag b = sfpi::abs(b_orig);

    // Convert to floats, but check for the edge case mentioned above.
    sfpi::vFloat b_f = sfpi::convert<sfpi::vFloat>(b, sfpi::RoundMode::Nearest);
    v_if(b_f < 0.0f) { b_f = 0x1.0p31f; }
    v_endif;

    // Compute 1/b accurate to ~22 bits of precision via Halley's Method.
    // Since the inputs can be as large as 2**31-1, this only gives us an
    // initial approximation.
    // We interleave SFPMAD with the loading and conversion of `a`.
    sfpi::vFloat inv_b_f = sfpi::approx_recip(b_f);
    sfpi::vFloat e = -inv_b_f * b_f + 1.0f;
    sfpi::vInt a_orig = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
    e = e * e + e;
    sfpi::vMag a = sfpi::abs(a_orig);
    inv_b_f = e * inv_b_f + inv_b_f;
    sfpi::vFloat a_f = sfpi::convert<sfpi::vFloat>(a, sfpi::RoundMode::Nearest);
    v_if(a_f < 0.0f) { a_f = 0x1.0p31f; }
    v_endif;

    // Initial approximation q = a * 1/b.
    // We add a special mantissa alignment factor 2.0f**(23+10), which shifts
    // the mantissa so that we extract the top 22 bits of the result.
    sfpi::vFloat q_f = a_f * inv_b_f + sfpi::vConstFloatPrgm0;
    sfpi::vMag q_m = sfpi::exman(q_f);

    // Compute qb = q * b.  This tells us how close our approximation `q` is to
    // the target `a`.  We split into 23-bit chunks.
    // Since inv_b is only accurate to ~22 bits, we only care about the upper
    // 22 bits, so we can compute qb = (q1<<10 + 0) * (b1<<22 + b0)
    //                               = (q1<<10) * b0

    sfpi::vInt qb{sfpi::fractional_mul(q_m, b)};
    // Fill the multiply's dependency slot with the independent quotient shift.
    sfpi::vInt q{q_m << 10};
    qb <<= 10;

    // Compute remainder.
    sfpi::vInt r = a - qb;
    // Shift before conversion so the valid magnitude 2**31 is representable as
    // a positive sign-magnitude integer. Dropping the low bit adds at most 1/|b|
    // to the correction error, on top of reciprocal and FP rounding error.
    // The single final adjustment relies on the ~22-bit reciprocal accuracy
    // from the Halley refinement above; do not weaken it without rechecking this
    // error budget, especially for odd residuals with |b| == 1.
    // Do not assume the same budget for ckernel_sfpu_binary_remainder.h: it uses
    // a less accurate reciprocal and retains the low bit (see its Blackhole
    // counterexample).
    sfpi::vFloat r_f = sfpi::convert<sfpi::vFloat>(sfpi::abs(r) >> 1, sfpi::RoundMode::Nearest);
    r_f = sfpi::addexp(r_f, 1 /* delta */);

    // Compute correction value in float32.
    sfpi::vFloat correction_f = r_f * inv_b_f;
    // Split b while the correction multiply completes, before consuming its result.
    sfpi::vMag b_high = b >> 23;
    sfpi::vMag correction = sfpi::convert<sfpi::vUInt16>(correction_f, sfpi::RoundMode::Nearest);

    // Compute tmp = correction * b.
    sfpi::vInt b1 = sfpi::fractional_mul(correction, b_high);
    sfpi::vInt tmp_hi = sfpi::fractional_mul(correction, b, sfpi::FractionalHalf::High);
    sfpi::vInt tmp_lo = sfpi::fractional_mul(correction, b);
    tmp_hi += b1;
    tmp_hi <<= 23;
    sfpi::vInt tmp = tmp_lo + tmp_hi;

    // Apply correction and adjust remainder.
    // When q is zero, qb is also zero, so r=INT_MIN represents the valid
    // positive magnitude 2**31 rather than a negative remainder.
    // Normalize the correction's sign so q and r can be updated unconditionally.
    sfpi::vInt cor = correction;
    v_if(r < 0 && q != 0) {
        tmp = -tmp;
        cor = -cor;
    }
    v_endif;
    // Keep this operand order with the sign updates above: it avoids an extra
    // move in current Blackhole SFPI allocation. Recheck both rounding modes.
    q = cor + q;
    r -= tmp;

    // Since the correction might have been rounded, we may need to correct one
    // additional bit.  The corrected remainder cannot be INT_MIN.
    // Reuse the subtraction for both the upper comparison and adjusted remainder.
    sfpi::vInt r_minus_b = r - b;
    v_if(r < 0) {
        q -= 1;
        r += b;
    }
    v_elseif(r_minus_b >= 0) {
        q += 1;
        r = r_minus_b;
    }
    v_endif;

    sfpi::vInt result = q;

    // Quasar deviation: the sign is recomputed from Dest (both inputs are still there; the output
    // is stored below) rather than held from the top of the body. Held live through the correction
    // sequence it exceeds the LReg file at -O2, the metal JIT's level ("too few lregs").
    sfpi::vInt a_reload = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
    sfpi::vInt sign = a_reload ^ sfpi::vInt(sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi]);

    // If a ^ b >= 0, then the result will be positive, otherwise negative.
    // Finally, if we expect a negative result, negate the value (two's complement).
    v_if(sign < 0) {
        result = -result;

        // Optionally, if we want "floor" rounding, check for a remainder
        // and subtract one for negative numbers, to round towards negative
        // infinity.

        if constexpr (floor) {
            v_if(r != 0) { result -= 1; }
            v_endif;
        }
    }
    v_endif;

    sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
sfpi_inline void calculate_div_int32_floor(
    const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_div_int32_body<true>(dst_index_in0, dst_index_in1, dst_index_out);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
sfpi_inline void calculate_div_int32_trunc(
    const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_div_int32_body<false>(dst_index_in0, dst_index_in1, dst_index_out);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
inline void div_trunc_init() {
    sfpi::vConstFloatPrgm0 = 8589934592.0f;
}

template <bool APPROXIMATION_MODE>
inline void div_floor_init() {
    div_trunc_init<APPROXIMATION_MODE>();
}

}  // namespace ckernel::sfpu
