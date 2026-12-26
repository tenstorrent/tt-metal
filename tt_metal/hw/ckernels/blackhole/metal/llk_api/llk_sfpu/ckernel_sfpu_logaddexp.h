// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_log1p.h"

namespace ckernel::sfpu {
// Shared by logaddexp and logaddexp2, which are both evaluated as
//     max(a, b) + correction(|a - b|)
//
// Leaves max(a, b) in result and returns the gap |a - b|, with every special case folded
// into one test on the gap. The gap is NaN exactly when an operand is NaN or the operands
// are equal infinities (inf - inf). For those lanes a + b is already the answer, NaN or
// the shared infinity, so it replaces max(a, b), whose SFPSWAP is a bare swap that orders
// a NaN by its sign. The gap becomes 0 so that the correction added afterwards is finite
// (ln 2, or 1 in base 2) and cannot disturb that answer. Opposite infinities give an
// infinite, not NaN, gap and a zero correction, so max(a, b) already holds the right
// infinity.
//
// The difference and the sum are both taken before the maximum. The operands are then dead at
// the SFPSWAP, which orders them in place: taken first, it needs a copy of each operand. The
// sum is only read in the NaN-gap lanes.
sfpi_inline sfpi::vFloat _sfpu_logaddexp_max_gap_(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat& result) {
    sfpi::vFloat gap = a - b;
    sfpi::vFloat sum = a + b;
    result = sfpi::max(a, b);
    gap = sfpi::abs(gap);
    v_if(sfpi::is_nan(gap)) {
        result = sum;
        gap = 0.0f;
    }
    v_endif;
    return gap;
}

// log1p(y) for y in [0, 1], the only range a logaddexp correction produces, for a bfloat16
// destination:
//     log1p(y) ~= y + y^2 * (c0 + c1 * y + c2 * y^2)
// with c0..c2 in the three program constant registers (calculate_sfpu_logaddexp_init), so
// no coefficient is reloaded per iteration. The linear term is kept exact, which keeps the
// relative error small as y -> 0, and the fit is constrained so that y = 1, the equal-input
// case, returns ln 2 correctly rounded to fp32. Maximum relative error on [0, 1] is 2^-10.8,
// below the 2^-8.8 of the general bfloat16 log1p, which has to cover (-1, inf) and whose
// NaN and infinity checks can never fire on this range.
//
// y * y is taken between the two Horner steps: the second step reads the result of the first,
// and a multiply-add that directly follows the one it reads from is held for a cycle.
sfpi_inline sfpi::vFloat _sfpu_logaddexp_log1p_unit_bf16_(const sfpi::vFloat& y) {
    sfpi::vFloat r = sfpi::vConstFloatPrgm2 * y + sfpi::vConstFloatPrgm1;
    sfpi::vFloat y2 = y * y;
    r = r * y + sfpi::vConstFloatPrgm0;
    return r * y2 + y;
}

// logaddexp(a, b) = max(a, b) + log1p(exp(-|a - b|))
//
// The composed form, log(exp(a) + exp(b)), overflows at |x| > 88.7 even though the
// result is bounded by its own inputs: max(a,b) <= logaddexp(a,b) <= max(a,b) + ln 2.
// Here the exponential argument is -|a - b| <= 0, so exp() lands in (0, 1] and cannot
// overflow; the magnitude comes from max(a, b), which is representable by assumption.
//
// The two inputs are dead once max(a, b) and the gap are known, and the exponential and
// the correction reuse their registers. The straightforward version, holding the two
// inputs plus max, difference, exponential and result at once, does not fit: the SFPI
// compiler reports "there are too few lregs to hold live values".
//
// APPROXIMATION_MODE is accepted and ignored, as in log1p_init: the exponential below is
// chosen by the destination precision instead, and is never the approximate body, which is
// not accurate enough here.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_sfpu_logaddexp(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    if constexpr (is_fp32_dest_acc_en) {
        // Each row loads its two operands at its start. Nothing is held across rows: a row of this
        // path uses all eight LREGs.
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
            sfpi::vFloat b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];

            sfpi::vFloat result;
            sfpi::vFloat gap = _sfpu_logaddexp_max_gap_(a, b, result);

            // Guarded against the large negative values -|a-b| reaches, which the unguarded
            // _sfpu_exp_fp32_accurate_unsafe_ is not.
            result = result + calculate_log1p_fp32<true>(_sfpu_exp_fp32_accurate_(-gap));

            // ADDR_MOD_6 at its dest += 2 invariant advances the destination on the store,
            // in place of a separate dst_reg++.
            sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode(ADDR_MOD_6) = result;
        }
    } else {
        static_assert(
            ITERATIONS >= 1, "calculate_sfpu_logaddexp loads the first row and finishes the last row outside the loop");
        // exp_21f's 1/ln 2 and its three fractional-part coefficients, loaded once for the whole loop
        // instead of as two SFPLOADIs each per element. A row of this path never has more than four
        // values live at a time (the two operands, their difference and their sum; later max(a, b)
        // and up to three values of the exponential or of the correction), so four registers are
        // free for the whole call and a fifth constant is not: one more live value is a compile
        // error ("too few lregs"), not a slowdown.
        sfpi::vFloat exp_one_ln2 = EXP_21F_BF16_ONE_LN2;
        sfpi::vFloat exp_c0 = EXP_21F_BF16_C0;
        sfpi::vFloat exp_c1 = EXP_21F_BF16_C1;
        sfpi::vFloat exp_c2 = EXP_21F_BF16_C2;

        // The operands of the first row. A row other than the last loads both operands of the next
        // row itself, at its end, where the loads cost nothing (see the comment at the loads).
        sfpi::vFloat a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat result;
        sfpi::vFloat correction;
        // The loop is left in the middle of the last row, after its correction: the end of the last
        // row is written out behind the loop, without the loads of a next row.
        for (int d = 0;; d++) {
            sfpi::vFloat gap = _sfpu_logaddexp_max_gap_(a, b, result);

            // exp_21f, the exponential exp itself uses for a bfloat16 result. Its argument
            // is -|a-b| <= 0, so the only bound it needs is the lower one: capping the gap at
            // 88 keeps val / ln 2 + 127 in [0, 256), the range the unclamped body requires,
            // at the same point where the clamped body would have saturated to 2^-127. The
            // body rounds its result to bfloat16, which the correction depends on: exp_21f
            // alone returns 1.0017 at zero, and the rounding makes it exactly 1, so equal
            // inputs get ln 2. The approximate body is not usable either: it returns
            // 255/256 rather than 1 at zero.
            correction = _sfpu_logaddexp_log1p_unit_bf16_(
                _sfpu_exp_21f_bf16_unsafe_<false>(-sfpi::min(gap, 88.0f), exp_one_ln2, exp_c0, exp_c1, exp_c2));

            if (d == ITERATIONS - 1) {
                break;
            }

            // A word that directly follows the multiply-add whose result it reads is held for a
            // cycle. Here the two such pairs at the end of the row are separated by the loads of
            // the next row's operands, one between the correction and the sum, the other between
            // the sum and its rounding: the registers they go to are free by then. The second
            // operand goes first: the register of the first still holds max(a, b) until the sum
            // has read it. Row d + 1 of an operand is read before row d of the result is stored,
            // which is safe when the tiles alias.
            b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi + 1];
            result = result + correction;
            a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi + 1];

            // SFPSTORE would truncate to bfloat16, so round first, the way calculate_log1p and
            // exp round their own bfloat16 results. The hardware rounds a tie away from zero
            // rather than to even, which can only matter when the fp32 sum lands exactly
            // halfway between two bfloat16 values.
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);

            // ADDR_MOD_6 at its dest += 2 invariant advances the destination on the store,
            // in place of a separate dst_reg++.
            sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode(ADDR_MOD_6) = result;
        }
        // The end of the last row: the same sum, rounding and store, with no load. The row behind
        // the last one is outside the call's range, and behind the last face of the last tile it is
        // a Dest row that may be marked undefined. An SFPLOAD of an undefined row is undefined
        // behaviour on Blackhole (ZEROACC in the public ISA documentation), also when the loaded
        // value is not used.
        result = result + correction;
        result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode(ADDR_MOD_6) = result;
    }
}

// The corrections read their polynomial coefficients from the program constant registers,
// so they have to be loaded here: an SFPU helper called from another op's kernel does not
// carry its own initialisation. ADDR_MOD_6 carries its dest += 2 invariant.
//
// The coefficient set differs by destination precision, which is why this init is
// templated where the surrounding binary inits are not.
template <bool is_fp32_dest_acc_en>
inline void calculate_sfpu_logaddexp_init() {
    // The store advances the destination by one SFPU row (dest.incr = 2, what dst_reg++
    // does), so each iteration saves a TTINCRWC. That is ADDR_MOD_6's invariant value.

    if constexpr (is_fp32_dest_acc_en) {
        // Delegating to log1p_init rather than copying its values keeps one source for the
        // tuned coefficients: a retune of the log1p polynomial reaches this op instead of
        // silently desyncing from it. log1p_init ignores its first two template parameters.
        // Without this, calculate_log1p_fp32 returns 2^24 instead of ln 2.
        log1p_init<false /* APPROXIMATION_MODE */, false /* FAST_APPROX */, true>();
    } else {
        // c0, c1, c2 of _sfpu_logaddexp_log1p_unit_bf16_.
        sfpi::vConstFloatPrgm0 = -0x1.f48448p-2f;
        sfpi::vConstFloatPrgm1 = 0x1.074d5ap-2f;
        sfpi::vConstFloatPrgm2 = -0x1.3402cep-4f;
    }
}

}  // namespace ckernel::sfpu
