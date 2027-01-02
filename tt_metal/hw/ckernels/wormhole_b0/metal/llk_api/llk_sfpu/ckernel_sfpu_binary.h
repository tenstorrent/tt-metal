// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_log.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

sfpi_inline sfpi::vFloat calculate_sfpu_binary_power(sfpi::vFloat base, sfpi::vFloat pow) {
    sfpi::vFloat original_base = base;

    // Check for integer power
    sfpi::vSMag16 pow_smag = sfpi::convert<sfpi::vSMag16>(
        pow, sfpi::RoundMode::Nearest);  // int16 should be plenty, since large powers will approach 0/Inf
    sfpi::vFloat pow_rounded = sfpi::convert<sfpi::vFloat>(pow_smag, sfpi::RoundMode::Nearest);
    v_if(pow_rounded == pow) {
        // if pow is integer, set base to positive
        base = sfpi::setsgn(base, 0);
    }
    v_endif;

    // Normalize base to calculation range
    sfpi::vFloat x = setexp(base, 127);  // set exp to exp bias (put base in range of 1-2)

    // 3rd order polynomial approx - determined using rminimax over [1,2], see LogPolyNoInit
    sfpi::vFloat series_result =
        x * (x * (x * LogPolyNoInit::A - LogPolyNoInit::B) + LogPolyNoInit::C) - LogPolyNoInit::D;

    // Convert exponent to float
    sfpi::vSMag exp = sfpi::convert<sfpi::vSMag>(exexp(base));
    sfpi::vFloat expf = sfpi::convert<sfpi::vFloat>(exp, sfpi::RoundMode::Nearest);

    // De-normalize to original range
    sfpi::vFloat vConstLn2 = LogPolyNoInit::LN2;
    sfpi::vFloat log_result = expf * vConstLn2 + series_result;  // exp correction: ln(1+x) + exp*ln(2)

    // Base case when input is 0. ln(0) = -inf
    v_if(base == 0.0f) {  // Reload for register pressure
        log_result = -std::numeric_limits<float>::infinity();
    }
    v_endif;

    // Take exp(pow * log(base)) to produce base^pow
    sfpi::vFloat val = pow * log_result;

    // Force sign to 0 (make number positive)
    sfpi::vFloat result = _sfpu_exp_(sfpi::setsgn(val, 0));

    v_if(val < 0) { result = sfpu_reciprocal_iter<2>(result); }
    v_endif;

    // Check valid base range
    v_if(original_base < 0.0f) {  // negative base
        // Check for integer power
        v_if(pow_rounded == pow) {
            // if pow is odd integer, set result to negative
            // Check if odd by dividing by 2 and comparing with floor
            sfpi::vFloat half_pow = pow_rounded * 0.5f;
            sfpi::vSMag16 half_pow_int = sfpi::convert<sfpi::vSMag16>(half_pow, sfpi::RoundMode::Nearest);
            sfpi::vFloat half_pow_floored = sfpi::convert<sfpi::vFloat>(half_pow_int, sfpi::RoundMode::Nearest);
            v_if(half_pow != half_pow_floored) { result = sfpi::setsgn(result, 1); }
            v_endif;
        }
        v_else { result = std::numeric_limits<float>::quiet_NaN(); }
        v_endif;
    }
    v_endif;

    // IEEE 754: pow(x, 0) == 1 for every x, including 0, +/-inf and NaN. Without this the
    // composition above forms 0 * ln(0) = 0 * -inf = NaN at base == 0 (SFPMAD), exp(NaN)
    // collapses to +0, and the v_if(val < 0) is then evaluated on a NaN, which the ISA
    // leaves undefined (VectorUnit, SFPSETCC) -- measured on Wormhole as 0**0 = 0 but
    // 0**-0.0 = inf, and on Blackhole as inf for both, the same predicate resolving one way
    // there instead of two.
    // Last, so the negative-base sign flip above cannot turn (-2)**0 into -1. Compared on
    // setsgn(pow, 0) because SFPSETCC's contract excludes negative zero: measured, a bare
    // pow == 0.0f does not fire for pow == -0.0 and leaves 0**-0.0 at inf.
    v_if(sfpi::setsgn(pow, 0) == 0.0f) { result = 1.0f; }
    v_endif;

    return result;
}

// True when calculate_sfpu_binary_two_row can serve the call: a single-instruction op with no
// software rounding after it, over an even row count. An odd ITERATIONS takes the one-row body
// instead; every caller passes 8 rows per face.
template <BinaryOp BINOP, int ITERATIONS, bool software_rounding>
inline constexpr bool use_two_row_binary =
    (BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB || BINOP == BinaryOp::MUL) &&
    !software_rounding && ITERATIONS % 2 == 0;

// ADD/SUB/RSUB/MUL rows that take no software rounding are load, load, op, store. The op -> store
// latency is two cycles, so a one-row body spends an SFPNOP on every row that nothing can fill
// (SFPLOAD x2, op, SFPNOP, SFPSTORE, TTINCRWC: 6 instructions per row). Two rows per iteration,
// the pattern ckernel_sfpu_addcmul.h uses, let the second row's op fill it: SFPLOAD x4, op x2,
// SFPSTORE x2 and one TTINCRWC, 9 instructions per two rows. Identical instructions on identical
// operands, only the issue order changes, so the results are bit-identical to the one-row body.
template <BinaryOp BINOP, int ITERATIONS>
inline void calculate_sfpu_binary_two_row(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        use_two_row_binary<BINOP, ITERATIONS, false /*software_rounding*/>,
        "two rows per iteration: ADD/SUB/RSUB/MUL over an even row count");
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    const std::uint32_t off_in0 = dst_index_in0 * dst_tile_size_sfpi;
    const std::uint32_t off_in1 = dst_index_in1 * dst_tile_size_sfpi;
    const std::uint32_t off_out = dst_index_out * dst_tile_size_sfpi;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat a_in0 = sfpi::dst_reg[off_in0];
        sfpi::vFloat a_in1 = sfpi::dst_reg[off_in1];
        sfpi::vFloat b_in0 = sfpi::dst_reg[off_in0 + 1];
        sfpi::vFloat b_in1 = sfpi::dst_reg[off_in1 + 1];
        sfpi::vFloat a_res;
        sfpi::vFloat b_res;
        if constexpr (BINOP == BinaryOp::ADD) {
            a_res = a_in0 + a_in1;
            b_res = b_in0 + b_in1;
        } else if constexpr (BINOP == BinaryOp::SUB) {
            a_res = a_in0 - a_in1;
            b_res = b_in0 - b_in1;
        } else if constexpr (BINOP == BinaryOp::RSUB) {
            a_res = a_in1 - a_in0;
            b_res = b_in1 - b_in0;
        } else {
            a_res = a_in0 * a_in1;
            b_res = b_in0 * b_in1;
        }
        sfpi::dst_reg[off_out] = a_res;
        sfpi::dst_reg[off_out + 1] = b_res;
        sfpi::dst_reg += 2;
    }
}

template <
    bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    DstRoundingMode dst_rounding_mode = DstRoundingMode::Default,
    // Row-loop unroll factor. Unrolled, the loop rolls into the replay buffer instead of a RISC
    // bnez loop. POW stays rolled: its body is SFPU-bound already, so unrolling only grows the
    // text and runs slower. A template parameter because `#pragma GCC unroll` only accepts a
    // literal or a bare template parameter.
    int UNROLL = (BINOP == BinaryOp::POW) ? 1 : 8>
inline void calculate_sfpu_binary(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr bool round_to_bf16_rne = (BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB) &&
                                       !is_fp32_dest_acc_en && dst_rounding_mode == DstRoundingMode::NearestEven;
    if constexpr (use_two_row_binary<BINOP, ITERATIONS, round_to_bf16_rne>) {
        calculate_sfpu_binary_two_row<BINOP, ITERATIONS>(dst_index_in0, dst_index_in1, dst_index_out);
        return;
    }
    // XLOGY: the log body's two polynomial constants are bound here and held in LREGs across the
    // loop; as literals inside the loop they would be re-materialised on every row.
    // Declared for every op but loaded only for XLOGY: sfpi does not drop an unused SFPLOADI.
    // Unassigned for every other op, so do not read them outside the XLOGY branch.
    sfpi::vFloat log_c;
    sfpi::vFloat log_d;
    if constexpr (BINOP == BinaryOp::XLOGY) {
        log_c = LogPoly::C;
        log_d = LogPoly::D;
    }
    // The bf16 RNE constants are bound outside the loop for the same reason (two SFPLOADI
    // per row otherwise). Unassigned unless round_to_bf16_rne, which also gates their use.
    sfpi::vUInt rne_bias;
    sfpi::vUInt rne_mask;
    if constexpr (round_to_bf16_rne) {
        rne_bias = kBf16RneBias;
        rne_mask = kBf16RneMask;
    }
    // NEXTAFTER: the +inf bit pattern its NaN classifier compares both magnitudes against, and
    // the smallest step away from zero (one ULP of the entry point's format), held in LREGs across
    // the loop for the same reason. Loaded only for NEXTAFTER; unassigned otherwise.
    sfpi::vInt inf_bits;
    sfpi::vFloat tiny;
    if constexpr (BINOP == BinaryOp::NEXTAFTER || BINOP == BinaryOp::NEXTAFTER_BF16) {
        inf_bits = 0x7F800000;
        tiny = sfpi::as<sfpi::vFloat>(sfpi::vInt((BINOP == BinaryOp::NEXTAFTER_BF16) ? 0x10000 : 1));
    }
    // SFPU microcode
#pragma GCC unroll UNROLL
    for (int d = 0; d < ITERATIONS; d++) {
        // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
        constexpr std::uint32_t dst_tile_size_sfpi = 32;
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat result = 0.0f;

        if constexpr (BINOP == BinaryOp::ADD) {
            result = in0 + in1;
        } else if constexpr (BINOP == BinaryOp::SUB) {
            result = in0 - in1;
        } else if constexpr (BINOP == BinaryOp::MUL) {
            result = in0 * in1;
        } else if constexpr (BINOP == BinaryOp::DIV) {
            result = in0 * sfpu_reciprocal_iter<2>(in1);
        } else if constexpr (BINOP == BinaryOp::RSUB) {
            result = in1 - in0;
        } else if constexpr (BINOP == BinaryOp::POW) {
            result = calculate_sfpu_binary_power(in0, in1);
        } else if constexpr (BINOP == BinaryOp::XLOGY) {
            if constexpr (is_fp32_dest_acc_en) {
                // ln(in1) on the register. The Dest round trip below (a store of in1, the
                // in-place log body's load and store, and a reload) is exact on a 32-bit Dest
                // except for its denormal flush, which the register body reproduces for
                // sign-clear in1; the guard turns the sign-set lanes, where the two differ,
                // into NaN. So this is bit-identical and four Dest accesses per row cheaper.
                result = _calculate_log_body_on_reg_(in1, log_c, log_d) * in0;
                v_if((in1 < 0.0f) || (in1 == nan)) { result = nan; }
                v_endif;
            } else {
                // The store to a 16-bit Dest truncates the log intermediate to the Dest format
                // before the multiply; kept so the result stays bit-identical on that Dest.
                v_if((in1 < 0.0f) || (in1 == nan)) { result = nan; }
                v_else {
                    sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = in1;
                    _calculate_log_body_(log_c, log_d, dst_index_out);
                    result = sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] * in0;
                }
                v_endif;
            }
        } else if constexpr (BINOP == BinaryOp::NEXTAFTER || BINOP == BinaryOp::NEXTAFTER_BF16) {
            // Step in0 one representable value toward in1. Consecutive floats of one sign are
            // consecutive integers when the bit pattern is read as an integer, so the step is taken
            // there: that gives one ULP at in0's own magnitude, which a fixed epsilon cannot.
            // bfloat16 keeps its mantissa in the top 16 bits of the fp32 dest register, so one of
            // its ULPs is 0x10000 there.
            constexpr int kUlpStep = (BINOP == BinaryOp::NEXTAFTER_BF16) ? 0x10000 : 1;
            // Every value is declared up front and nothing nests inside a v_else: the sfpi
            // predication pass does not survive a v_if nested inside a v_else here.
            sfpi::vInt bits = sfpi::as<sfpi::vInt>(in0);
            // A step of zero leaves in0 alone, which is what in0 == in1 wants.
            sfpi::vInt step = 0;
            // The bit pattern grows away from zero for either sign, so the direction of the step
            // depends on in0's sign as well as on which side in1 lies. The two sides are not
            // written symmetrically, and the asymmetry is load-bearing: sfpi lowers `in0 < 0.0f`
            // to an SFPSETCC on in0's bits, but `in0 <= 0.0f` has no SETCC mode and goes through
            // an SFPMAD negation, which flushes a denormal in0 to zero. The nested test below
            // uses that flush-based arm on the in0 > in1 side, so a positive denormal in0 with
            // in1 < in0 steps one ULP away from in1 (the largest denormal lands on +FLT_MIN); a
            // sign-bit test there would step it toward zero instead. The in0 < in1 side needs only
            // the sign bit, so it is one arm plus a flip.
            v_if(in0 < in1) { step = kUlpStep; }
            v_endif;
            v_if(in0 < 0.0f) { step = -step; }
            v_endif;
            v_if(in0 > in1) {
                step = -kUlpStep;
                // Nested on purpose: the inner SETCC narrows the outer predicate, so the
                // in1 - in0 difference is formed once for both arms.
                v_if(in0 <= 0.0f) { step = kUlpStep; }
                v_endif;
            }
            v_endif;
            result = sfpi::as<sfpi::vFloat>(bits + step);
            // Equal operands return the target. The direction tests above compare through a
            // subtraction, which is NaN for two equal infinities, so +inf against +inf would
            // step down to the largest finite value. Identical bit patterns settle it exactly.
            v_if(bits == sfpi::as<sfpi::vInt>(in1)) { result = in1; }
            v_endif;
            // Zeros need their own path: neither zero reaches its neighbour by stepping its own
            // pattern, and the sign of the answer comes from the target rather than from in0.
            // The guards test the magnitudes, not in0 and in1 directly, because SFPSETCC is
            // specified only for a comparand that is not negative zero (VectorUnit.md), and
            // in0 == 0.0f tests in0 - 0.0f, which is negative zero exactly when in0 is. Clearing
            // the sign first is what brings -0.0 into the guard.
            sfpi::vFloat mag_a = sfpi::setsgn(in0, 0);
            sfpi::vFloat mag_b = sfpi::setsgn(in1, 0);
            v_if(mag_a == 0.0f) {
                // The smallest step toward in1 carries in1's sign, except that a positive in1 the
                // direction compares flush to zero (+0, +denormal) keeps in0. For a zero in0 those
                // compares leave step non-zero exactly when in1 is normal or infinite.
                v_if(in1 < 0.0f || step != 0) { result = sfpi::copysgn(tiny, in1); }
                v_endif;
                // Equal operands return the target, so two zeros return in1's zero, which is not
                // always in0's: nextafter(+0, -0) is -0.
                v_if(mag_b == 0.0f) { result = in1; }
                v_endif;
            }
            v_endif;
            // A NaN in either operand has to propagate, and nothing above arranges that: SFPSETCC
            // is specified only for a comparand that is neither negative zero nor NaN, so the
            // direction predicates decide arbitrarily here. Measured on silicon, nextafter(1.0f,
            // NaN) stepped its operand and returned 1.0000001 rather than NaN. Classify on the
            // integer pattern instead -- exponent all ones with a non-zero mantissa -- the same
            // reason ckernel_sfpu_isclose.h reads bit patterns for its own Inf/NaN lanes. A
            // widened bfloat16 NaN has that exponent and a non-zero mantissa too, so this serves
            // both entry points unchanged. Last, so it wins over the direction and zero arms.
            // setsgn(x, 0) clears only the sign bit, so the magnitudes above are the masked patterns.
            v_if(sfpi::as<sfpi::vInt>(mag_a) > inf_bits || sfpi::as<sfpi::vInt>(mag_b) > inf_bits) { result = nan; }
            v_endif;
        }

        if constexpr (round_to_bf16_rne) {
            result = float32_to_bf16_rne(result, rne_bias, rne_mask);
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, BinaryOp BINOP, int ITERATIONS, bool is_fp32_dest_acc_en>
inline void calculate_sfpu_binary_mul(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    // A 16-bit Dest rounds the product to bf16 in software and stores x * 0 as +0, so it keeps the
    // one-row body.
    if constexpr (use_two_row_binary<BinaryOp::MUL, ITERATIONS, !is_fp32_dest_acc_en>) {
        calculate_sfpu_binary_two_row<BinaryOp::MUL, ITERATIONS>(dst_index_in0, dst_index_in1, dst_index_out);
        return;
    }
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    // RNE constants bound once per face, not re-materialised on every row.
    // Unassigned unless round_to_bf16_rne, which also gates their use.
    constexpr bool round_to_bf16_rne = !is_fp32_dest_acc_en;
    sfpi::vUInt rne_bias;
    sfpi::vUInt rne_mask;
    if constexpr (round_to_bf16_rne) {
        rne_bias = kBf16RneBias;
        rne_mask = kBf16RneMask;
    }
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];

        sfpi::vFloat result = in0 * in1;

        if constexpr (round_to_bf16_rne) {
            // Software RNE approach (kept for reference):
            result = float32_to_bf16_rne(result, rne_bias, rne_mask);
            // To match FPU behaviour for bfloat16 multiplication, 0 * x = 0 and x * 0 = 0
            v_if(in0 == 0 || in1 == 0) { result = 0.0f; }
            v_endif;
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, BinaryOp BINOP, int ITERATIONS, bool is_fp32_dest_acc_en>
inline void calculate_sfpu_binary_div(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    if constexpr (ITERATIONS == 8) {
        {
            const std::uint32_t a0 = dst_index_in0 * 64, a1 = dst_index_in1 * 64, ao = dst_index_out * 64;
            if constexpr (!is_fp32_dest_acc_en) {
                TTI_SFPLOADI(6, 0, 32640);
                TTI_SFPLOADI(7, 2, 32767);
                TTI_REPLAY(0, 12, 1, 1);
                TT_SFPLOAD(3, 0, 3, a1);
                TTI_SFPMOV(0, 3, 1, 2);
                TTI_SFPSETMAN(0, 11, 1, 0);
                TTI_SFPMAD(12, 1, 13, 0, 0);
                TTI_SFPNOT(0, 3, 4, 0);
                TTI_SFPMAD(0, 1, 14, 0, 0);
                TTI_SFPSETMAN(0, 4, 4, 1);
                TTI_SFPMAD(1, 0, 10, 5, 0);
                TTI_SFPMULI(16128, 4, 0);
                TTI_SFPMAD(0, 5, 0, 0, 0);
                TT_SFPLOAD(2, 0, 3, a0);
                TTI_SFPMAD(1, 0, 10, 1, 0);
                TTI_SFPNOP;
                TTI_SFPMAD(0, 1, 0, 0, 0);
                TTI_SFPMOV(0, 3, 1, 2);
                TTI_SFPMUL(0, 4, 9, 0, 0);
                TTI_SFPNOP;
                TTI_SFPSETSGN(0, 0, 1, 0);
                TTI_SFPMUL(2, 1, 9, 1, 0);
                TTI_SFPNOP;
                TTI_SFPMOV(0, 1, 0, 2);
                TTI_SFPSETCC(0, 3, 0, 6);
                TTI_SFPMOV(0, 2, 0, 0);
                TTI_SFPSETSGN(0, 6, 0, 0);
                TTI_SFPSETCC(0, 2, 0, 6);
                TTI_SFPLOADI(0, 0, 32704);
                TTI_SFPENCC(3, 0, 0, 10);
                TTI_SFPMOV(0, 0, 1, 2);
                TTI_SFPSHFT(4080, 0, 1, 1);
                TTI_SFPLOADI(2, 2, 1);
                TTI_SFPAND(0, 2, 1, 0);
                TTI_SFPIADD(0, 7, 0, 4);
                TTI_SFPIADD(0, 1, 0, 4);
                TTI_SFPLOADI(1, 0, 65535);
                TTI_SFPAND(0, 1, 0, 0);
                TT_SFPSTORE(0, 0, 2, ao);
#pragma GCC unroll 1
                for (int d = 1; d < ITERATIONS; d++) {
                    TTI_REPLAY(0, 12, 0, 0);
                    TTI_SFPNOP;
                    TTI_SFPMAD(0, 1, 0, 0, 0);
                    TTI_SFPMOV(0, 3, 1, 2);
                    TTI_SFPMUL(0, 4, 9, 0, 0);
                    TTI_SFPNOP;
                    TTI_SFPSETSGN(0, 0, 1, 0);
                    TTI_SFPMUL(2, 1, 9, 1, 0);
                    TTI_SFPNOP;
                    TTI_SFPMOV(0, 1, 0, 2);
                    TTI_SFPSETCC(0, 3, 0, 6);
                    TTI_SFPMOV(0, 2, 0, 0);
                    TTI_SFPSETSGN(0, 6, 0, 0);
                    TTI_SFPSETCC(0, 2, 0, 6);
                    TTI_SFPLOADI(0, 0, 32704);
                    TTI_SFPENCC(3, 0, 0, 10);
                    TTI_SFPMOV(0, 0, 1, 2);
                    TTI_SFPSHFT(4080, 0, 1, 1);
                    TTI_SFPLOADI(2, 2, 1);
                    TTI_SFPAND(0, 2, 1, 0);
                    TTI_SFPIADD(0, 7, 0, 4);
                    TTI_SFPIADD(0, 1, 0, 4);
                    TTI_SFPLOADI(1, 0, 65535);
                    TTI_SFPAND(0, 1, 0, 0);
                    TT_SFPSTORE(0, 0, 2, ao);
                }
                return;
            }
            if constexpr (is_fp32_dest_acc_en) {
                TTI_REPLAY(0, 16, 1, 1);
                TT_SFPLOAD(2, 0, 3, a1);
                TTI_SFPSETEXP(127, 2, 0, 1);
                TTI_SFPSETSGN(1, 0, 5, 1);
                TTI_SFPMAD(12, 5, 13, 1, 0);
                TT_SFPLOAD(3, 0, 3, a0);
                TTI_SFPMAD(1, 5, 14, 1, 0);
                TTI_SFPSETEXP(127, 3, 4, 1);
                TTI_SFPMAD(5, 1, 10, 6, 0);
                TTI_SFPEXEXP(0, 2, 0, 0);
                TTI_SFPMAD(1, 6, 1, 1, 0);
                TTI_SFPEXEXP(0, 3, 7, 1);
                TTI_SFPMUL(4, 1, 9, 6, 0);
                TTI_SFPNOP;
                TTI_SFPMAD(6, 5, 4, 4, 0);
                TTI_SFPMOV(0, 0, 5, 2);
                TTI_SFPMAD(4, 1, 6, 4, 0);
                TTI_SFPIADD(0, 7, 5, 6);
                TTI_SFPEXEXP(0, 4, 1, 1);
                TTI_SFPIADD(0, 5, 1, 4);
                TTI_SFPIADD(1, 1, 6, 5);
                TTI_SFPSETMAN(0, 2, 5, 1);
                TTI_SFPSHFT(4095, 0, 1, 1);
                TTI_SFPSHFT(4095, 0, 6, 1);
                TTI_SFPSETEXP(0, 5, 6, 0);
                TTI_SFPSETEXP(0, 4, 1, 0);
                TTI_SFPMUL(1, 6, 9, 4, 0);
                TTI_SFPIADD(4095, 7, 1, 9);
                TTI_SFPIADD(3841, 7, 7, 1);
                TTI_SFPIADD(126, 0, 1, 9);
                TTI_SFPIADD(3968, 0, 0, 1);
                TTI_SFPCOMPC(0, 0, 0, 0);
                TTI_SFPLOADI(0, 0, 32640);
                TTI_SFPXOR(0, 0, 5, 0);
                TTI_SFPMUL(3, 5, 9, 4, 0);
                TTI_SFPSETSGN(0, 2, 1, 1);
                TTI_SFPIADD(0, 0, 1, 2);
                TTI_SFPMOV(0, 2, 4, 0);
                TTI_SFPENCC(3, 0, 0, 10);
                TT_SFPSTORE(4, 0, 2, ao);
#pragma GCC unroll 1
                for (int d = 1; d < ITERATIONS; d++) {
                    TTI_REPLAY(0, 16, 0, 0);
                    TTI_SFPIADD(0, 7, 5, 6);
                    TTI_SFPEXEXP(0, 4, 1, 1);
                    TTI_SFPIADD(0, 5, 1, 4);
                    TTI_SFPIADD(1, 1, 6, 5);
                    TTI_SFPSETMAN(0, 2, 5, 1);
                    TTI_SFPSHFT(4095, 0, 1, 1);
                    TTI_SFPSHFT(4095, 0, 6, 1);
                    TTI_SFPSETEXP(0, 5, 6, 0);
                    TTI_SFPSETEXP(0, 4, 1, 0);
                    TTI_SFPMUL(1, 6, 9, 4, 0);
                    TTI_SFPIADD(4095, 7, 1, 9);
                    TTI_SFPIADD(3841, 7, 7, 1);
                    TTI_SFPIADD(126, 0, 1, 9);
                    TTI_SFPIADD(3968, 0, 0, 1);
                    TTI_SFPCOMPC(0, 0, 0, 0);
                    TTI_SFPLOADI(0, 0, 32640);
                    TTI_SFPXOR(0, 0, 5, 0);
                    TTI_SFPMUL(3, 5, 9, 4, 0);
                    TTI_SFPSETSGN(0, 2, 1, 1);
                    TTI_SFPIADD(0, 0, 1, 2);
                    TTI_SFPMOV(0, 2, 4, 0);
                    TTI_SFPENCC(3, 0, 0, 10);
                    TT_SFPSTORE(4, 0, 2, ao);
                }
                return;
            }
        }
    }
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];

        sfpi::vFloat result;
        if constexpr (is_fp32_dest_acc_en) {
            // Refine signed mantissas with magnitudes in [1, 2), so neither the
            // reciprocal nor the residual underflows, then restore the exponent.
            sfpi::vFloat ma = sfpi::setexp(in0, 127);
            sfpi::vFloat mb = sfpi::setexp(in1, 127);
            // One Newton step suffices when the residual uses a single multiply-add.
            sfpi::vFloat r = sfpu_reciprocal_iter<1 /*max_iter*/, false /*round_to_bf16*/, true /*normalized*/>(mb);
            sfpi::vFloat q = ma * r;
            // Wormhole SFPMAD has no subtract modifier: negate an operand first.
            sfpi::vFloat residual = ma + q * (-mb);
            q = q + residual * r;

            sfpi::vInt ea = sfpi::exexp(in0, sfpi::ExponentMode::Biased);
            // eb is unbiased, which absorbs the bias in exponent below.
            sfpi::vInt eb = sfpi::exexp(in1);
            // Split exponent restoration between two factors. Their product
            // supplies hardware overflow/underflow handling, while power-of-two
            // scaling is exact for normal results.
            sfpi::vInt exponent = ea - eb + sfpi::exexp(q, sfpi::ExponentMode::Biased);
            sfpi::vInt half = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(exponent) >> 1);
            result = sfpi::setexp(q, half) * sfpi::setexp(sfpi::vFloat(1.0f), exponent - half);

            // For exceptional inputs only the reciprocal's sign and zero/Inf
            // classification matter. Inverting its exponent gives Inf for zero,
            // zero for Inf/NaN, and a finite nonzero scale for every normal divisor.
            // XOR inverts the exponent but keeps the divisor's sign, avoiding a copysgn.
            // Normal inputs have biased exponents in [1, 254], or unbiased exponents
            // in [-126, 127]; zero/subnormal and Inf/NaN fall outside. Each bound is a
            // sign test on SFPIADD, and the compares narrow lanes without SFPAND.
            v_if(!(ea >= 1 && ea < 255 && eb >= -126 && eb < 128)) {
                sfpi::vInt inf_bits = 0x7f800000;
                // Clear the mantissa first so XOR can reuse the scale register.
                sfpi::vInt scale_bits = sfpi::as<sfpi::vInt>(sfpi::setman(in1, 0));
                sfpi::vFloat scale = sfpi::as<sfpi::vFloat>(scale_bits ^ inf_bits);
                result = in0 * scale;
                // The zero scale would hide NaN divisors, so propagate them.
                v_and(sfpi::as<sfpi::vInt>(sfpi::setsgn(in1, 0)) > inf_bits);
                result = in1;
            }
            v_endif;
        } else {
            result = in0 * sfpu_reciprocal_iter<2>(in1);
            v_if(in1 == 0) {
                v_if(in0 == 0) { result = std::numeric_limits<float>::quiet_NaN(); }
                v_else {
                    result = std::numeric_limits<float>::infinity();
                    result = sfpi::copysgn(result, in0);
                }
                v_endif;
            }
            v_endif;
        }

        if constexpr (!is_fp32_dest_acc_en) {
            // software RNE approach:
            result = float32_to_bf16_rne(result);
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE /*unused*/, BinaryOp BINOP>
inline void sfpu_binary_init() {
    if constexpr (BINOP == BinaryOp::DIV || BINOP == BinaryOp::POW) {
        // Initialisation for use of sfpu_reciprocal_iter<2> in DIV or POW.
        sfpu_reciprocal_init<false>();
        if constexpr (BINOP == BinaryOp::DIV) {
            addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
        }
    } else if constexpr (BINOP == BinaryOp::XLOGY) {
        _init_log_<APPROXIMATION_MODE>();
    }
}

}  // namespace sfpu
}  // namespace ckernel
