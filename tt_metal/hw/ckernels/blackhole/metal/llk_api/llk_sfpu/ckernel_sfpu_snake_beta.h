// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "sfpi.h"
#include "ckernel_sfpu_recip.h"

namespace ckernel::sfpu {

constexpr float SNAKE_BETA_ONE_OVER_PI = 0.318309886183791f;
constexpr float SNAKE_BETA_PI = 3.141592653589793f;

// An fp32 literal as two separate SFPLOADI instructions. sfpi::vFloat(float) emits the same two instructions,
// but always next to each other; split, each one can sit between a multiply-add and the instruction that reads
// its result, where the hardware would otherwise hold the reader for one cycle.
// Low half: LReg = {0, bits[15:0]}, writes the whole register.
sfpi_inline sfpi::vFloat snake_beta_literal_low(float literal) {
    return __builtin_rvtt_sfploadi(
        ckernel::instrn_buffer,
        __builtin_bit_cast(std::uint32_t, literal) & 0xFFFFu,
        0 /*insn*/,
        0 /*id*/,
        sfpi::SFPLOADI_MOD0_USHORT);
}
// High half: LReg[31:16] = bits[31:16], LReg[15:0] kept. `low` is the value snake_beta_literal_low returned for
// the same literal.
sfpi_inline sfpi::vFloat snake_beta_literal_high(sfpi::vFloat low, float literal) {
    return __builtin_rvtt_sfploadi_lv(
        ckernel::instrn_buffer,
        low.get(),
        __builtin_bit_cast(std::uint32_t, literal) >> 16,
        0 /*insn*/,
        0 /*id*/,
        sfpi::SFPLOADI_MOD0_UPPER);
}

// SnakeBeta activation: y = x + sin²(α·x) / β.
// Range-reduces α·x to (-π/2, π/2] then evaluates sin(a) via the calculate_sine() minimax
// polynomial; sin² is even, so no quadrant sign-fix is needed. Valid for |α·x| < 32767·π
// (≈1.03e5) before convert<vSMag16> saturates.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, DataFormat data_format, int ITERATIONS = 8>
inline void calculate_snake_beta(uint dst_index_x, uint dst_index_alpha, uint dst_index_beta, uint dst_index_out) {
    static_assert(
        data_format == DataFormat::Float32 || data_format == DataFormat::Float16_b,
        "snake_beta supports only Float32 and Float16_b");

    constexpr uint dst_tile_size_sfpi = 32;

    // sin(a) minimax coefficients on a ∈ (-π/2, π/2]; mirror calculate_sine().
    constexpr float fp32_C3 = 0x1.5dc908p-19f;
    constexpr float fp32_C2 = -0x1.9f70fp-13f;
    constexpr float fp32_C1 = 0x1.110edap-7f;
    constexpr float fp32_C0 = -0x1.55554cp-3f;
    constexpr float bf16_C2 = -0x1.8b10a4p-13f;
    constexpr float bf16_C1 = 0x1.10c2a2p-7f;
    constexpr float bf16_C0 = -0x1.5554a4p-3f;

    // 2 NR iters for fp32 (≤1 ULP), 1 for bf16 (≤0.5 ULP).
    constexpr int RECIP_ITER = is_fp32_dest_acc_en ? 2 : 1;

    // Loop-invariant constants: 1/π and π are in vConstFloatPrgm1/2 from snake_beta_init (Prgm0 is the
    // reciprocal's 2.0f), the highest sine coefficient is loaded once here and kept in the one free LReg.
    // sfpi (through 7.89.0) never hoists a literal out of a loop by itself: each costs an SFPLOADI pair per row.
    sfpi::vFloat c_top = is_fp32_dest_acc_en ? fp32_C3 : bf16_C2;
    // The other coefficients of the Horner chain, highest order first: c_hi is added in its first step, c_lo in
    // the next one. fp32 has one more (fp32_C0), named in its branch below.
    constexpr float c_hi = is_fp32_dest_acc_en ? fp32_C2 : bf16_C1;
    constexpr float c_lo = is_fp32_dest_acc_en ? fp32_C1 : bf16_C0;

    // Order of the row body. The arithmetic is one chain of multiply-adds in which every step reads the result
    // of the step before, and a multiply-add result is written one cycle late: an instruction that reads it
    // directly behind is held for a cycle. The instructions that do not depend on the chain (the two halves of
    // each coefficient, the load of beta, a³, the reciprocal of beta) are therefore placed between the steps,
    // one per step, and the compiler keeps this order. The values and the operations are those of
    //   r = c * PolynomialEvaluator::eval(s, C0, C1, ..., c_top) + a;   result = x + r² * (1 / beta).
    // The row ends with the store, which steps Dest through ADDR_MOD_6 (Dest += 2) instead of dst_reg++.
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[dst_index_x * dst_tile_size_sfpi];
        sfpi::vFloat alpha = sfpi::dst_reg[dst_index_alpha * dst_tile_size_sfpi];

        sfpi::vFloat ax = alpha * x;
        sfpi::vFloat k_hi = snake_beta_literal_low(c_hi);

        // a = (ax/π - round(ax/π)) * π, single-stage reduction via convert<vSMag16>.
        sfpi::vFloat ax_over_pi = ax * sfpi::vConstFloatPrgm1;
        k_hi = snake_beta_literal_high(k_hi, c_hi);
        sfpi::vSMag16 k = sfpi::convert<sfpi::vSMag16>(ax_over_pi, sfpi::RoundMode::Nearest);
        sfpi::vFloat k_f = sfpi::convert<sfpi::vFloat>(k, sfpi::RoundMode::Nearest);
        sfpi::vFloat a = ax_over_pi - k_f;
        sfpi::vFloat k_lo = snake_beta_literal_low(c_lo);
        a = a * sfpi::vConstFloatPrgm2;
        k_lo = snake_beta_literal_high(k_lo, c_lo);

        // sin(a) = a + a·s·poly(s), s = a².  poly(s) is a Horner chain from c_top down.
        sfpi::vFloat s = a * a;
        sfpi::vFloat c;
        sfpi::vFloat poly;
        if constexpr (is_fp32_dest_acc_en) {
            sfpi::vFloat k_0 = snake_beta_literal_low(fp32_C0);
            poly = k_hi + s * c_top;
            c = a * s;  // a³
            poly = k_lo + s * poly;
            k_0 = snake_beta_literal_high(k_0, fp32_C0);
            poly = k_0 + s * poly;
        } else {
            poly = k_hi + s * c_top;
            c = a * s;  // a³
            poly = k_lo + s * poly;
        }
        sfpi::vFloat beta = sfpi::dst_reg[dst_index_beta * dst_tile_size_sfpi];
        sfpi::vFloat r = c * poly + a;

        sfpi::vFloat sin2_ax = r * r;
        sfpi::vFloat inv_beta = sfpu_reciprocal_iter<RECIP_ITER>(beta);
        sfpi::vFloat result = x + sin2_ax * inv_beta;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode(ADDR_MOD_6) = result;
    }
}

template <bool APPROXIMATE>
inline void snake_beta_init() {
    // Common SFPU init (SFPU config register + counter reset), then the op-specific
    // reciprocal setup below -- one self-contained init, matching exp_init. snake_beta uses ADDR_MOD_7 for
    // its loads and ADDR_MOD_6 for its store, at their invariants (zero advance, Dest += 2).
    sfpu::_init_sfpu_config_reg();
    math::reset_counters(p_setrwc::SET_ABD_F);
    // The body runs sfpu_reciprocal_iter's Newton step in every mode, so program its 2.0 constant in every mode:
    // sfpu_reciprocal_init<true> leaves vConstFloatPrgm0 to whichever init ran before.
    sfpu_reciprocal_init<false /*APPROXIMATE*/>();
    // Prgm0 = 2.0f from the reciprocal init; Prgm1/2 hold the range reduction's 1/π and π, read by
    // calculate_snake_beta on every row.
    sfpi::vConstFloatPrgm1 = SNAKE_BETA_ONE_OVER_PI;
    sfpi::vConstFloatPrgm2 = SNAKE_BETA_PI;
}

}  // namespace ckernel::sfpu
