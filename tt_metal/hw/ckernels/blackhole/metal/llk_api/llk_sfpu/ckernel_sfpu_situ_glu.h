// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_softcap.h"
#include "ckernel_sfpu_tanh.h"

// SiTU-GLU activation, a fused binary SFPU op:
//
//   situ_a  = beta_gate * tanh(gate / beta_gate) * sigmoid(gate)
//   up_half = beta_up   * tanh(up   / beta_up)
//   result  = situ_a * up_half
//
// gate and up are pinned in dst simultaneously, so the activation runs in one pass with no
// intermediate materialized to L1/DRAM. See api/compute/situ_glu.h for the kernel-facing API.
//
// Init: tanh_init claims all three vConstFloatPrgm registers, so the sigmoid half cannot use
// the stock reciprocal -- see _situ_glu_reciprocal_ below.

namespace ckernel::sfpu {

// Betas are compile-time so the kernel never divides and no LReg holds them.
struct SituGluConfigKimi {
    static constexpr float beta_gate = 4.0f;
    static constexpr float beta_up = 25.0f;
};

// Newton reciprocal with 2.0 as a literal. The stock sfpu_reciprocal_iter reads that
// constant from vConstFloatPrgm0, which tanh_init has loaded with a tanh coefficient.
// Identical to sfpu_reciprocal_iter for MAX_ITER >= 1, the only values instantiated here;
// it drops the stock MAX_ITER == 0 case, which returns the raw estimate. Keep in sync with recip.h.
template <int MAX_ITER>
sfpi_inline sfpi::vFloat _situ_glu_reciprocal_(const sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::approx_recip(x);
    // t is negated so NaN detection is a sign check (comparisons against NaN are all
    // false, keeping the correct seed for x=0/inf). `- 0.0f` is SFPMAD shape and
    // preserves signed zero.
    sfpi::vFloat t = x * y - 2.0f;
    if constexpr (MAX_ITER > 1) {
        sfpi::vFloat y1 = y * -t - 0.0f;
        v_if(t < 0) {
            t = x * y1 - 2.0f;
            y = y1 * -t - 0.0f;
        }
        v_endif;
    } else {
        v_if(t < 0) { y = y * -t - 0.0f; }
        v_endif;
    }
    return y;
}

// sigmoid(x) = 1 / (1 + exp(-x)); both exp variants are free of vConstFloatPrgm.
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _situ_glu_sigmoid_(sfpi::vFloat x) {
    sfpi::vFloat exp_neg_x;
    if constexpr (is_fp32_dest_acc_en) {
        exp_neg_x = _sfpu_exp_accurate_<true>(-x);
    } else {
        exp_neg_x = _sfpu_exp_21f_bf16_<true>(-x);
    }
    return _situ_glu_reciprocal_<is_fp32_dest_acc_en ? 2 : 1>(1.0f + exp_neg_x);
}

// softcap(gate) and softcap(up) of one row in step: every operation is issued for the up half and then for the
// gate half, so a multiply-add is never followed by the instruction that reads its result and no cycle is lost
// waiting for it. The three literal coefficients are loaded once for both halves.
// The arithmetic of each half is that of _sfpu_softcap_ (same operations, same operands, same order), so the
// results are bit-identical. Keep the two in step.
//
// This is a third hand-written copy of the tanh Horner chain, next to _sfpu_tanh_polynomial_ and
// _sfpu_tanh_polynomial_x2_ in ckernel_sfpu_tanh.h. The paired helper there is not reused because it takes c1 as
// an sfpi::vFloat argument, which stays live through its whole body: with the raw gate also live that is a ninth
// LReg, and the kernel does not compile ("too few lregs to hold live values"). Here c1 is loaded after c2 is dead.
// TANH_POLY_C1..C3 are shared by name, but a change to the shape of the chain (its degree, or which coefficients
// tanh_init programs into vConstFloatPrgm0/1/2) has to be made here by hand.
//
// Six LRegs hold the two halves (x * inv_beta, its magnitude, the Horner accumulator), one holds the raw gate
// for the sigmoid and the last one takes c3, c2 and c1 in turn (and inv_beta / beta when they are not
// immediates), each loaded once per row.
// Reads vConstFloatPrgm0/1/2 from situ_glu_init().
template <class Config>
sfpi_inline void _situ_glu_softcap_x2_(
    sfpi::vFloat& cap_gate, sfpi::vFloat& cap_up, sfpi::vFloat gate, sfpi::vFloat up) {
    constexpr float beta_gate = Config::beta_gate;
    constexpr float inv_beta_gate = 1.0f / Config::beta_gate;
    constexpr float beta_up = Config::beta_up;
    constexpr float inv_beta_up = 1.0f / Config::beta_up;

    sfpi::vFloat x1 = up * sfpi::vFloat(inv_beta_up);
    sfpi::vFloat x0 = gate * sfpi::vFloat(inv_beta_gate);
    sfpi::vFloat a1 = sfpi::abs(x1);
    sfpi::vFloat a0 = sfpi::abs(x0);

    sfpi::vFloat r1 = a1 * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
    sfpi::vFloat r0 = a0 * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
    r1 = a1 * r1 + sfpi::vConstFloatPrgm2;
    r0 = a0 * r0 + sfpi::vConstFloatPrgm2;
    sfpi::vFloat c3 = TANH_POLY_C3;
    r1 = a1 * r1 + c3;
    r0 = a0 * r0 + c3;
    sfpi::vFloat c2 = TANH_POLY_C2;
    r1 = a1 * r1 + c2;
    r0 = a0 * r0 + c2;
    sfpi::vFloat c1 = TANH_POLY_C1;
    r1 = a1 * r1 + c1;
    r0 = a0 * r0 + c1;
    r1 = a1 * r1 + 0.0f;
    r0 = a0 * r0 + 0.0f;

    r1 = sfpi::min(r1, 1.0f);
    r0 = sfpi::min(r0, 1.0f);
    r1 = sfpi::copysgn(r1, x1);
    r0 = sfpi::copysgn(r0, x0);

    cap_up = r1 * sfpi::vFloat(beta_up);
    cap_gate = r0 * sfpi::vFloat(beta_gate);
}

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8, class Config = SituGluConfigKimi>
inline void calculate_situ_glu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr uint dst_tile_size = 32;  // 32 rows per tile in SFPU addressing

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        sfpi::vFloat up = sfpi::dst_reg[up_tile_idx * dst_tile_size];

        sfpi::vFloat cap_gate, cap_up;
        _situ_glu_softcap_x2_<Config>(cap_gate, cap_up, gate, up);

        // sigmoid takes the raw gate, not the capped value.
        sfpi::vFloat situ_a = cap_gate * _situ_glu_sigmoid_<is_fp32_dest_acc_en>(gate);

        sfpi::vFloat result = situ_a * cap_up;
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        // ADDR_MOD_6 (dest += 2, set by the hw configure) advances Dest by one row: no separate dst_reg++.
        sfpi::dst_reg[out_tile_idx * dst_tile_size].mode(ADDR_MOD_6) = result;
    }
}

inline void situ_glu_init() {
    // One tanh init serves the whole op; the sigmoid half claims no vConstFloatPrgm.
    tanh_init</*APPROXIMATION_MODE=*/false, /*is_fp32_dest_acc_en=*/false>();
}

}  // namespace ckernel::sfpu
