// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/compute_kernel_api.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "ckernel_sfpu_polyval.h"
#include "ckernel_sfpu_tanh.h"
#endif

// relu(16 * tanh(x / 16))^2 in place on one DEST tile, for the NON_GATED routed-expert epilogue. BIT-IDENTICAL to
// ckernel::sfpu::calculate_relu2_softcap (ckernel_sfpu_situ_glu.h) in fewer SFPU instructions. That function is
// issue-bound on the MATH RISC (about one instruction a cycle) and spends 29 instructions per 32-lane row: the three
// Sollya coefficients without a programmable constant register are re-loaded (an SFPLOADI pair each) on every row and
// the row loop is not unrolled. Here they are loaded once per face into LRegs and the loop is unrolled.
//
// The relu moves to the input: the reference computes t = copysign(min(p(|x|), 1), x) with p the tanh Horner
// polynomial of _sfpu_tanh_polynomial_, then max(16 t, 0)^2 (as a compare and a conditional zero). Here it is
// p(max(x, 0)) with no sign restore and no final relu:
//   * x > 0: max(x, 0) == |x| == x, and p(v) > 0 for every v > 0 (checked over all positive bf16 x: min p(v)/v is
//     0.28, far from any rounding), so the copysign and the final max are no-ops -- the same MADs on the same values.
//   * x <= 0 (incl. -0): the reference gives (16 * -min(p(|x|), 1))^2 zeroed by the relu, i.e. +0 (a -0 squares to
//     +0); here v = +0, p(0) = 0 * (...) + 0 = +0, and min / scale / square keep it +0.
// Same coefficients in the same Horner order, same bf16 rounding of the square.
//
// Needs the tanh constants in vConstFloatPrgm0..2, i.e. situ_glu_tile_init() / tanh_init<false>.
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_relu2_softcap_hoisted(const uint tile_idx, const uint, const uint) {
    constexpr float cap = 16.0f;
    constexpr float inv_cap = 1.0f / 16.0f;
    constexpr uint dst_tile_size = 32;  // 32 rows per tile in SFPU addressing
    const sfpi::vFloat c1 = TANH_POLY_C1;
    const sfpi::vFloat c2 = TANH_POLY_C2;
    const sfpi::vFloat c3 = TANH_POLY_C3;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat val = sfpi::max(sfpi::dst_reg[tile_idx * dst_tile_size] * inv_cap, 0.0f);
        sfpi::vFloat t = PolynomialEvaluator::eval(
            val, 0.0f, c1, c2, c3, sfpi::vConstFloatPrgm2, sfpi::vConstFloatPrgm1, sfpi::vConstFloatPrgm0);
        t = sfpi::min(t, 1.0f);
        const sfpi::vFloat capped = t * cap;
        sfpi::vFloat result = capped * capped;
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[tile_idx * dst_tile_size] = result;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
ALWI void relu2_softcap_hoisted_tile(uint32_t idst, VectorMode vector_mode = VectorMode::RC) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_relu2_softcap_hoisted,
        (DST_ACCUM_MODE, 8 /* ITERATIONS */),
        idst,
        idst,
        idst,
        vector_mode)));
}
}  // namespace ckernel
