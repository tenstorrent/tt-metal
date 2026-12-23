// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "ckernel_sfpu_tanh.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {

// softcap(x) = beta * tanh(x / beta). The caller precomputes 1/beta so the kernel never
// divides (same contract as celu's alpha / alpha_recip).
//
// Always the Sollya polynomial, never _sfpu_tanh_fp32_accurate_: the accurate tanh plus a
// runtime beta exhausts the SFPU LReg file, a hard compile abort rather than a slowdown.
// Use tanh_tile if fp32-grade tanh is needed.
//
// +/-Inf clamps to +/-beta; NaN does not propagate and -0.0 comes back as +0.0 (measured),
// both matching stock calculate_tanh / tanh_tile rather than torch. Leaves rounding to the
// caller, so fused callers can round once at the end.
sfpi_inline sfpi::vFloat _sfpu_softcap_(sfpi::vFloat x, sfpi::vFloat beta, sfpi::vFloat inv_beta) {
    return _sfpu_tanh_polynomial_(x * inv_beta) * beta;
}

inline void softcap_init() { tanh_init</*APPROXIMATION_MODE=*/false, /*is_fp32_dest_acc_en=*/false>(); }

// Two Dest rows through _sfpu_softcap_ in step: every operation is issued for row 0 and then for row 1, so a
// multiply-add is never followed by the instruction that reads its result and no cycle is lost waiting for it.
// The arithmetic of each row is that of _sfpu_softcap_ (same operations, same operands, same order), so the
// results are bit-identical. Keep the two in step.
//
// The Horner chain, the clamp and the sign restore below are also in ckernel_sfpu_tanh.h, as _sfpu_tanh_polynomial_
// (one row; _sfpu_softcap_ calls it) and as _sfpu_tanh_polynomial_x2_ (two rows): a change to the polynomial must be
// made in all three. _sfpu_tanh_polynomial_x2_ is not called here because that changes the instruction stream of
// this kernel (tried with sfpi 8.7.0; it compiles). Its multiply-adds take the accumulator as the first factor
// instead of the second and its last step is an SFPMUL instead of an SFPMAD; it clamps and restores the sign row by
// row (SFPSWAP, SFPSETSGN, SFPSWAP, SFPSETSGN) where this body issues both SFPSWAPs first; and the 16-bit Dest
// build gets one more instruction per pair of rows (an SFPMOV).
//
// Six LRegs hold the two rows (x * inv_beta, its magnitude, the Horner accumulator). One more holds c1 for the
// whole call (see calculate_softcap) and the last one takes inv_beta, c3, c2 and beta in turn, each loaded once
// and used by both rows. The first store advances Dest by one row through ADDR_MOD_6 (dest += 2, set by the hw
// configure), so the second store addresses offset 0 again and no separate counter instruction is needed.
// Reads vConstFloatPrgm0/1/2 from softcap_init().
template <bool is_fp32_dest_acc_en>
sfpi_inline void _calculate_softcap_x2_(const float beta, const float inv_beta, sfpi::vFloat c1) {
    sfpi::vFloat scale = inv_beta;
    sfpi::vFloat x0 = sfpi::dst_reg[0];
    sfpi::vFloat x1 = sfpi::dst_reg[1];
    x0 = x0 * scale;
    x1 = x1 * scale;
    sfpi::vFloat a0 = sfpi::abs(x0);
    sfpi::vFloat a1 = sfpi::abs(x1);

    sfpi::vFloat r0 = a0 * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
    sfpi::vFloat r1 = a1 * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
    r0 = a0 * r0 + sfpi::vConstFloatPrgm2;
    r1 = a1 * r1 + sfpi::vConstFloatPrgm2;
    sfpi::vFloat c3 = TANH_POLY_C3;
    r0 = a0 * r0 + c3;
    r1 = a1 * r1 + c3;
    sfpi::vFloat c2 = TANH_POLY_C2;
    r0 = a0 * r0 + c2;
    r1 = a1 * r1 + c2;
    r0 = a0 * r0 + c1;
    r1 = a1 * r1 + c1;
    r0 = a0 * r0 + 0.0f;
    r1 = a1 * r1 + 0.0f;

    r0 = sfpi::min(r0, 1.0f);
    r1 = sfpi::min(r1, 1.0f);
    r0 = sfpi::copysgn(r0, x0);
    r1 = sfpi::copysgn(r1, x1);

    sfpi::vFloat b = beta;
    r0 = r0 * b;
    r1 = r1 * b;
    // Round after the beta rescale, not before: the multiply amplifies discarded bits.
    if constexpr (!is_fp32_dest_acc_en) {
        r0 = sfpi::convert<sfpi::vFloat16b>(r0, sfpi::RoundMode::Nearest);
        r1 = sfpi::convert<sfpi::vFloat16b>(r1, sfpi::RoundMode::Nearest);
    }

    sfpi::dst_reg[0].mode(ADDR_MOD_6) = r0;
    sfpi::dst_reg[0].mode(ADDR_MOD_6) = r1;
}

// beta and its reciprocal arrive as fp32 bit patterns.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en = false, int ITERATIONS = 8>
inline void calculate_softcap(std::uint32_t param0, std::uint32_t param1) {
    const float beta = Converter::as_float(param0);
    const float inv_beta = Converter::as_float(param1);

    if constexpr (ITERATIONS >= 2) {
        // c1 stays in an LReg for the whole call; the other constants share the remaining LReg, see
        // _calculate_softcap_x2_.
        sfpi::vFloat c1 = TANH_POLY_C1;
        for (int d = 0; d < ITERATIONS / 2; d++) {
            _calculate_softcap_x2_<is_fp32_dest_acc_en>(beta, inv_beta, c1);
        }
    }

    if constexpr (ITERATIONS % 2 != 0) {
        // Round after the beta rescale, not before: the multiply amplifies discarded bits.
        sfpi::vFloat result = _sfpu_softcap_(sfpi::dst_reg[0], beta, inv_beta);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
