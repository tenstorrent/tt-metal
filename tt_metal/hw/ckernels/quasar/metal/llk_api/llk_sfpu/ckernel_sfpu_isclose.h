// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_sfpu_binary_comp.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// isclose math policy, out = (|a - b| <= atol + rtol * |b|) ? 1.0f : 0.0f, shared by Dest and SrcS. EQUAL_NAN as in
// torch.isclose: false, any NaN input gives 0; true, both NaN give 1.
template <bool EQUAL_NAN>
struct IscloseMath {
    using value_type = sfpi::vFloat;

    // The tolerances, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat atol;
        sfpi::vFloat rtol;
    };

    // Programs the sign-clear mask into a constant register so the hot loop does not
    // rebuild it with a per-element SFPLOADI inside the replay block.
    static void init_op() { sfpi::vConstIntPrgm0 = 0x7FFFFFFF; }

    // rtol_bits / atol_bits: the tolerances as fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t rtol_bits, const std::uint32_t atol_bits) {
        return {Converter::as_float(atol_bits), Converter::as_float(rtol_bits)};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat a, sfpi::vFloat b) {
        // IEEE-754 abs(+inf). abs_bits == inf_bits -> +-Inf; abs_bits > inf_bits -> NaN
        // (NaN has exp == 0xFF and a non-zero mantissa, irrespective of sign or
        // quiet/signaling bit). One comparison classifies both special cases.
        constexpr std::int32_t inf_bits = 0x7F800000;

        // Integer views of a, b and their abs bit patterns. Two constraints: the abs
        // bits must stay vInt (a vFloat against inf_bits binds to the float overload,
        // converting it to 2139095040.0f), and the mask cannot be replaced by
        // bit-casting sfpi::abs() because SFPABS float mode leaves -NaN sign-set.
        // vConstIntPrgm0 holds 0x7FFFFFFF, programmed in init_op().
        sfpi::vInt a_bits = sfpi::as<sfpi::vInt>(a);
        sfpi::vInt b_bits = sfpi::as<sfpi::vInt>(b);
        sfpi::vInt a_abs_bits = a_bits & sfpi::vConstIntPrgm0;
        sfpi::vInt b_abs_bits = b_bits & sfpi::vConstIntPrgm0;
        sfpi::vFloat b_abs = sfpi::abs(b);

        // abs(a - b) via sign-bit clear.
        sfpi::vFloat abs_diff = sfpi::abs(a - b);

        // tolerance = atol + rtol * |b|
        sfpi::vFloat tol = setup.atol + setup.rtol * b_abs;

        // |a - b| <= atol + rtol * |b|.
        //
        // For finite inputs this is the final answer. For +-Inf inputs the
        // tolerance formula yields inf<=inf=true even for mismatched signs,
        // and for NaN inputs the hardware comparison can be unreliable; both
        // are corrected in the single fix-up branch below.
        sfpi::vFloat result = 0.0f;
        v_if(abs_diff <= tol) { result = 1.0f; }
        v_endif;

        // Single fix-up branch covering every "special" lane (Inf or NaN).
        // Detected by `abs_bits >= inf_bits` which holds iff exp == 0xFF.
        // Inside, we discard the tolerance result and rebuild from scratch:
        //   * matching-sign Inf  -> 1     (a_abs_bits == inf AND a_bits == b_bits)
        //   * both NaN, EQUAL_NAN -> 1    (a_abs_bits >  inf AND b_abs_bits >  inf)
        //   * everything else (mismatched Inf, one-sided NaN, EQUAL_NAN=false
        //     NaN) stays at 0.
        // Folding both old fix-ups into one v_if removes two predicate-stack
        // push/pop pairs from the hot loop.
        v_if(a_abs_bits >= inf_bits || b_abs_bits >= inf_bits) {
            result = 0.0f;
            v_if(a_abs_bits == inf_bits && a_bits == b_bits) { result = 1.0f; }
            v_endif;
            if constexpr (EQUAL_NAN) {
                v_if(a_abs_bits > inf_bits && b_abs_bits > inf_bits) { result = 1.0f; }
                v_endif;
            }
        }
        v_endif;

        return result;
    }
};

/** @brief Math of op::Isclose on Dest and SrcS; values: rtol, atol as fp32 bit patterns. */
template <bool EQUAL_NAN, sfpi::DataLayout LAYOUT>
struct math_for<op::Isclose<EQUAL_NAN>, LAYOUT> {
    using type = IscloseMath<EQUAL_NAN>;
};

// isclose of Dest tiles in0, in1 into out; the tolerances are fp32 bit patterns. Float tiles only: Int32 tensors are
// typecast to Float32 before they reach this kernel. Call isclose_init first.
template <bool APPROXIMATION_MODE, int ITERATIONS, bool EQUAL_NAN, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_sfpu_isclose(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    std::uint32_t rtol_bits,
    std::uint32_t atol_bits) {
    SfpuDestOp<IscloseMath<EQUAL_NAN>, LAYOUT, ITERATIONS>::calculate(
        dst_index_in0, dst_index_in1, dst_index_out, rtol_bits, atol_bits);
}

// The mask does not depend on EQUAL_NAN.
inline void isclose_init() { IscloseMath<false /*EQUAL_NAN*/>::init_op(); }

}  // namespace ckernel::sfpu
