// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_sfpu_binary_comp.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "sfpi.h"

namespace ckernel::sfpu {

/**
 * @brief isclose math policy, out = (|a - b| <= atol + rtol * |b|) ? 1.0f : 0.0f (inputs: a, b), shared by Dest
 *        and SrcS.
 *
 * @tparam EQUAL_NAN: NaN semantics, matching torch.isclose. false: any NaN input gives 0; true: both NaN give 1,
 *         one NaN gives 0.
 */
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

/**
 * @brief isclose over two Dest operand tiles into a result tile.
 *
 * @tparam APPROXIMATION_MODE: unused, kept for the common SFPU call signature.
 * @tparam ITERATIONS: number of SFPI steps (SFP_ROWS rows each) processed per call.
 * @tparam EQUAL_NAN: NaN semantics, see @ref IscloseMath.
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param dst_index_in0: Dest tile index of a.
 * @param dst_index_in1: Dest tile index of b.
 * @param dst_index_out: Dest tile index the result is written to.
 * @param rtol_bits: relative tolerance as an fp32 bit pattern.
 * @param atol_bits: absolute tolerance as an fp32 bit pattern.
 * @note Call @ref isclose_init before this.
 * @note Inputs are float32 or bfloat16. INT32 tensors must be promoted to FLOAT32 before reaching this
 *       kernel; invoke_binary_ng_isclose does it with explicit ttnn::typecast calls before dispatch.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, bool EQUAL_NAN, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_sfpu_isclose(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    std::uint32_t rtol_bits,
    std::uint32_t atol_bits) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    using Math = IscloseMath<EQUAL_NAN>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const Operand in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
    const Operand in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
    const Operand out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};
    const auto setup = math_setup<Math>(rtol_bits, atol_bits);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<Math, 1 /*ITERATIONS*/>(setup, in0, in1, out);
        sfpi::dst_reg++;
    }
}

/** @brief SrcS isclose op type, run(num_tiles, rtol_bits, atol_bits); Sfpi only. */
template <sfpi::DataLayout LAYOUT, bool EQUAL_NAN = false, SfpuImpl IMPL = SfpuImpl::Sfpi>
using IscloseSrcs = SrcsBinary<IscloseMath<EQUAL_NAN>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

// The mask does not depend on EQUAL_NAN.
inline void isclose_init() { IscloseMath<false /*EQUAL_NAN*/>::init_op(); }

}  // namespace ckernel::sfpu
