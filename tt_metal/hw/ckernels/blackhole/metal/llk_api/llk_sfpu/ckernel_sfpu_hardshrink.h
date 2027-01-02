// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cmath_common.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {

inline void hardshrink_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

}  // namespace ckernel::sfpu

#include "ckernel_sfpu_hardshrink_bf16.h"

namespace ckernel::sfpu {

// The param0 the generated hardshrink kernel is fitted for, as FP32 bits; any other param0 runs the stock kernel.
inline constexpr std::uint32_t hardshrink_bf16_param0_bits = 0x3f000000u;
// Whether BF16 DEST runs the generated hardshrink kernel as one call over the whole tile.
inline constexpr bool hardshrink_bf16_whole_tile = true;
/**
 * @brief hardshrink(x, lambda) = x if |x| > lambda, else 0, over ITERATIONS Dest rows.
 *
 * @tparam APPROXIMATION_MODE: Unused; the kernel is exact in both modes.
 * @tparam ITERATIONS: Number of Dest rows to process; must be even.
 * @tparam is_fp32_dest_acc_en: false selects the generated kernel for BF16 Dest, a whole tile and lambda = 0.5.
 * @param param0: lambda as fp32 bits.
 * @note Call @ref hardshrink_init first. Except on the generated BF16 path, the body programs ADDR_MOD_6
 *       (dest.incr = 4) itself and restores the dest.incr = 2 invariant on exit.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en = true>
inline void calculate_hardshrink(uint32_t param0) {
    static_assert(ITERATIONS % 2 == 0, "calculate_hardshrink() processes dest rows in pairs.");
    if constexpr (!is_fp32_dest_acc_en && ITERATIONS == 32) {
        if (bf16_dest_hardshrink() && param0 == ckernel::sfpu::hardshrink_bf16_param0_bits) {
            calculate_hardshrink_bf16<ITERATIONS>();
            return;
        }
    }
    // The paired store advances dest through ADDR_MOD_6 past the two rows just written.
    // Writes only the dest word; the src/bias words of ADDR_MOD_6 stay 0 as programmed by hw_configure.
    TTI_SETC16(addr_mod_t::addr_mod_dest_reg_addr[ADDR_MOD_6], 4);
    // Hardshrink(x, λ) = x if |x| > λ, else 0
    // Single comparison using abs: setsgn(v, 0) clears sign bit
    // param0 contains lambda as FP32 bits. For BF16 inputs, the host pre-rounds
    // lambda to BF16 precision (then re-expands to FP32) so that FP32→FP19b
    // truncation on SFPU preserves the BF16 value exactly. For FP32 inputs,
    // lambda is passed as full FP32, so both input and lambda undergo the same
    // FP32→FP19b truncation, keeping comparisons consistent.
    sfpi::vFloat lambda = Converter::as_float(param0);
    // Two rows per body: the second row's store advances Dest (ADDR_MOD_6).
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[1];
        sfpi::vFloat abs_v0 = sfpi::setsgn(v0, 0);
        sfpi::vFloat abs_v1 = sfpi::setsgn(v1, 0);
        v_if(abs_v0 <= lambda) { sfpi::dst_reg[0] = 0.0f; }
        v_endif;
        v_if(abs_v1 <= lambda) { sfpi::dst_reg[1].mode(ADDR_MOD_6) = 0.0f; }
        v_endif;
    }

    // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
    TTI_SETC16(addr_mod_t::addr_mod_dest_reg_addr[ADDR_MOD_6], 2);
}

}  // namespace ckernel::sfpu
