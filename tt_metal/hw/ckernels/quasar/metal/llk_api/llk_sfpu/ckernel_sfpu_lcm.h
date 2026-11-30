// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "ckernel_sfpu_gcd.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// q * |b| must stay below 2^31, and SFPMUL24 reads only the low 23 bits.
constexpr int LCM_MAX_INPUT_BITS = 15;

// n-bit operands reach g within n - 1 Stein steps (exhaustive check, n = 1..15). Two steps per two bits; the
// one min/max that 1-bit operands still need counts as a step.
constexpr int lcm_gcd_steps(const int max_input_bits) { return max_input_bits < 2 ? 1 : 2 * (max_input_bits / 2); }

/**
 * @brief Int32 lcm(|a|, |b|) math policy, shared by Dest and SrcS: Stein GCD, fp32 quotient, SFPMUL24 product.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: Operands are sign-magnitude. The result is not negative, so it is the same
 *         word in both encodings.
 * @tparam MAX_INPUT_BITS: |a|, |b| must be <= 2^MAX_INPUT_BITS - 1.
 * @note lcm(0, 0) = 0 only because SFPMUL24 by |b| = 0 is 0.
 */
template <bool SIGN_MAGNITUDE_FORMAT, int MAX_INPUT_BITS = LCM_MAX_INPUT_BITS>
struct LcmMath {
    static_assert(
        MAX_INPUT_BITS > 0 && MAX_INPUT_BITS <= LCM_MAX_INPUT_BITS, "lcm operands must fit a 15-bit magnitude budget");

    using value_type = sfpi::vInt;

    sfpi_inline static sfpi::vInt apply(sfpi::vInt a, sfpi::vInt b) {
        sfpi::vUInt abs_a;
        sfpi::vUInt abs_b;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            abs_a = sfpi::abs(sfpi::as<sfpi::vSMag>(a));
            abs_b = sfpi::abs(sfpi::as<sfpi::vSMag>(b));
        } else {
            abs_a = sfpi::abs(a);
            abs_b = sfpi::abs(b);
        }

        const sfpi::vInt g = _gcd_stein_<lcm_gcd_steps(MAX_INPUT_BITS)>(abs_a, abs_b);

        // q = |a| / g: reciprocal seed + two Newton steps. The |a| cast keeps y from being consumed
        // by the instruction right after SFPNONLINEAR. SM32 cast is safe: every cast operand is non-negative.
        const sfpi::vFloat g_f = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(g), sfpi::RoundMode::Nearest);
        sfpi::vFloat y = sfpi::approx_recip(g_f);  // y ~ 1/g
        const sfpi::vFloat a_f = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(abs_a), sfpi::RoundMode::Nearest);
        sfpi::vFloat t = 1.0f - g_f * y;
        y = t * y + y;
        t = 1.0f - g_f * y;
        y = t * y + y;
        // q is an exact integer below 2^15.
        const sfpi::vUInt q = sfpi::convert<sfpi::vUInt16>(a_f * y, sfpi::RoundMode::Nearest);

        // lcm = q * |b| from the SFPMUL24 halves. SFPSHFT/SFPIADD don't stall on a 2-cycle producer
        // (TEN-4581), so each consumer sits two instructions after its SFPMUL24: both multiplies first.
        const sfpi::vUInt high = sfpi::fractional_mul(q, abs_b, sfpi::FractionalHalf::High);  // (q*b) >> 23
        const sfpi::vUInt low = sfpi::fractional_mul(q, abs_b, sfpi::FractionalHalf::Low);    // low 23 bits
        return sfpi::as<sfpi::vInt>(low + (high << 23));
    }
};

/**
 * @brief Kept for the callers of the lcm init: the lcm programs and records nothing at init time.
 *
 * @note The compiler records the gcd steps into the replay buffer inside every calculate_lcm call: an op that
 *       records its own body at init time must be re-initialised after an lcm.
 */
inline void calculate_lcm_init() {}

/**
 * @brief Element-wise Int32 lcm(|a|, |b|) over Dest: Stein GCD, fp32 quotient, SFPMUL24 product.
 * @tparam SIGN_MAGNITUDE_FORMAT: Dest holds SMAG32.
 * @tparam ITERATIONS: 2-row iterations per face (8 for a 16-row face).
 * @param dst_index_out: May alias either input.
 * @note |a|, |b| must be <= 2^MAX_INPUT_BITS - 1. lcm(0, 0) = 0 only because SFPMUL24 by |b| = 0 is 0.
 */
template <
    bool SIGN_MAGNITUDE_FORMAT = false,
    int MAX_INPUT_BITS = LCM_MAX_INPUT_BITS,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_lcm(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        MAX_INPUT_BITS > 0 && MAX_INPUT_BITS <= LCM_MAX_INPUT_BITS, "lcm operands must fit a 15-bit magnitude budget");

    // Explicit I32 layout for integer loads/stores (TEN-4674).
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    calculate_binary_operands<LcmMath<SIGN_MAGNITUDE_FORMAT, MAX_INPUT_BITS>, ITERATIONS>(
        Operand{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)});
    if constexpr (ITERATIONS == 1) {
        // The caller's face walk moves Dest with a raw instruction the compiler does not see: without this INCRWC
        // (no increment) it reuses the row stored here as the next call's load of the same address.
        sfpi::dst_reg += 0;
    }
}

/**
 * @brief SrcS Int32 lcm op type (LAYOUT I32), sign-magnitude as SrcS holds it; Sfpi only.
 * @tparam MAX_INPUT_BITS: |a|, |b| must be <= 2^MAX_INPUT_BITS - 1.
 */
template <sfpi::DataLayout LAYOUT, int MAX_INPUT_BITS = LCM_MAX_INPUT_BITS, SfpuImpl IMPL = SfpuImpl::Sfpi>
using LcmSrcs = SrcsBinary<
    LcmMath<true /*SIGN_MAGNITUDE_FORMAT*/, MAX_INPUT_BITS>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
