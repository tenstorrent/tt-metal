// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_sfpu_dest.h"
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

// Int32 lcm(|a|, |b|) math policy: Stein GCD, fp32 quotient, SFPMUL24 product; |a|, |b| <= 2^MAX_INPUT_BITS - 1.
// The result is not negative: one word in both encodings. lcm(0, 0) = 0 only because SFPMUL24 by |b| = 0 is 0.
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

// Math of op::Lcm on Dest and SrcS: I32 takes two's-complement operands, SM32 sign-magnitude ones.
template <int MAX_INPUT_BITS, sfpi::DataLayout LAYOUT>
struct math_for<op::Lcm<MAX_INPUT_BITS>, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        LcmMath<LAYOUT == sfpi::DataLayout::SM32, MAX_INPUT_BITS>,
        NoMath>;
};

/**
 * @brief Empty: the compiler records the gcd steps into the replay buffer inside every calculate_lcm call.
 * @note An op that records its body at init must be re-initialised after an lcm.
 */
inline void calculate_lcm_init() {}

/**
 * @brief Element-wise Int32 lcm(|in0|, |in1|) over Dest, rows walked by index.
 * @tparam SIGN_MAGNITUDE_FORMAT: Dest holds sign-magnitude Int32.
 * @param dst_index_out: May alias either input.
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

    using Math = LcmMath<SIGN_MAGNITUDE_FORMAT, MAX_INPUT_BITS>;
    // Explicit I32 layout for integer loads/stores (TEN-4674).
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    calculate_operands<Math, ITERATIONS>(
        math_setup<Math>(),
        Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)});
    if constexpr (ITERATIONS == 1) {
        // The caller's face walk moves Dest with a raw instruction the compiler does not see: without this INCRWC
        // (no increment) it reuses the row stored here as the next call's load of the same address.
        sfpi::dst_reg += 0;
    }
}

/** @brief Dest Int32 lcm op type: index-walked rows, see @ref calculate_lcm. */
template <bool SIGN_MAGNITUDE_FORMAT, int MAX_INPUT_BITS, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<LcmMath<SIGN_MAGNITUDE_FORMAT, MAX_INPUT_BITS>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<LcmMath<SIGN_MAGNITUDE_FORMAT, MAX_INPUT_BITS>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>,
          2 /*ARITY*/> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        calculate_lcm<SIGN_MAGNITUDE_FORMAT, MAX_INPUT_BITS, ITERATIONS, TILE_SHAPE>(
            dst_index_in0, dst_index_in1, dst_index_out);
    }
};

}  // namespace sfpu
}  // namespace ckernel
