// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// -2^31 is excluded: Quasar SFPABS saturates it to 2^31 - 1.
constexpr std::uint32_t GCD_MAX_INPUT_BITS = 31;

// a + b at least halves per step, so 30 steps suffice for 31-bit operands, with no slack:
// (2147483645, 3) needs all 30. Also the unroll count of the step loop (`#pragma GCC unroll` needs a
// non-dependent value).
constexpr int GCD_STEIN_STEPS = GCD_MAX_INPUT_BITS - 1;

// x ^ (x - 1): ones from bit 0 up to the lowest set bit of x, so lz() of it is 31 - ctz(x). All ones for x == 0:
// lz() is 0, as for a value with 31 trailing zeros.
sfpi_inline sfpi::vInt _gcd_low_ones_(const sfpi::vInt x) { return (x + (-1)) ^ x; }

// Binary (Stein) gcd of two magnitudes below 2^31; the other operand where one is 0. Both operands are stripped to
// exactly k = ctz(a | b) trailing zeros; a step is then (a, b) <- (max - min, min), with a stripped to k trailing
// zeros again. No lane is retired: every lane runs all STEPS. A lane that reaches a == 0 holds (a, b) = (g, 0) from
// the next step on, so the gcd is the smaller operand of the last step, or the larger one where the smaller is 0.
template <int STEPS>
sfpi_inline sfpi::vInt _gcd_stein_(const sfpi::vUInt mag_a, const sfpi::vUInt mag_b) {
    static_assert(STEPS >= 1 && STEPS <= GCD_STEIN_STEPS, "the step loop is unrolled GCD_STEIN_STEPS times");

    sfpi::vInt low_a = _gcd_low_ones_(sfpi::as<sfpi::vInt>(mag_a));
    const sfpi::vInt low_b = _gcd_low_ones_(sfpi::as<sfpi::vInt>(mag_b));
    const sfpi::vInt cnt_b = sfpi::lz(low_b);  // 31 - ctz(b)
    const sfpi::vInt cnt_a = sfpi::lz(low_a);  // 31 - ctz(a)
    low_a &= low_b;
    const sfpi::vInt kbias = 0 - sfpi::vInt(sfpi::lz(low_a));  // k - 31

    // The shift amounts are k - ctz <= 0: SFPSHFT shifts right for a negative amount.
    sfpi::vInt b = sfpi::as<sfpi::vInt>(sfpi::shft(mag_b, cnt_b + kbias));
    sfpi::vInt a = sfpi::as<sfpi::vInt>(sfpi::shft(mag_a, cnt_a + kbias));

#pragma GCC unroll GCD_STEIN_STEPS
    for (int step = 1; step < STEPS; step++) {
        const auto [smaller, larger] = sfpi::min_max(b, a);
        b = smaller;
        // -a' and |-a'| give the lowest set bit of a' = larger - smaller with one SFPABS and one SFPAND.
        const sfpi::vInt neg_a = smaller - larger;
        const sfpi::vInt work = sfpi::abs(neg_a);
        const sfpi::vInt shift = sfpi::vInt(sfpi::lz(neg_a & work)) + kbias;  // k - ctz(a')
        a = sfpi::as<sfpi::vInt>(sfpi::shft(sfpi::as<sfpi::vUInt>(work), shift));
    }

    // The last step needs no subtract.
    const auto [smaller, larger] = sfpi::min_max(b, a);
    sfpi::vInt gcd = smaller;
    v_if(smaller == 0) { gcd = larger; }
    v_endif;
    return gcd;
}

// Int32 gcd(|a|, |b|) math policy, shared by Dest and SrcS; -2^31 is out of contract. SIGN_MAGNITUDE_FORMAT: the
// operands are sign-magnitude. The result is not negative, so it is the same word in both encodings.
template <bool SIGN_MAGNITUDE_FORMAT>
struct GcdMath {
    using value_type = sfpi::vInt;

    sfpi_inline static sfpi::vInt apply(sfpi::vInt a, sfpi::vInt b) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            return _gcd_stein_<GCD_STEIN_STEPS>(
                sfpi::abs(sfpi::as<sfpi::vSMag>(a)), sfpi::abs(sfpi::as<sfpi::vSMag>(b)));
        } else {
            return _gcd_stein_<GCD_STEIN_STEPS>(sfpi::abs(a), sfpi::abs(b));
        }
    }
};

/** @brief Math of op::Gcd on Dest and SrcS: I32 is two's complement, SM32 sign-magnitude. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Gcd, LAYOUT> {
    using type = GcdMath<LAYOUT == sfpi::DataLayout::SM32>;
};

// Kept for the callers of the gcd init: the gcd programs and records nothing at init time. The compiler records the
// gcd steps into the replay buffer inside every calculate_gcd call: an op that records its own body at init time
// must be re-initialised after a gcd.
inline void calculate_gcd_init() {}

// Elementwise Int32 gcd(|in0|, |in1|) of Dest tiles; the output tile may alias either input. SIGN_MAGNITUDE_FORMAT:
// Dest holds sign-magnitude Int32. Own loop: the rows are walked by index, Dest does not advance.
template <
    bool SIGN_MAGNITUDE_FORMAT = false,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_gcd(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    calculate_operands<GcdMath<SIGN_MAGNITUDE_FORMAT>, ITERATIONS>(
        math_setup<GcdMath<SIGN_MAGNITUDE_FORMAT>>(),
        Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)});
    if constexpr (ITERATIONS == 1) {
        // The caller's face walk moves Dest with a raw instruction the compiler does not see: without this INCRWC
        // (no increment) it reuses the row stored here as the next call's load of the same address.
        sfpi::dst_reg += 0;
    }
}

/** @brief Dest Int32 gcd op type: index-walked rows, see @ref calculate_gcd. */
template <bool SIGN_MAGNITUDE_FORMAT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<GcdMath<SIGN_MAGNITUDE_FORMAT>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<GcdMath<SIGN_MAGNITUDE_FORMAT>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>,
          2 /*ARITY*/> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        calculate_gcd<SIGN_MAGNITUDE_FORMAT, ITERATIONS, TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out);
    }
};

}  // namespace sfpu
}  // namespace ckernel
