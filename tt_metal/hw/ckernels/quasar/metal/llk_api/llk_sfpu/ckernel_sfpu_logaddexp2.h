// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_trisc_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_exp2.h"
#include "ckernel_sfpu_log1p.h"
#include "ckernel_sfpu_logaddexp.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

// logaddexp2(a, b) = max(a, b) + log2(1 + 2^-|a - b|)
//
// The composed form, log2(2^a + 2^b), overflows at |x| > 127 (2^128 is not
// representable) and underflows below -149, even though the result is bounded by its
// own inputs: max(a,b) <= logaddexp2(a,b) <= max(a,b) + 1. Here the argument of the
// power is -|a - b| <= 0, so it lands in (0, 1] and cannot overflow; the magnitude comes
// from max(a, b), which is representable by assumption.
//
// Evaluated through the primitives that ckernel_sfpu_logaddexp.h already relies on:
//     2^-|a - b|    by exp's fp32 body in base 2 for an fp32 destination
//     2^-|a - b|    by exp2's bfloat16 body   for a bfloat16 destination
//     log2(1 + t)   = log1p(t) * log2(e)
// No new polynomial: log1p sees exactly the same (0, 1] argument range as it does in
// logaddexp, so the same log1p applies, calculate_log1p_fp32 for fp32 and
// _sfpu_logaddexp_log1p_unit_bf16_ for bfloat16, with the coefficients logaddexp's init
// loads. A variant with log2(e) folded into its own fit was simulated against
// torch.logaddexp2 over 262144 pairs from U(-200, 200) and was indistinguishable from this
// form at every percentile measured; the dominant error is the cancellation in
// max + correction, not the extra multiply.
//
// The two inputs are dead once max(a, b) and the gap are known, for the same
// register-spill reason documented in ckernel_sfpu_logaddexp.h.
//
// Equal infinities and NaN operands are handled by _sfpu_logaddexp_max_gap_ in
// ckernel_sfpu_logaddexp.h, shared with logaddexp.
/** @brief Logaddexp2 math policy (inputs: a, b), shared by Dest and SrcS. */
template <bool IS_FP32>
struct Logaddexp2Math {
    using value_type = sfpi::vFloat;

    // The first two of exp2's fractional-part coefficients, loaded once for the whole loop, as
    // in logaddexp. Only the bfloat16 path uses them.
    struct Setup {
        sfpi::vFloat exp_c0;
        sfpi::vFloat exp_c1;
    };

    // The coefficients the log1p correction reads, as logaddexp programs them.
    static void init_op() { LogaddexpMath<IS_FP32>::init_op(); }

    sfpi_inline static Setup setup() { return {EXP_21F_BF16_C0, EXP_21F_BF16_C1}; }

    sfpi_inline static sfpi::vFloat apply([[maybe_unused]] const Setup& setup, sfpi::vFloat a, sfpi::vFloat b) {
        // log2(e), the correctly rounded float32 nearest value.
        constexpr float LOG2_E = 1.442695041f;

        sfpi::vFloat result;
        a = _sfpu_logaddexp_max_gap_(a, b, result);
        // The exponential follows the destination precision, as in logaddexp. For fp32 it is
        // the guarded exponential, for the reason given there, entered in base 2 so that -|a - b|
        // is reduced exactly rather than rounded by a multiply with ln 2. For bfloat16, _sfpu_exp2_bf16_
        // is what exp2 uses for a bfloat16 result: logaddexp's exp_21f taken in base 2, so the
        // ln 2 multiply drops out, and like logaddexp's it rounds 2^0 to exactly 1. The
        // approximate body is not usable: its 255/256 at zero lands on the correction term
        // whose exact value at |a - b| = 0 is 1.
        if constexpr (IS_FP32) {
            b = _sfpu_exp_fp32_accurate_base2_(-a);
            result = result + calculate_log1p_fp32<true>(b) * LOG2_E;
        } else {
            b = _sfpu_exp2_bf16_(-a, setup.exp_c0, setup.exp_c1, EXP_21F_BF16_C2);
            result = result + _sfpu_logaddexp_log1p_unit_bf16_(b) * LOG2_E;

            // Rounded as in logaddexp: SFPSTORE would truncate, and the hardware rounds a tie
            // away from zero rather than to even.
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

// Math of op::Logaddexp2 on Dest and SrcS: the fp32 exponential and log1p on the F32 layout, else the bfloat16 ones.
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Logaddexp2, LAYOUT> {
    using type = Logaddexp2Math<LAYOUT == sfpi::DataLayout::F32>;
};

// Logaddexp2 of Dest tiles in0, in1 into out; call calculate_sfpu_logaddexp2_init first. APPROXIMATION_MODE is ignored,
// as in calculate_sfpu_logaddexp.
template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    int ITERATIONS = 8,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_sfpu_logaddexp2(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    using Math = Logaddexp2Math<is_fp32_dest_acc_en>;
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    // ADDR_MOD_6 (set by logaddexp's init) advances the destination on the store,
    // in place of a separate dst_reg++.
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;
    const Input in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
    const Input in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
    const Output out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};
    const auto setup = math_setup<Math>();
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<Math, 1 /*ITERATIONS*/>(setup, out, in0, in1);
    }
}

// Identical to logaddexp's init, and for the same reason: the log1p correction reads its
// polynomial coefficients from the program constant registers and an SFPU helper called
// from another op's kernel does not carry its own initialisation. The coefficient set
// differs by destination precision, which is why this init is templated.
//
// The base conversion lives in the kernel above, not here, so these constants stay
// exactly the ones the log1p correction expects.
template <bool is_fp32_dest_acc_en>
inline void calculate_sfpu_logaddexp2_init() {
    // Identical setup to logaddexp: both need the log1p coefficients and the store's
    // ADDR_MOD_6, and nothing else. This forwards instead of repeating the setup so the two
    // cannot drift apart.
    calculate_sfpu_logaddexp_init<is_fp32_dest_acc_en>();
}

/** @brief Dest logaddexp2 op type: the ADDR_MOD_6 loop of @ref calculate_sfpu_logaddexp2. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<Logaddexp2Math<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<Logaddexp2Math<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 2 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");
    static_assert(TILE_SHAPE == trisc::DstTileShape::Tile32x32, "calculate_sfpu_logaddexp2 addresses 32x32 Dest tiles");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { calculate_sfpu_logaddexp2_init<IS_FP32>(); }
    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        calculate_sfpu_logaddexp2<false /*APPROXIMATION_MODE*/, IS_FP32, ITERATIONS, LAYOUT>(
            dst_index_in0, dst_index_in1, dst_index_out);
    }
};

}  // namespace ckernel::sfpu
