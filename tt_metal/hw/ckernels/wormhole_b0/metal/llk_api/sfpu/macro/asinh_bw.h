// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sanitizer/api.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

class AsinhBw : public Operation {
private:
    // asinh'(x) = 1 / sqrt(q), q = x * x + 1: a seed from rsqrt_magic minus half of q's bits, a quadratic correction
    // (c * (c + correction_c1) + correction_c0), then one Newton step.
    static constexpr std::int32_t rsqrt_magic = 0x5f1110a0;
    static constexpr float correction_c1 = 2.253304958343506f;
    static constexpr float correction_c0 = 2.2825186252593994f;
    // From 2^64, x * x overflows and the result is 0.
    static constexpr float zero_from = 1.8446744073709552e+19f;
    // Where grad * asinh'(x) flushes to 0, it is formed again at the 2^64 scale: from scaled_smallest_normal it gives
    // the smallest normal BF16 of its sign, below that 0.
    static constexpr float scale = 1.8446744073709552e+19f;
    static constexpr float scaled_smallest_normal = 2.1599340154984659e-19f;
    static constexpr float smallest_normal = 1.1754943508222875e-38f;
    // A BF16 word as Dest holds it: exponent in bits 7:0, mantissa in bits 14:8, sign in bit 15.
    static constexpr std::uint32_t dest_bf16_exponent = 0x00ff;
    static constexpr std::uint32_t dest_bf16_mantissa = 0x7f00;

    static constexpr float quiet_nan = std::numeric_limits<float>::quiet_NaN();

    // Architecture: Wormhole's multiply gives a NaN the sign of its product, which the pack stores as an infinity of
    // that sign; Blackhole gives the positive NaN. Wormhole makes a NaN grad the positive NaN before multiplying. The
    // rows per trip of the row loop differ too.

    /// Wormhole: replace a NaN grad by the positive NaN.
    [[gnu::always_inline]] static void canonicalize_grad(sfpi::vFloat& grad) {
        v_if(sfpi::is_nan(grad)) { grad = quiet_nan; }
        v_endif;
    }

    /// Wormhole: two rows per trip of the row loop, so the second replays the first's opening instructions from the
    /// replay buffer; eight rows per trip is slower here.
    static constexpr std::size_t unrolled_rows = 2;

public:
    /**
     * @brief Reset the SFPU config and the read/write counters for @ref execute.
     *
     * @note Call before @ref execute, and again after an op that changes either.
     */
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        // execute walks from wherever the Dest counter is, and a hand-written SFPU walk can leave it moved.
        ckernel::math::reset_counters(ckernel::p_setrwc::SET_ABD_F);
    }

    /**
     * @brief output = grad * asinh'(input) = grad / sqrt(input * input + 1), rounded to BF16 (ties away from zero),
     *        over shape, in a BF16 Dest. Any of the three tiles may be the same tile.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output, input and grad tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile of x
     * @param grad: Dest tile of the incoming gradient
     * @note Call @ref init before this function.
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t grad) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::AsinhBw::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        assert_dest_index_valid<sync>(grad);
        SAN_HOOK(unsupported());

        // The face loop stays rolled.
        constexpr EltwiseOptions::Struct options = EltwiseOptions().unroll_vectors(unrolled_rows).create();

        // Loaded once per tile: the row only reads them. Held too, either correction coefficient would add a Wormhole
        // wait per row, and no other constant fits beside the row's values.
        const sfpi::vInt magic = rsqrt_magic;
        const sfpi::vFloat smallest = smallest_normal;
        const sfpi::vUInt exponent_mask = dest_bf16_exponent;

        eltwise_binary<shape, padding, options>(
            output,
            input,
            grad,
            [magic, smallest, exponent_mask](
                const DestRegister& out, const DestRegister& x_in, const DestRegister& grad_in)
                __attribute__((always_inline)) {
                    using sfpi::vFloat;
                    using sfpi::vInt;
                    using sfpi::vUInt;
                    vFloat derivative;
                    {
                        const vFloat x = x_in;
                        const vFloat q = x * x + 1.0f;
                        const vInt half_bits = sfpi::as<vInt>(sfpi::as<vUInt>(q) >> 1);
                        vFloat y = sfpi::as<vFloat>(magic - half_bits);
                        const vFloat c = -y * (q * y);
                        y = y * (c * (c + correction_c1) + correction_c0);
                        const vFloat one_minus_qyy = -y * (q * y) + 1.0f;
                        derivative = one_minus_qyy * sfpi::addexp(y, -1) + y;
                    }
                    vFloat dy = grad_in;
                    canonicalize_grad(dy);
                    const vFloat product = dy * derivative;
                    vFloat result = sfpi::convert<sfpi::vFloat16b>(product, sfpi::RoundMode::Nearest);
                    v_if(sfpi::setsgn(product, 0) == 0.0f) {
                        const vFloat scaled = (dy * scale) * derivative;
                        result = 0.0f;
                        v_if(sfpi::setsgn(scaled, 0) >= scaled_smallest_normal) {
                            result = sfpi::copysgn(smallest, scaled);
                        }
                        v_endif;
                    }
                    v_endif;
                    {
                        const vFloat x = x_in;
                        v_if(sfpi::setsgn(x, 0) >= zero_from) { result = 0.0f; }
                        v_endif;
                    }
                    // x is infinite or NaN: tested on its raw Dest bits.
                    const vUInt raw = x_in.mode<sfpi::DataLayout::U16>();
                    v_if((raw & exponent_mask) == dest_bf16_exponent) {
                        result = 0.0f;
                        v_if((raw & dest_bf16_mantissa) != 0) { result = quiet_nan; }
                        v_endif;
                    }
                    v_endif;
                    // Outside the v_if: every lane must be written, and the store is what advances Dest.
                    out = result;
                });
    }

    /// @brief No-op: AsinhBw leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
