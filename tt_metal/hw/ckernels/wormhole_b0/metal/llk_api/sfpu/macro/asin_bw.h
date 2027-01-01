// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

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

class AsinBw : public Operation {
private:
    // asin'(x) = 1 / sqrt(q), q = 1 - x * x: a seed y from q's bits, y * (c * (c + rsqrt_c1) + rsqrt_c0) with
    // c = -q * y * y, then one Newton step.
    static constexpr std::int32_t rsqrt_seed = 0x5f1110a0;
    static constexpr float rsqrt_c1 = 2.253304958343506f;
    static constexpr float rsqrt_c0 = 2.2825186252593994f;

    // A BF16 word as Dest holds it has its exponent in bits 7:0: all ones for an infinity or a NaN.
    static constexpr std::uint32_t dest_bf16_exponent = 0x00ff;

    static constexpr float quiet_nan = std::numeric_limits<float>::quiet_NaN();
    static constexpr float infinity = std::numeric_limits<float>::infinity();

    // One vector per trip of the rolled vector loop, and the face loop rolled.
    static constexpr EltwiseOptions::Struct options = EltwiseOptions().unroll_vectors(0).create();

    /// 1 - x * x.
    [[gnu::always_inline]] static sfpi::vFloat one_minus_square(const sfpi::vFloat x) { return -x * x + 1.0f; }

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
     * @brief output = grad * asin'(input) = grad / sqrt(1 - input^2), rounded to bf16, over shape, on a 16-bit Dest:
     *        the infinity of grad's sign where input is +-1 (NaN for a zero grad), and NaN where |input| > 1 or input
     *        is not finite. A NaN grad gives NaN, except at input = +-1, where it gives +inf. Any operand may be
     *        the same tile as another.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output, input and grad tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile of x
     * @param grad: Dest tile of the gradient
     * @note Call @ref init before this function.
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t grad) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::AsinBw::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        assert_dest_index_valid<sync>(grad);
        SAN_HOOK(unsupported());

        // Loaded once per tile: the row only reads them.
        const sfpi::vInt seed = rsqrt_seed;
        const sfpi::vFloat pole = sfpi::sFloat16b(infinity);
        const sfpi::vUInt exponent_mask = dest_bf16_exponent;

        eltwise_binary<shape, padding, options>(
            output,
            input,
            grad,
            [seed, pole, exponent_mask](const DestRegister& out, const DestRegister& x_in, const DestRegister& grad_in)
                __attribute__((always_inline)) {
                    using sfpi::vFloat;
                    using sfpi::vInt;
                    using sfpi::vUInt;
                    vFloat factor;
                    {
                        const vFloat q = one_minus_square(x_in);
                        const vInt shifted = sfpi::as<vInt>(sfpi::as<vUInt>(q) >> 1);
                        vFloat y = sfpi::as<vFloat>(seed - shifted);
                        const vFloat c = -y * (q * y);
                        y = y * (c * (c + rsqrt_c1) + rsqrt_c0);
                        const vFloat residual = -y * (q * y) + 1.0f;
                        factor = residual * sfpi::addexp(y, -1) + y;
                    }
                    vFloat g = grad_in;
                    // A NaN grad of either sign becomes the positive NaN: copysgn at the pole and Wormhole's multiply
                    // keep a NaN's sign, which the pack would store as -inf.
                    v_if(sfpi::is_nan(g)) { g = quiet_nan; }
                    v_endif;
                    vFloat result = sfpi::convert<sfpi::vFloat16b>(g * factor, sfpi::RoundMode::Nearest);
                    {
                        const vFloat q = one_minus_square(x_in);
                        v_if(q < 0.0f) { result = quiet_nan; }
                        v_endif;
                        v_if(sfpi::setsgn(q, 0) == 0.0f) {
                            result = sfpi::copysgn(pole, g);
                            v_if(sfpi::setsgn(g, 0) == 0.0f) { result = quiet_nan; }
                            v_endif;
                        }
                        v_endif;
                    }
                    // An infinite or NaN x, by its Dest word.
                    const vUInt raw = x_in.mode<sfpi::DataLayout::U16>();
                    v_if((raw & exponent_mask) == dest_bf16_exponent) { result = quiet_nan; }
                    v_endif;
                    // Outside the v_if: every lane must be written, and the store is what advances Dest.
                    out = result;
                });
    }

    /// @brief No-op: AsinBw leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
