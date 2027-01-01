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

class AcosBw : public Operation {
private:
    // 1 / sqrt(q), q = 1 - x * x: a seed from q's bits, a polynomial step y * (c * (c + c1) + c0) with c = -q * y * y,
    // then one Newton step.
    static constexpr std::int32_t rsqrt_seed_bits = 0x5f1110a0;
    static constexpr float rsqrt_c1 = 2.253304958343506f;
    static constexpr float rsqrt_c0 = 2.2825186252593994f;

    static constexpr float quiet_nan = std::numeric_limits<float>::quiet_NaN();
    // +inf's bits: a NaN's magnitude is above them.
    static constexpr std::int32_t infinity_bits = 0x7f800000;
    // A BF16 word as Dest holds it: exponent in bits 7:0.
    static constexpr std::uint32_t dest_bf16_exponent = 0x00ff;

    // The row loop stays rolled, one row per trip, as do the faces.
    static constexpr std::size_t unrolled_vectors = 0;

    /// Architecture: Wormhole's multiply gives a NaN the sign of its product, and the pack stores a NaN as the infinity
    /// of its sign. Wormhole makes a NaN product the positive NaN.
    [[gnu::always_inline]] static void canonicalize_product(sfpi::vFloat& result, const sfpi::vFloat product) {
        v_if(sfpi::is_nan(product)) { result = quiet_nan; }
        v_endif;
    }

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
     * @brief output = grad * acos'(input) = -grad / sqrt(1 - input * input), rounded to bf16 (ties away from zero),
     *        over shape. At input = +-1 it is an infinity of the opposite sign to grad, or NaN where grad is zero or
     *        NaN; where |input| > 1 or input is infinite or NaN it is NaN. Any operand may be the same tile as another.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output, input and grad tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile of the forward input x
     * @param grad: Dest tile of the incoming gradient
     * @note Dest holds bf16 (16-bit Dest). Call @ref init before this function.
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t grad) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::AcosBw::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        assert_dest_index_valid<sync>(grad);
        SAN_HOOK(unsupported());

        constexpr EltwiseOptions::Struct options = EltwiseOptions().unroll_vectors(unrolled_vectors).create();

        // Loaded once per tile: the row only reads them. It has three registers to spare; rsqrt_c1 and rsqrt_c0 stay
        // per-row loads, as in a register either makes Wormhole wait after the multiply that feeds it.
        const sfpi::vInt seed = rsqrt_seed_bits;
        const sfpi::vInt infinity = infinity_bits;
        const sfpi::vUInt exponent_mask = dest_bf16_exponent;

        eltwise_binary<shape, padding, options>(
            output,
            input,
            grad,
            [seed, infinity, exponent_mask](
                const DestRegister& out, const DestRegister& x_in, const DestRegister& grad_in)
                __attribute__((always_inline)) {
                    using sfpi::vFloat;
                    using sfpi::vInt;
                    vFloat r;
                    {
                        const vFloat x = x_in;
                        const vFloat q = -x * x + 1.0f;
                        const vInt i = sfpi::as<vInt>(sfpi::as<sfpi::vUInt>(q) >> 1);
                        vFloat y = sfpi::as<vFloat>(seed - i);
                        const vFloat c = -y * (q * y);
                        y = y * (c * (c + rsqrt_c1) + rsqrt_c0);
                        const vFloat one_minus_qyy = -y * (q * y) + 1.0f;
                        r = one_minus_qyy * sfpi::addexp(y, -1) + y;
                    }
                    const vFloat factor = -r;
                    vFloat dy = grad_in;
                    // A NaN grad of either sign gives the positive NaN.
                    v_if(sfpi::is_nan(dy)) { dy = quiet_nan; }
                    v_endif;
                    const vFloat product = dy * factor;
                    vFloat result = sfpi::convert<sfpi::vFloat16b>(product, sfpi::RoundMode::Nearest);
                    canonicalize_product(result, product);
                    {
                        const vFloat x = x_in;
                        const vFloat q = -x * x + 1.0f;
                        v_if(q < 0.0f) { result = quiet_nan; }
                        v_endif;
                        // x = +-1: an infinity of the opposite sign to grad, or NaN where grad is zero or NaN.
                        v_if(sfpi::setsgn(q, 0) == 0.0f) {
                            result = -sfpi::copysgn(sfpi::as<vFloat>(infinity), dy);
                            v_if(sfpi::setsgn(dy, 0) == 0.0f || sfpi::as<vInt>(sfpi::setsgn(dy, 0)) > infinity) {
                                result = quiet_nan;
                            }
                            v_endif;
                        }
                        v_endif;
                    }
                    // x is infinite or NaN: tested on its raw Dest bits.
                    const sfpi::vUInt raw = x_in.mode<sfpi::DataLayout::U16>();
                    v_if((raw & exponent_mask) == dest_bf16_exponent) { result = quiet_nan; }
                    v_endif;
                    // Outside the v_if: every lane must be written, and the store is what advances Dest.
                    out = result;
                });
    }

    /// @brief No-op: AcosBw leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
