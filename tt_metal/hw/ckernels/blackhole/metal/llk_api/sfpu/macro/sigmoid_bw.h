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

class SigmoidBw : public Operation {
private:
    // exp(-|x|) as 2^t, t = -|x| * log2(e), split into an integer n and r = t - n in [-0.5, 0.5].
    static constexpr float log2_e = 1.4426950216293335f;
    static constexpr float t_min = -191.0f;
    static constexpr float t_max = 127.0f;
    // Adding 1.5 * 2^23 rounds t to an integer, which the sum's low mantissa bits then hold.
    static constexpr float round_bias = 12582912.0f;
    static constexpr int round_bias_bits = 0x4B400000;
    // 2^r on [-0.5, 0.5], highest power first.
    static constexpr float exp2_c3 = 0.05500870198011398f;
    static constexpr float exp2_c2 = 0.24221089482307434f;
    static constexpr float exp2_c1 = 0.693282961845398f;
    static constexpr float exp2_c0 = 1.0f;
    // es = exp(-|x|) * 2^64 stays normal far beyond where exp(-|x|) itself would underflow.
    static constexpr int scale_exponent = 64;
    static constexpr float inverse_scale = 5.421010862427522e-20f;  // 2^-64
    // 1 / (1 + e) for 1 + e in [1, 2]: a linear seed and two Newton steps.
    static constexpr float reciprocal_seed_slope = -0.5f;
    static constexpr float reciprocal_seed_offset = 1.4571068286895752f;
    static constexpr float newton_two = 2.0f;
    // Below 2^-25, 1 + e rounds to 1.
    static constexpr float reciprocal_one_below = 2.9802322387695312e-08f;
    // From 100 ln 2, grad * e^-|x| is formed at the 2^64 scale, rounded to BF16, then scaled back.
    static constexpr float scaled_from = 69.31472778320312f;
    // From here a float64 e^-|x| is 0, so an infinite grad gives NaN rather than an infinity.
    static constexpr float infinite_grad_nan_from = 748.0f;
    // exexp of an infinity or a NaN.
    static constexpr int nonfinite_exponent = 128;
    // A BF16 word as Dest holds it: exponent in bits 7:0, mantissa in bits 14:8, sign in bit 15.
    static constexpr std::uint32_t dest_bf16_exponent = 0x00ff;
    static constexpr std::uint32_t dest_bf16_mantissa = 0x7f00;

    static constexpr float quiet_nan = std::numeric_limits<float>::quiet_NaN();

    // Architecture: Wormhole's multiply gives a NaN the sign of its product, which the pack stores as an infinity of
    // that sign; Blackhole gives the positive NaN. Wormhole makes a NaN grad the positive NaN before it is read, in
    // Dest; Blackhole only where grad passes through unmultiplied.

    /// Wormhole only: Blackhole's multiply already gives the positive NaN.
    [[gnu::always_inline]] static void canonicalize_grad(const DestRegister&) {}

    /// Blackhole: replace a NaN grad that passes through unmultiplied by the positive NaN.
    [[gnu::always_inline]] static void canonicalize_passthrough(sfpi::vFloat& product) {
        v_if(sfpi::is_nan(product)) { product = quiet_nan; }
        v_endif;
    }

    /// One Newton step towards 1 / denominator.
    [[gnu::always_inline]] static sfpi::vFloat reciprocal_step(const sfpi::vFloat p, const sfpi::vFloat denominator) {
        return p * (-denominator * p + newton_two);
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
     * @brief output = grad * sigmoid'(input), over shape, in a BF16 Dest. Any of the three tiles may be the same tile.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output, input and grad tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile of x
     * @param grad: Dest tile of the incoming gradient. A NaN in it may be rewritten as the positive NaN.
     * @note Call @ref init before this function.
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t grad) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::SigmoidBw::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        assert_dest_index_valid<sync>(grad);
        SAN_HOOK(unsupported());

        // Two rows per loop iteration.
        constexpr EltwiseOptions::Struct options = EltwiseOptions().unroll_vectors(2).create();

        // Loaded once per tile: the row only reads them.
        const sfpi::vFloat exponent_scale = log2_e;
        const sfpi::vFloat seed_offset = reciprocal_seed_offset;

        eltwise_binary<shape, padding, options>(
            output,
            input,
            grad,
            [exponent_scale, seed_offset](const DestRegister& out, const DestRegister& in, const DestRegister& dy)
                __attribute__((always_inline)) {
                    using sfpi::vFloat;
                    using sfpi::vInt;
                    canonicalize_grad(dy);
                    vFloat es;
                    {
                        const vFloat a = sfpi::setsgn(vFloat(in), 0);
                        vFloat t = (-a) * exponent_scale;
                        v_if(t < t_min) { t = t_min; }
                        v_elseif(t > t_max) { t = t_max; }
                        v_endif;
                        const vFloat biased = t + round_bias;
                        const vFloat n = biased - round_bias;
                        const vInt k = sfpi::as<vInt>(biased) - round_bias_bits;
                        const vFloat r = t - n;
                        vFloat p = exp2_c3;
                        p = p * r + exp2_c2;
                        p = p * r + exp2_c1;
                        p = p * r + exp2_c0;
                        const vInt exponent = sfpi::exexp(p, sfpi::ExponentMode::Biased) + k + scale_exponent;
                        v_if(exponent <= 0) { p = 0.0f; }
                        v_else { p = sfpi::setexp(p, exponent); }
                        v_endif;
                        es = p;
                    }
                    const vFloat e = es * inverse_scale;
                    const vFloat denominator = e + 1.0f;
                    vFloat reciprocal = denominator * reciprocal_seed_slope + seed_offset;
                    reciprocal = reciprocal_step(reciprocal, denominator);
                    reciprocal = reciprocal_step(reciprocal, denominator);
                    v_if(e < reciprocal_one_below) { reciprocal = 1.0f; }
                    v_endif;
                    const vFloat sigmoid = e * reciprocal;
                    const vFloat x = in;
                    vFloat product = dy * (sigmoid * reciprocal);
                    v_if(sfpi::setsgn(x, 0) >= scaled_from) {
                        const vFloat scaled_sigmoid = es * reciprocal;
                        product = sfpi::convert<sfpi::vFloat16b>(
                                      dy * (scaled_sigmoid * reciprocal), sfpi::RoundMode::Nearest) *
                                  inverse_scale;
                    }
                    v_endif;
                    v_if(es == 0.0f) {
                        product = 0.0f;
                        v_if(sfpi::exexp(vFloat(dy)) == nonfinite_exponent) {
                            product = dy;
                            canonicalize_passthrough(product);
                            v_if(sfpi::setsgn(x, 0) >= infinite_grad_nan_from) { product = quiet_nan; }
                            v_endif;
                        }
                        v_endif;
                    }
                    v_endif;
                    vFloat result = sfpi::convert<sfpi::vFloat16b>(product, sfpi::RoundMode::Nearest);
                    // x is NaN: tested on its raw Dest bits.
                    const sfpi::vUInt raw = in.mode<sfpi::DataLayout::U16>();
                    v_if((raw & dest_bf16_exponent) == dest_bf16_exponent && (raw & dest_bf16_mantissa) != 0) {
                        result = quiet_nan;
                    }
                    v_endif;
                    // Outside the v_if: every lane must be written, and the store is what advances Dest.
                    out = result;
                });
    }

    /// @brief No-op: SigmoidBw leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
