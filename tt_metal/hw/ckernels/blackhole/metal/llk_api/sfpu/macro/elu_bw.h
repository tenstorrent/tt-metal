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

class EluBw : public Operation {
private:
    // exp(x) is 2^n * p(r), formed as (p(r) * 2^(n + exponent_offset)) * 2^-exponent_offset: t = x * log2(e),
    // clamped to [t_min, t_max]; n = t rounded to an integer by adding and subtracting rounding_bias; p a cubic in
    // r = t - n, whose exponent is raised by n + exponent_offset before unscale. The 2^64 keeps p(r) normal down to
    // t_min.
    static constexpr float log2_e = 1.4426950216293335f;
    static constexpr float t_min = -191.0f;
    static constexpr float t_max = 127.0f;
    static constexpr float rounding_bias = 12582912.0f;  // 1.5 * 2^23
    static constexpr int rounding_bias_bits = 0x4b400000;
    static constexpr float cubic_3 = 0.05500870198011398f;
    static constexpr float cubic_2 = 0.24221089482307434f;
    static constexpr float cubic_1 = 0.693282961845398f;
    static constexpr float cubic_0 = 1.0f;
    static constexpr int exponent_offset = 64;
    static constexpr float unscale = 5.421010862427522e-20f;  // 2^-exponent_offset
    // Below this t, grad * p(r) is rounded to bfloat16 before the 2^-64, which could otherwise leave it denormal.
    static constexpr float scaled_below = -100.0f;

    // A bfloat16 Dest word read as U16 holds the exponent in its low byte and the mantissa above it.
    static constexpr std::uint32_t dest_exponent = 0x00ff;
    static constexpr std::uint32_t dest_mantissa = 0x7f00;

    // Four rows per unrolled step, faces rolled: a row runs 75 to 89 instructions.
    static constexpr EltwiseOptions::Struct options = EltwiseOptions().unroll_vectors(4).create();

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
     * @brief output = grad * d/dx elu(input) with alpha = 1, over shape, on a 16-bit Dest: grad where input > 0, and
     *        grad * exp(input) rounded to bfloat16 where input <= 0. Any operand may be the same tile as another.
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
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::EluBw::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        assert_dest_index_valid<sync>(grad);
        SAN_HOOK(unsupported());

        eltwise_binary<shape, padding, options>(
            output,
            input,
            grad,
            [](const DestRegister& out, const DestRegister& x_in, const DestRegister& grad_in)
                __attribute__((always_inline)) {
                    using sfpi::vFloat;
                    using sfpi::vInt;
                    using sfpi::vUInt;
                    const vFloat x = x_in;
                    vFloat g = grad_in;
                    v_if(sfpi::is_nan(g)) { g = std::numeric_limits<float>::quiet_NaN(); }
                    v_endif;
                    vFloat t = x * log2_e;
                    v_if(t < t_min) { t = t_min; }
                    v_elseif(t > t_max) { t = t_max; }
                    v_endif;
                    const vFloat shifted = t + rounding_bias;
                    const vFloat n = shifted - rounding_bias;
                    const vInt k = sfpi::as<vInt>(shifted) - rounding_bias_bits;
                    const vFloat r = t - n;
                    vFloat p = cubic_3;
                    p = p * r + cubic_2;
                    p = p * r + cubic_1;
                    p = p * r + cubic_0;
                    const vInt exponent = sfpi::exexp(p, sfpi::ExponentMode::Biased) + k + exponent_offset;
                    v_if(exponent <= 0) { p = 0.0f; }
                    v_else { p = sfpi::setexp(p, exponent); }
                    v_endif;
                    const vFloat e = p * unscale;
                    vFloat product = g * e;
                    v_if(t < scaled_below) {
                        product = sfpi::convert<sfpi::vFloat16b>(g * p, sfpi::RoundMode::Nearest) * unscale;
                    }
                    v_endif;
                    v_if(p == 0.0f) { product = 0.0f; }
                    v_endif;
                    const vFloat scaled = sfpi::convert<sfpi::vFloat16b>(product, sfpi::RoundMode::Nearest);
                    vFloat result = g;
                    v_if(x <= 0.0f) { result = scaled; }
                    v_endif;
                    // NaN by x's Dest word.
                    const vUInt raw = x_in.mode<sfpi::DataLayout::U16>();
                    v_if((raw & dest_exponent) == dest_exponent && (raw & dest_mantissa) != 0) {
                        result = std::numeric_limits<float>::quiet_NaN();
                    }
                    v_endif;
                    // Outside the v_if: every lane must be written, and the store is what advances Dest.
                    out = result;
                });
    }

    /// @brief No-op: EluBw leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
