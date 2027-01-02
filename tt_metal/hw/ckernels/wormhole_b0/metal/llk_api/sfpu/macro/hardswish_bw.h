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

class HardswishBw : public Operation {
private:
    // hardswish'(x) is 0 for x <= -knee, 1 for x >= knee, and (x + offset) * third in between.
    static constexpr float knee = 3.0f;
    static constexpr float offset = 1.5f;
    static constexpr float third = 0.3333333432674408f;

    // A float's bits without the sign, and +inf's bits: a NaN's magnitude is above infinity_bits.
    static constexpr std::int32_t magnitude_bits = 0x7fffffff;
    static constexpr std::int32_t infinity_bits = 0x7f800000;

    // Vectors per trip of the vector loop; the face loop stays rolled.
    static constexpr std::size_t unrolled_vectors = 4;

    /// @p product rounded to bf16, to nearest with ties away from zero. Wormhole stores a NaN product as the quiet NaN
    /// first.
    [[gnu::always_inline]] static sfpi::vFloat to_bf16(
        sfpi::vFloat product, const sfpi::vInt& magnitude, const sfpi::vInt& infinity) {
        v_if((sfpi::as<sfpi::vInt>(product) & magnitude) > infinity) {
            product = std::numeric_limits<float>::quiet_NaN();
        }
        v_endif;
        return sfpi::convert<sfpi::vFloat16b>(product, sfpi::RoundMode::Nearest);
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
     * @brief output = grad * hardswish'(input), rounded to bf16 (ties away from zero), over shape: 0 where
     *        input <= -3, grad where input >= 3 or is NaN, and grad * (input + 1.5) / 3 in between. A NaN grad gives
     *        the quiet NaN, except where input <= -3. Any operand may be the same tile as another.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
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
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::HardswishBw::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        assert_dest_index_valid<sync>(grad);
        SAN_HOOK(unsupported());

        constexpr EltwiseOptions::Struct options = EltwiseOptions().unroll_vectors(unrolled_vectors).create();

        // Loaded once per tile: the row only reads them. third is still loaded per row: in a register it makes Wormhole
        // wait after each multiply by it, and it doesn't fit beside the knees.
        const sfpi::vInt magnitude = magnitude_bits;
        const sfpi::vInt infinity = infinity_bits;
        const sfpi::vFloat lower = -knee;
        const sfpi::vFloat upper = knee;

        eltwise_binary<shape, padding, options>(
            output,
            input,
            grad,
            [magnitude, infinity, lower, upper](
                const DestRegister& out, const DestRegister& x_in, const DestRegister& grad_in)
                __attribute__((always_inline)) {
                    const sfpi::vFloat x = x_in;
                    sfpi::vFloat dy = grad_in;
                    v_if((sfpi::as<sfpi::vInt>(dy) & magnitude) > infinity) {
                        dy = std::numeric_limits<float>::quiet_NaN();
                    }
                    v_endif;
                    const sfpi::vFloat scaled = to_bf16(dy * ((x + offset) * third), magnitude, infinity);
                    sfpi::vFloat result = dy;
                    v_if((sfpi::as<sfpi::vInt>(x) & magnitude) <= infinity) {
                        v_if(x <= lower) { result = 0.0f; }
                        v_elseif(x < upper) { result = scaled; }
                        v_endif;
                    }
                    v_endif;
                    // Outside the v_if: every lane must be written, and the store is what advances Dest.
                    out = result;
                });
    }

    /// @brief No-op: HardswishBw leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
