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

class HardsigmoidBw : public Operation {
private:
    // hardsigmoid'(x) is slope for -knee < x < knee and 0 elsewhere.
    static constexpr float knee = 3.0f;
    static constexpr float slope = 1.0f / 6.0f;

    // Vectors per trip of the vector loop; the face loop stays rolled.
    static constexpr std::size_t unrolled_vectors = 4;

    // Architecture: Wormhole makes a NaN grad the positive quiet NaN before the multiply.

    // An fp32 word is a NaN when its magnitude bits exceed those of +inf.
    static constexpr std::int32_t magnitude_mask = 0x7fffffff;
    static constexpr std::int32_t infinity_bits = 0x7f800000;

    /// The masks the NaN test reads.
    struct NanConstants {
        sfpi::vInt magnitude;
        sfpi::vInt infinity;
    };

    [[gnu::always_inline]] static NanConstants nan_constants() { return {magnitude_mask, infinity_bits}; }

    /// @p grad, or the positive quiet NaN where it is a NaN.
    [[gnu::always_inline]] static sfpi::vFloat quiet_nan(const NanConstants& constants, sfpi::vFloat grad) {
        v_if((sfpi::as<sfpi::vInt>(grad) & constants.magnitude) > constants.infinity) {
            grad = std::numeric_limits<float>::quiet_NaN();
        }
        v_endif;
        return grad;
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
     * @brief output = grad * f'(input), the input gradient of hardsigmoid, over shape: f'(x) is 1/6 for -3 < x < 3
     *        and 0 elsewhere. The product is rounded to the nearest bf16, ties away from zero. Any operand may be
     *        the same tile as another.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile of x
     * @param grad: Dest tile of the output gradient
     * @note Call @ref init before this function.
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t grad) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::HardsigmoidBw::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        assert_dest_index_valid<sync>(grad);
        SAN_HOOK(unsupported());

        constexpr EltwiseOptions::Struct options = EltwiseOptions().unroll_vectors(unrolled_vectors).create();

        // Loaded once per tile: the row only reads them.
        const NanConstants nan_masks = nan_constants();
        const sfpi::vFloat lower = -knee;
        const sfpi::vFloat upper = knee;
        const sfpi::vFloat factor = slope;

        eltwise_binary<shape, padding, options>(
            output,
            input,
            grad,
            [nan_masks, lower, upper, factor](
                const DestRegister& out, const DestRegister& x_in, const DestRegister& grad_in)
                __attribute__((always_inline)) {
                    const sfpi::vFloat x = x_in;
                    const sfpi::vFloat g = quiet_nan(nan_masks, grad_in);
                    const sfpi::vFloat scaled = sfpi::convert<sfpi::vFloat16b>(g * factor, sfpi::RoundMode::Nearest);
                    sfpi::vFloat result = 0.0f;
                    v_if(x <= lower) { result = 0.0f; }
                    v_elseif(x < upper) { result = scaled; }
                    v_endif;
                    // Outside the v_if: every lane must be written, and the store is what advances Dest.
                    out = result;
                });
    }

    /// @brief No-op: HardsigmoidBw leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
