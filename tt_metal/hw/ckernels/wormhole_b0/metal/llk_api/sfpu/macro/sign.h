// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sanitizer/api.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"
#include "sfpu/span.h"
#include "sfpu/traverse.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

class Sign : public Operation {
private:
    // Two vectors per step, interleaved: fewer instructions per tile than one per step. Only a face one column wide
    // has an odd number of vectors.
    template <ckernel::TensorShape shape>
    static constexpr std::size_t vectors_per_step() {
        static_assert(
            vector_count(shape) / face_count(shape) % 2 == 0,
            "Sign: on Wormhole a face must have an even number of vectors, since each step takes two");
        return 2;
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
     * @brief output = sign(input): 1 where input > 0, -1 where input < 0 and 0 where input is +0.0 or -0.0, over
     *        shape. Out of place; pass output == input to operate in place.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read, as floats
     * @note Call @ref init before this function.
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(const std::uint32_t output, const std::uint32_t input) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::Sign::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        constexpr std::size_t vectors = vectors_per_step<shape>();
        // Every face unrolled: a tile's faces are back to back in Dest, so sfpi records one step and replays it over
        // the tile rather than recording it again for each face.
        constexpr EltwiseOptions::Struct options =
            EltwiseOptions().span_size(vectors).unroll_faces(face_count(shape)).create();

        eltwise_unary<shape, padding, options>(
            output,
            input,
            [](const detail::DestOperand<vectors>& out,
               const detail::DestOperand<vectors>& in) __attribute__((always_inline)) {
                using sfpi::vFloat;
                // Each stage runs on every vector of the step before the next stage starts.
                const vFloatArray<vectors> x(in);
                // SFPSETCC is unspecified for -0.0, so the zero test reads |x|.
                const auto magnitudes =
                    map([](const vFloat& v) __attribute__((always_inline)) { return sfpi::abs(v); }, x);
                // copysgn(1.0, x) is +-1 by x's sign bit; only the zero case needs a predicate.
                const auto units = map(
                    [](const vFloat& v) __attribute__((always_inline)) { return sfpi::copysgn(vFloat(1.0f), v); }, x);
                const auto result = map(
                    [](const vFloat& unit, const vFloat& magnitude) __attribute__((always_inline)) {
                        vFloat sign = unit;
                        v_if(magnitude == 0.0f) { sign = 0.0f; }
                        v_endif;
                        return sign;
                    },
                    units,
                    magnitudes);
                // Outside the v_if: every lane must be written, and the store is what advances Dest.
                if constexpr (vectors == 1) {
                    out = result[0];
                } else {
                    out = result;
                }
            });
    }

    /// @brief No-op: Sign leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
