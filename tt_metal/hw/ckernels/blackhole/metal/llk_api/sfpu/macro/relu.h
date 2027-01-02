// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sanitizer/api.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

/// Bound Relu applies to each element x with the threshold t.
enum class ReluMode {
    Min,  ///< max(x, t): relu is Min at t = 0
    Max,  ///< max(min(x, t), 0)
};

class Relu : public Operation {
private:
    /// False for every mode, so a static_assert on it fires only in the branch that is instantiated.
    template <ReluMode>
    static constexpr bool always_false = false;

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
     * @brief output = mode(input, threshold), over shape. Out of place; pass output == input to operate in place.
     *
     * Values are ordered by sign and magnitude: -NaN < -Inf < ... < -0 < +0 < ... < +Inf < +NaN.
     *
     * @tparam mode: Bound to apply. See @ref ReluMode.
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @param threshold: The threshold's fp32 bits
     * @note Call @ref init before this function. ReluMode::Max overwrites vConstFloatPrgm1.
     */
    template <
        ReluMode mode,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t threshold) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::Relu::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        if constexpr (mode == ReluMode::Min) {
            const sfpi::vFloat lower = ckernel::sfpu::Converter::as_float(threshold);

            eltwise_unary<shape, padding>(
                output, input, [lower](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                    out = sfpi::max(sfpi::vFloat(in), lower);
                });
        } else if constexpr (mode == ReluMode::Max) {
            // SFPSWAP writes both operands but can't write a constant register, which saves a copy per vector.
            sfpi::vConstFloatPrgm1 = ckernel::sfpu::Converter::as_float(threshold);

            eltwise_unary<shape, padding>(
                output, input, [](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                    // The threshold first: a negative one gives 0, and a NaN is gone before the clamp at 0.
                    out = sfpi::max(sfpi::min(sfpi::vFloat(in), sfpi::vFloat(sfpi::vConstFloatPrgm1)), 0.0f);
                });
        } else {
            static_assert(always_false<mode>, "Relu: unhandled ReluMode");
        }
    }

    /// @brief No-op: Relu leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
