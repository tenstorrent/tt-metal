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

class Prelu : public Operation {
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
     * @brief output = input < 0 ? input * slope : input, over shape. Out of place; pass output == input to operate in
     *        place.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @param slope: The slope's fp32 bits
     * @note Call @ref init before this function.
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t slope) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::Prelu::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        const sfpi::vFloat scale = ckernel::sfpu::Converter::as_float(slope);

        eltwise_unary<shape, padding>(
            output, input, [scale](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                sfpi::vFloat x = in;
                v_if(x < 0.0f) { x = x * scale; }
                v_endif;
                // Outside the v_if: every lane must be written, and the store is what advances Dest.
                out = x;
            });
    }

    /// @brief No-op: Prelu leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
