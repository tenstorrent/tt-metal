// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_sfpu_softshrink.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"

namespace llk::sfpu {

/// Softshrink: x - lambda for x > lambda, x + lambda for x < -lambda, 0 otherwise.
class Softshrink : public Operation {
public:
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        ckernel::sfpu::softshrink_init();
    }

    /**
     * @brief output = softshrink(input), over shape. Out of place; pass output == input to operate in place.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @param lambda_bits: The fp32 bits of lambda
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t lambda_bits) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        // Loaded once per call and held across the walk.
        const sfpi::vFloat lambda = ckernel::sfpu::Converter::as_float(lambda_bits);
        const sfpi::vFloat neg_lambda = -lambda;

        eltwise_unary<shape, padding>(
            output, input, [&](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                const sfpi::vFloat x = in;
                // One store per row: the result starts as 0 and each arm overwrites it under its condition.
                sfpi::vFloat result = 0.0f;
                v_if(x > lambda) { result = x - lambda; }
                v_elseif(x < neg_lambda) { result = x + lambda; }
                v_endif;
                out = result;
            });
    }

    static void uninit() {}
};

}  // namespace llk::sfpu
