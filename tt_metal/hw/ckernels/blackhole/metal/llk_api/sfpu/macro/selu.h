// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_defs.h"
#include "ckernel_sfpu_selu.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"

namespace llk::sfpu {

/// Selu: scale * x for x >= 0, scale * alpha * (exp(x) - 1) for x < 0.
class Selu : public Operation {
public:
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        ckernel::sfpu::selu_init();
    }

    /**
     * @brief output = selu(input), over shape. Out of place; pass output == input to operate in place.
     *
     * @tparam format: Format Dest holds: Float32, or Float16_b (the result is rounded to nearest)
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @param scale_bits: The fp32 bits of scale
     * @param alpha_bits: The fp32 bits of alpha
     */
    template <
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output,
        const std::uint32_t input,
        const std::uint32_t scale_bits,
        const std::uint32_t alpha_bits) {
        static_assert(
            format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b,
            "Selu: Dest format must be Float32 or Float16_b");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        // Loaded once per call and held across the walk.
        const sfpi::vFloat scale_val = ckernel::sfpu::Converter::as_float(scale_bits);
        const sfpi::vFloat scale_alpha =
            ckernel::sfpu::Converter::as_float(scale_bits) * ckernel::sfpu::Converter::as_float(alpha_bits);
        const sfpi::vFloat h_top1 = ckernel::sfpu::CW_EXPM1_H_TOP1, h_top0 = ckernel::sfpu::CW_EXPM1_H_TOP0;

        // Two vectors per loop iteration, as the per-face kernel unrolls.
        eltwise_unary<shape, padding, EltwiseOptions().unroll_vectors(2).create()>(
            output, input, [&](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                out = ckernel::sfpu::selu_row < format ==
                      ::DataFormat::Float32 > (in, scale_val, scale_alpha, h_top1, h_top0);
            });
    }

    static void uninit() {}
};

}  // namespace llk::sfpu
