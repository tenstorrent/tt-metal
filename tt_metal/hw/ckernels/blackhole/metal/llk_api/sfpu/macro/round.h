// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_sfpu_rounding_ops.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"

namespace llk::sfpu {

/// Round: every element is rounded to a number of decimal places, ties to even.
class Round : public Operation {
private:
    /// 10^n as a float: +inf above the float range, 0 below it.
    static float pow10(const int n) {
        if (n > 38) {
            return 1.0F / 0.0F;
        }
        if (n < -45) {
            return 0.0F;
        }
        return ckernel::sfpu::PRECOMPUTED_POW10_TABLE[n + 45];
    }

public:
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        ckernel::sfpu::round_init();
    }

    /**
     * @brief output = round(input * 10^decimals) / 10^decimals, over shape. Out of place; pass output == input to
     * operate in place.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @param decimals: Number of decimal places to round to
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const int decimals) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        // Loaded once per call and held across the walk.
        const sfpi::vFloat coeff = pow10(decimals);
        const sfpi::vFloat inverse = pow10(-decimals);

        constexpr std::size_t face_vectors = vector_count(shape) / face_count(shape);
        if constexpr (face_vectors % 2 == 0) {
            // Two Dest vectors per call, the steps of the two alternating: no multiply-add waits a cycle for the
            // result of the one in front of it.
            eltwise_unary<shape, padding, EltwiseOptions().span_size(2).create()>(
                output, input, [&](const vSpan<2>& out, const vSpan<2>& in) __attribute__((always_inline)) {
                    vArray<sfpi::vFloat, 2> v = in.load();
                    v[0] = v[0] * coeff;
                    v[1] = v[1] * coeff;
                    ckernel::sfpu::_round_even_pair_(v[0], v[1]);
                    v[0] = inverse * v[0];
                    v[1] = inverse * v[1];
                    out = v;
                });
        } else {
            eltwise_unary<shape, padding>(output, input, [&](const sfpi::vFloat x) __attribute__((always_inline)) {
                return inverse * ckernel::sfpu::_round_even_(x * coeff);
            });
        }
    }

    static void uninit() {}
};

}  // namespace llk::sfpu
