// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_sfpu_alt_complex_rotate90.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"

namespace llk::sfpu {

/**
 * AltComplexRotate90: a tile of complex numbers, real parts in the even columns and imaginary parts in the odd ones,
 * is rotated by 90 degrees: (re, im) becomes (-im, re).
 */
class AltComplexRotate90 : public Operation {
public:
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        ckernel::sfpu::alt_complex_rotate90_init();
    }

    /**
     * @brief output = input rotated by 90 degrees, over shape. Out of place; pass output == input to operate in place.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process; its faces must be more than one column wide
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(const std::uint32_t output, const std::uint32_t input) {
        static_assert(shape.face_c_dim > 1, "AltComplexRotate90: a face must hold both columns of a complex number");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        // Two Dest vectors per call: the even columns (real parts) and the odd columns (imaginary parts) of a band.
        // The face loop is unrolled as well: a pair is four instructions, so the loop branch would show.
        eltwise_unary<shape, padding, EltwiseOptions().span_size(2).unroll_faces(ckernel::MAX_NUM_FACES).create()>(
            output, input, [](const vSpan<2>& out, const vSpan<2>& in) __attribute__((always_inline)) {
                const sfpi::vFloat re = in[0];
                const sfpi::vFloat rotated_re = -sfpi::vFloat(in[1]);
                // Both lanes are loaded before the first store, which moves Dest.
                out[0] = rotated_re;
                out[1] = re;
            });
    }

    static void uninit() {}
};

}  // namespace llk::sfpu
