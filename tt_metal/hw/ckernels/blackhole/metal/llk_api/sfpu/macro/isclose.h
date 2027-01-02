// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_sfpu_isclose.h"
#include "cmath_common.h"
#include "sfpu/operation.h"
#include "sfpu/row_loop.h"

namespace llk::sfpu {

/// Isclose: 1 where |a - b| <= atol + rtol * |b|, 0 elsewhere, with the infinity and NaN rules of torch.isclose.
class Isclose : public Operation {
public:
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        ckernel::math::reset_counters(ckernel::p_setrwc::SET_ABD_F);
        ckernel::sfpu::isclose_init();
    }

    /**
     * @brief output = isclose(a, b), over shape.
     *
     * The kernel is a hand-scheduled loop over Dest vectors that loads the two tolerances once per call. It
     * addresses its tiles from Dest tile 0.
     *
     * @tparam equal_nan: Whether two NaNs are close
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param a: Dest tile holding a
     * @param b: Dest tile holding b
     * @param output: Dest tile the result is written to
     * @param rtol_bits: The fp32 bits of the relative tolerance
     * @param atol_bits: The fp32 bits of the absolute tolerance
     */
    template <
        bool equal_nan,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t a,
        const std::uint32_t b,
        const std::uint32_t output,
        const std::uint32_t rtol_bits,
        const std::uint32_t atol_bits) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(a);
        assert_dest_index_valid<sync>(b);
        assert_dest_index_valid<sync>(output);
        SAN_HOOK(unsupported());

        walk_rows<shape>(0, [&](auto vectors) __attribute__((always_inline)) {
            ckernel::sfpu::calculate_sfpu_isclose<false, decltype(vectors)::value, equal_nan>(
                a, b, output, rtol_bits, atol_bits);
        });
    }

    static void uninit() {}
};

}  // namespace llk::sfpu
