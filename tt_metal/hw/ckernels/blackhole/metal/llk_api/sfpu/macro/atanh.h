// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_defs.h"
#include "ckernel_sfpu_trigonometry.h"
#include "sfpu/operation.h"
#include "sfpu/row_loop.h"

namespace llk::sfpu {

/// Atanh: inverse hyperbolic tangent; +/-inf at |x| == 1, NaN for |x| > 1.
class Atanh : public Operation {
public:
    template <bool approximation_mode, ::DataFormat format>
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        ckernel::sfpu::init_atanh<approximation_mode, format == ::DataFormat::Float32>();
    }

    /**
     * @brief tile = atanh(tile), over shape, in place.
     *
     * The kernel is a hand-scheduled loop over Dest vectors. On a Float16_b Dest it stores an intermediate value to
     * the tile and reads it back, so it cannot run out of place.
     *
     * @tparam approximation_mode: Passed to the kernel, which has one implementation
     * @tparam format: Format Dest holds: Float32, or Float16_b (the result is rounded to nearest)
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the tile to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param tile: Dest tile read and written
     */
    template <
        bool approximation_mode,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(const std::uint32_t tile) {
        static_assert(
            format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b,
            "Atanh: Dest format must be Float32 or Float16_b");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(tile);
        SAN_HOOK(unsupported());

        walk_rows<shape>(tile, [](auto vectors) __attribute__((always_inline)) {
            ckernel::sfpu::
                calculate_atanh<approximation_mode, format == ::DataFormat::Float32, decltype(vectors)::value>();
        });
    }

    static void uninit() {}
};

}  // namespace llk::sfpu
