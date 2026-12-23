// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_defs.h"
#include "ckernel_sfpu_lgamma.h"
#include "sfpu/operation.h"
#include "sfpu/row_loop.h"

namespace llk::sfpu {

/**
 * Lgamma: log|gamma(x)|, in three steps that a kernel chains: the Stirling series of the reflected argument (one
 * variant per Dest format) and the reflection adjustment for x < 0.5.
 *
 * Each step is a hand-scheduled loop over Dest vectors that loads its constants once per call. The steps address
 * their tiles from Dest tile 0.
 */
class Lgamma : public Operation {
public:
    /// Init of the two Stirling steps. The adjustment step needs no state of its own.
    template <bool approximation_mode>
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        ckernel::sfpu::lgamma_stirling_init<approximation_mode>();
    }

    /**
     * @brief tile = Stirling lgamma of the reflected tile, over shape, in place.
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
    [[gnu::always_inline]] static void execute_stirling(const std::uint32_t tile) {
        static_assert(
            format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b,
            "Lgamma: Dest format must be Float32 or Float16_b");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(tile);
        SAN_HOOK(unsupported());

        walk_rows<shape>(tile, [](auto vectors) __attribute__((always_inline)) {
            ckernel::sfpu::calculate_lgamma_stirling<
                approximation_mode,
                format == ::DataFormat::Float32,
                decltype(vectors)::value>();
        });
    }

    /**
     * @brief output = Stirling lgamma of the reflected input, with log_input = log of the reflected input, over
     * shape. The fp32 variant: it switches to a polynomial near 1 and 2.
     *
     * @tparam approximation_mode: Passed to the kernel, which has one implementation
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param input: Dest tile holding x
     * @param log_input: Dest tile holding the log of the reflected x
     * @param output: Dest tile the result is written to
     */
    template <
        bool approximation_mode,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute_stirling_float(
        const std::uint32_t input, const std::uint32_t log_input, const std::uint32_t output) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(input);
        assert_dest_index_valid<sync>(log_input);
        assert_dest_index_valid<sync>(output);
        SAN_HOOK(unsupported());

        walk_rows<shape>(0, [&](auto vectors) __attribute__((always_inline)) {
            ckernel::sfpu::calculate_lgamma_stirling_fp32<approximation_mode, decltype(vectors)::value>(
                input, log_input, output);
        });
    }

    /**
     * @brief output = lgamma(x) from the Stirling result and log|sin(pi * x)|: the reflection for x < 0.5 and the
     * values at the poles and at infinity, over shape.
     *
     * @tparam approximation_mode: Passed to the kernel, which has one implementation
     * @tparam format: Format Dest holds: Float32, or Float16_b (the result is rounded to nearest)
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param stirling: Dest tile holding the Stirling result
     * @param log_sin: Dest tile holding log|sin(pi * frac(x))|
     * @param input: Dest tile holding x
     * @param output: Dest tile the result is written to
     */
    template <
        bool approximation_mode,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute_adjusted(
        const std::uint32_t stirling,
        const std::uint32_t log_sin,
        const std::uint32_t input,
        const std::uint32_t output) {
        static_assert(
            format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b,
            "Lgamma: Dest format must be Float32 or Float16_b");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(stirling);
        assert_dest_index_valid<sync>(log_sin);
        assert_dest_index_valid<sync>(input);
        assert_dest_index_valid<sync>(output);
        SAN_HOOK(unsupported());

        walk_rows<shape>(0, [&](auto vectors) __attribute__((always_inline)) {
            ckernel::sfpu::calculate_lgamma_adjusted<
                approximation_mode,
                format == ::DataFormat::Float32,
                decltype(vectors)::value>(stirling, log_sin, input, output);
        });
    }

    static void uninit() {}
};

}  // namespace llk::sfpu
