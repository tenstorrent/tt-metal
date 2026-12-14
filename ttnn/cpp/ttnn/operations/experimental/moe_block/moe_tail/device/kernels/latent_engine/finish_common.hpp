// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_common.hpp"

// Both data movers visit the same rows.
constexpr uint32_t output_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kOutputTiles);
constexpr uint32_t second_tile = get_named_compile_time_arg_val(moe_tail_named_args::kSecondFinishTile);
static_assert((second_tile != 0) == finish_workers);

template <typename F>
FORCE_INLINE void for_each_finish_group(uint32_t block, uint32_t pair, F visit) {
    for (uint32_t step = 0; step < max_steps; ++step) {
        const auto row = step_row_tile(landing_step(step, true, pair), pair);
        const auto out_row =
            moe_block_args::arg(2 + row / row_tiles_per_chunk) * row_tiles_per_chunk + row % row_tiles_per_chunk;
        for (uint32_t group = 0; group < moe_tail_finish::groups; ++group) {
            const auto first = out_row * output_tiles + (group ? second_tile : 0);
            visit(group, first, step);
        }
    }
}
