// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_common.hpp"

// Both data movers visit the same rows. The last five-tile group stays on the engine.
constexpr uint32_t blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
constexpr uint32_t second_tile = get_named_compile_time_arg_val(moe_tail_named_args::kSecondFinishTile);
static_assert((second_tile != 0) == finish_workers);

template <typename F>
FORCE_INLINE void for_each_finish_group(uint32_t block, uint32_t pair, F visit) {
    for (uint32_t step = 0; step < max_steps; ++step) {
        const auto row = step_row_tile(landing_step(step, true, pair), pair);
        const auto out_row =
            moe_block_args::arg(2 + row / row_tiles_per_chunk) * row_tiles_per_chunk + row % row_tiles_per_chunk;
        const bool last = block + 1 == blocks && step + 1 == max_steps;
        for (uint32_t group = 0; group < (last ? 1 : finish_groups); ++group) {
            const auto first = out_row * 56 + (group ? second_tile : 0);
            visit(group, first, step);
        }
    }
}
