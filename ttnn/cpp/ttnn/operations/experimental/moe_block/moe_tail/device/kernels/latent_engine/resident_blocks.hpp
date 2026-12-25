// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/config.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/transport.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

// The plan and its transport layout cover the entire pack. Only the live prefix executes.
constexpr uint32_t block_capacity = get_named_compile_time_arg_val(moe_tail_named_args::kBlockCapacity);
constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
constexpr uint32_t max_steps = get_named_compile_time_arg_val(moe_tail_named_args::kMaxSteps);
constexpr uint32_t max_share_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kMaxShareTiles);
constexpr uint32_t engine_columns = get_named_compile_time_arg_val(moe_tail_named_args::kEngineColumns);
constexpr uint32_t transport_mask = get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask);
constexpr bool finish_workers = transport_mask == moe_tail_transport::kFolded;

namespace transport = moe_tail_transport;

struct Panel {
    uint32_t columns, tiles;
};

// The writer publishes exactly the prefix that compute waits for. On short
// projections columns 5..7 can square their inputs after six owners (42 tiles).
constexpr Panel first_panel(uint32_t column, uint32_t panel_columns, uint32_t half_tiles) {
    constexpr uint32_t early_columns = 8;
    constexpr uint32_t owners = __builtin_popcount(transport::kRectangular & ((1u << early_columns) - 1));
    if (transport::is_short_projection(transport_mask, block_capacity, max_steps) &&
        column >= transport::kPanelColumns && column < early_columns) {
        return {early_columns, owners * transport::kShareTiles};
    }
    return {panel_columns, panel_columns < engine_columns ? half_tiles / 2 : half_tiles};
}

constexpr bool transports(uint32_t column) { return !transport_mask || ((transport_mask >> column) & 1); }
constexpr bool delegates_output(uint32_t column, uint32_t reduction_column) {
    return finish_workers && (column == 0 || column == reduction_column);
}

// Pipelined calls have a distinct landing window and arrival words for every
// block. The ports need a single start gate because no window is reused.
constexpr uint32_t resident_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kResidentBlocks);
constexpr bool pipeline_blocks = resident_blocks > 1;

using namespace engine_cb;
using namespace engine_semaphore;
