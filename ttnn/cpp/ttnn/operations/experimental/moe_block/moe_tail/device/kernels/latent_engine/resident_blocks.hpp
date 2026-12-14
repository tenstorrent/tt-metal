// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/config.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/transport.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
constexpr uint32_t max_steps = get_named_compile_time_arg_val(moe_tail_named_args::kMaxSteps);
constexpr uint32_t max_share_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kMaxShareTiles);
constexpr uint32_t engine_columns = get_named_compile_time_arg_val(moe_tail_named_args::kEngineColumns);
constexpr uint32_t transport_mask = get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask);
constexpr bool finish_workers = transport_mask == moe_tail_transport::kFolded;

constexpr bool transports(uint32_t column) { return !transport_mask || ((transport_mask >> column) & 1); }
constexpr bool delegates_output(uint32_t column, uint32_t reduction_column) {
    return finish_workers && (column == 0 || column == reduction_column);
}

// Pipelined calls have a distinct landing window and arrival words for every
// block. The ports need a single start gate because no window is reused.
constexpr uint32_t resident_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kResidentBlocks);
constexpr bool pipeline_blocks = resident_blocks > 1;

using namespace engine_cb;
