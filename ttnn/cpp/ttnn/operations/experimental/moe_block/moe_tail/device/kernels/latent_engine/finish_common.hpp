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
