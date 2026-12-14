// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/config.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/transport.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

// Layout 1 moves the first engine row and uses first-row output workers.
// Layout 2 keeps the engine rectangular and uses otherwise idle edge cores.
constexpr uint32_t finish_layout = get_named_compile_time_arg_val(moe_tail_named_args::kFinishWorkers);
constexpr bool finish_workers = finish_layout == 1;
constexpr bool edge_finish = finish_layout == 2;
constexpr uint32_t finish_groups = finish_workers ? 2 : 1;

// Pipelined calls have a distinct landing window and arrival words for every
// block. The ports need a single start gate because no window is reused.
constexpr uint32_t resident_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kResidentBlocks);
constexpr bool pipeline_blocks = resident_blocks > 1;

using namespace engine_cb;
