// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "tt-metalium/workload/legacy/kernel_types.hpp"
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/experimental/llk2_switch.hpp>

namespace ttnn::prim {

struct TilizeParams {
    tt::tt_metal::MemoryConfig output_mem_config;
    tt::tt_metal::DataType output_dtype;
    bool use_multicore = false;
    bool enough_space_height = false;
    const bool use_low_perf = false;
    tt::tt_metal::Tile tile;
    const std::optional<CoreRangeSet> sub_core_grids = std::nullopt;
    // LLK 2.0 switch, read at launch (Switch::at_launch), so it is in the program-cache key. With it on, the program
    // factories select the 2.0 compute kernels they support (data_movement/common/llk2_datamove_select.hpp).
    tt::tt_metal::experimental::llk2::Switch llk2{};
};

struct TilizeInputs {
    Tensor input_tensor;
    std::optional<Tensor> optional_input_tensor;
};

}  // namespace ttnn::prim
