// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/experimental/llk2_switch.hpp>

namespace ttnn::prim {

struct TilizeWithValPaddingParams {
    ttnn::Shape output_padded_shape{};
    ttnn::PadValue pad_value;
    tt::tt_metal::MemoryConfig output_mem_config;
    tt::tt_metal::DataType output_dtype{tt::tt_metal::DataType::INVALID};
    bool use_multicore{};
    bool enough_space_height{};
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids;
    // LLK 2.0 switch, read at launch (Switch::at_launch), so it is in the program-cache key. With it on, the program
    // factories select the 2.0 compute kernels they support (data_movement/common/llk2_datamove_select.hpp).
    tt::tt_metal::experimental::llk2::Switch llk2{};
};

}  // namespace ttnn::prim
