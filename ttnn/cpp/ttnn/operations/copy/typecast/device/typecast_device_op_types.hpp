// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/experimental/llk2_switch.hpp>

namespace ttnn::prim {

struct TypecastParams {
    const tt::tt_metal::DataType input_dtype;
    const tt::tt_metal::DataType output_dtype;
    const tt::tt_metal::MemoryConfig output_memory_config;
    const bool fp32_dest_acc_en = false;
    const bool preserve_fp32_precision = false;
    const bool bfp8_pack_precise = false;
    const std::optional<CoreRangeSet> sub_core_grids = std::nullopt;
    // Unset keeps the input layout.
    const std::optional<tt::tt_metal::Layout> output_layout = std::nullopt;
    // LLK 2.0 switch, read at launch (Switch::at_launch), so it is in the program-cache key. With it on, the program
    // factories select the 2.0 compute kernels they support (data_movement/common/llk2_datamove_select.hpp).
    tt::tt_metal::experimental::llk2::Switch llk2{};
};

struct TypecastInputs {
    Tensor input;
    std::optional<Tensor> preallocated_output;
};

}  // namespace ttnn::prim
