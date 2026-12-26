// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "tt-metalium/workload/legacy/kernel_types.hpp"
#include <tt-metalium/data_formats/tile.hpp>

namespace ttnn::prim {

inline uint32_t tilize_shard_width(const Tensor& tensor) {
    return tensor.shard_spec().has_value() ? tensor.shard_spec()->shape[1] : tensor.nd_shard_spec()->shard_shape[-1];
}

struct TilizeParams {
    tt::tt_metal::MemoryConfig output_mem_config;
    tt::tt_metal::DataType output_dtype;
    bool use_multicore = false;
    bool enough_space_height = false;
    const bool use_low_perf = false;
    tt::tt_metal::Tile tile;
    const std::optional<CoreRangeSet> sub_core_grids = std::nullopt;
};

struct TilizeInputs {
    Tensor input_tensor;
    std::optional<Tensor> optional_input_tensor;
};

}  // namespace ttnn::prim
