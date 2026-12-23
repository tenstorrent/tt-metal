// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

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
    // A row-major program serves every row count of the same row width and
    // rank, and a hit rewrites its per-core args (see typecast_rm_chunked_is_shape_free).
    // ttnn::prim::typecast clears the flag where it has no effect, so a set flag means
    // the call runs shape-free.
    bool runtime_rows = false;
};

struct TypecastInputs {
    Tensor input;
    std::optional<Tensor> preallocated_output;
};

}  // namespace ttnn::prim
