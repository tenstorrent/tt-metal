// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::prim {

struct TypecastParams {
    tt::tt_metal::DataType input_dtype;
    tt::tt_metal::DataType output_dtype;
    tt::tt_metal::MemoryConfig output_memory_config;
    bool fp32_dest_acc_en = false;
    bool preserve_fp32_precision = false;
    bool bfp8_pack_precise = false;
    std::optional<CoreRangeSet> sub_core_grids = std::nullopt;
    // A row-major program serves every row count of the same row width and
    // rank, and a hit rewrites its per-core args (see typecast_rm_chunked_is_shape_free).
    bool runtime_shapes = false;
};

struct TypecastInputs {
    Tensor input;
    std::optional<Tensor> preallocated_output;
};

}  // namespace ttnn::prim
