// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

#include <cstdint>
#include <optional>

namespace ttnn::experimental::prim {

struct IsUniqueParams {
    // Non-negative; std::nullopt checks the whole tensor as one row.
    const std::optional<int32_t> dim;
    const bool keepdim;
    const tt::tt_metal::MemoryConfig output_memory_config;
    // Dtype whose comparison rules apply. BFLOAT16 over a UINT16 input compares bfloat16 values carried as raw bits.
    const tt::tt_metal::DataType value_dtype;
};

struct IsUniqueInputs {
    const Tensor input_tensor;
    const std::optional<Tensor> optional_output;
};

}  // namespace ttnn::experimental::prim
