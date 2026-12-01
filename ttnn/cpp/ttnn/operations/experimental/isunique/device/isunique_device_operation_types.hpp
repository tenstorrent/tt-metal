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
};

struct IsUniqueInputs {
    const Tensor input_tensor;
    const std::optional<Tensor> optional_output;
};

}  // namespace ttnn::experimental::prim
