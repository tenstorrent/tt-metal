// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>

namespace ttnn::prim {

enum class TransposeOpDim { WH, HC, CN, NH, NW, CW };

enum class TransposeOpParallelizationStrategy { MULTI_CORE_WH, MULTI_CORE_HC, MULTI_CORE_CN };

struct TransposeParams {
    TransposeOpDim dim{};
    tt::tt_metal::MemoryConfig output_mem_config;
    float pad_value = 0.0f;
    bool output_mem_config_is_explicit = false;
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids;
};

struct TransposeInputs {
    Tensor input;
};

}  // namespace ttnn::prim
