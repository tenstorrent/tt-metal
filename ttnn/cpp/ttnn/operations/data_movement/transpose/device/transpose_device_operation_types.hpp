// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

enum class TransposeOpDim { WH, HC, CN, NH, NW, CW };

enum class TransposeOpParallelizationStrategy { MULTI_CORE_WH, MULTI_CORE_HC, MULTI_CORE_CN };

struct TransposeParams {
    TransposeOpDim dim{};
    tt::tt_metal::MemoryConfig output_mem_config;
    float pad_value = 0.0f;
    bool output_mem_config_is_explicit = false;
    // Part of the cache key so a cached block program is never reused under a tighter L1 budget.
    bool allow_hc_tiled_blocks = false;
};

struct TransposeInputs {
    Tensor input;
};

}  // namespace ttnn::prim
