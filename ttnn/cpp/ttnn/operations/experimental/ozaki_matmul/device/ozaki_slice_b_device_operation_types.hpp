// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

struct OzakiSliceBParams {
    uint32_t num_slices_b = 6;
    uint32_t bits_b = 5;
    bool transpose_b = false;
    MemoryConfig output_mem_config;
    CoreRangeSet worker_core_grid;
};

struct OzakiSliceBInputs {
    Tensor weight_tensor;
};

}  // namespace ttnn::operations::experimental::ozaki_matmul
