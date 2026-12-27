// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>

namespace ttnn::prim {

enum class MoveOpParallelizationStrategy { MULTI_CORE, MULTI_CORE_OVERLAP, MULTI_CORE_SHARDED, MULTI_CORE_BANK_SPLIT };

// Operation attributes - non-tensor parameters
struct MoveOperationAttributes {
    tt::tt_metal::MemoryConfig output_mem_config;
    MoveOpParallelizationStrategy move_op_parallelization_strategy;
    bool backwards = false;
    // MULTI_CORE_BANK_SPLIT only: pages read into the CB before they are written back. It sizes the CB, so it is part
    // of the program cache key.
    uint32_t bank_split_pages_per_batch = 1;
};

// Tensor arguments - tensor parameters
struct MoveTensorArgs {
    Tensor input_tensor;
    Tensor output_tensor;
};

// Return types

}  // namespace ttnn::prim
