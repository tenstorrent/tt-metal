// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>

namespace ttnn::prim::qsr {

enum class MoveOpParallelizationStrategy { MULTI_CORE, MULTI_CORE_OVERLAP, MULTI_CORE_SHARDED };

// Operation attributes - non-tensor parameters
struct MoveOperationAttributes {
    tt::tt_metal::MemoryConfig output_mem_config;
    MoveOpParallelizationStrategy move_op_parallelization_strategy;
    bool backwards = false;
    // MULTI_CORE only: run on one core because src and dst overlap. Splitting an overlapping move across cores
    // lets one core overwrite src pages that another core has not read yet.
    bool single_core = false;
};

// Tensor arguments - tensor parameters
struct MoveTensorArgs {
    Tensor input_tensor;
    Tensor output_tensor;
};

// Return types

}  // namespace ttnn::prim::qsr
