// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/core.hpp"

namespace ttnn::experimental::prim {

struct NlpConcatHeadsParams {
    tt::tt_metal::MemoryConfig output_mem_config;
    // Interleaved input and output only: one program serves every row count (the rows are a runtime word).
    bool runtime_rows = false;
    // Interleaved input only: the program runs on these cores. Default: the device grid.
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids;
};

}  // namespace ttnn::experimental::prim
