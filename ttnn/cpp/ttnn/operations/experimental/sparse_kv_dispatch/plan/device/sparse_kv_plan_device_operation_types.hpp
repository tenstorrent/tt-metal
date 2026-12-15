// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

struct SparseKvPlanParams {
    uint32_t stripe_chunk = 0;
    uint32_t max_rows = 0;
    // The chunk start row from the host: a runtime arg, not hashed. Rows of blocks before it are the prefix part.
    std::optional<uint32_t> chunk_start;
    // The plan runs only for chunks starting at or after this row (0: always); for an earlier chunk the outputs stay
    // unwritten. Needs a chunk start. Hashed.
    uint32_t active_from = 0;
    // Build only the table, for a natural_landing dispatch: no compact indices or rank table (one output). Hashed.
    bool table_only = false;
};

struct SparseKvPlanInputs {
    Tensor indices;  // uint32 row-major [1, 1, rows, topk] per device, 0xFFFFFFFF = masked
    // The trace-safe chunk start: a 1-element uint32 tensor holding the row, read on device.
    std::optional<Tensor> chunk_start_tensor;
};

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
