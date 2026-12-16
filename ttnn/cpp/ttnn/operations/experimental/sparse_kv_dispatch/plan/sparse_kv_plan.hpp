// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

// Builds this chip's plan for sparse_kv_dispatch from its top-k indices. Returns {plan table (one owner-major slot an
// owner), indices rewritten to compact-buffer pages, rank table}; with table_only {plan table} (for a natural_landing
// dispatch).
std::vector<Tensor> sparse_kv_plan(
    const Tensor& indices,
    uint32_t stripe_chunk,
    uint32_t max_rows,
    std::optional<uint32_t> chunk_start = std::nullopt,
    const std::optional<Tensor>& chunk_start_tensor = std::nullopt,
    uint32_t active_from = 0,
    bool table_only = false);

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch

namespace ttnn::experimental {
using operations::experimental::sparse_kv_dispatch::sparse_kv_plan;
}  // namespace ttnn::experimental
