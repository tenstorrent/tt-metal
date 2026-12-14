// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_kv_plan.hpp"

#include "device/sparse_kv_plan_device_operation.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

std::vector<Tensor> sparse_kv_plan(
    const Tensor& indices,
    uint32_t stripe_chunk,
    uint32_t max_rows,
    std::optional<uint32_t> chunk_start,
    const std::optional<Tensor>& chunk_start_tensor,
    uint32_t active_from,
    bool table_only) {
    return ttnn::prim::sparse_kv_plan(
        indices, stripe_chunk, max_rows, chunk_start, chunk_start_tensor, active_from, table_only);
}

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
