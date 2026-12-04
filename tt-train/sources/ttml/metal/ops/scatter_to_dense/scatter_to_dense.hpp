// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// Dense [N, 1, S, local_V] TILE bf16 rows from k global ids per row: ids (ROW_MAJOR UINT32, [N, S * k] or any shape
// with N leading and N * S * k elements) and their values ([N, 1, S, k] TILE bf16, or 1.0 when absent). On each
// device, ids in its vocabulary window [first_v + r * local_V, first_v + (r + 1) * local_V) (r its coordinate on
// cluster_axis, 0 without one) land on column id - window start; every other element is zero.
ttnn::Tensor scatter_to_dense(
    const ttnn::Tensor& ids,
    uint32_t k,
    uint32_t local_V,
    const std::optional<ttnn::Tensor>& values = std::nullopt,
    std::optional<uint32_t> cluster_axis = std::nullopt,
    uint32_t first_v = 0U);

}  // namespace ttml::metal
