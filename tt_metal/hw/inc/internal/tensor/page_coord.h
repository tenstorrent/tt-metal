// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tensor_accessor::detail {

// Writes the row-major coordinates of flat index `index` in `shape`, of rank `rank`, to `coord`.
// Precondition: `index` is less than the volume of `shape`.
template <typename Shape, typename Coord>
constexpr void unflatten_row_major(uint32_t index, const Shape& shape, uint32_t rank, Coord& coord) {
    for (int i = static_cast<int>(rank) - 1; i >= 0; --i) {
        coord[i] = index % shape[i];
        index /= shape[i];
    }
}

// Writes the tensor coordinates of the page at `local_coord` of the shard at `shard_coord` to `global_coord`, and
// returns whether that page is inside the tensor.
// Side-effect: for a page outside the tensor, `global_coord` is written only up to the first dim that is outside.
template <typename ShardCoord, typename LocalCoord, typename ShardShape, typename TensorShape, typename GlobalCoord>
constexpr bool shard_page_in_tensor(
    uint32_t rank,
    const ShardCoord& shard_coord,
    const LocalCoord& local_coord,
    const ShardShape& shard_shape,
    const TensorShape& tensor_shape,
    GlobalCoord& global_coord) {
    for (uint32_t i = 0; i < rank; ++i) {
        global_coord[i] = shard_coord[i] * shard_shape[i] + local_coord[i];
        // Check bounds - some shards at edges might have fewer pages (in case of padding)
        if (global_coord[i] >= tensor_shape[i]) {
            return false;  // Page is outside logical tensor bounds
        }
    }
    return true;
}

}  // namespace tensor_accessor::detail
