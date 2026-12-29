// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "shard_extents.hpp"

#include <algorithm>
#include <iterator>
#include <optional>
#include <ranges>

namespace ttnn::operations::data_movement::common {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::TensorMemoryLayout;

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// Returns the (row, col) in the shard grid of the shard that the i-th core holds.
//   HEIGHT_SHARDED: row=i, col=0  (full-width shards)
//   WIDTH_SHARDED:  row=0, col=i  (full-height shards)
//   BLOCK_SHARDED:  row/col from 2-D grid layout
std::array<uint32_t, 2> shard_grid_position(
    TensorMemoryLayout layout, ShardOrientation orientation, const CoreRange& bounding_box, uint32_t i) {
    if (layout == TensorMemoryLayout::HEIGHT_SHARDED) {
        return {i, 0};
    }
    if (layout == TensorMemoryLayout::WIDTH_SHARDED) {
        return {0, i};
    }
    const uint32_t num_cols = bounding_box.end_coord.x - bounding_box.start_coord.x + 1;
    const uint32_t num_rows = bounding_box.end_coord.y - bounding_box.start_coord.y + 1;
    if (orientation == ShardOrientation::ROW_MAJOR) {
        return {i / num_cols, i % num_cols};
    }
    // COL_MAJOR places shard (row r, column c) on core (start.x + r, start.y + c), and the core list
    // walks the grid column by column, so i = r * num_rows + c.
    return {i / num_rows, i % num_rows};
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

std::vector<ShardExtent> shard_extents(
    TensorMemoryLayout layout,
    const CoreRangeSet& grid,
    ShardOrientation orientation,
    const std::array<uint32_t, 2>& shard_shape,
    const std::array<uint32_t, 2>& tensor_shape) {
    const std::vector<CoreCoord> cores =
        tt::tt_metal::corerange_to_cores(grid, std::nullopt, orientation == ShardOrientation::ROW_MAJOR);
    const CoreRange bounding_box = grid.bounding_box();
    const auto [shard_h, shard_w] = shard_shape;
    const auto [tensor_h, tensor_w] = tensor_shape;

    std::vector<ShardExtent> extents;
    extents.reserve(cores.size());
    std::ranges::transform(
        std::views::iota(uint32_t{0}, static_cast<uint32_t>(cores.size())),
        std::back_inserter(extents),
        [&](uint32_t i) {
            const auto [row, col] = CMAKE_UNIQUE_NAMESPACE::shard_grid_position(layout, orientation, bounding_box, i);
            const uint32_t first_row = row * shard_h;
            const uint32_t first_col = col * shard_w;
            if (first_row >= tensor_h || first_col >= tensor_w) {
                return ShardExtent{.core = cores[i], .first_row = first_row, .first_col = first_col};
            }
            return ShardExtent{
                .core = cores[i],
                .first_row = first_row,
                .first_col = first_col,
                .num_rows = std::min(shard_h, tensor_h - first_row),
                .num_cols = std::min(shard_w, tensor_w - first_col)};
        });
    return extents;
}

}  // namespace ttnn::operations::data_movement::common
