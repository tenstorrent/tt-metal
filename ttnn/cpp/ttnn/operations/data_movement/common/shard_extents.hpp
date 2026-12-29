// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>

namespace ttnn::operations::data_movement::common {

// The rectangle of a 2D-sharded tensor that one core's shard holds, in the unit of the caller's shapes.
struct ShardExtent {
    // invariant: num_rows and num_cols are both zero (the shard holds no tensor data) or both nonzero.
    tt::tt_metal::CoreCoord core;
    // Row and column, in the tensor, of the shard's first element.
    uint32_t first_row = 0;
    uint32_t first_col = 0;
    uint32_t num_rows = 0;
    uint32_t num_cols = 0;
};

// Returns the part of the tensor that the shard on each core of `grid` holds.
// precondition: layout is HEIGHT_SHARDED, WIDTH_SHARDED or BLOCK_SHARDED.
// precondition: a BLOCK_SHARDED grid is one core range.
// precondition: both dims of shard_shape are nonzero.
// precondition: shard_shape and tensor_shape ({height, width}) use the same unit (elements, rows or pages).
// postcondition: there is one extent per core of grid, in the order of corerange_to_cores(grid, std::nullopt,
// orientation == ShardOrientation::ROW_MAJOR).
std::vector<ShardExtent> shard_extents(
    tt::tt_metal::TensorMemoryLayout layout,
    const tt::tt_metal::CoreRangeSet& grid,
    tt::tt_metal::ShardOrientation orientation,
    const std::array<uint32_t, 2>& shard_shape,
    const std::array<uint32_t, 2>& tensor_shape);

}  // namespace ttnn::operations::data_movement::common
