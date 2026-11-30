// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "ttnn/types.hpp"

namespace ttnn::operations::normalization {

// Returns the size (width x height) of a shard grid's bounding box as a CoreGrid.
ttnn::CoreGrid core_grid_from_shard_bounding_box(const tt::tt_metal::CoreRange& bbox);

struct GroupNormShardedConfigAndGridSize {
    ttnn::MemoryConfig memory_config;
    ttnn::CoreGrid core_grid;
};

// Port of Python ``determine_expected_group_norm_sharded_config_and_grid_size`` (L1 shard spec + CoreGrid).
GroupNormShardedConfigAndGridSize determine_expected_group_norm_sharded_config_and_grid_size(
    tt::tt_metal::CoreCoord device_compute_grid,
    uint32_t num_channels,
    int num_groups,
    uint32_t input_nhw,
    bool is_height_sharded,
    bool is_row_major);

// Compute the number of virtual columns for DRAM group-norm.
// Finds the largest nvc <= min(grid_x, num_groups) such that:
//   (num_channels / nvc) % TILE_SIZE == 0  &&  num_groups % nvc == 0
// Returns 0 if no valid value exists for the given grid_x.
uint32_t compute_num_virtual_cols(uint32_t grid_x, int num_groups, uint32_t num_channels);

}  // namespace ttnn::operations::normalization
