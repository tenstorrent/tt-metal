// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::normalization {

// Create 4D mask [1, num_groups, 32, 32*block_wt].
// Deprecated for ttnn.group_norm (which builds its own masks and ignores input_mask); retained for
// ttnn.experimental.dit_fused_distributed_groupnorm.
// block_wt is computed from worst-case tile span across groups; num_cores_across_channel splits groups evenly across
// cores (must divide num_groups). rows_in_last_tile (= logical_hw % 32) appends a second set of groups with rows >=
// rows_in_last_tile zeroed for non-tile-aligned H*W (leave at 0 for tile-aligned H*W).
ttnn::Tensor create_group_norm_input_mask(
    int64_t num_channel,
    int64_t num_groups,
    int64_t num_cores_across_channel,
    tt::tt_metal::DataType data_type = tt::tt_metal::DataType::BFLOAT16,
    int64_t tile_height = 32,
    int64_t tile_width = 32,
    int64_t rows_in_last_tile = 0);

[[deprecated("ttnn::group_norm no longer accepts a negative mask; call group_norm without it.")]] ttnn::Tensor
create_group_norm_input_negative_mask(
    int64_t num_channel,
    int64_t num_groups,
    int64_t num_cores_across_channel,
    tt::tt_metal::DataType data_type = tt::tt_metal::DataType::BFLOAT16,
    int64_t tile_height = 32,
    int64_t tile_width = 32);
}  // namespace ttnn::operations::normalization
