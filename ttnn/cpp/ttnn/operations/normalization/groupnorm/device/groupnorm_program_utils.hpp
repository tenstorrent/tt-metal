// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Helpers no longer used by ttnn::group_norm; retained for experimental/ccl/dit_fused_distributed_groupnorm.

#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

namespace ttnn::prim {

enum class GroupNormMode : uint32_t { TILE_REDUCTION = 0, TWO_PASS = 1 };

// True when any reconfig-relevant CB format is fp32, so the compute kernel must run its
// reconfig_data_format calls. When all are bf16 those calls are no-ops and the kernel skips them.
bool groupnorm_needs_fp32_reconfig(std::initializer_list<tt::DataFormat> reconfig_formats);

// Welford row_stats_normalize CB (c_1).
inline bool groupnorm_uses_row_stats_cb(
    bool use_welford, bool fp32_sfpu_normalizer, uint32_t channels_per_group, uint32_t tile_width) {
    return use_welford && !fp32_sfpu_normalizer && channels_per_group < tile_width;
}

bool is_rectangle_grid(const std::vector<tt::tt_metal::CoreCoord>& core_coords);

// Each output rectangle follows group order, from its low to its high corner.
void split_and_form_rectangle_grids(
    std::vector<tt::tt_metal::CoreCoord>& group,
    std::vector<tt::tt_metal::CoreCoord>& mcast_group_first,
    std::vector<tt::tt_metal::CoreCoord>& mcast_group_mid,
    std::vector<tt::tt_metal::CoreCoord>& mcast_group_last);

std::pair<uint32_t, uint32_t> find_max_tile_span(uint32_t W, uint32_t group_size, uint32_t tile_width = 32);

// Memory-based num_out_blocks heuristic: next power of two, capped at 256.
// `volume` is H * W * C (padded), `num_virtual_cores` is num_virtual_cols * num_virtual_rows.
uint32_t groupnorm_heuristic_num_out_blocks(uint32_t volume, uint32_t num_virtual_cores);

}  // namespace ttnn::prim
