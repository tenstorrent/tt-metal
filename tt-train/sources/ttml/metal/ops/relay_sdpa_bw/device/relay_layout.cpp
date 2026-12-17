// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "relay_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/math.hpp>
#include <vector>

#include "metal/common/program_utils.hpp"

namespace ttml::metal::ops::relay_sdpa_bw::device {

namespace {

// Cell k of the serpentine path over the grid: row k / width, left to right on even rows.
tt::tt_metal::CoreCoord path_cell(const tt::tt_metal::CoreCoord& origin, uint32_t width, uint32_t k) {
    const uint32_t row = k / width;
    const uint32_t along = k % width;
    return {origin.x + (row % 2U == 0U ? along : width - 1U - along), origin.y + row};
}

// Cells first to first + count - 1 of the path, one rectangle per run of rows over the same columns.
std::vector<tt::tt_metal::CoreRange> path_ranges(
    const tt::tt_metal::CoreCoord& origin, uint32_t width, uint32_t first, uint32_t count) {
    std::vector<tt::tt_metal::CoreRange> ranges;
    for (uint32_t k = first; k < first + count;) {
        const uint32_t row = k / width;
        const uint32_t end = std::min(first + count, (row + 1U) * width);
        const auto a = path_cell(origin, width, k);
        const auto b = path_cell(origin, width, end - 1U);
        const tt::tt_metal::CoreCoord start{std::min(a.x, b.x), origin.y + row};
        const tt::tt_metal::CoreCoord stop{std::max(a.x, b.x), origin.y + row};
        if (!ranges.empty() && ranges.back().start_coord.x == start.x && ranges.back().end_coord.x == stop.x) {
            ranges.back().end_coord.y = origin.y + row;
        } else {
            ranges.emplace_back(start, stop);
        }
        k = end;
    }
    return ranges;
}

}  // namespace

std::optional<tt::tt_metal::CoreRange> resolve_relay_core_grid(
    const ttnn::distributed::MeshDevice& device, std::optional<tt::tt_metal::CoreRange> sub_core_grid) {
    const auto grid = device.compute_with_storage_grid_size();
    if (!sub_core_grid.has_value()) {
        return tt::tt_metal::CoreRange({0U, 0U}, {grid.x - 1U, grid.y - 1U});
    }
    const auto& range = *sub_core_grid;
    if (range.start_coord.x > range.end_coord.x || range.start_coord.y > range.end_coord.y ||
        range.end_coord.x >= grid.x || range.end_coord.y >= grid.y) {
        return std::nullopt;
    }
    return range;
}

// The allocator starts every CB at a DRAM-aligned address.
uint64_t relay_cb_bytes(uint32_t Bt, uint32_t Wt, bool dual_column) {
    const uint64_t alignment = tt::tt_metal::hal::get_dram_alignment();
    uint64_t total = 0U;
    for_each_relay_cb(Bt, Wt, dual_column, [&](const RelayCbSpec& spec) {
        total += tt::align(static_cast<uint64_t>(spec.page_bytes) * spec.pages, alignment);
    });
    return total;
}

bool relay_uses_dual_column(const ttnn::distributed::MeshDevice& device, const RelayPlan& plan) {
    return !plan.is_full() && !plan.multi_pass() &&
           relay_cb_bytes(plan.block_tiles, plan.head_dim_tiles, /*dual_column=*/true) <= available_l1_bytes(device);
}

tt::tt_metal::CoreCoord relay_path_cell(const RelayPlan& plan, uint32_t g, uint32_t pos) {
    return path_cell(plan.grid_origin, plan.grid_width, g * plan.cores + pos);
}

tt::tt_metal::CoreCoord relay_core_of(const RelayPlan& plan, uint32_t g, uint32_t c) {
    return path_cell(
        plan.grid_origin,
        plan.grid_width,
        g * plan.cores + RelaySchedule(plan.cores, relay_schedule_mode(plan.mask_type)).snake_index_of(c));
}

std::vector<tt::tt_metal::CoreRange> relay_group_ranges(const RelayPlan& plan, uint32_t g) {
    return path_ranges(plan.grid_origin, plan.grid_width, g * plan.cores, plan.cores);
}

// Only the cells of the groups that run: a core past them would get kernels but no runtime args.
tt::tt_metal::CoreRangeSet relay_plan_region(const RelayPlan& plan, uint32_t groups) {
    return tt::tt_metal::CoreRangeSet(path_ranges(plan.grid_origin, plan.grid_width, 0U, groups * plan.cores));
}

void check_relay_runtime_args(size_t count) {
    TT_FATAL(
        count <= tt::tt_metal::max_runtime_args,
        "RelaySDPABackward: a core group runs too many query heads: {} runtime args, at most {}",
        count,
        tt::tt_metal::max_runtime_args);
}

void check_relay_head_load(uint32_t max_heads_per_group, bool multi_pass) {
    const uint32_t fixed_args = multi_pass ? kMultiPassWriterFixedRuntimeArgs : kSinglePassWriterFixedRuntimeArgs;
    check_relay_runtime_args(fixed_args + kWriterArgsPerHead * static_cast<size_t>(max_heads_per_group));
}

}  // namespace ttml::metal::ops::relay_sdpa_bw::device
