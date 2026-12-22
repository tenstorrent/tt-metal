// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "relay_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tuple>
#include <utility>
#include <vector>

#include "metal/common/program_utils.hpp"

namespace ttml::metal::ops::relay_sdpa_bw::device {

namespace {

// Compute splits the Bt key tiles into groups of two, so Bt = 3 would drop a key tile.
constexpr std::array<uint32_t, 3> kBlockTileChoices = {4U, 2U, 1U};
constexpr uint32_t kTile = tt::constants::TILE_HEIGHT;

struct GroupShape {
    uint32_t width, height, across, capacity;
};

// A closed 1-hop loop through every cell of a w x h grid exists iff both sides are >= 2 and the cell count is even.
bool has_one_hop_ring(uint32_t w, uint32_t h) {
    return w >= 2U && h >= 2U && (w % 2U == 0U || h % 2U == 0U);
}

// Rectangle of area C fitting the most groups on grid; full-attention ties go to a 1-hop ring, then the wider one.
std::optional<GroupShape> best_group_shape(uint32_t C, const tt::tt_metal::CoreCoord& grid, bool full) {
    const auto gx = static_cast<uint32_t>(grid.x), gy = static_cast<uint32_t>(grid.y);
    const auto rank = [full](const GroupShape& s) {
        return std::tuple{s.capacity, full && has_one_hop_ring(s.width, s.height), s.width};
    };
    std::optional<GroupShape> best;
    for (uint32_t h = 1U; h <= gy; ++h) {
        if (C % h != 0U || C / h > gx) {
            continue;
        }
        const uint32_t w = C / h;
        const GroupShape s{w, h, gx / w, (gx / w) * (gy / h)};
        if (!best || rank(s) > rank(*best)) {
            best = s;
        }
    }
    return best;
}

tt::tt_metal::CoreCoord serpentine_offset(uint32_t k, uint32_t w) {
    const uint32_t row = k / w;
    const uint32_t along = k % w;
    return {row % 2U == 0U ? along : w - 1U - along, row};
}

// Row 0 left to right, a serpentine over columns 1..w-1 of rows 1..h-1 ending at column 1, then up column 0.
tt::tt_metal::CoreCoord even_height_ring_offset(uint32_t p, uint32_t w, uint32_t h) {
    const uint32_t body = (h - 1U) * (w - 1U);
    if (p < w) {
        return {p, 0U};
    }
    if (p >= w + body) {
        return {0U, h - 1U - (p - w - body)};
    }
    const auto s = serpentine_offset(p - w, w - 1U);
    return {w - 1U - s.x, 1U + s.y};
}

tt::tt_metal::CoreCoord one_hop_ring_offset(uint32_t p, uint32_t w, uint32_t h) {
    if (h % 2U == 0U) {
        return even_height_ring_offset(p, w, h);
    }
    const auto transposed = even_height_ring_offset(p, h, w);
    return {transposed.y, transposed.x};
}

// Causal core owns 2 row blocks (C >= 2); full owns 1 (C >= 3 so prev/next ring neighbors don't share a credit word).
std::optional<RelayPlan> try_plan(
    const tt::tt_metal::CoreCoord& grid,
    uint64_t l1_budget,
    uint32_t S,
    uint32_t Wt,
    uint32_t Bt,
    AttentionMaskType mask_type) {
    if (!is_supported_relay_mask_type(mask_type)) {
        return std::nullopt;
    }
    const bool causal = mask_type == AttentionMaskType::Causal;
    const uint32_t core_rows = (causal ? 2U : 1U) * Bt * kTile;
    if (S % core_rows != 0U || S / core_rows < (causal ? 2U : 3U) || relay_cb_bytes(Bt, Wt) > l1_budget) {
        return std::nullopt;
    }
    const uint32_t C = S / core_rows;
    const auto shape = best_group_shape(C, grid, !causal);
    if (!shape) {
        return std::nullopt;
    }
    return RelayPlan{Bt, C, Wt, shape->width, shape->height, shape->across, shape->capacity, mask_type};
}

void check_assignment_inputs(uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads) {
    TT_FATAL(
        capacity > 0U && batch > 0U && heads > 0U && key_heads > 0U && heads % key_heads == 0U,
        "RelaySDPABackward: invalid head assignment inputs (capacity={}, B={}, H={}, Hk={})",
        capacity, batch, heads, key_heads);
}

}  // namespace

uint64_t relay_cb_bytes(uint32_t Bt, uint32_t Wt) {
    const uint64_t alignment = tt::tt_metal::hal::get_dram_alignment();
    uint64_t total = 0U;
    for_each_relay_cb(Bt, Wt, [&](const RelayCbSpec& spec) {
        total += tt::align(static_cast<uint64_t>(spec.page_bytes) * spec.pages, alignment);
    });
    return total;
}

tt::tt_metal::CoreRange relay_group_range(const RelayPlan& plan, uint32_t g) {
    const tt::tt_metal::CoreCoord origin{
        (g % plan.groups_across) * plan.group_width, (g / plan.groups_across) * plan.group_height};
    return tt::tt_metal::CoreRange(origin, {origin.x + plan.group_width - 1U, origin.y + plan.group_height - 1U});
}

// Full attention walks a closed 1-hop loop when the rectangle has one; otherwise core c sits at its snake position on
// the serpentine path.
tt::tt_metal::CoreCoord relay_core_of(const RelayPlan& plan, uint32_t g, uint32_t c) {
    const uint32_t w = plan.group_width, h = plan.group_height;
    const auto offset =
        plan.is_full() && has_one_hop_ring(w, h)
            ? one_hop_ring_offset(c - 1U, w, h)
            : serpentine_offset(RelaySchedule(plan.cores, relay_schedule_mode(plan.mask_type)).snake_index_of(c), w);
    const auto origin = relay_group_range(plan, g).start_coord;
    return {origin.x + offset.x, origin.y + offset.y};
}

// Union of group rectangles, never their bounding box: a gap core would get kernels without runtime args.
tt::tt_metal::CoreRangeSet relay_plan_region(const RelayPlan& plan, uint32_t groups) {
    std::vector<tt::tt_metal::CoreRange> ranges;
    ranges.reserve(groups);
    for (uint32_t g = 0U; g < groups; ++g) {
        ranges.push_back(relay_group_range(plan, g));
    }
    return tt::tt_metal::CoreRangeSet(std::move(ranges));
}

std::vector<RelayGroupHeads> relay_assign_groups(
    uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads) {
    check_assignment_inputs(capacity, batch, heads, key_heads);
    const uint32_t key_units = batch * key_heads;
    const uint32_t group_size = heads / key_heads;
    const uint32_t groups = std::min(capacity, key_units);
    std::vector<RelayGroupHeads> result;
    result.reserve(groups);
    for (uint32_t g = 0U; g < groups; ++g) {
        result.push_back({
            .first_kv = g,
            .num_kv = tt::div_up(key_units - g, groups),
            .kv_stride = groups,
            .group_size = group_size,
        });
    }
    return result;
}

std::optional<RelayPlan> find_relay_plan(
    const ttnn::distributed::MeshDevice& device,
    uint32_t sequence_length,
    uint32_t head_dim,
    AttentionMaskType mask_type) {
    if (!is_supported_relay_mask_type(mask_type)) {
        return std::nullopt;
    }
    const auto grid = device.compute_with_storage_grid_size();
    const uint64_t l1_budget = available_l1_bytes(device);
    for (const uint32_t Bt : kBlockTileChoices) {
        if (const auto plan = try_plan(grid, l1_budget, sequence_length, head_dim / kTile, Bt, mask_type)) {
            return plan;
        }
    }
    return std::nullopt;
}

RelayPlan plan_relay_layout(
    const ttnn::distributed::MeshDevice& device,
    uint32_t sequence_length,
    uint32_t head_dim,
    std::optional<uint32_t> block_tiles,
    AttentionMaskType mask_type) {
    TT_FATAL(
        is_supported_relay_mask_type(mask_type),
        "RelaySDPABackward: only Causal and None attention masks are supported (Arbitrary mask is not supported)");
    const bool causal = mask_type == AttentionMaskType::Causal;
    const auto grid = device.compute_with_storage_grid_size();
    const uint64_t l1 = available_l1_bytes(device);
    const uint32_t Wt = head_dim / kTile;
    if (block_tiles.has_value()) {
        const uint32_t Bt = *block_tiles;
        TT_FATAL(
            std::find(kBlockTileChoices.begin(), kBlockTileChoices.end(), Bt) != kBlockTileChoices.end(),
            "RelaySDPABackward: block_tiles must be 1, 2 or 4, got {}", Bt);
        const auto plan = try_plan(grid, l1, sequence_length, Wt, Bt, mask_type);
        TT_FATAL(
            plan.has_value(),
            "RelaySDPABackward: S = {}, d = {} does not fit block_tiles = {} ({}*C*{} with C >= {}, {}x{} grid, "
            "{} B CBs / {} B L1)",
            sequence_length,
            head_dim,
            Bt,
            causal ? 2U : 1U,
            Bt * kTile,
            causal ? 2U : 3U,
            grid.x,
            grid.y,
            relay_cb_bytes(Bt, Wt),
            l1);
        return *plan;
    }
    if (const auto plan = find_relay_plan(device, sequence_length, head_dim, mask_type)) {
        return *plan;
    }
    TT_THROW(
        "RelaySDPABackward: S = {}, d = {} fits no block_tiles in {{4, 2, 1}} ({}*C*Bt*32 with C >= {}, {}x{} grid, "
        "{} B CBs at Bt = 1 / {} B L1)",
        sequence_length,
        head_dim,
        causal ? 2U : 1U,
        causal ? 2U : 3U,
        grid.x,
        grid.y,
        relay_cb_bytes(1U, Wt),
        l1);
}

}  // namespace ttml::metal::ops::relay_sdpa_bw::device
