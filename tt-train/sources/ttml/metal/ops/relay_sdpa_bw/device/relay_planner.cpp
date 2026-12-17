// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "relay_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/small_vector.hpp>
#include <vector>

#include "metal/common/program_utils.hpp"

namespace ttml::metal::ops::relay_sdpa_bw::device {

namespace {

// Measured on Blackhole: multi-pass DRAM dQ reloads add ~1% per step, each pass barrier ~0.8 steps, fixed per-step
// overhead ~10 units (37 us at Bt = 5, Wt = 4), and sustained DRAM roofline ~260 GB/s.
constexpr uint64_t kMultiPassOverheadPct = 101U;
constexpr uint64_t kBarrierStepPct = 80U;
constexpr double kStepFixedOverhead = 10.0;
constexpr double kStepUsScale = 37.0 / (45.0 + kStepFixedOverhead);
constexpr double kDramBandwidthBytesPerUs = 260e3;

// Measured on Blackhole, a step takes about Bt * (Bt + 4) time units up to Bt = 5 and grows faster above it, so the
// default plan stops there.
constexpr uint32_t kMaxAutoBlockTiles = 5U;
constexpr uint32_t kTile = tt::constants::TILE_HEIGHT;

bool use_dual_column(const RelayPlan& plan, uint64_t l1_budget) {
    return !plan.is_full() && !plan.multi_pass() &&
           relay_cb_bytes(plan.block_tiles, plan.head_dim_tiles, /*dual_column=*/true) <= l1_budget;
}

// Single-pass full needs C >= 3 (on a 2-core ring prev and next share one credit word); causal and multi-pass linear
// pipelines work for any C >= 2.
std::optional<RelayPlan> try_plan(
    const tt::tt_metal::CoreRange& core_grid,
    uint32_t C,
    uint32_t Wt,
    uint32_t Bt,
    uint32_t seq_blocks,
    AttentionMaskType mask_type) {
    if (!is_supported_relay_mask_type(mask_type)) {
        return std::nullopt;
    }
    const bool causal = mask_type == AttentionMaskType::Causal;
    const auto grid = core_grid.grid_size();
    const uint32_t grid_cores = static_cast<uint32_t>(grid.x) * static_cast<uint32_t>(grid.y);
    const bool single_pass_full = !causal && seq_blocks <= C;
    if (C < (single_pass_full ? 3U : 2U) || C > grid_cores) {
        return std::nullopt;
    }
    return RelayPlan{
        .block_tiles = Bt,
        .cores = C,
        .head_dim_tiles = Wt,
        .seq_blocks = seq_blocks,
        .grid_origin = core_grid.start_coord,
        .grid_width = static_cast<uint32_t>(grid.x),
        .capacity = grid_cores / C,
        .mask_type = mask_type,
    };
}

// Over C from 2 up to the single-pass minimum (capped by grid size), pick the plan with the least modeled time.
std::optional<RelayPlan> best_plan_for_block_tiles(
    const tt::tt_metal::CoreRange& core_grid,
    uint64_t l1_budget,
    uint32_t S,
    uint32_t Wt,
    uint32_t Bt,
    uint32_t heads,
    AttentionMaskType mask_type,
    uint32_t total_key_heads) {
    if (!is_supported_relay_mask_type(mask_type) || relay_cb_bytes(Bt, Wt) > l1_budget) {
        return std::nullopt;
    }
    const bool causal = mask_type == AttentionMaskType::Causal;
    const uint32_t seq_tiles = S / kTile;
    const uint32_t seq_blocks = tt::div_up(seq_tiles, Bt);
    const uint32_t grid_cores = static_cast<uint32_t>(core_grid.size());
    const uint32_t single_pass_cores = std::max(causal ? 2U : 3U, causal ? tt::div_up(seq_blocks, 2U) : seq_blocks);
    const uint32_t max_cores = std::min(grid_cores, single_pass_cores);
    std::optional<RelayPlan> best;
    uint64_t best_time = std::numeric_limits<uint64_t>::max();
    for (uint32_t C = 2U; C <= max_cores; ++C) {
        const auto plan = try_plan(core_grid, C, Wt, Bt, seq_blocks, mask_type);
        if (!plan.has_value() || tt::div_up(heads, plan->capacity) > relay_max_heads_per_group(plan->multi_pass())) {
            continue;
        }
        const uint64_t time =
            relay_modeled_time(*plan, heads, seq_tiles, total_key_heads, use_dual_column(*plan, l1_budget));
        const bool prefer_on_tie = best.has_value() && time == best_time && best->multi_pass() && !plan->multi_pass();
        if (time < best_time || prefer_on_tie) {
            best_time = time;
            best = plan;
        }
    }
    return best;
}

void check_assignment_inputs(uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads) {
    TT_FATAL(
        capacity > 0U && batch > 0U && heads > 0U && key_heads > 0U && heads % key_heads == 0U,
        "RelaySDPABackward: invalid head assignment inputs (capacity={}, B={}, H={}, Hk={}); H must be a positive "
        "multiple of Hk",
        capacity,
        batch,
        heads,
        key_heads);
}

// Allocation-free load-only evaluation used on every launch (validate / output specs / unsupported_reason).
uint32_t split_max_load(uint32_t capacity, uint32_t key_units, uint32_t group_size, uint32_t copies) {
    const uint32_t units = copies * key_units;
    const uint32_t groups = std::min(capacity, units);
    ttsl::SmallVector<uint32_t, 128> load(groups, 0U);
    for (uint32_t unit = 0U; unit < units; ++unit) {
        const auto g = static_cast<uint32_t>(std::min_element(load.begin(), load.end()) - load.begin());
        load[g] += tt::div_up(group_size - unit / key_units, copies);
    }
    return *std::max_element(load.begin(), load.end());
}

// Unit r * U + u holds query heads r, r + R, ... of KV head u, so units come in non-increasing size.
std::vector<std::vector<uint32_t>> split_units(
    uint32_t capacity, uint32_t key_units, uint32_t group_size, uint32_t copies) {
    const uint32_t units = copies * key_units;
    const uint32_t groups = std::min(capacity, units);
    ttsl::SmallVector<uint32_t, 128> load(groups, 0U);
    std::vector<std::vector<uint32_t>> result(groups);
    for (uint32_t unit = 0U; unit < units; ++unit) {
        const auto g = static_cast<uint32_t>(std::min_element(load.begin(), load.end()) - load.begin());
        load[g] += tt::div_up(group_size - unit / key_units, copies);
        result[g].push_back(unit);
    }
    return result;
}

}  // namespace

RelayLoadSummary relay_summarize_head_load(uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads) {
    check_assignment_inputs(capacity, batch, heads, key_heads);
    const uint32_t key_units = batch * key_heads;
    const uint32_t group_size = heads / key_heads;
    RelayLoadSummary best{.copies = 1U, .max_heads_per_group = split_max_load(capacity, key_units, group_size, 1U)};
    for (uint32_t r = 2U; r <= group_size; ++r) {
        const uint32_t max_load = split_max_load(capacity, key_units, group_size, r);
        if (max_load < best.max_heads_per_group) {
            best = {.copies = r, .max_heads_per_group = max_load};
        }
    }
    return best;
}

RelayAssignment relay_assign_heads(uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads) {
    const auto summary = relay_summarize_head_load(capacity, batch, heads, key_heads);
    const uint32_t key_units = batch * key_heads;
    const uint32_t group_size = heads / key_heads;
    const auto best_units = split_units(capacity, key_units, group_size, summary.copies);
    RelayAssignment assignment{.copies = summary.copies, .groups = {}};
    assignment.groups.reserve(best_units.size());
    for (const auto& units : best_units) {
        auto& slots = assignment.groups.emplace_back();
        for (const uint32_t unit : units) {
            const uint32_t key_head = unit % key_units;
            const uint32_t b = key_head / key_heads;
            const uint32_t first_head = (key_head % key_heads) * group_size;
            for (uint32_t gi = unit / key_units; gi < group_size; gi += summary.copies) {
                slots.push_back(
                    {.query_head = b * heads + first_head + gi,
                     .key_head = key_head,
                     .grad_head = unit,
                     .seeded = gi >= summary.copies});
            }
        }
    }
    return assignment;
}

uint32_t relay_grad_copies(uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads) {
    return relay_summarize_head_load(capacity, batch, heads, key_heads).copies;
}

uint64_t relay_modeled_time(
    const RelayPlan& plan, uint32_t heads, uint32_t seq_tiles, uint32_t total_key_heads, bool dual_column) {
    const RelayScheduleMode mode = relay_schedule_mode(plan.mask_type);
    const RelayHeadPlan hp(plan.cores, plan.seq_blocks, mode);
    const double per_head_steps =
        hp.multi_pass() ? static_cast<double>(hp.total_steps()) * (static_cast<double>(kMultiPassOverheadPct) / 100.0) +
                              static_cast<double>(hp.barrier_count()) * (static_cast<double>(kBarrierStepPct) / 100.0)
                        : static_cast<double>(hp.total_steps());
    const double waves = static_cast<double>(tt::div_up(heads, plan.capacity));
    const double bt = static_cast<double>(plan.block_tiles);
    const double wt = static_cast<double>(plan.head_dim_tiles);
    const double t_comp_us =
        waves * per_head_steps * (bt * (bt + 4.0) + kStepFixedOverhead) * kStepUsScale * ((wt + 1.0) / 5.0);
    const uint32_t key_heads = (total_key_heads > 0U && heads % total_key_heads == 0U) ? total_key_heads : heads;
    const uint32_t copies = relay_grad_copies(plan.capacity, 1U, heads, key_heads);
    const uint32_t kv_units = std::min(heads, copies * key_heads);
    const uint64_t dram_bytes = relay_dram_bytes(
        plan.cores, seq_tiles, plan.head_dim_tiles, plan.block_tiles, heads, kv_units, mode, dual_column);
    const double t_dram_us = static_cast<double>(dram_bytes) / kDramBandwidthBytesPerUs;
    const double modeled_us = std::cbrt(t_comp_us * t_comp_us * t_comp_us + t_dram_us * t_dram_us * t_dram_us);
    return static_cast<uint64_t>(std::llround(modeled_us * 1000.0));
}

std::optional<RelayPlan> find_relay_plan(
    const ttnn::distributed::MeshDevice& device,
    uint32_t sequence_length,
    uint32_t head_dim,
    uint32_t heads,
    AttentionMaskType mask_type,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid,
    uint32_t total_key_heads) {
    if (!is_supported_relay_mask_type(mask_type)) {
        return std::nullopt;
    }
    const auto core_grid = resolve_relay_core_grid(device, sub_core_grid);
    if (!core_grid.has_value()) {
        return std::nullopt;
    }
    const uint64_t l1_budget = available_l1_bytes(device);
    const uint32_t seq_tiles = sequence_length / kTile;
    std::optional<RelayPlan> best;
    uint64_t best_time = std::numeric_limits<uint64_t>::max();
    for (uint32_t Bt = 1U; Bt <= std::min(kMaxAutoBlockTiles, seq_tiles); ++Bt) {
        const auto plan = best_plan_for_block_tiles(
            *core_grid, l1_budget, sequence_length, head_dim / kTile, Bt, heads, mask_type, total_key_heads);
        if (!plan.has_value()) {
            continue;
        }
        const uint64_t time =
            relay_modeled_time(*plan, heads, seq_tiles, total_key_heads, use_dual_column(*plan, l1_budget));
        if (time < best_time) {
            best_time = time;
            best = plan;
        }
    }
    return best;
}

RelayPlan plan_relay_layout(
    const ttnn::distributed::MeshDevice& device,
    uint32_t sequence_length,
    uint32_t head_dim,
    std::optional<uint32_t> block_tiles,
    uint32_t heads,
    AttentionMaskType mask_type,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid,
    uint32_t total_key_heads) {
    TT_FATAL(
        is_supported_relay_mask_type(mask_type),
        "RelaySDPABackward: only Causal and None attention masks are supported (Arbitrary mask is not supported)");
    const auto full_grid = device.compute_with_storage_grid_size();
    const auto core_grid = resolve_relay_core_grid(device, sub_core_grid);
    TT_FATAL(
        core_grid.has_value(),
        "RelaySDPABackward: sub_core_grid {} is outside the {}x{} device grid",
        sub_core_grid->str(),
        full_grid.x,
        full_grid.y);
    const auto grid = core_grid->grid_size();
    const uint64_t l1_budget = available_l1_bytes(device);
    const uint32_t Wt = head_dim / kTile;
    if (block_tiles.has_value()) {
        const uint32_t Bt = *block_tiles;
        TT_FATAL(
            Bt >= 1U && Bt <= sequence_length / kTile,
            "RelaySDPABackward: block_tiles = {} must be 1 to S / 32 = {}",
            Bt,
            sequence_length / kTile);
        const auto plan = best_plan_for_block_tiles(
            *core_grid, l1_budget, sequence_length, Wt, Bt, heads, mask_type, total_key_heads);
        TT_FATAL(
            plan.has_value(),
            "RelaySDPABackward: S = {}, d = {} does not fit block_tiles = {}: at most {} ({} multi-pass) of the {} "
            "heads per core group on the {}x{} grid, and {} B of circular buffers must fit {} B of L1",
            sequence_length,
            head_dim,
            Bt,
            kMaxSinglePassHeadsPerGroup,
            kMaxMultiPassHeadsPerGroup,
            heads,
            grid.x,
            grid.y,
            relay_cb_bytes(Bt, Wt),
            l1_budget);
        return *plan;
    }
    if (const auto plan =
            find_relay_plan(device, sequence_length, head_dim, heads, mask_type, sub_core_grid, total_key_heads);
        plan.has_value()) {
        return *plan;
    }
    TT_THROW(
        "RelaySDPABackward: S = {}, d = {} fits no block_tiles from 1 to {}: at most {} ({} multi-pass) of the {} "
        "heads per core group on the {}x{} grid, and the circular buffers ({} B at block_tiles = 1) must fit {} B of "
        "L1",
        sequence_length,
        head_dim,
        kMaxAutoBlockTiles,
        kMaxSinglePassHeadsPerGroup,
        kMaxMultiPassHeadsPerGroup,
        heads,
        grid.x,
        grid.y,
        relay_cb_bytes(1U, Wt),
        l1_budget);
}

}  // namespace ttml::metal::ops::relay_sdpa_bw::device
