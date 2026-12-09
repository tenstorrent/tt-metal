// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_typecast_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt_stl/assert.hpp>

namespace ttnn::operations::aten_typecast::detail {

namespace {

// ---- blocking knobs (single sources; scheduling choices, not hardware facts) ----
// Lower bound on a core's assignment, in tiles (grid-synchronization lamp).
constexpr uint32_t kMinTilesPerCore = 1;
// Pipeline depth, in blocks: a core's assignment is cut into at least this many blocks (as far as its tile count
// allows) so that read, convert and write of different blocks overlap inside the core.
constexpr uint32_t kMinBlocksPerCore = 4;
// Cap on block_tiles, in tiles (further capped by the DEST group, kDestGroupTiles).
constexpr uint32_t kBlockTilesCap = 4;
// CB depth, in blocks: every block the CB holds may be in flight on the reader's transaction-id ring.
constexpr uint32_t kBufferDepthBlocks = 4;
// Bank affinity and the grouped ("dram_column") range order apply from this many tiles per core. At one tile per
// core consecutive cores already rotate over the banks and the grouped order measured slower (+3..+6%); from two
// tiles per core a contiguous range can straddle the two DRAM columns, and the grouped order wins (-11..-16%).
constexpr uint32_t kBankAffinityMinTiles = 2;
// ---- mechanism caps (hardware facts) ----
// fp32 DEST in half-sync holds 4 tiles: one block is one DEST group.
constexpr uint32_t kDestGroupTiles = 4;
// Reader transaction ids are 1..15.
constexpr uint32_t kMaxReadDepth = 15;

// Where core `core_index` starts walking its page range (bank stagger).
uint32_t walk_offset(uint32_t core_index, uint32_t tiles_per_core, uint32_t core_tiles, uint32_t num_banks) {
    if (num_banks <= 1) {
        return 0;
    }
    const uint32_t g = std::gcd(tiles_per_core, num_banks);
    TT_FATAL(core_tiles > 0, "aten_typecast: a core's range is empty (integer modulo by zero)");
    return ((core_index / (num_banks / g)) % g) % core_tiles;
}

// The bank group of RANGE_ORDER = "dram_column"; nb (contiguous pages) when it does not apply.
uint32_t range_group(
    const std::vector<CoreCoord>& anchors, uint32_t num_tiles, uint32_t tiles_per_core, bool dram_input) {
    const auto nb = static_cast<uint32_t>(anchors.size());
    if (!dram_input || tiles_per_core < kBankAffinityMinTiles) {
        return nb;
    }
    uint32_t group = nb;
    for (uint32_t i = 1; i < nb; ++i) {
        if (anchors[i].x != anchors[0].x) {
            group = i;
            break;
        }
    }
    if (nb % group != 0) {
        return nb;
    }
    for (uint32_t b = 0; b < nb; ++b) {
        if (anchors[b].x != anchors[b - (b % group)].x) {
            return nb;
        }
    }
    const uint32_t base = num_tiles / nb;
    if (tiles_per_core > group * base) {
        return nb;
    }
    return group;
}

struct Segment {
    WalkWords walk{};
    std::vector<uint32_t> pages_per_bank;
};

std::vector<Segment> core_segments(
    uint32_t num_tiles, uint32_t tiles_per_core, uint32_t num_cores, uint32_t nb, uint32_t group) {
    TT_FATAL(nb % group == 0, "aten_typecast: bank group {} does not divide {} banks", group, nb);
    const uint32_t base = num_tiles / nb;
    const uint32_t rem = num_tiles % nb;
    const uint32_t num_groups = nb / group;
    std::vector<uint32_t> count(num_groups, 0);
    std::vector<uint32_t> first(num_groups, 0);
    for (uint32_t g = 0; g < num_groups; ++g) {
        for (uint32_t b = g * group; b < (g + 1) * group; ++b) {
            count[g] += base + (b < rem ? 1 : 0);
        }
        first[g] = g == 0 ? 0 : first[g - 1] + count[g - 1];
    }
    auto page = [&](uint32_t g, uint32_t j) { return ((j / group) * nb) + (g * group) + (j % group); };
    auto add_banks = [&](std::vector<uint32_t>& per_bank, uint32_t g, uint32_t j, uint32_t n) {
        for (uint32_t o = 0; o < group; ++o) {
            const uint32_t pos = (o + group - (j % group)) % group;
            per_bank[(g * group) + o] = (n / group) + (pos < n % group ? 1 : 0);
        }
    };

    std::vector<Segment> out;
    out.reserve(num_cores);
    for (uint32_t k = 0; k < num_cores; ++k) {
        const uint32_t q0 = k * tiles_per_core;
        const uint32_t n = std::min(tiles_per_core, num_tiles - q0);
        uint32_t g = 0;
        for (uint32_t i = 0; i < num_groups; ++i) {
            if (first[i] <= q0) {
                g = i;
            }
        }
        const uint32_t j = q0 - first[g];
        const uint32_t c0 = std::min(n, count[g] - j);
        const uint32_t c1 = n - c0;
        Segment seg;
        seg.pages_per_bank.assign(nb, 0);
        using namespace ::aten_typecast::walk_word;
        if (c1 == 0) {
            const uint32_t off = walk_offset(k, tiles_per_core, n, group);
            seg.walk[SEG0_PAGE] = page(g, j + off);
            seg.walk[SEG0_COUNT] = n - off;
            seg.walk[SEG0_RUN_POS] = (j + off) % group;
            seg.walk[SEG1_PAGE] = page(g, j);
            seg.walk[SEG1_COUNT] = off;
            seg.walk[SEG1_RUN_POS] = j % group;
            add_banks(seg.pages_per_bank, g, j, n);
        } else {
            TT_FATAL(
                g + 1 < num_groups && c1 <= count[g + 1], "aten_typecast: a range spans more than two bank groups");
            seg.walk[SEG0_PAGE] = page(g, j);
            seg.walk[SEG0_COUNT] = c0;
            seg.walk[SEG0_RUN_POS] = j % group;
            seg.walk[SEG1_PAGE] = page(g + 1, 0);
            seg.walk[SEG1_COUNT] = c1;
            seg.walk[SEG1_RUN_POS] = 0;
            add_banks(seg.pages_per_bank, g, j, c0);
            add_banks(seg.pages_per_bank, g + 1, 0, c1);
        }
        out.push_back(std::move(seg));
    }
    return out;
}

// The logical core that runs range k (BANK_AFFINITY on, AFFINITY_ROWS off: the column-only cost model).
std::vector<CoreCoord> affinity_cores(
    const std::vector<Segment>& segments, const CoreCoord& grid, const std::vector<CoreCoord>& anchors, bool affinity) {
    const auto num_cores = static_cast<uint32_t>(segments.size());
    // The first num_cores cores of the grid in row-major order: the cores of the row-wise core set.
    std::vector<CoreCoord> all_cores = tt::tt_metal::grid_to_cores(
        num_cores, static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y), /*row_wise=*/true);
    if (!affinity || anchors.size() <= 1) {
        return all_cores;
    }
    const size_t nb = anchors.size();
    const auto grid_x = static_cast<int64_t>(grid.x);
    // range_cost[k][c]: sum over banks of pages * eastward column distance from the bank's read anchor.
    std::vector<std::vector<int64_t>> range_cost(num_cores, std::vector<int64_t>(all_cores.size(), 0));
    for (size_t c = 0; c < all_cores.size(); ++c) {
        std::vector<int64_t> bank_cost(nb);
        for (size_t b = 0; b < nb; ++b) {
            const int64_t d = static_cast<int64_t>(all_cores[c].x) - static_cast<int64_t>(anchors[b].x);
            bank_cost[b] = ((d % grid_x) + grid_x) % grid_x;
        }
        for (uint32_t k = 0; k < num_cores; ++k) {
            int64_t sum = 0;
            for (size_t b = 0; b < nb; ++b) {
                sum += static_cast<int64_t>(segments[k].pages_per_bank[b]) * bank_cost[b];
            }
            range_cost[k][c] = sum;
        }
    }
    std::vector<int64_t> preference(num_cores);
    for (uint32_t k = 0; k < num_cores; ++k) {
        const auto [lo, hi] = std::minmax_element(range_cost[k].begin(), range_cost[k].end());
        preference[k] = *lo - *hi;
    }
    std::vector<uint32_t> order(num_cores);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return preference[a] < preference[b]; });

    std::vector<bool> used(all_cores.size(), false);
    std::vector<CoreCoord> placed(num_cores);
    for (const uint32_t k : order) {
        size_t best = all_cores.size();
        for (size_t c = 0; c < all_cores.size(); ++c) {
            if (used[c]) {
                continue;
            }
            if (best == all_cores.size() || std::tie(range_cost[k][c], all_cores[c].y, all_cores[c].x) <
                                                std::tie(range_cost[k][best], all_cores[best].y, all_cores[best].x)) {
                best = c;
            }
        }
        used[best] = true;
        placed[k] = all_cores[best];
    }
    return placed;
}

TypecastPlan solve(const PlanInputs& in) {
    TT_FATAL(!in.read_anchors.empty(), "aten_typecast: the device names no DRAM bank");
    TypecastPlan plan;
    const auto grid_cores = static_cast<uint32_t>(in.grid.x * in.grid.y);
    plan.tiles_per_core = std::max(kMinTilesPerCore, tt::div_up(in.num_tiles, grid_cores));
    plan.num_cores = std::max(1u, tt::div_up(in.num_tiles, plan.tiles_per_core));
    const uint32_t block_cap = std::max(1u, std::min(kBlockTilesCap, kDestGroupTiles));
    plan.num_blocks_per_core =
        tt::div_up(plan.tiles_per_core, std::min(block_cap, tt::div_up(plan.tiles_per_core, kMinBlocksPerCore)));
    plan.block_tiles = tt::div_up(plan.tiles_per_core, plan.num_blocks_per_core);
    plan.cb_depth_blocks = std::min(kBufferDepthBlocks, plan.num_blocks_per_core);
    const bool whole = plan.num_blocks_per_core <= plan.cb_depth_blocks;
    plan.read_depth = std::min(kMaxReadDepth, whole ? plan.cb_depth_blocks : std::max(1u, plan.cb_depth_blocks - 1));

    const auto nb = static_cast<uint32_t>(in.read_anchors.size());
    const uint32_t group = range_group(in.read_anchors, in.num_tiles, plan.tiles_per_core, in.dram_input);
    const auto segments = core_segments(in.num_tiles, plan.tiles_per_core, plan.num_cores, nb, group);
    plan.cores = affinity_cores(segments, in.grid, in.read_anchors, plan.tiles_per_core >= kBankAffinityMinTiles);
    plan.walks.reserve(segments.size());
    for (const auto& seg : segments) {
        plan.walks.push_back(seg.walk);
    }
    plan.walk_group = group;
    plan.walk_skip = nb - group;
    plan.core_set = tt::tt_metal::num_cores_to_corerangeset(plan.num_cores, in.grid, /*row_wise=*/true).merge_ranges();
    TT_FATAL(plan.core_set.num_cores() == plan.num_cores, "aten_typecast: core set size != num_cores");
    return plan;
}

}  // namespace

const TypecastPlan& plan_typecast(const PlanInputs& inputs) {
    using Key = std::tuple<uint32_t, size_t, size_t, bool, std::vector<std::pair<size_t, size_t>>>;
    static std::mutex mutex;
    static std::map<Key, std::unique_ptr<TypecastPlan>> memo;
    std::vector<std::pair<size_t, size_t>> anchors;
    anchors.reserve(inputs.read_anchors.size());
    for (const auto& a : inputs.read_anchors) {
        anchors.emplace_back(a.x, a.y);
    }
    Key key{inputs.num_tiles, inputs.grid.x, inputs.grid.y, inputs.dram_input, std::move(anchors)};
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = memo.find(key);
    if (it == memo.end()) {
        it = memo.emplace(std::move(key), std::make_unique<TypecastPlan>(solve(inputs))).first;
    }
    return *it->second;
}

}  // namespace ttnn::operations::aten_typecast::detail
