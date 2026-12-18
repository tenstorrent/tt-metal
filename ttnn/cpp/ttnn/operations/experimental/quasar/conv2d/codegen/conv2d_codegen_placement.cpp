// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt_stl/assert.hpp>

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

namespace {

using Rect = std::array<i64, 4>;  // (x0, y0, x1, y1), logical

i64 placement_ceil_div(i64 a, i64 b) { return (a + b - 1) / b; }

// The plan's clusters with each N group on grid rows of its own.
std::vector<CoreCoord> compact_cores(const Plan& plan, const CoreCoord& grid) {
    const i64 rows = placement_ceil_div(plan.g_m, static_cast<i64>(grid.x));
    const i64 cols = placement_ceil_div(plan.g_m, rows);
    std::vector<CoreCoord> cores;
    for (i64 n = 0; n < plan.g_n; ++n) {
        for (i64 m = 0; m < plan.g_m; ++m) {
            cores.emplace_back(m % cols, n * rows + m / cols);
        }
    }
    return cores;
}

// The plan's clusters row-major over the grid.
std::vector<CoreCoord> linear_cores(const Plan& plan, const CoreCoord& grid) {
    const auto core_set = tt::tt_metal::num_cores_to_corerangeset(plan.clusters(), grid, true);
    return tt::tt_metal::corerange_to_cores(core_set, std::nullopt, true);
}

// The rectangles covering a group's cores laid out row by row: one per grid row, rows of the same span merged.
std::vector<Rect> group_rects_of(const std::vector<CoreCoord>& cores) {
    std::map<i64, std::pair<i64, i64>> rows;
    for (const auto& c : cores) {
        const i64 x = c.x;
        auto it = rows.find(c.y);
        if (it == rows.end()) {
            rows.emplace(c.y, std::make_pair(x, x));
        } else {
            it->second = {std::min(it->second.first, x), std::max(it->second.second, x)};
        }
    }
    std::vector<Rect> rects;
    for (const auto& [y, span] : rows) {
        const auto [x0, x1] = span;
        if (!rects.empty() && rects.back()[0] == x0 && rects.back()[2] == x1 && rects.back()[3] == y - 1) {
            rects.back()[3] = y;
        } else {
            rects.push_back(Rect{x0, y, x1, y});
        }
    }
    return rects;
}

std::vector<std::size_t> wmc_self_rects(const Plan& plan, const std::vector<Rect>& rects) {
    return plan.wmc_self_tail() ? wmc_tail_rects(rects) : std::vector<std::size_t>{};
}

std::vector<CoreCoord> slice_of(const std::vector<CoreCoord>& cores, i64 first, i64 count) {
    return {cores.begin() + first, cores.begin() + first + count};
}

// The multicasts one share of the wave costs under a placement, on the N group that pays most.
i64 wave_multicasts(const Plan& plan, const CoreCoord& grid, bool compact) {
    const auto cores = compact ? compact_cores(plan, grid) : linear_cores(plan, grid);
    const auto padded = wmc_pad_groups(plan, cores);
    i64 most = 0;
    for (i64 n = 0; n < plan.g_n; ++n) {
        i64 count = 0;
        if (padded.contains(n)) {
            count = 1;
        } else if (compact) {
            count = static_cast<i64>(group_rects_of(slice_of(cores, n * plan.g_m, plan.g_m)).size());
        } else {
            const auto rects = wmc_group_rects(n * plan.g_m, plan.g_m, grid.x);
            count = static_cast<i64>(rects.size() - wmc_self_rects(plan, rects).size());
        }
        most = std::max(most, count);
    }
    return most;
}

// Whether a shard-local placement keeps the wave's injector cores free of clusters, given `idle` cores in the group's
// box: a plan that stages its band from the input's shards, idle cores for every injector (the shares and the bias
// injector) and a band of at least a share's size.
bool band_keeps_injectors_idle(const Plan& plan, i64 idle) {
    if (!(plan.wmc() && plan.band_from_shards())) {
        return false;
    }
    const i64 shares = plan.placed_shares();
    const i64 share_tiles = placement_ceil_div(plan.geo.k_t() * plan.n_b(), shares);
    return idle >= shares + static_cast<i64>(plan.geo.has_bias) &&
           plan.limit_terms().stage >= static_cast<double>(share_tiles) * 1.0;
}

// Whether a padded group's pads inject the shares and the bias in place of its members of least reach.
bool wmc_pads_inject(const Plan& plan, i64 num_pads) {
    if (!num_pads) {
        return false;
    }
    // On a shard-local placement the pads inject wherever the placement kept the injectors' cores for them.
    if (shard_local_cores(plan) && band_keeps_injectors_idle(plan, num_pads)) {
        return true;
    }
    const i64 shares = plan.wmc_shares();
    const i64 share_tiles = placement_ceil_div(plan.geo.k_t() * plan.n_b(), shares);
    return num_pads >= shares + static_cast<i64>(plan.geo.has_bias) &&
           plan.limit_terms().gather >= static_cast<double>(share_tiles) * 1.0;
}

std::uint32_t noc_xy(tt::tt_metal::distributed::MeshDevice& device, const CoreCoord& core) {
    const CoreCoord w = device.worker_core_from_logical_core(core);
    return static_cast<std::uint32_t>((w.x << 16) | w.y);
}

}  // namespace

bool compact_placement(const Plan& plan, const CoreCoord& grid) {
    if (!(plan.wmc() && plan.g_n > 1)) {
        return false;
    }
    const i64 rows = placement_ceil_div(plan.g_m, static_cast<i64>(grid.x));
    if (plan.g_n * rows > static_cast<i64>(grid.y)) {
        return false;
    }
    if (plan.mb2()) {
        return true;
    }
    if (plan.wmc_self_tail()) {
        return false;
    }
    return wave_multicasts(plan, grid, true) < wave_multicasts(plan, grid, false);
}

std::optional<std::vector<CoreCoord>> shard_local_cores(const Plan& plan) {
    const Geometry& geo = plan.geo;
    if (!(plan.band_from_shards() && plan.g_n == 1 && geo.source == Source::Shard && !geo.in_shard_cores.empty() &&
          !geo.in_shards_by_plan)) {
        return std::nullopt;
    }
    using XY = std::pair<i64, i64>;
    const i64 rows = geo.in_shard_rows;
    // held[m]: [(the shard's core, the band's sticks it holds)], in shard order
    std::vector<std::vector<std::pair<XY, i64>>> held;
    std::vector<XY> want;
    for (i64 m = 0; m < plan.g_m; ++m) {
        const auto [lo, count] = plan.band_of(m);
        const i64 hi = std::min(lo + count, geo.source_sticks());
        std::vector<std::pair<XY, i64>> mine;
        for (std::size_t k = 0; k < geo.in_shard_cores.size(); ++k) {
            const i64 kk = static_cast<i64>(k);
            const i64 sticks = std::min(hi, (kk + 1) * rows) - std::max(lo, kk * rows);
            if (sticks > 0) {
                mine.emplace_back(geo.in_shard_cores[k], sticks);
            }
        }
        if (mine.empty()) {
            return std::nullopt;
        }
        // the first of equals, in shard order
        const auto most = std::max_element(
            mine.begin(), mine.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        want.push_back(most->first);
        held.push_back(std::move(mine));
    }
    if (std::set<XY>(want.begin(), want.end()).size() != want.size()) {
        return std::nullopt;
    }
    auto boxed = [](const std::vector<XY>& at) {
        std::array<i64, 4> box{at.front().first, at.front().second, at.front().first, at.front().second};
        for (const auto& [x, y] : at) {
            box[0] = std::min(box[0], x);
            box[1] = std::min(box[1], y);
            box[2] = std::max(box[2], x);
            box[3] = std::max(box[3], y);
        }
        return box;
    };
    auto to_cores = [](const std::vector<XY>& at) {
        std::vector<CoreCoord> cores;
        cores.reserve(at.size());
        for (const auto& [x, y] : at) {
            cores.emplace_back(x, y);
        }
        return cores;
    };
    std::vector<XY> at = want;
    if (plan.wmc()) {
        const auto [x0, y0, x1, y1] = boxed(want);
        std::vector<XY> box;
        for (i64 y = y0; y <= y1; ++y) {
            for (i64 x = x0; x <= x1; ++x) {
                box.emplace_back(x, y);
            }
        }
        const i64 idle = static_cast<i64>(box.size() - want.size());
        if (band_keeps_injectors_idle(plan, idle)) {
            auto reach = [&](const XY& c) {
                return std::max(c.first - x0, x1 - c.first) + std::max(c.second - y0, y1 - c.second);
            };
            std::vector<XY> by_reach = box;
            std::stable_sort(by_reach.begin(), by_reach.end(), [&](const XY& a, const XY& b) {
                return std::make_tuple(reach(a), a.second, a.first) < std::make_tuple(reach(b), b.second, b.first);
            });
            by_reach.resize(std::min<std::size_t>(by_reach.size(), static_cast<std::size_t>(plan.placed_shares())));
            const std::set<XY> keep(by_reach.begin(), by_reach.end());
            std::set<XY> taken;
            for (const auto& c : want) {
                if (!keep.contains(c)) {
                    taken.insert(c);
                }
            }
            for (i64 m = 0; m < plan.g_m; ++m) {
                if (!keep.contains(want[m])) {
                    continue;
                }
                auto held_at = [&](const XY& c) {
                    for (const auto& [core, sticks] : held[m]) {
                        if (core == c) {
                            return sticks;
                        }
                    }
                    return i64{0};
                };
                std::optional<std::tuple<i64, i64, i64, i64>> best_key;
                XY best{0, 0};
                for (const auto& c : box) {
                    if (taken.contains(c) || keep.contains(c)) {
                        continue;
                    }
                    const i64 hops = std::abs(c.first - want[m].first) + std::abs(c.second - want[m].second);
                    const std::tuple<i64, i64, i64, i64> key{-held_at(c), hops, c.second, c.first};
                    if (!best_key || key < *best_key) {
                        best_key = key;
                        best = c;
                    }
                }
                TT_FATAL(best_key.has_value(), "conv2d codegen: no free core for a shard-local cluster");
                at[m] = best;
                taken.insert(best);
            }
            if (boxed(at) != std::array<i64, 4>{x0, y0, x1, y1}) {
                at = want;
            }
        }
    }
    // The native op's cores instead, the grid's first ones row by row, where the plan's shards are the native op's
    // but for their cores (Geometry::native_out_rows tile-rows each): the clusters then pack the native op's output
    // where it lies, each reading its band from the cores that hold it. The idle cores of the group's box, the last
    // row's, are the wave's injectors where there are enough of them (wmc_pads_inject). (Not a plan whose band
    // outweighs its output, Plan::band_outweighs_output: its clusters stay here and its writers send the output.)
    if (geo.native_out_rows == plan.rounds_per_group * plan.m_b && plan.grid_x > 0 && plan.packs_native_shards()) {
        for (i64 m = 0; m < plan.g_m; ++m) {
            at[m] = {m % plan.grid_x, m / plan.grid_x};
        }
    }
    if (plan.wmc()) {
        const auto [x0, y0, x1, y1] = boxed(at);
        const auto pads = wmc_pad_groups(plan, to_cores(at));
        const std::size_t pad_count = pads.contains(0) ? pads.at(0).size() : 0;
        if (static_cast<i64>(at.size() + pad_count) != (x1 - x0 + 1) * (y1 - y0 + 1)) {
            return std::nullopt;
        }
    }
    return to_cores(at);
}

std::vector<CoreCoord> plan_cores(const Plan& plan, const CoreCoord& grid) {
    if (auto local = shard_local_cores(plan)) {
        return *local;
    }
    return compact_placement(plan, grid) ? compact_cores(plan, grid) : linear_cores(plan, grid);
}

CoreRangeSet cores_to_set(const std::vector<CoreCoord>& cores) {
    std::vector<tt::tt_metal::CoreRange> ranges;
    std::optional<CoreCoord> start;
    CoreCoord prev{0, 0};
    for (const auto& c : cores) {
        if (start && c.y == prev.y && c.x == prev.x + 1) {
            prev = c;
            continue;
        }
        if (start) {
            ranges.emplace_back(*start, prev);
        }
        start = c;
        prev = c;
    }
    ranges.emplace_back(*start, prev);
    return CoreRangeSet(ranges);
}

ClusterCores cluster_cores(const Plan& plan, const CoreCoord& grid) {
    auto cores = plan_cores(plan, grid);
    if (!compact_placement(plan, grid) && !shard_local_cores(plan)) {
        return ClusterCores{
            .core_set = tt::tt_metal::num_cores_to_corerangeset(plan.clusters(), grid, true),
            .cores = std::move(cores),
            .shard_set = tt::tt_metal::num_cores_to_corerangeset(plan.g_m, grid, true)};
    }
    auto core_set = cores_to_set(cores);
    auto shard_set = cores_to_set(slice_of(cores, 0, plan.g_m));
    return ClusterCores{.core_set = std::move(core_set), .cores = std::move(cores), .shard_set = std::move(shard_set)};
}

tt::tt_metal::MemoryConfig output_memory_config(const Plan& plan, const CoreCoord& grid) {
    if (plan.out_dram) {
        return tt::tt_metal::MemoryConfig{
            tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM};
    }
    // Through the writer (Plan::out_through_writer) the output lies in the native op's shards, not the plan's: the
    // grid's first cores row by row, Geometry::native_out_rows tile-rows each.
    if (plan.out_through_writer()) {
        const tt::tt_metal::ShardSpec native(
            tt::tt_metal::num_cores_to_corerangeset(static_cast<uint32_t>(plan.geo.native_out_cores), grid, true),
            {static_cast<uint32_t>(plan.geo.native_out_rows * kTile), static_cast<uint32_t>(plan.geo.n_t() * kTile)},
            tt::tt_metal::ShardOrientation::ROW_MAJOR);
        return tt::tt_metal::MemoryConfig{
            tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, native};
    }
    const auto shard_set = cluster_cores(plan, grid).shard_set;
    const tt::tt_metal::ShardSpec shard(
        shard_set,
        {static_cast<uint32_t>(plan.out_shard_rows()), static_cast<uint32_t>(plan.geo.n_t() * kTile)},
        tt::tt_metal::ShardOrientation::ROW_MAJOR);
    return tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard};
}

tt::tt_metal::MemoryConfig host_input_memory_config(const Plan& plan, const CoreCoord& grid) {
    const Geometry& geo = plan.geo;
    if (geo.host_upload != HostUpload::L1Shards) {
        return tt::tt_metal::MemoryConfig{
            tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM};
    }
    const auto placed = plan_cores(plan, grid);
    // A plan that stages bands from the input's shards has one shard an M group: on the group's cluster of N group 0.
    const i64 shard_groups = plan.band_from_shards() ? 1 : plan.g_n;
    std::vector<CoreCoord> cores;
    for (i64 m = 0; m < plan.g_m; ++m) {
        for (i64 n = 0; n < shard_groups; ++n) {
            cores.push_back(placed[n * plan.g_m + m]);
        }
    }
    const std::set<CoreCoord> taken(cores.begin(), cores.end());
    const auto all = tt::tt_metal::corerange_to_cores(
        tt::tt_metal::num_cores_to_corerangeset(grid.x * grid.y, grid, true), std::nullopt, true);
    for (const auto& c : all) {
        if (!taken.contains(c)) {
            cores.push_back(c);
        }
    }
    cores.resize(std::min<std::size_t>(cores.size(), static_cast<std::size_t>(host_shard_count(geo))));
    const i64 width = geo.tiled ? geo.c_in_t() * kTile : geo.c_in;
    const tt::tt_metal::ShardSpec shard(
        cores_to_set(cores),
        {static_cast<uint32_t>(geo.in_shard_rows), static_cast<uint32_t>(width)},
        tt::tt_metal::ShardOrientation::ROW_MAJOR);
    return tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard};
}

std::map<i64, std::vector<CoreCoord>> wmc_pad_groups(const Plan& plan, const std::vector<CoreCoord>& cores) {
    std::map<i64, std::vector<CoreCoord>> pads;
    if (!plan.wmc()) {
        return pads;
    }
    const std::set<CoreCoord> taken(cores.begin(), cores.end());
    for (i64 n = 0; n < plan.g_n; ++n) {
        const auto group = slice_of(cores, n * plan.g_m, plan.g_m);
        const std::set<CoreCoord> members(group.begin(), group.end());
        std::size_t x0 = group.front().x, x1 = group.front().x, y0 = group.front().y, y1 = group.front().y;
        for (const auto& c : group) {
            x0 = std::min(x0, c.x);
            x1 = std::max(x1, c.x);
            y0 = std::min(y0, c.y);
            y1 = std::max(y1, c.y);
        }
        std::vector<CoreCoord> extra;
        for (std::size_t y = y0; y <= y1; ++y) {
            for (std::size_t x = x0; x <= x1; ++x) {
                if (!members.contains(CoreCoord{x, y})) {
                    extra.emplace_back(x, y);
                }
            }
        }
        const bool any_taken = std::any_of(extra.begin(), extra.end(), [&](const auto& c) { return taken.count(c); });
        if (!extra.empty() && !any_taken &&
            static_cast<double>(extra.size()) <= 0.3 * static_cast<double>(group.size())) {
            pads[n] = extra;
        }
    }
    return pads;
}

CoreValues wmc_runtime_args(
    const Plan& plan,
    tt::tt_metal::distributed::MeshDevice& device,
    const std::vector<CoreCoord>& cores,
    i64 grid_x,
    const std::map<i64, std::vector<CoreCoord>>& pads) {
    CoreValues values;
    const i64 total = plan.geo.k_t() * plan.n_b();
    const bool compact = compact_placement(plan, device.compute_with_storage_grid_size());
    const bool local = shard_local_cores(plan).has_value();
    for (i64 n = 0; n < plan.g_n; ++n) {
        const auto own_cores = slice_of(cores, n * plan.g_m, plan.g_m);
        std::vector<CoreCoord> group = own_cores;
        const bool padded = pads.contains(n);
        if (padded) {
            group.insert(group.end(), pads.at(n).begin(), pads.at(n).end());
        }
        std::vector<Rect> rects;
        if (padded) {
            Rect box{
                static_cast<i64>(group.front().x),
                static_cast<i64>(group.front().y),
                static_cast<i64>(group.front().x),
                static_cast<i64>(group.front().y)};
            for (const auto& c : group) {
                box[0] = std::min<i64>(box[0], c.x);
                box[1] = std::min<i64>(box[1], c.y);
                box[2] = std::max<i64>(box[2], c.x);
                box[3] = std::max<i64>(box[3], c.y);
            }
            rects.push_back(box);
        } else if (compact || local) {  // (a shard-local group without pads is one rectangle)
            rects = group_rects_of(own_cores);
        } else {
            rects = wmc_group_rects(n * plan.g_m, plan.g_m, grid_x);
        }
        TT_FATAL(
            static_cast<i64>(rects.size()) <= kWmcMaxRects,
            "conv2d codegen: a wave group of {} rectangles",
            rects.size());
        const auto selfs = compact || padded ? std::vector<std::size_t>{} : wmc_self_rects(plan, rects);
        auto in_rect = [](const CoreCoord& core, const Rect& r) {
            return r[0] <= static_cast<i64>(core.x) && static_cast<i64>(core.x) <= r[2] &&
                   r[1] <= static_cast<i64>(core.y) && static_cast<i64>(core.y) <= r[3];
        };
        std::vector<Rect> wave_rects;
        for (std::size_t i = 0; i < rects.size(); ++i) {
            if (std::find(selfs.begin(), selfs.end(), i) == selfs.end()) {
                wave_rects.push_back(rects[i]);
            }
        }
        std::vector<std::pair<Rect, Rect>> noc_rects;
        for (const auto& r : wave_rects) {
            const CoreCoord lo = device.worker_core_from_logical_core(CoreCoord(r[0], r[1]));
            const CoreCoord hi = device.worker_core_from_logical_core(CoreCoord(r[2], r[3]));
            noc_rects.emplace_back(
                r,
                Rect{static_cast<i64>(lo.x), static_cast<i64>(lo.y), static_cast<i64>(hi.x), static_cast<i64>(hi.y)});
        }
        const i64 size = static_cast<i64>(group.size());
        std::vector<i64> members;
        for (i64 m = 0; m < size; ++m) {
            if (std::any_of(
                    wave_rects.begin(), wave_rects.end(), [&](const Rect& r) { return in_rect(group[m], r); })) {
                members.push_back(m);
            }
        }
        const i64 count = std::min<i64>(plan.wmc_shares(), static_cast<i64>(members.size()));
        auto reach = [&](i64 m) {
            i64 most = 0;
            bool first = true;
            for (const auto& r : wave_rects) {
                const i64 x = group[m].x;
                const i64 y = group[m].y;
                const i64 hops =
                    std::max(std::abs(x - r[0]), std::abs(x - r[2])) + std::max(std::abs(y - r[1]), std::abs(y - r[3]));
                most = first ? hops : std::max(most, hops);
                first = false;
            }
            return most;
        };
        const bool pads_first = padded && wmc_pads_inject(plan, static_cast<i64>(pads.at(n).size()));
        auto idle_first = [&](i64 m) { return pads_first && m < plan.g_m; };
        auto by_reach = [&](i64 a, i64 b) {
            return std::make_tuple(idle_first(a), reach(a), a) < std::make_tuple(idle_first(b), reach(b), b);
        };
        std::vector<i64> inj;
        if (padded) {
            inj = members;
            std::stable_sort(inj.begin(), inj.end(), by_reach);
            inj.resize(count);
        } else {
            for (i64 i = 0; i < count; ++i) {
                inj.push_back(members[i * static_cast<i64>(members.size()) / count]);
            }
        }
        auto injector_of = [&](i64 m) -> std::optional<i64> {
            const auto it = std::find(inj.begin(), inj.end(), m);
            if (it == inj.end()) {
                return std::nullopt;
            }
            return static_cast<i64>(it - inj.begin());
        };
        std::vector<i64> free_members;
        for (const i64 m : members) {
            if (!injector_of(m)) {
                free_members.push_back(m);
            }
        }
        std::stable_sort(free_members.begin(), free_members.end(), by_reach);
        const i64 bias_inj = free_members.empty() ? inj.back() : free_members.front();
        std::vector<i64> pullers;
        for (i64 m = 0; m < size; ++m) {
            if (std::find(members.begin(), members.end(), m) == members.end()) {
                pullers.push_back(m);
            }
        }
        TT_FATAL(pullers.size() <= 2, "conv2d codegen: {} members pull their slice", pullers.size());
        auto nearest = [&](const CoreCoord& core) {
            std::optional<std::tuple<i64, i64, i64>> best_key;
            CoreCoord best{0, 0};
            for (const i64 m : members) {
                const CoreCoord& c = group[m];
                const i64 hops = std::abs(static_cast<i64>(c.x) - static_cast<i64>(core.x)) +
                                 std::abs(static_cast<i64>(c.y) - static_cast<i64>(core.y));
                const std::tuple<i64, i64, i64> key{hops, c.y, c.x};
                if (!best_key || key < *best_key) {
                    best_key = key;
                    best = c;
                }
            }
            return best;
        };
        const i64 lag = plan.wmc_pipe() ? plan.wmc_dram_readers() : kWmcDramReaders;
        for (i64 m = 0; m < size; ++m) {
            const CoreCoord core = group[m];
            const bool own = std::find(members.begin(), members.end(), m) == members.end();
            const auto i = injector_of(m);
            const i64 begin = i ? *i * total / count : 0;
            const i64 end = i ? (*i + 1) * total / count : 0;
            auto set = [&](const std::string& name, i64 value) {
                values[name][core] = static_cast<std::uint32_t>(value);
            };
            set("wmc_share_begin", begin);
            set("wmc_share_end", end);
            set("wmc_others", static_cast<i64>(members.size()) - 1);
            set("wmc_rank", i ? *i : 0);
            set("wmc_num_inj", count);
            set("wmc_self", own ? 1 : 0);
            set("wmc_next", noc_xy(device, group[inj[((i ? *i : 0) + 1) % count]]));
            set("wmc_first", noc_xy(device, group[inj[0]]));
            set("wmc_num_rects", own ? 0 : static_cast<i64>(noc_rects.size()));
            set("wmc_dram_readers", lag);
            set("wmc_dnext", i && *i + lag < count ? noc_xy(device, group[inj[*i + lag]]) : 0);
            set("wmc_bias_inj", m == bias_inj ? 1 : 0);
            set("wmc_src", own ? noc_xy(device, nearest(core)) : 0);
            set("wmc_nself", i ? static_cast<i64>(pullers.size()) : 0);
            for (std::size_t t = 0; t < 2; ++t) {
                set("wmc_self" + std::to_string(t), i && t < pullers.size() ? noc_xy(device, group[pullers[t]]) : 0);
            }
            for (i64 r = 0; r < kWmcMaxRects; ++r) {
                i64 sx = 0, sy = 0, ex = 0, ey = 0, dests = 0;
                if (r < static_cast<i64>(noc_rects.size()) && !own) {
                    const auto& [logical, noc] = noc_rects[r];
                    const bool inside = in_rect(core, logical);
                    dests = (logical[2] - logical[0] + 1) * (logical[3] - logical[1] + 1) - (inside ? 1 : 0);
                    sx = noc[0];
                    sy = noc[1];
                    ex = noc[2];
                    ey = noc[3];
                }
                const std::string prefix = "wmc_r" + std::to_string(r) + "_";
                set(prefix + "sx", sx);
                set(prefix + "sy", sy);
                set(prefix + "ex", ex);
                set(prefix + "ey", ey);
                set(prefix + "dests", dests);
            }
        }
    }
    return values;
}

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
