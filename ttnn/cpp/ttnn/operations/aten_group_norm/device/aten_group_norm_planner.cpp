// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_group_norm_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt-metalium/tt_backend_api_types.hpp>

namespace ttnn::operations::aten_group_norm::detail {

namespace {

namespace lanes_args = ::aten_group_norm::lanes;
namespace nchw_args = ::aten_group_norm::nchw;
namespace engine_args = ::aten_group_norm::engine;

using tt::tt_metal::DataType;

constexpr uint32_t kTile = tt::constants::TILE_WIDTH;

CoreRangeSet merged_core_set(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const auto& core : cores) {
        ranges.emplace_back(core, core);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

uint32_t inventory_bytes(const std::vector<CbEntry>& inventory) {
    uint32_t total = 0;
    for (const auto& entry : inventory) {
        total += entry.pages * entry.page_bytes;
    }
    return total;
}

// A plan's CB inventory, one equation for both uses: the L1 bytes it takes per core (the regime, on every call) and,
// when `entries` is given, its entries (the plan, on a miss).
class Inventory {
public:
    explicit Inventory(std::vector<CbEntry>* entries) : entries_(entries) {}

    void add(uint32_t pages, uint32_t page_bytes, DataType dtype, std::initializer_list<uint32_t> indices) {
        bytes_ += pages * page_bytes;
        if (entries_ != nullptr) {
            entries_->push_back(CbEntry{
                .pages = pages, .page_bytes = page_bytes, .dtype = dtype, .indices = std::vector<uint32_t>(indices)});
        }
    }

    uint32_t bytes() const { return bytes_; }

private:
    std::vector<CbEntry>* entries_;
    uint32_t bytes_ = 0;
};

// =====================================================================================================================
// lanes (aten_group_norm_lanes._geometry / _plan)
// =====================================================================================================================
LanesGeometry lanes_geometry(const PlanInputs& in) {
    const auto& s = in.shape;
    LanesGeometry p;
    const auto rank = s.size();
    p.mode = rank == 4 ? lanes_args::mode::COLS : (rank == 3 ? lanes_args::mode::ROWS : lanes_args::mode::GRID);
    const uint32_t groups = in.num_groups;
    p.num_groups = groups;
    p.n_samples = s[0];
    if (p.mode == lanes_args::mode::COLS) {
        p.mats = s[0];
        p.rows = s[2];
        p.cols = s[3];
        p.channels = s[3];
        p.group_elems = (s[3] / groups) * s[2];
    } else if (p.mode == lanes_args::mode::ROWS) {
        p.mats = s[0];
        p.rows = s[1];
        p.cols = s[2];
        p.channels = s[1];
        p.group_elems = (s[1] / groups) * s[2];
    } else {
        p.mats = 1;
        p.rows = s[0];
        p.cols = s[1];
        p.channels = s[1];
        p.group_elems = s[1] / groups;
    }
    p.row_tiles = tt::div_up(p.rows, kTile);
    p.col_tiles = tt::div_up(p.cols, kTile);
    p.group_channels = p.channels / groups;
    if (p.mode == lanes_args::mode::ROWS) {
        p.block_rows = std::min(p.row_tiles, std::lcm(p.group_channels, kTile) / kTile);
        p.units_per_mat = tt::div_up(p.row_tiles, p.block_rows);
    } else if (p.mode == lanes_args::mode::COLS) {
        p.block_rows = p.row_tiles;
        p.units_per_mat = 1;
    } else {
        p.block_rows = 1;
        p.units_per_mat = p.row_tiles;
    }
    p.last_rows = p.rows - (kTile * (p.row_tiles - 1));
    p.last_cols = p.cols - (kTile * (p.col_tiles - 1));
    p.num_units = p.mats * p.units_per_mat;
    p.unit_tiles = p.block_rows * p.col_tiles;
    p.unit_groups = p.mode != lanes_args::mode::ROWS
                        ? groups
                        : std::min(groups, tt::div_up(kTile * p.block_rows, p.group_channels));
    p.wb_rows = (in.has_weight || in.has_bias) ? tt::div_up(p.channels, kFaceRowElems) : 0;
    p.stat_tiles = tt::div_up(p.n_samples, kTile) * tt::div_up(groups, kTile);
    p.group_tiles = tt::div_up(groups, kTile);
    return p;
}

// _plan's inventory with x_pages pages of x: its L1 bytes per core, and its entries into `entries` when given.
uint32_t lanes_inventory(
    const LanesGeometry& g, const PlanInputs& in, uint32_t x_pages, bool streamed, std::vector<CbEntry>* entries) {
    const uint32_t groups = g.num_groups;
    const uint32_t tile_bytes = tt::tt_metal::tile_size(in.dtype);
    const uint32_t fp32_tile = tt::tt_metal::tile_size(DataType::FLOAT32);
    const uint32_t stage_bytes =
        (2 * kNocRowReadBytes * g.wb_rows) + (2 * kFloat64Bytes * g.unit_groups) + (kSlotBytes * g.unit_groups);
    const uint32_t n_records = g.n_samples * groups;
    constexpr uint32_t windows = kLanesTableDepthWindows;
    const uint32_t stage = stage_bytes + (streamed ? kNocRowReadBytes * g.unit_groups : 0);
    const uint32_t stage_page = tt::round_up(std::max(stage, kNocRowReadBytes), kNocRowReadBytes);
    const uint32_t inbox_page = tt::round_up(kSlotBytes * n_records, kNocRowReadBytes);

    Inventory inv(entries);
    inv.add(x_pages, tile_bytes, in.dtype, {lanes_args::cb::X});
    inv.add(kLanesOutputDepthBatches * kLanesStoreBatchTiles, tile_bytes, in.dtype, {lanes_args::cb::OUT});
    inv.add(windows, fp32_tile, DataType::FLOAT32, {lanes_args::cb::PIVOTS});
    inv.add(1, stage_page, DataType::FLOAT32, {lanes_args::cb::STAGE});
    if (g.mode == lanes_args::mode::GRID) {
        inv.add(2 * windows, fp32_tile, DataType::FLOAT32, {lanes_args::cb::COEFS});
        inv.add(2 * groups, fp32_tile, DataType::FLOAT32, {lanes_args::cb::GSTATS});
        if (in.write_stats) {
            inv.add(2 * windows, fp32_tile, DataType::FLOAT32, {lanes_args::cb::GSTATS_OUT});
            inv.add(2 * g.group_tiles, tile_bytes, in.dtype, {lanes_args::cb::STATS_TILES});
        }
    } else {
        inv.add(2 * windows, fp32_tile, DataType::FLOAT32, {lanes_args::cb::PARTIALS});
        inv.add(kLanesCoefsPerWindow * windows, fp32_tile, DataType::FLOAT32, {lanes_args::cb::COEFS});
        if (in.write_stats) {
            inv.add(1, inbox_page, DataType::FLOAT32, {lanes_args::cb::STATS_INBOX});
            inv.add(2 * g.stat_tiles, tile_bytes, in.dtype, {lanes_args::cb::STATS_TILES});
        }
    }
    return inv.bytes();
}

// _plan's choice against `budget`: whole units resident, else (rows / cols) a ring of load batches.
LanesRegime lanes_regime(const PlanInputs& in, uint32_t budget) {
    const LanesGeometry g = lanes_geometry(in);
    LanesRegime regime;
    regime.streamed = false;
    regime.x_pages = g.unit_tiles;
    regime.l1_bytes_per_core = lanes_inventory(g, in, regime.x_pages, false, nullptr);
    if (g.mode != lanes_args::mode::GRID && regime.l1_bytes_per_core > budget) {
        regime.streamed = true;
        regime.x_pages = std::min(g.unit_tiles, kLanesStreamRingBatches * kLanesLoadBatchTiles);
        regime.l1_bytes_per_core = lanes_inventory(g, in, regime.x_pages, true, nullptr);
    }
    if (regime.l1_bytes_per_core > budget) {
        const char* mode_name = g.mode == lanes_args::mode::ROWS   ? "rows"
                                : g.mode == lanes_args::mode::COLS ? "cols"
                                                                   : "grid";
        throw std::invalid_argument(fmt::format(
            "aten_group_norm: the {} plan needs {} B of L1 per core (budget {}; units of {} tiles, {} groups)",
            mode_name,
            regime.l1_bytes_per_core,
            budget,
            g.unit_tiles,
            g.num_groups));
    }
    return regime;
}

// The plan of a regime (miss): the unit split over the cores and the CB inventory.
LanesPlan compute_lanes(const PlanInputs& in, const LanesRegime& regime) {
    LanesPlan p;
    static_cast<LanesGeometry&>(p) = lanes_geometry(in);
    const uint32_t num_cores = std::max<uint32_t>(1, std::min(in.grid_x * in.grid_y, p.num_units));
    const uint32_t base = p.num_units / num_cores;
    const uint32_t extra = p.num_units % num_cores;
    uint32_t first = 0;
    std::vector<CoreCoord> coords;
    for (uint32_t i = 0; i < num_cores; ++i) {
        const uint32_t count = base + (i < extra ? 1 : 0);
        const CoreCoord core(i % in.grid_x, i / in.grid_x);
        p.cores.push_back(LanesCore{.core = core, .unit_first = first, .unit_count = count});
        coords.push_back(core);
        first += count;
    }
    p.all_cores = merged_core_set(coords);
    p.streamed = regime.streamed;
    p.x_pages = regime.x_pages;
    p.l1_bytes_per_core = lanes_inventory(p, in, regime.x_pages, regime.streamed, &p.cbs);
    return p;
}

// =====================================================================================================================
// nchw (aten_group_norm_nchw._geometry / _work_split / _plan / _core_nocs)
// =====================================================================================================================
uint32_t wb_row_reads(uint32_t start, uint32_t count, uint32_t plane_tiles, uint32_t channels) {
    const uint32_t ch_first = start / plane_tiles;
    const uint32_t ch_last = (start + count - 1) / plane_tiles;
    uint32_t reads = 0;
    std::optional<uint32_t> last;
    for (uint32_t ch = ch_first; ch <= ch_last; ++ch) {
        const uint32_t row = (ch % channels) / kFaceRowElems;
        if (!last.has_value() || row != *last) {
            ++reads;
            last = row;
        }
    }
    return reads;
}

int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) {
        --q;
    }
    return q;
}

// _work_split: total tiles over num_cores cores, the first `extra` cores one tile more.
struct NchwSplit {
    uint32_t num_cores = 1;
    uint32_t base = 0;
    uint32_t extra = 0;
};

uint32_t split_start(const NchwSplit& split, uint32_t index) {
    return (index * split.base) + std::min(index, split.extra);
}

uint32_t split_count(const NchwSplit& split, uint32_t index) { return split.base + (index < split.extra ? 1 : 0); }

uint32_t split_core_of_tile(const NchwSplit& split, uint32_t tile) {
    uint32_t lo = 0;
    uint32_t hi = split.num_cores - 1;
    while (lo < hi) {
        const uint32_t mid = (lo + hi + 1) / 2;
        if (split_start(split, mid) <= tile) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// One core's share of the split, as integers: its tiles, its group root and the cores it gathers from.
struct NchwSpan {
    uint32_t start = 0, count = 0, rank = 0, root = 0;
    uint32_t last_remote = 0;  // remote cores: index + 1 .. last_remote (none when it equals index)
    uint32_t group_segments = 0, channel_segments = 0, wb_reads = 0;
};

NchwSpan nchw_span(const NchwSplit& split, uint32_t index, const NchwGeometry& g, bool affine) {
    const uint32_t tg = g.group_tiles;
    const uint32_t pt = g.plane_tiles;
    NchwSpan span;
    span.start = split_start(split, index);
    span.count = split_count(split, index);
    const uint32_t st = span.start;
    const uint32_t e = st + span.count;
    const uint32_t g_first = st / tg;
    const uint32_t g_last = (e - 1) / tg;
    span.root = index;
    if (st % tg != 0) {
        span.root = split_core_of_tile(split, g_first * tg);
        span.rank = index - span.root;
    }
    span.last_remote = index;
    if (g_last * tg >= st && (g_last + 1) * tg > e) {
        span.last_remote = std::max(index, split_core_of_tile(split, ((g_last + 1) * tg) - 1));
    }
    span.group_segments = g_last - g_first + 1;
    span.channel_segments = ((e - 1) / pt) - (st / pt) + 1;
    span.wb_reads = affine ? wb_row_reads(st, span.count, pt, g.channels) : 0;
    return span;
}

// The budget-free layout of the inputs: the geometry, the split and the per-core maxima the inventory sizes by.
struct NchwLayout {
    NchwGeometry geometry;  // max_group_segments included
    NchwSplit split;
    uint32_t max_tiles = 0, max_channel_segments = 0, max_wb_reads = 0, max_remote = 0;
};

NchwLayout compute_nchw_layout(const PlanInputs& in) {
    const auto& s = in.shape;
    NchwLayout layout;
    NchwGeometry& p = layout.geometry;
    p.n_samples = s[0];
    p.channels = s[1];
    p.num_groups = in.num_groups;
    const uint32_t h = s[s.size() - 2];
    const uint32_t w = s[s.size() - 1];
    uint32_t depth = 1;
    for (size_t i = 2; i + 2 < s.size(); ++i) {
        depth *= s[i];
    }
    p.h_tiles = tt::div_up(h, kTile);
    p.w_tiles = tt::div_up(w, kTile);
    p.plane_tiles = depth * p.h_tiles * p.w_tiles;
    p.group_channels = p.channels / p.num_groups;
    p.group_tiles = p.group_channels * p.plane_tiles;
    p.total_tiles = p.n_samples * p.channels * p.plane_tiles;
    p.group_elems = p.group_channels * depth * h * w;
    p.last_rows = h - (kTile * (p.h_tiles - 1));
    p.last_cols = w - (kTile * (p.w_tiles - 1));
    p.pivot_elems = std::min(kNchwPivotElems, p.w_tiles == 1 ? p.last_cols : kNchwPivotElems);
    p.stat_tiles = tt::div_up(p.n_samples, kTile) * tt::div_up(p.num_groups, kTile);

    const uint32_t total = p.total_tiles;
    const uint32_t num_cores = std::max<uint32_t>(1, std::min(in.grid_x * in.grid_y, total / kNchwMinTilesPerCore));
    layout.split = NchwSplit{.num_cores = num_cores, .base = total / num_cores, .extra = total % num_cores};
    const bool affine = in.has_weight || in.has_bias;
    for (uint32_t i = 0; i < num_cores; ++i) {
        const NchwSpan span = nchw_span(layout.split, i, p, affine);
        layout.max_tiles = std::max(layout.max_tiles, span.count);
        p.max_group_segments = std::max(p.max_group_segments, span.group_segments);
        layout.max_channel_segments = std::max(layout.max_channel_segments, span.channel_segments);
        layout.max_wb_reads = std::max(layout.max_wb_reads, span.wb_reads);
        layout.max_remote = std::max(layout.max_remote, span.last_remote - i);
    }
    return layout;
}

const NchwLayout& nchw_layout(const PlanInputs& in) {
    static std::mutex mutex;
    static std::map<PlanInputs, NchwLayout> memo;
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = memo.find(in);
    if (it == memo.end()) {
        it = memo.emplace(in, compute_nchw_layout(in)).first;
    }
    return it->second;
}

// _plan's inventory: x resident (prefix_tiles = the core's tiles) or a prefix of it plus the ring; its L1 bytes per
// core, and its entries into `entries` when given.
uint32_t nchw_inventory(
    const NchwLayout& layout,
    const PlanInputs& in,
    bool resident,
    uint32_t prefix_tiles,
    std::vector<CbEntry>* entries) {
    const NchwGeometry& g = layout.geometry;
    const uint32_t tile_bytes = tt::tt_metal::tile_size(in.dtype);
    const uint32_t fp32_tile = tt::tt_metal::tile_size(DataType::FLOAT32);
    const uint32_t n_groups_total = g.n_samples * g.num_groups;
    const uint32_t max_k = g.max_group_segments;
    const uint32_t partial_segments = resident ? 2 : max_k;
    const uint32_t pivots_page = tt::round_up(kWordBytes * max_k, kNocRowReadBytes);
    const uint32_t coefs_words = kNchwCoefWords * layout.max_channel_segments;
    const uint32_t coefs_page = tt::round_up(kWordBytes * coefs_words, kNocRowReadBytes);
    const uint32_t stage_page = kNocRowReadBytes * (max_k + (2 * layout.max_wb_reads));
    const uint32_t segs_page = tt::round_up(kWordBytes * kSegWords * max_k, kNocRowReadBytes);
    const uint32_t gather_slots = std::max<uint32_t>(1, layout.max_remote);
    const uint32_t gather_page = tt::round_up(kSlotBytes * gather_slots, kNocRowReadBytes);
    const uint32_t inbox_page = tt::round_up(kSlotBytes * n_groups_total, kNocRowReadBytes);

    Inventory inv(entries);
    inv.add(std::max<uint32_t>(1, prefix_tiles), tile_bytes, in.dtype, {nchw_args::cb::X});
    inv.add(kNchwOutputDepthBatches * kNchwStoreBatchTiles, tile_bytes, in.dtype, {nchw_args::cb::OUT});
    inv.add(2 * partial_segments, fp32_tile, DataType::FLOAT32, {nchw_args::cb::PARTIALS});
    inv.add(1, pivots_page, DataType::FLOAT32, {nchw_args::cb::PIVOTS});
    inv.add(1, coefs_page, DataType::FLOAT32, {nchw_args::cb::COEFS});
    inv.add(1, stage_page, DataType::FLOAT32, {nchw_args::cb::STAGE});
    inv.add(1, segs_page, DataType::FLOAT32, {nchw_args::cb::SEGS});
    inv.add(1, gather_page, DataType::FLOAT32, {nchw_args::cb::GATHER});
    inv.add(1, kNocRowReadBytes, DataType::FLOAT32, {nchw_args::cb::RESULT});
    if (!resident) {
        inv.add(kNchwStreamRingBatches * kNchwLoadBatchTiles, tile_bytes, in.dtype, {nchw_args::cb::X_RING});
    }
    if (in.write_stats) {
        inv.add(1, inbox_page, DataType::FLOAT32, {nchw_args::cb::STATS_INBOX});
        inv.add(2 * g.stat_tiles, tile_bytes, in.dtype, {nchw_args::cb::STATS_TILES});
    }
    return inv.bytes();
}

// _plan's choice against `budget`: every core's tiles resident, else the largest prefix that fits beside the ring.
NchwRegime nchw_regime(const NchwLayout& layout, const PlanInputs& in, uint32_t l1_budget_bytes) {
    const uint32_t max_tiles = layout.max_tiles;
    NchwRegime regime;
    regime.resident = true;
    regime.prefix_tiles = max_tiles;
    regime.l1_bytes_per_core = nchw_inventory(layout, in, true, max_tiles, nullptr);
    if (regime.l1_bytes_per_core > l1_budget_bytes) {
        const uint32_t tile_bytes = tt::tt_metal::tile_size(in.dtype);
        regime.resident = false;
        const auto ring_bytes = static_cast<int64_t>(nchw_inventory(layout, in, false, 0, nullptr));
        const int64_t spare = static_cast<int64_t>(l1_budget_bytes) - ring_bytes + static_cast<int64_t>(tile_bytes);
        const int64_t fit = floor_div(spare, static_cast<int64_t>(tile_bytes));
        regime.prefix_tiles = static_cast<uint32_t>(std::max<int64_t>(0, std::min<int64_t>(max_tiles - 1, fit)));
        regime.l1_bytes_per_core = nchw_inventory(layout, in, false, regime.prefix_tiles, nullptr);
    }
    if (regime.l1_bytes_per_core > l1_budget_bytes) {
        throw std::invalid_argument(fmt::format(
            "aten_group_norm: the NCHW plan needs {} B of L1 per core (budget {})",
            regime.l1_bytes_per_core,
            l1_budget_bytes));
    }
    return regime;
}

// The plan of a regime (miss): the per-core records (_core_nocs included), the core sets and the CB inventory.
NchwPlan compute_nchw(const NchwLayout& layout, const PlanInputs& in, const NchwRegime& regime) {
    NchwPlan p;
    static_cast<NchwGeometry&>(p) = layout.geometry;
    const uint32_t gx = in.grid_x;
    auto coord_of = [gx](uint32_t i) { return CoreCoord(i % gx, i / gx); };
    const bool affine = in.has_weight || in.has_bias;
    const uint32_t num_cores = layout.split.num_cores;
    std::vector<CoreCoord> coords;
    coords.reserve(num_cores);
    p.cores.reserve(num_cores);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const NchwSpan span = nchw_span(layout.split, i, layout.geometry, affine);
        NchwCore core;
        core.core = coord_of(i);
        core.start = span.start;
        core.count = span.count;
        core.rank = span.rank;
        core.root = coord_of(span.root);
        for (uint32_t j = i + 1; j <= span.last_remote; ++j) {
            core.remote.push_back(coord_of(j));
        }
        const uint32_t x = core.core.x;
        const uint32_t y = core.core.y;
        core.read_noc = x % 2;
        core.write_noc = y < kNchwWriteNoc1TopRows ? 1 : 1 - core.read_noc;
        coords.push_back(core.core);
        p.cores.push_back(std::move(core));
    }
    p.all_cores = merged_core_set(coords);
    for (uint32_t i = 0; i < p.cores.size(); ++i) {
        const auto& c = p.cores[i];
        auto it = std::find_if(p.noc_sets.begin(), p.noc_sets.end(), [&](const NchwNocSet& set) {
            return set.read_noc == c.read_noc && set.write_noc == c.write_noc;
        });
        if (it == p.noc_sets.end()) {
            p.noc_sets.push_back(NchwNocSet{.read_noc = c.read_noc, .write_noc = c.write_noc});
            it = std::prev(p.noc_sets.end());
        }
        it->core_indices.push_back(i);
    }
    for (auto& set : p.noc_sets) {
        std::vector<CoreCoord> set_cores;
        set_cores.reserve(set.core_indices.size());
        for (const uint32_t i : set.core_indices) {
            set_cores.push_back(p.cores[i].core);
        }
        set.ranges = merged_core_set(set_cores);
    }
    p.resident = regime.resident;
    p.prefix_tiles = regime.prefix_tiles;
    p.l1_bytes_per_core = nchw_inventory(layout, in, regime.resident, regime.prefix_tiles, &p.cbs);
    return p;
}

// =====================================================================================================================
// engine (aten_group_norm_engine._build_plan / _select_plan and its work splits; interleaved TILE only)
// =====================================================================================================================
struct RowSplit {
    uint32_t cores_per_sample = 0;
    uint32_t block_rows_tiles = 0;
    std::vector<EngineCore> cores;
};

RowSplit row_work_split(
    uint32_t n_samples,
    uint32_t sample_rows_tiles,
    uint32_t tail_valid_rows,
    uint32_t grid_x,
    uint32_t num_cores,
    uint32_t position_offset,
    uint32_t col_start) {
    RowSplit split;
    auto at = [&](uint32_t position) { return CoreCoord(position % grid_x, position / grid_x); };
    if (n_samples <= num_cores) {
        const uint32_t cps =
            std::max<uint32_t>(1, std::min(num_cores / n_samples, sample_rows_tiles / kEngineMinBlockRowsTiles));
        const uint32_t base = sample_rows_tiles / cps;
        const uint32_t rem = sample_rows_tiles % cps;
        split.cores_per_sample = cps;
        split.block_rows_tiles = base + (rem != 0 ? 1 : 0);
        for (uint32_t sample = 0; sample < n_samples; ++sample) {
            uint32_t row = sample * sample_rows_tiles;
            for (uint32_t index = 0; index < cps; ++index) {
                const bool heavy = tail_valid_rows != 0 ? index >= cps - rem : index < rem;
                const uint32_t rows = base + (heavy ? 1 : 0);
                EngineCore c;
                c.core = at(position_offset + (sample * cps) + index);
                c.root = at(position_offset + (sample * cps));
                c.index_in_group = index;
                c.num_blocks = 1;
                c.first_tile_row = row;
                c.block_rows_tiles = rows;
                c.block_col_start = col_start;
                c.affine_stick_start = col_start;
                c.masks_tail = (tail_valid_rows != 0 && index == cps - 1) ? 1 : 0;
                c.last_slot_rows = rows;
                split.cores.push_back(std::move(c));
                row += rows;
            }
        }
    } else {
        split.cores_per_sample = 1;
        split.block_rows_tiles = sample_rows_tiles;
        const uint32_t base = n_samples / num_cores;
        const uint32_t rem = n_samples % num_cores;
        uint32_t sample = 0;
        for (uint32_t index = 0; index < num_cores; ++index) {
            const uint32_t owned = base + (index < rem ? 1 : 0);
            EngineCore c;
            c.core = at(position_offset + index);
            c.root = c.core;
            c.index_in_group = 0;
            c.num_blocks = owned;
            c.first_tile_row = sample * sample_rows_tiles;
            c.block_rows_tiles = sample_rows_tiles;
            c.block_col_start = col_start;
            c.affine_stick_start = col_start;
            c.masks_tail = tail_valid_rows != 0 ? 1 : 0;
            c.last_slot_rows = sample_rows_tiles;
            split.cores.push_back(std::move(c));
            sample += owned;
        }
    }
    return split;
}

struct BankedSplit {
    uint32_t cores_per_sample = 0;
    uint32_t block_rows_tiles = 0;
    uint32_t slots_nominal = 0;
    std::vector<EngineCore> cores;
};

std::optional<BankedSplit> banked_work_split(
    const std::vector<EngineCore>& ref_cores, const std::vector<uint32_t>& columns, uint32_t grid_y) {
    struct Run {
        uint32_t first, count, rows;
    };
    std::vector<Run> runs;
    for (uint32_t index = 0; index < ref_cores.size(); ++index) {
        if (!runs.empty() && runs.back().rows == ref_cores[index].block_rows_tiles) {
            ++runs.back().count;
        } else {
            runs.push_back(Run{index, 1, ref_cores[index].block_rows_tiles});
        }
    }
    if (runs.size() > grid_y) {
        return std::nullopt;
    }
    uint64_t total = 0;
    for (const auto& r : runs) {
        total += static_cast<uint64_t>(r.count) * r.rows;
    }
    std::vector<uint32_t> shares;
    shares.reserve(runs.size());
    for (const auto& r : runs) {
        shares.push_back(
            static_cast<uint32_t>(std::max<uint64_t>(1, (static_cast<uint64_t>(grid_y) * r.count * r.rows) / total)));
    }
    auto load = [&](size_t k) {
        return static_cast<double>(runs[k].count) * runs[k].rows / static_cast<double>(shares[k]);
    };
    auto sum_shares = [&]() { return std::accumulate(shares.begin(), shares.end(), 0u); };
    while (sum_shares() < grid_y) {
        size_t heaviest = 0;
        for (size_t k = 1; k < runs.size(); ++k) {
            if (load(k) > load(heaviest)) {
                heaviest = k;
            }
        }
        ++shares[heaviest];
    }
    while (sum_shares() > grid_y) {
        std::optional<size_t> lightest;
        for (size_t k = 0; k < runs.size(); ++k) {
            if (shares[k] > 1 && (!lightest.has_value() || load(k) < load(*lightest))) {
                lightest = k;
            }
        }
        TT_FATAL(lightest.has_value(), "aten_group_norm: banked split has no share to give up");
        --shares[*lightest];
    }
    for (size_t k = 0; k < runs.size(); ++k) {
        if (shares[k] > runs[k].count) {
            return std::nullopt;
        }
    }
    struct Span {
        uint32_t first, slots, rows;
    };
    std::vector<Span> spans;
    for (size_t k = 0; k < runs.size(); ++k) {
        uint32_t first = runs[k].first;
        const uint32_t base = runs[k].count / shares[k];
        const uint32_t rem = runs[k].count % shares[k];
        for (uint32_t i = 0; i < shares[k]; ++i) {
            const uint32_t slots = base + (i < rem ? 1 : 0);
            spans.push_back(Span{first, slots, runs[k].rows});
            first += slots;
        }
    }
    BankedSplit split;
    split.cores_per_sample = grid_y;
    for (uint32_t col = 0; col < columns.size(); ++col) {
        const uint32_t x = columns[col];
        for (uint32_t y = 0; y < spans.size(); ++y) {
            const auto& span = spans[y];
            EngineCore c;
            c.core = CoreCoord(x, y);
            c.root = CoreCoord(x, 0);
            c.index_in_group = span.first;
            c.num_blocks = 1;
            c.first_tile_row = ref_cores[span.first].first_tile_row;
            c.block_rows_tiles = span.rows;
            c.num_slots = span.slots;
            c.block_col_start = col;
            c.affine_stick_start = col;
            c.masks_tail = 0;
            c.last_slot_rows = span.rows;
            split.cores.push_back(std::move(c));
        }
    }
    for (const auto& span : spans) {
        split.block_rows_tiles = std::max(split.block_rows_tiles, span.rows);
        split.slots_nominal = std::max(split.slots_nominal, span.slots);
    }
    return split;
}

struct TwoPassSplit {
    uint32_t cores_per_sample = 0;
    uint32_t slots_nominal = 0;
    uint32_t gather_rows = 0;
    uint32_t max_core_rows_tiles = 0;
    std::vector<EngineCore> cores;
};

std::optional<TwoPassSplit> two_pass_work_split(
    uint32_t n_samples,
    uint32_t sample_rows_tiles,
    uint32_t tensor_cols_tiles,
    uint32_t grid_x,
    uint32_t grid_y,
    const std::vector<uint32_t>* columns,
    uint32_t sub_rows) {
    const uint32_t num_groups_of_cores = n_samples * tensor_cols_tiles;
    const bool banked = columns != nullptr && columns->size() == tensor_cols_tiles && grid_y % n_samples == 0;
    uint32_t cps = banked ? grid_y / n_samples : (grid_x * grid_y) / num_groups_of_cores;
    cps = std::min(cps, sample_rows_tiles / kEngineMinBlockRowsTiles);
    if (cps < 1) {
        return std::nullopt;
    }
    auto core_at = [&](uint32_t sample, uint32_t col, uint32_t index) {
        if (banked) {
            return CoreCoord((*columns)[col], (sample * cps) + index);
        }
        const uint32_t position = (((sample * tensor_cols_tiles) + col) * cps) + index;
        return CoreCoord(position % grid_x, position / grid_x);
    };
    const uint32_t base = sample_rows_tiles / cps;
    const uint32_t rem = sample_rows_tiles % cps;
    TwoPassSplit split;
    split.cores_per_sample = cps;
    for (uint32_t sample = 0; sample < n_samples; ++sample) {
        for (uint32_t col = 0; col < tensor_cols_tiles; ++col) {
            uint32_t row = sample * sample_rows_tiles;
            uint32_t gather_row = 0;
            for (uint32_t index = 0; index < cps; ++index) {
                const uint32_t rows = base + (index < rem ? 1 : 0);
                const uint32_t slots = tt::div_up(rows, sub_rows);
                EngineCore c;
                c.core = core_at(sample, col, index);
                c.root = core_at(sample, col, 0);
                c.index_in_group = gather_row;
                c.num_blocks = 1;
                c.first_tile_row = row;
                c.block_rows_tiles = sub_rows;
                c.num_slots = slots;
                c.last_slot_rows = rows - ((slots - 1) * sub_rows);
                c.block_col_start = col;
                c.affine_stick_start = col;
                c.masks_tail = 0;
                split.cores.push_back(std::move(c));
                row += rows;
                gather_row += slots;
                split.slots_nominal = std::max(split.slots_nominal, slots);
            }
            split.gather_rows = std::max(split.gather_rows, gather_row);
        }
    }
    split.max_core_rows_tiles = base + (rem != 0 ? 1 : 0);
    return split;
}

// _stats_roles: annotates the roots, returns (windows_max, landing_blocks).
std::pair<uint32_t, uint32_t> assign_stats_roles(
    std::vector<EngineCore>& cores,
    uint32_t sample_rows_tiles,
    uint32_t channels,
    uint32_t num_groups,
    uint32_t block_width_tiles) {
    const uint32_t cpg = channels / num_groups;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> by_samples;
    for (size_t i = 0; i < cores.size(); ++i) {
        auto& c = cores[i];
        if (c.index_in_group != 0) {
            continue;
        }
        const uint32_t lo_ch = c.block_col_start * kTile;
        const uint32_t hi_ch = lo_ch + (block_width_tiles * kTile);
        c.stats_g_lo = std::min(num_groups, tt::div_up(lo_ch, cpg));
        c.stats_g_hi = std::min(num_groups, tt::div_up(hi_ch, cpg));
        c.stats_sample = c.first_tile_row / sample_rows_tiles;
        c.stats_rank = 0;
        c.stats_owner = c.core;
        c.stats_contributors = 0;
        if (c.stats_g_hi > c.stats_g_lo) {
            by_samples[{c.stats_sample, c.num_blocks}].push_back(i);
        }
    }
    uint32_t windows_max = 0;
    uint32_t landing_blocks = 0;
    for (auto& [key, members] : by_samples) {
        std::stable_sort(members.begin(), members.end(), [&](size_t a, size_t b) {
            return cores[a].stats_g_lo < cores[b].stats_g_lo;
        });
        for (const size_t i : members) {
            const uint32_t lo = cores[i].stats_g_lo;
            const uint32_t hi = cores[i].stats_g_hi;
            windows_max = std::max(windows_max, ((hi - 1) / kTile) - (lo / kTile) + 1);
            if (lo % kTile == 0) {
                continue;
            }
            const uint32_t window = lo / kTile;
            const auto owner_it = std::find_if(members.begin(), members.end(), [&](size_t m) {
                return cores[m].stats_g_lo <= window * kTile && window * kTile < cores[m].stats_g_hi;
            });
            TT_FATAL(owner_it != members.end(), "aten_group_norm: no owner for statistics window {}", window);
            auto& owner = cores[*owner_it];
            owner.stats_contributors += 1;
            cores[i].stats_rank = owner.stats_contributors;
            cores[i].stats_owner = owner.core;
        }
        for (const size_t i : members) {
            if (cores[i].stats_contributors != 0) {
                TT_FATAL(cores[i].stats_contributors < kTile, "aten_group_norm: too many statistics contributors");
                landing_blocks = std::max(landing_blocks, cores[i].num_blocks);
            }
        }
    }
    return {windows_max, landing_blocks};
}

struct EngineDraft {
    EnginePlan plan;
    uint32_t max_core_rows_tiles = 0;
};

// _build_plan of one candidate. It does not read the budget: the selection judges its l1_bytes_per_core.
EngineDraft build_engine(
    const PlanInputs& in, uint32_t col_chunks, bool use_banked, std::optional<uint32_t> two_pass_rows) {
    EngineDraft draft;
    EnginePlan& p = draft.plan;
    const uint32_t n_samples = in.shape[0];
    const uint32_t hw = in.shape[2];
    const uint32_t channels = in.shape[3];
    const uint32_t num_groups = in.num_groups;
    const uint32_t grid_x = in.grid_x;
    const uint32_t grid_y = in.grid_y;
    const uint32_t num_cores = grid_x * grid_y;
    const std::vector<uint32_t>* columns = in.banked_columns.empty() ? nullptr : &in.banked_columns;

    const uint32_t sample_rows_tiles = tt::div_up(hw, kTile);
    const uint32_t tensor_cols_tiles = tt::div_up(channels, kTile);
    uint32_t block_width_tiles = tensor_cols_tiles;
    const uint32_t channels_per_group = channels / num_groups;
    const uint32_t group_lanes = std::min(channels_per_group, kTile);
    const uint32_t group_tiles = std::max<uint32_t>(1, channels_per_group / kTile);
    const uint32_t pivot_rows_tiles = std::min(kEnginePivotRowsTiles, sample_rows_tiles);
    const uint32_t tail_valid_rows = hw % kTile;
    const uint32_t pivot_positions = std::min(kTile * pivot_rows_tiles, hw);
    const uint32_t pivot_tail_rows = pivot_rows_tiles == sample_rows_tiles ? tail_valid_rows : 0;
    const bool group_straddling =
        !(channels_per_group % kTile == 0 || (channels_per_group < kTile && kTile % channels_per_group == 0));
    uint32_t group_period_tiles = group_straddling ? std::lcm(channels_per_group, kTile) / kTile : 1;
    uint32_t spread_channels = group_period_tiles * kTile;
    if (group_straddling && tensor_cols_tiles % group_period_tiles != 0) {
        group_period_tiles = tensor_cols_tiles;
        spread_channels = channels;
    }

    bool row_slots = false;
    bool two_pass = false;
    uint32_t cores_per_sample = 0;
    uint32_t block_rows_tiles = 0;
    uint32_t slots_nominal = 0;
    uint32_t gather_rows = 0;
    uint32_t nominal_block_tiles = 0;
    std::vector<EngineCore> cores;
    if (two_pass_rows.has_value()) {
        auto split = two_pass_work_split(
            n_samples, sample_rows_tiles, tensor_cols_tiles, grid_x, grid_y, columns, *two_pass_rows);
        if (split.has_value()) {
            row_slots = two_pass = true;
            block_width_tiles = 1;
            col_chunks = tensor_cols_tiles;
            block_rows_tiles = *two_pass_rows;
            cores_per_sample = split->cores_per_sample;
            slots_nominal = split->slots_nominal;
            gather_rows = split->gather_rows;
            draft.max_core_rows_tiles = split->max_core_rows_tiles;
            cores = std::move(split->cores);
            nominal_block_tiles = kEngineTwoPassRingChunks * *two_pass_rows;
        }
    } else if (use_banked && columns != nullptr) {
        auto ref = row_work_split(n_samples, sample_rows_tiles, tail_valid_rows, grid_x, num_cores, 0, 0);
        gather_rows = ref.cores_per_sample;
        auto banked = banked_work_split(ref.cores, *columns, grid_y);
        if (banked.has_value()) {
            row_slots = true;
            block_width_tiles = 1;
            col_chunks = tensor_cols_tiles;
            cores_per_sample = banked->cores_per_sample;
            block_rows_tiles = banked->block_rows_tiles;
            slots_nominal = banked->slots_nominal;
            cores = std::move(banked->cores);
            for (const auto& c : cores) {
                nominal_block_tiles = std::max(nominal_block_tiles, c.block_rows_tiles * c.num_slots);
            }
        }
    }
    if (!row_slots) {
        TT_FATAL(
            tensor_cols_tiles % col_chunks == 0 && col_chunks <= num_cores,
            "aten_group_norm: {} channel chunks do not split {} tile columns on {} cores",
            col_chunks,
            tensor_cols_tiles,
            num_cores);
        block_width_tiles = tensor_cols_tiles / col_chunks;
        cores.clear();
        for (uint32_t chunk = 0; chunk < col_chunks; ++chunk) {
            auto split = row_work_split(
                n_samples,
                sample_rows_tiles,
                tail_valid_rows,
                grid_x,
                num_cores / col_chunks,
                static_cast<uint32_t>(cores.size()),
                chunk * block_width_tiles);
            cores_per_sample = split.cores_per_sample;
            block_rows_tiles = split.block_rows_tiles;
            for (auto& c : split.cores) {
                cores.push_back(std::move(c));
            }
        }
    }
    for (uint32_t flat = 0; flat < cores.size(); ++flat) {
        cores[flat].stagger_col = flat % block_width_tiles;
    }
    const bool spread_exchange = group_straddling && block_width_tiles % group_period_tiles != 0;
    TT_FATAL(
        !spread_exchange || group_period_tiles % block_width_tiles == 0,
        "aten_group_norm: a spread-exchange chunk must divide the group period");
    const uint32_t spread_peers = spread_exchange ? group_period_tiles / block_width_tiles : 0;
    const uint32_t spread_tiles =
        group_straddling ? std::min(group_period_tiles, block_width_tiles) : engine_args::SPREAD_MATRICES;
    // cb_spread_in tiles per run: one row per chunk root of the group period (spread_exchange_tiles_of).
    const uint32_t spread_in_tiles_per_run = tt::div_up(spread_peers, tt::constants::TILE_HEIGHT);
    if (spread_exchange) {
        std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> periods;
        for (size_t i = 0; i < cores.size(); ++i) {
            if (cores[i].index_in_group == 0) {
                periods[{cores[i].first_tile_row, cores[i].block_col_start / group_period_tiles}].push_back(i);
            }
        }
        for (auto& [key, roots] : periods) {
            std::stable_sort(roots.begin(), roots.end(), [&](size_t a, size_t b) {
                return cores[a].block_col_start < cores[b].block_col_start;
            });
            TT_FATAL(roots.size() == spread_peers, "aten_group_norm: a group period has the wrong number of roots");
            std::vector<CoreCoord> peer_roots;
            for (const size_t i : roots) {
                peer_roots.push_back(cores[i].core);
            }
            for (uint32_t index = 0; index < roots.size(); ++index) {
                cores[roots[index]].spread_peer_index = index;
                cores[roots[index]].spread_peer_roots = peer_roots;
            }
        }
    }
    if (!row_slots) {
        slots_nominal = block_width_tiles;
        gather_rows = cores_per_sample;
        nominal_block_tiles = block_rows_tiles * block_width_tiles;
        for (auto& c : cores) {
            c.num_slots = block_width_tiles;
        }
    }
    for (const auto& c : cores) {
        TT_FATAL(c.masks_tail == 0 || c.block_rows_tiles == block_rows_tiles, "aten_group_norm: tail core block");
    }
    const uint32_t gather_tiles_per_col = tt::div_up(gather_rows, kTile);
    TT_FATAL(
        spread_exchange || block_width_tiles % group_period_tiles == 0,
        "aten_group_norm: a block of {} tile columns is not whole group periods of {}",
        block_width_tiles,
        group_period_tiles);
    const uint32_t load_batch_tiles =
        std::min(nominal_block_tiles, row_slots ? kEngineBankedLoadBatchTiles : kEngineLoadBatchTilesMax);
    const uint32_t store_batch_tiles = std::min(nominal_block_tiles, kEngineStoreBatchTilesMax);
    const bool is_fp32 = in.dtype == DataType::FLOAT32;
    bool streamed = !is_fp32 && (row_slots || sample_rows_tiles * block_width_tiles >= kEngineStreamMinSampleTiles);
    uint32_t stream_cols =
        streamed ? std::min(slots_nominal, tt::div_up(kEngineStreamChunkTiles, block_rows_tiles)) : slots_nominal;
    if (two_pass) {
        streamed = false;
        stream_cols = 1;
    }
    const uint32_t stream_chunks = tt::div_up(slots_nominal, stream_cols);
    const uint32_t load_ahead_chunks =
        (streamed && stream_chunks > kEngineLoadAheadChunks) ? kEngineLoadAheadChunks : 0;
    const uint32_t handoff_slots = two_pass ? stream_cols : slots_nominal;
    for (auto& c : cores) {
        const bool one_chunk = tail_valid_rows != 0 && c.masks_tail != 0;
        c.moment_chunk_cols = one_chunk ? slots_nominal : stream_cols;
        c.load_ahead_chunks = one_chunk ? 0 : load_ahead_chunks;
    }
    // Banked: the whole block (None); two pass and the row split: OUTPUT_DEPTH_BATCHES.
    const std::optional<uint32_t> output_depth_batches =
        (row_slots && !two_pass) ? std::nullopt : std::optional<uint32_t>(kEngineOutputDepthBatches);
    const uint32_t output_window_tiles = output_depth_batches.has_value()
                                             ? std::min(nominal_block_tiles, *output_depth_batches * store_batch_tiles)
                                             : nominal_block_tiles;

    const DataType affine_dtype = in.dtype;  // weight / bias have x's dtype (validated)
    const DataType stat_dtype = kEngineStatDtype;
    const uint32_t handoff_tiles = engine_args::NUM_STATS * std::max(block_width_tiles, handoff_slots);
    const bool exact_pivot = is_fp32 && !spread_exchange && pivot_rows_tiles * block_width_tiles <= handoff_tiles;
    const bool pivot_grid =
        in.dtype == DataType::BFLOAT16 && !spread_exchange && channels_per_group >= kEnginePivotGridMinGroupChannels &&
        ((!group_straddling && channels_per_group % kTile == 0) ||
         tt::div_up(block_width_tiles * kTile, channels_per_group) <= kEnginePivotGridMaxBlockGroups);
    const bool exact_eligible = in.dtype == DataType::BFLOAT16;
    const bool exact_stats = exact_eligible;
    const bool exact_normalize = exact_eligible;
    const bool exact_spread = exact_stats && !spread_exchange;
    const bool zero_pivot = exact_stats && !pivot_grid;
    const bool pivot_regime_dynamic = exact_pivot;
    TT_FATAL(
        !pivot_regime_dynamic || handoff_tiles > block_width_tiles,
        "aten_group_norm: the pivot payload has no page for the regime word");
    uint32_t stats_windows = 0;
    uint32_t stats_landing_blocks = 0;
    // One row of a mean / rstd tile: 32 elements of x's dtype (the outputs have x's dtype).
    const uint32_t stats_row_bytes = kTile * tt::datum_size(tt::tt_metal::datatype_to_dataformat_converter(in.dtype));
    if (in.write_stats) {
        std::tie(stats_windows, stats_landing_blocks) =
            assign_stats_roles(cores, sample_rows_tiles, channels, num_groups, block_width_tiles);
    }
    const uint32_t stats_stage_bytes =
        engine_args::NUM_STATS * (stats_windows + (stats_landing_blocks * kTile)) * stats_row_bytes;
    const bool stats_on_work_b = exact_spread;

    // ---- cb_inventory (interleaved) ----
    namespace cb = engine_args::cb;
    const uint32_t gather_tiles = engine_args::NUM_STATS * gather_tiles_per_col * block_width_tiles;
    const uint32_t affine_tiles = engine_args::NUM_STATS * block_width_tiles;
    const uint32_t in_tile = tt::tt_metal::tile_size(in.dtype);
    const uint32_t stat_tile = tt::tt_metal::tile_size(stat_dtype);
    const uint32_t bcast_payloads = two_pass ? 2 : 1;
    std::vector<CbEntry> inv;
    {
        std::vector<uint32_t> pivot_src_ids{cb::PIVOT_SRC_TILES};
        if (exact_pivot) {
            pivot_src_ids.push_back(cb::PIVOT_SRC_EXACT);
        }
        inv.push_back(CbEntry{
            .pages = nominal_block_tiles,
            .page_bytes = in_tile,
            .dtype = in.dtype,
            .indices = {cb::INPUT_TILES, cb::CENTRED_TILES}});
        inv.push_back(CbEntry{
            .pages = output_window_tiles, .page_bytes = in_tile, .dtype = in.dtype, .indices = {cb::OUTPUT_TILES}});
        inv.push_back(CbEntry{
            .pages = pivot_rows_tiles * block_width_tiles,
            .page_bytes = in_tile,
            .dtype = in.dtype,
            .indices = std::move(pivot_src_ids)});
        inv.push_back(CbEntry{
            .pages = affine_tiles,
            .page_bytes = tt::tt_metal::tile_size(affine_dtype),
            .dtype = affine_dtype,
            .indices = {cb::AFFINE_ROWS}});
        inv.push_back(CbEntry{
            .pages = 1,
            .page_bytes = tt::tt_metal::tile_size(DataType::BFLOAT16),
            .dtype = DataType::BFLOAT16,
            .indices = {cb::SCALER}});
        inv.push_back(CbEntry{
            .pages = spread_tiles, .page_bytes = stat_tile, .dtype = stat_dtype, .indices = {cb::GROUP_SPREAD}});
        std::vector<uint32_t> handoff_ids{cb::HANDOFF_OUT};
        if (exact_pivot || pivot_grid) {
            handoff_ids.push_back(cb::PIVOT_REP);
        }
        inv.push_back(CbEntry{
            .pages = handoff_tiles, .page_bytes = stat_tile, .dtype = stat_dtype, .indices = std::move(handoff_ids)});
        std::vector<uint32_t> bcast_ids{cb::BCAST_IN};
        if (exact_pivot) {
            bcast_ids.push_back(cb::PIVOT_FULL);
        }
        if (exact_normalize) {
            bcast_ids.push_back(cb::SCALE_SHIFT_FP32);
        }
        if (in.write_stats) {
            bcast_ids.push_back(cb::PIVOT_STATS_FP32);
        }
        inv.push_back(CbEntry{
            .pages = bcast_payloads * handoff_tiles,
            .page_bytes = stat_tile,
            .dtype = stat_dtype,
            .indices = std::move(bcast_ids)});
        inv.push_back(
            CbEntry{.pages = gather_tiles, .page_bytes = stat_tile, .dtype = stat_dtype, .indices = {cb::GATHER}});
        std::vector<uint32_t> work_a_ids{cb::WORK_A};
        if (exact_stats) {
            work_a_ids.push_back(cb::WORK_A_FP32);
        }
        if (in.write_stats && !stats_on_work_b) {
            work_a_ids.push_back(cb::STATS_ROWS);
        }
        inv.push_back(CbEntry{
            .pages = handoff_tiles, .page_bytes = stat_tile, .dtype = stat_dtype, .indices = std::move(work_a_ids)});
        std::vector<uint32_t> work_b_ids{cb::WORK_B};
        if (exact_stats) {
            work_b_ids.push_back(cb::WORK_B_FP32);
        }
        if (in.write_stats && stats_on_work_b) {
            work_b_ids.push_back(cb::STATS_ROWS);
        }
        inv.push_back(CbEntry{
            .pages = handoff_tiles, .page_bytes = stat_tile, .dtype = stat_dtype, .indices = std::move(work_b_ids)});
        if (in.write_stats) {
            inv.push_back(CbEntry{
                .pages = 1,
                .page_bytes = std::max(stats_stage_bytes, engine_args::STATS_STAGE_MIN_BYTES),
                .dtype = in.dtype,
                .indices = {cb::STATS_STAGE}});
        }
        if (tail_valid_rows != 0) {
            inv.push_back(CbEntry{.pages = 1, .page_bytes = in_tile, .dtype = in.dtype, .indices = {cb::TAIL_MASK}});
        }
        if (load_ahead_chunks != 0) {
            inv.push_back(CbEntry{
                .pages = stream_chunks,
                .page_bytes = engine_args::LOAD_CREDIT_PAGE_BYTES,
                .dtype = DataType::BFLOAT16,
                .indices = {cb::LOAD_CREDIT}});
        }
        if (spread_peers != 0) {
            constexpr uint32_t spread_round_runs = 1 + engine_args::NUM_STATS;
            inv.push_back(CbEntry{
                .pages = spread_round_runs, .page_bytes = stat_tile, .dtype = stat_dtype, .indices = {cb::SPREAD_OUT}});
            inv.push_back(CbEntry{
                .pages = spread_round_runs * spread_in_tiles_per_run,
                .page_bytes = stat_tile,
                .dtype = stat_dtype,
                .indices = {cb::SPREAD_IN}});
        }
    }

    p.two_pass = two_pass;
    p.row_slots = row_slots;
    p.exact_pivot = exact_pivot;
    p.pivot_regime_dynamic = pivot_regime_dynamic;
    p.pivot_grid = pivot_grid;
    p.exact_stats = exact_stats;
    p.exact_spread = exact_spread;
    p.exact_normalize = exact_normalize;
    p.zero_pivot = zero_pivot;
    p.group_straddling = group_straddling;
    p.write_stats = in.write_stats;
    p.stats_on_work_b = stats_on_work_b;
    p.pivot_grid_margin_bits = exact_stats ? kEnginePivotGridLooseZeroBits : kEnginePivotGridMarginBits;
    p.cores_per_sample = cores_per_sample;
    p.block_rows_tiles = block_rows_tiles;
    p.block_width_tiles = block_width_tiles;
    p.col_chunks = col_chunks;
    p.gather_tiles_per_col = gather_tiles_per_col;
    p.gather_rows = gather_rows;
    p.slots_nominal = slots_nominal;
    p.handoff_slots = handoff_slots;
    p.sub_block_tiles = two_pass ? block_rows_tiles * stream_cols : 0;
    p.nominal_block_tiles = nominal_block_tiles;
    p.sample_rows_tiles = sample_rows_tiles;
    p.tensor_cols_tiles = tensor_cols_tiles;
    p.pivot_rows_tiles = pivot_rows_tiles;
    p.load_batch_tiles = load_batch_tiles;
    p.store_batch_tiles = store_batch_tiles;
    p.stream_cols = stream_cols;
    p.output_window_tiles = output_window_tiles;
    p.mcast_send_tiles = engine_args::NUM_STATS * block_width_tiles;
    p.group_lanes = group_lanes;
    p.group_tiles = group_tiles;
    p.channels_per_group = channels_per_group;
    p.positions = hw;
    p.tail_valid_rows = tail_valid_rows;
    p.pivot_positions = pivot_positions;
    p.pivot_tail_rows = pivot_tail_rows;
    p.group_period_tiles = group_period_tiles;
    p.spread_channels = spread_channels;
    p.spread_tiles = spread_tiles;
    p.spread_peers = spread_peers;
    p.spread_in_tiles_per_run = spread_in_tiles_per_run;
    p.num_samples = n_samples;
    p.num_groups = num_groups;
    p.stats_windows = stats_windows;
    p.stats_landing_blocks = stats_landing_blocks;
    p.stats_row_bytes = stats_row_bytes;
    p.handoff_tiles = handoff_tiles;
    p.gather_tiles = gather_tiles;
    p.affine_dtype = affine_dtype;
    p.l1_bytes_per_core = inventory_bytes(inv);
    p.cores = std::move(cores);
    p.cbs = std::move(inv);
    return draft;
}

using RowSplitKey = std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>>;

RowSplitKey row_split_of(const EnginePlan& p) {
    RowSplitKey key;
    for (const auto& c : p.cores) {
        if (c.block_col_start == 0) {
            key.emplace_back(c.index_in_group, c.num_blocks, c.first_tile_row, c.block_rows_tiles, c.masks_tail);
        }
    }
    return key;
}

EngineDraft build_choice(const PlanInputs& in, const EngineChoice& choice) {
    return build_engine(
        in,
        choice.col_chunks,
        choice.banked,
        choice.two_pass_rows != 0 ? std::optional<uint32_t>(choice.two_pass_rows) : std::nullopt);
}

// The integers _select_plan reads of one candidate. Kept per inputs, so a budget only compares numbers: a candidate
// is built once per shape, whatever budgets the shape meets.
struct EngineCandidate {
    EngineChoice choice;
    bool row_slots = false;
    bool two_pass = false;
    bool group_straddling = false;
    bool same_row_split = false;  // its row split (the cores of tile column 0) is the base plan's
    uint32_t l1_bytes_per_core = 0;
    uint32_t num_cores = 0;
    uint32_t cores_per_sample = 0;
    uint32_t max_core_rows_tiles = 0;
    uint32_t num_samples = 0;
    uint32_t tail_valid_rows = 0;
    uint32_t group_tiles = 0;
    uint32_t group_period_tiles = 0;
    uint32_t tensor_cols_tiles = 0;
};

// The candidates of one inputs, built as the selection first needs them.
struct EngineCandidates {
    std::map<EngineChoice, EngineCandidate> built;
    RowSplitKey base_row_split;
    // The rows per core of the two-pass split (0: none), known once a two-pass candidate is built: neither depends on
    // the sub-block rows, so a later budget starts its walk there and builds no candidate above it.
    std::optional<uint32_t> two_pass_core_rows;
};

const EngineCandidate& candidate_of(EngineCandidates& entry, const PlanInputs& in, const EngineChoice& choice) {
    const auto it = entry.built.find(choice);
    if (it != entry.built.end()) {
        return it->second;
    }
    const EngineChoice base_choice{};
    if (choice != base_choice && !entry.built.contains(base_choice)) {
        candidate_of(entry, in, base_choice);  // the row split every other candidate is compared with
    }
    const EngineDraft draft = build_choice(in, choice);
    const EnginePlan& p = draft.plan;
    EngineCandidate candidate;
    candidate.choice = choice;
    candidate.row_slots = p.row_slots;
    candidate.two_pass = p.two_pass;
    candidate.group_straddling = p.group_straddling;
    candidate.l1_bytes_per_core = p.l1_bytes_per_core;
    candidate.num_cores = static_cast<uint32_t>(p.cores.size());
    candidate.cores_per_sample = p.cores_per_sample;
    candidate.max_core_rows_tiles = draft.max_core_rows_tiles;
    candidate.num_samples = p.num_samples;
    candidate.tail_valid_rows = p.tail_valid_rows;
    candidate.group_tiles = p.group_tiles;
    candidate.group_period_tiles = p.group_period_tiles;
    candidate.tensor_cols_tiles = p.tensor_cols_tiles;
    RowSplitKey row_split = row_split_of(p);
    if (choice == base_choice) {
        candidate.same_row_split = true;
        entry.base_row_split = std::move(row_split);
    } else {
        candidate.same_row_split = row_split == entry.base_row_split;
    }
    if (choice.two_pass_rows != 0) {
        entry.two_pass_core_rows = p.two_pass ? draft.max_core_rows_tiles : 0;
    }
    return entry.built.emplace(choice, candidate).first->second;
}

const EngineCandidate* best_fitting(
    EngineCandidates& entry, const PlanInputs& in, const std::vector<uint32_t>& chunk_counts, uint32_t budget) {
    const EngineCandidate* best = nullptr;
    for (const uint32_t col_chunks : chunk_counts) {
        const EngineCandidate& candidate = candidate_of(entry, in, EngineChoice{.col_chunks = col_chunks});
        if (candidate.l1_bytes_per_core <= budget && (best == nullptr || candidate.num_cores > best->num_cores)) {
            best = &candidate;
        }
    }
    return best;
}

const EngineCandidate* two_pass_plan(
    EngineCandidates& entry, const PlanInputs& in, const EngineCandidate& plan, uint32_t budget) {
    if (plan.tail_valid_rows != 0 || plan.group_straddling || plan.group_tiles != 1) {
        return nullptr;
    }
    const int64_t row_bytes = static_cast<int64_t>(kEngineTwoPassRingChunks) * tt::tt_metal::tile_size(in.dtype);
    int64_t rows = std::max<int64_t>(1, static_cast<int64_t>(budget) / row_bytes);
    if (entry.two_pass_core_rows.has_value()) {
        // The walk below would build the candidate at `rows` only to learn this (no split, or rows clamped to it).
        if (*entry.two_pass_core_rows == 0) {
            return nullptr;
        }
        rows = std::min<int64_t>(rows, *entry.two_pass_core_rows);
    }
    const EngineCandidate* best = nullptr;
    while (rows >= 1) {
        const EngineCandidate& candidate =
            candidate_of(entry, in, EngineChoice{.two_pass_rows = static_cast<uint32_t>(rows)});
        if (!candidate.two_pass) {
            return nullptr;
        }
        if (rows > candidate.max_core_rows_tiles) {
            rows = candidate.max_core_rows_tiles;
            continue;
        }
        if (candidate.l1_bytes_per_core <= budget) {
            best = &candidate;
            break;
        }
        const int64_t over = static_cast<int64_t>(candidate.l1_bytes_per_core) - static_cast<int64_t>(budget);
        rows -= std::max<int64_t>(1, (over + row_bytes - 1) / row_bytes);
    }
    if (best == nullptr) {
        return nullptr;
    }
    const auto core_rows = static_cast<int64_t>(best->max_core_rows_tiles);
    const int64_t pieces = (core_rows + rows - 1) / rows;
    const int64_t even = (core_rows + pieces - 1) / pieces;
    if (even != rows) {
        const EngineCandidate& candidate =
            candidate_of(entry, in, EngineChoice{.two_pass_rows = static_cast<uint32_t>(even)});
        if (candidate.l1_bytes_per_core <= budget) {
            best = &candidate;
        }
    }
    return best;
}

// _select_plan against `budget`, over the candidates' integers. Returns the base plan when nothing fits.
const EngineCandidate& select_candidate(EngineCandidates& entry, const PlanInputs& in, uint32_t budget) {
    const EngineCandidate& plan = candidate_of(entry, in, EngineChoice{});
    const auto fits = [budget](const EngineCandidate& candidate) { return candidate.l1_bytes_per_core <= budget; };
    const uint32_t unit = plan.group_straddling ? plan.group_period_tiles : plan.group_tiles;
    const uint32_t units = plan.tensor_cols_tiles / unit;
    const uint32_t num_cores = in.grid_x * in.grid_y;
    const uint32_t limit = std::min(units, num_cores);
    // _banked_plan
    if (fits(plan) && plan.num_samples == 1 && plan.tail_valid_rows == 0 && !plan.group_straddling &&
        plan.group_tiles == 1 && !in.banked_columns.empty() && plan.cores_per_sample >= in.grid_y) {
        const EngineCandidate& candidate = candidate_of(entry, in, EngineChoice{.banked = true});
        if (candidate.row_slots && fits(candidate)) {
            return candidate;
        }
    }
    if (fits(plan)) {
        for (uint32_t col_chunks = std::min(limit, num_cores / plan.num_cores); col_chunks > 1; --col_chunks) {
            if (units % col_chunks != 0) {
                continue;
            }
            const EngineCandidate& candidate = candidate_of(entry, in, EngineChoice{.col_chunks = col_chunks});
            if (fits(candidate) && candidate.same_row_split) {
                return candidate;
            }
        }
        return plan;
    }
    std::vector<uint32_t> counts;
    for (uint32_t n = 2; n <= limit; ++n) {
        if (units % n == 0) {
            counts.push_back(n);
        }
    }
    const EngineCandidate* best = best_fitting(entry, in, counts, budget);
    if (best == nullptr && plan.group_straddling) {
        const uint32_t period = plan.group_period_tiles;
        const uint32_t cols = plan.tensor_cols_tiles;
        std::vector<uint32_t> spread_counts;
        for (uint32_t n = 2; n <= std::min(cols, num_cores); ++n) {
            if (cols % n == 0 && period % (cols / n) == 0 && cols / n < period) {
                spread_counts.push_back(n);
            }
        }
        best = best_fitting(entry, in, spread_counts, budget);
    }
    if (best == nullptr) {
        best = two_pass_plan(entry, in, plan, budget);
    }
    return best != nullptr ? *best : plan;
}

// The selected candidate's regime against `budget`; not judged against it (the pressured retry compares itself).
EngineRegime select_engine_regime(const PlanInputs& in, uint32_t budget) {
    static std::mutex mutex;
    static std::map<PlanInputs, EngineCandidates> memo;
    const std::lock_guard<std::mutex> lock(mutex);
    EngineCandidates& entry = memo.try_emplace(in).first->second;
    const EngineCandidate& selected = select_candidate(entry, in, budget);
    return EngineRegime{.choice = selected.choice, .l1_bytes_per_core = selected.l1_bytes_per_core};
}

// The selected regime, refused (ValueError) when it does not fit `budget` (_check_regime).
EngineRegime engine_regime(const PlanInputs& in, uint32_t budget) {
    const EngineRegime regime = select_engine_regime(in, budget);
    if (regime.l1_bytes_per_core > budget) {
        throw std::invalid_argument(fmt::format(
            "gen_group_norm: this shape needs more L1 per core than the op may use ({} B against a budget of {} B: no "
            "channel chunking holds, and streamed_two_pass holds only for groups inside a tile column, whole tile "
            "rows and a core per sample and tile column)",
            regime.l1_bytes_per_core,
            budget));
    }
    return regime;
}

// The participating set, the root / worker variants and the multicast order of the chosen plan.
void finalize_engine(EnginePlan& p) {
    std::vector<CoreCoord> all;
    std::vector<CoreCoord> roots;
    std::vector<CoreCoord> workers;
    EngineVariant root_variant{.is_root = true};
    EngineVariant worker_variant{.is_root = false};
    for (uint32_t i = 0; i < p.cores.size(); ++i) {
        const auto& c = p.cores[i];
        all.push_back(c.core);
        if (c.index_in_group == 0) {
            roots.push_back(c.core);
            root_variant.core_indices.push_back(i);
        } else {
            workers.push_back(c.core);
            worker_variant.core_indices.push_back(i);
        }
    }
    p.participating = merged_core_set(all);
    p.variants.clear();
    if (!roots.empty()) {
        root_variant.ranges = merged_core_set(roots);
        p.variants.push_back(std::move(root_variant));
    }
    if (!workers.empty()) {
        worker_variant.ranges = merged_core_set(workers);
        p.variants.push_back(std::move(worker_variant));
    }

    // _mcast_order over the combine groups (cores sharing a root, by index_in_group).
    using XY = std::pair<size_t, size_t>;
    struct Group {
        XY root;
        std::vector<std::pair<uint32_t, XY>> members;
    };
    std::vector<Group> groups;
    for (const auto& c : p.cores) {
        const XY root{c.root.x, c.root.y};
        auto it = std::find_if(groups.begin(), groups.end(), [&](const Group& g) { return g.root == root; });
        if (it == groups.end()) {
            groups.push_back(Group{.root = root});
            it = std::prev(groups.end());
        }
        it->members.emplace_back(c.index_in_group, XY{c.core.x, c.core.y});
    }
    std::vector<std::vector<XY>> wanted;
    std::vector<XY> cores;
    for (auto& g : groups) {
        std::stable_sort(
            g.members.begin(), g.members.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<XY> sorted_members;
        for (const auto& m : g.members) {
            sorted_members.push_back(m.second);
            cores.push_back(m.second);
        }
        std::sort(sorted_members.begin(), sorted_members.end());
        wanted.push_back(std::move(sorted_members));
    }
    std::sort(wanted.begin(), wanted.end());
    const size_t group_size = p.cores_per_sample;
    for (const bool row_major : {true, false}) {
        auto key_less = [row_major](const XY& a, const XY& b) {
            return row_major ? std::make_pair(a.second, a.first) < std::make_pair(b.second, b.first) : a < b;
        };
        auto ordered = cores;
        std::stable_sort(ordered.begin(), ordered.end(), key_less);
        std::vector<std::vector<XY>> chunks;
        for (size_t i = 0; i < ordered.size(); i += group_size) {
            std::vector<XY> chunk(
                ordered.begin() + static_cast<std::ptrdiff_t>(i),
                ordered.begin() + static_cast<std::ptrdiff_t>(std::min(ordered.size(), i + group_size)));
            std::sort(chunk.begin(), chunk.end());
            chunks.push_back(std::move(chunk));
        }
        std::sort(chunks.begin(), chunks.end());
        if (chunks != wanted) {
            continue;
        }
        std::set<size_t> sender_indices;
        for (const auto& g : groups) {
            std::vector<XY> members;
            members.reserve(g.members.size());
            for (const auto& m : g.members) {
                members.push_back(m.second);
            }
            std::stable_sort(members.begin(), members.end(), key_less);
            sender_indices.insert(
                static_cast<size_t>(std::find(members.begin(), members.end(), g.root) - members.begin()));
        }
        if (sender_indices.size() == 1) {
            p.mcast_row_major = row_major;
            p.mcast_sender_index = static_cast<uint32_t>(*sender_indices.begin());
            return;
        }
    }
    throw std::invalid_argument("gen_group_norm: the combine groups are not consecutive runs of the core grid");
}

// _banked_columns: the grid column of each DRAM bank's cores, empty when the device offers none.
std::vector<uint32_t> compute_banked_columns(tt::tt_metal::IDevice* device, uint32_t grid_x, uint32_t num_banks) {
    std::vector<CoreCoord> workers;
    try {
        workers = device->get_optimal_dram_bank_to_logical_worker_assignment(tt::tt_metal::NOC::NOC_1);
    } catch (const std::exception&) {
        return {};
    }
    if (workers.size() != num_banks) {
        return {};
    }
    std::set<uint32_t> side_starts;
    for (const auto& w : workers) {
        side_starts.insert(static_cast<uint32_t>(w.x));
    }
    std::vector<uint32_t> columns;
    std::map<uint32_t, uint32_t> taken;
    for (const auto& w : workers) {
        const auto start = static_cast<uint32_t>(w.x);
        const auto next = side_starts.upper_bound(start);
        const uint32_t end = next != side_starts.end() ? std::min(*next, grid_x) : grid_x;
        const uint32_t column = start + taken[start];
        taken[start] += 1;
        if (column >= end) {
            return {};
        }
        columns.push_back(column);
    }
    return columns;
}

const std::vector<uint32_t>& banked_columns_of(tt::tt_metal::IDevice* device, uint32_t grid_x, uint32_t num_banks) {
    static std::mutex mutex;
    static std::map<std::tuple<int64_t, uint32_t, uint32_t>, std::vector<uint32_t>> memo;
    const std::lock_guard<std::mutex> lock(mutex);
    const std::tuple<int64_t, uint32_t, uint32_t> key{static_cast<int64_t>(device->id()), grid_x, num_banks};
    auto it = memo.find(key);
    if (it == memo.end()) {
        it = memo.emplace(key, compute_banked_columns(device, grid_x, num_banks)).first;
    }
    return it->second;
}

}  // namespace

ProgramPath select_path(const AtenGroupNormParams& attrs, const Tensor& input) {
    const auto& shape = input.logical_shape();
    if (attrs.memory_format == MemoryFormat::CHANNELS_LAST) {
        const bool aligned = shape[-2] % kTile == 0 && shape[-1] % kTile == 0;
        return aligned ? ProgramPath::ENGINE : ProgramPath::LANES;
    }
    return shape.rank() <= 3 ? ProgramPath::LANES : ProgramPath::NCHW;
}

uint32_t l1_free_bytes(tt::tt_metal::IDevice* device) {
    const auto lowest = device->lowest_occupied_compute_l1_address();
    if (lowest.has_value()) {
        return static_cast<uint32_t>(*lowest);
    }
    return static_cast<uint32_t>(
        device->allocator()->get_statistics(tt::tt_metal::BufferType::L1).total_allocatable_size_bytes);
}

uint32_t quantised_free_budget(uint32_t free_bytes) {
    const uint32_t over = free_bytes > kL1FreeMarginBytes ? free_bytes - kL1FreeMarginBytes : 0;
    return over / kL1BudgetQuantumBytes * kL1BudgetQuantumBytes;
}

PlanCall plan_call(const AtenGroupNormParams& attrs, const AtenGroupNormInputs& tensor_args) {
    const Tensor& input = tensor_args.input;
    PlanCall call;
    PlanInputs& in = call.inputs;
    in.path = select_path(attrs, input);
    const auto& shape = input.logical_shape();
    for (uint32_t i = 0; i < shape.rank(); ++i) {
        in.shape.push_back(shape[static_cast<int32_t>(i)]);
    }
    in.dtype = input.dtype();
    in.num_groups = attrs.num_groups;
    in.has_weight = tensor_args.weight.has_value();
    in.has_bias = tensor_args.bias.has_value();
    in.write_stats = attrs.return_stats;
    tt::tt_metal::IDevice* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    in.grid_x = static_cast<uint32_t>(grid.x);
    in.grid_y = static_cast<uint32_t>(grid.y);

    switch (in.path) {
        case ProgramPath::NCHW: {
            call.regime = nchw_regime(nchw_layout(in), in, quantised_free_budget(l1_free_bytes(device)));
            break;
        }
        case ProgramPath::LANES: {
            // Refuses what the 1 MiB plan does not hold; under L1 pressure, chosen again against the free L1.
            LanesRegime regime = lanes_regime(in, kEngineL1BudgetBytes);
            const uint32_t free_bytes = l1_free_bytes(device);
            if (regime.l1_bytes_per_core > free_bytes) {
                regime = lanes_regime(in, quantised_free_budget(free_bytes));
            }
            call.regime = regime;
            break;
        }
        case ProgramPath::ENGINE: {
            in.banked_columns = banked_columns_of(device, in.grid_x, tt::div_up(in.shape[3], kTile));
            EngineRegime regime = engine_regime(in, kEngineL1BudgetBytes);  // _check_regime
            const uint32_t free_bytes = l1_free_bytes(device);
            if (regime.l1_bytes_per_core > free_bytes) {
                const uint32_t pressured_budget = quantised_free_budget(free_bytes);
                const EngineRegime pressured = select_engine_regime(in, pressured_budget);
                if (pressured.l1_bytes_per_core <= pressured_budget) {
                    regime = pressured;
                }
            }
            call.regime = regime;
            break;
        }
    }
    return call;
}

const LanesPlan& solve_lanes(const PlanCall& call) {
    using Key = std::pair<PlanInputs, LanesRegime>;
    static std::mutex mutex;
    static std::map<Key, LanesPlan> memo;
    Key key{call.inputs, std::get<LanesRegime>(call.regime)};
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = memo.find(key);
    if (it == memo.end()) {
        LanesPlan plan = compute_lanes(key.first, key.second);
        it = memo.emplace(std::move(key), std::move(plan)).first;
    }
    return it->second;
}

const NchwPlan& solve_nchw(const PlanCall& call) {
    using Key = std::pair<PlanInputs, NchwRegime>;
    static std::mutex mutex;
    static std::map<Key, NchwPlan> memo;
    const NchwLayout& layout = nchw_layout(call.inputs);
    Key key{call.inputs, std::get<NchwRegime>(call.regime)};
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = memo.find(key);
    if (it == memo.end()) {
        NchwPlan plan = compute_nchw(layout, key.first, key.second);
        it = memo.emplace(std::move(key), std::move(plan)).first;
    }
    return it->second;
}

const EnginePlan& solve_engine(const PlanCall& call) {
    using Key = std::pair<PlanInputs, EngineChoice>;
    static std::mutex mutex;
    static std::map<Key, EnginePlan> memo;
    Key key{call.inputs, std::get<EngineRegime>(call.regime).choice};
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = memo.find(key);
    if (it == memo.end()) {
        EngineDraft draft = build_choice(key.first, key.second);
        finalize_engine(draft.plan);
        it = memo.emplace(std::move(key), std::move(draft.plan)).first;
    }
    return it->second;
}

std::vector<uint32_t> plan_hash_fields(const PlanCall& call) {
    switch (call.inputs.path) {
        case ProgramPath::LANES: {
            const auto& regime = std::get<LanesRegime>(call.regime);
            return {0u, regime.streamed ? 1u : 0u, regime.x_pages, regime.l1_bytes_per_core};
        }
        case ProgramPath::NCHW: {
            const auto& regime = std::get<NchwRegime>(call.regime);
            return {1u, regime.resident ? 1u : 0u, regime.prefix_tiles, regime.l1_bytes_per_core};
        }
        case ProgramPath::ENGINE: {
            const auto& regime = std::get<EngineRegime>(call.regime);
            return {
                2u,
                regime.choice.col_chunks,
                regime.choice.banked ? 1u : 0u,
                regime.choice.two_pass_rows,
                regime.l1_bytes_per_core};
        }
    }
    return {};
}

}  // namespace ttnn::operations::aten_group_norm::detail
