// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The aten_softmax planner: the C++ of the generic op's aten_softmax_program_descriptor.py blocking and
// aten_softmax.py's _select_regime, branch for branch and with the same integer arithmetic.

#include "aten_softmax_planner.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>

#include "kernels/aten_softmax_args.hpp"

namespace ttnn::operations::aten_softmax::planner {

namespace detail {

using namespace tt::tt_metal;
namespace cbid = ::aten_softmax::cb;

constexpr uint32_t TILE_H = tt::constants::TILE_HEIGHT;
constexpr uint32_t TILE_W = tt::constants::TILE_WIDTH;
constexpr uint32_t FP32_TILE_BYTES = tt::constants::TILE_HW * sizeof(float);
// A row longer than this many tiles is "long" (aten_softmax.py LONG_ROW_TILES).
constexpr uint32_t LONG_ROW_TILES = 128;
constexpr uint32_t X_DEPTH = 1;           // column family's resident x depth, in blocks
constexpr uint32_t X_DEPTH_PREFETCH = 2;  // last_resident's x depth when a core has several blocks
constexpr uint32_t STATS_TILES_PER_TILE_ROW = 3;
constexpr uint32_t LAST_RESIDENT_STATS_TILES = STATS_TILES_PER_TILE_ROW + 1;
constexpr uint32_t OUT_DEPTH = 2;      // output ring depth, in writer batches
constexpr uint32_t OUT_BATCH_MAX = 8;  // writer batch cap, tiles
constexpr uint32_t READ_BATCH_BYTES = 8 * FP32_TILE_BYTES;
constexpr uint32_t READ_NOCS = 2;
constexpr uint32_t READ_WINDOW_BATCHES = 4;
constexpr uint32_t CHAIN_LANES = 2;
constexpr uint32_t FP32_HALF_SYNC_DEST_TILES = 4;
constexpr uint32_t EXP_BLOCK_LANES = FP32_HALF_SYNC_DEST_TILES - 1;
constexpr uint32_t STREAM_EMIT_CHAIN_SLOTS = 3;
constexpr uint32_t STREAM_X_DEPTH = 2;
constexpr uint32_t STREAM_CHUNK_TILES = 32;
constexpr uint32_t STREAM_BLOCK_BYTES = LONG_ROW_TILES * FP32_TILE_BYTES;
constexpr uint32_t GATHER_MEMBERS_PER_TILE = TILE_H;
constexpr uint32_t EXCHANGE_STATS = 2;
constexpr uint32_t STATS_VECTOR_BYTES = TILE_W * sizeof(float);
constexpr uint32_t STATS_CHUNK_BYTES = STATS_VECTOR_BYTES / 2;
constexpr uint32_t RAGGED_MAX_PIECES = 2;
constexpr uint32_t RAGGED_MAX_GATHER_TILES = 4;
constexpr uint32_t COLUMN_STREAM_STATS_SECOND_LAST = 5;
constexpr uint32_t COLUMN_STREAM_STATS_OUTER = 3;
// SPLIT_MIN_SAVED_TILES: one_row {fp32: 10, bf16: 11}, ragged {10, 10}.
constexpr uint32_t SPLIT_MIN_SAVED_ONE_ROW_FP32 = 10;
constexpr uint32_t SPLIT_MIN_SAVED_ONE_ROW_BF16 = 11;
constexpr uint32_t SPLIT_MIN_SAVED_RAGGED = 10;

uint64_t resident_tile_row_bytes(uint32_t row_tiles, uint32_t x_tile_bytes, uint32_t x_depth, uint32_t stats_tiles) {
    return (static_cast<uint64_t>(row_tiles) * ((x_depth * x_tile_bytes) + FP32_TILE_BYTES)) +
           (static_cast<uint64_t>(stats_tiles) * FP32_TILE_BYTES);
}

const uint64_t RESIDENT_BLOCK_BYTES =
    resident_tile_row_bytes(LONG_ROW_TILES, FP32_TILE_BYTES, X_DEPTH, STATS_TILES_PER_TILE_ROW);
const uint64_t RAGGED_MAX_CORE_TILES = RESIDENT_BLOCK_BYTES / (3 * FP32_TILE_BYTES);

int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) {
        --q;
    }
    return q;
}

uint64_t product(const std::vector<uint32_t>& s, size_t begin, size_t end) {
    uint64_t p = 1;
    for (size_t i = begin; i < end; ++i) {
        p *= s[i];
    }
    return p;
}

uint32_t image_h(const std::vector<uint32_t>& s) { return s.size() > 1 ? s[s.size() - 2] : 1; }

struct Padding {
    uint32_t ht, wt, h_last, w_last;
};

Padding tile_padding(const std::vector<uint32_t>& s) {
    const uint32_t h = image_h(s);
    const uint32_t w = s.back();
    const uint32_t ht = tt::div_up(h, TILE_H);
    const uint32_t wt = tt::div_up(w, TILE_W);
    return {ht, wt, h - ((ht - 1) * TILE_H), w - ((wt - 1) * TILE_W)};
}

uint32_t read_nocs_for(const std::vector<uint32_t>& s, bool waits_for_last_arrival) {
    const Padding p = tile_padding(s);
    return waits_for_last_arrival && p.h_last == TILE_H && p.w_last == TILE_W ? READ_NOCS : 1;
}

uint32_t read_batch_tiles_for(uint32_t x_tile_bytes, uint32_t row_tiles) {
    return std::max(1u, std::min(READ_BATCH_BYTES / x_tile_bytes, row_tiles));
}

uint32_t max_divisor_at_most(uint32_t n, uint32_t cap) {
    for (uint32_t d = std::min(n, cap); d > 0; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

uint32_t emit_block_lanes(SoftmaxMode mode) {
    return FP32_HALF_SYNC_DEST_TILES - (mode == SoftmaxMode::LOG_SOFTMAX ? 2u : 1u);
}

uint32_t stream_emit_lanes(uint32_t emit_slots, uint32_t out_batch_tiles) {
    const uint32_t lanes_fit = std::max(1u, std::min(CHAIN_LANES, FP32_HALF_SYNC_DEST_TILES / emit_slots));
    return std::gcd(lanes_fit, out_batch_tiles);
}

struct Geometry {
    uint32_t total_tile_rows, row_tiles;
};

Geometry last_dim_geometry(const std::vector<uint32_t>& s) {
    const uint64_t batch = s.size() > 2 ? product(s, 0, s.size() - 2) : 1;
    return {static_cast<uint32_t>(batch * tt::div_up(image_h(s), TILE_H)), tt::div_up(s.back(), TILE_W)};
}

struct RowRange {
    CoreCoord core;
    uint32_t start, count;
};

struct TileRowSplit {
    CoreRangeSet all_cores;
    std::vector<RowRange> assignment;
    uint32_t max_per_core;
};

TileRowSplit tile_row_split(const CoreCoord& grid, uint32_t total) {
    const auto [num_cores, all_cores, group_1, group_2, units_1, units_2] =
        split_work_to_cores(grid, total, /*row_wise=*/true);
    TileRowSplit out{all_cores, {}, units_1};
    uint32_t start = 0;
    for (const auto& [group, units] : {std::pair{group_1, units_1}, std::pair{group_2, units_2}}) {
        if (units == 0) {
            continue;
        }
        for (const CoreCoord& core : corerange_to_cores(group, std::nullopt, true)) {
            out.assignment.push_back({core, start, units});
            start += units;
        }
    }
    TT_FATAL(start == total, "aten_softmax: work split covers {} of {} tile rows", start, total);
    return out;
}

// ---- long rows ----

uint32_t long_row_group_size(uint32_t total_tile_rows, uint32_t row_tiles, uint32_t num_cores) {
    return std::max(1u, std::min(row_tiles, num_cores / total_tile_rows));
}

struct RawPiece {
    uint32_t k, seg_start, seg_tiles, position;
};

std::pair<std::vector<std::vector<RawPiece>>, std::vector<uint32_t>> ragged_group_pieces(
    uint32_t rows, uint32_t row_tiles, uint32_t g) {
    const uint32_t total = rows * row_tiles;
    const uint32_t base = total / g;
    const uint32_t extra = total % g;
    std::vector<uint32_t> row_counts(rows, 0);
    std::vector<std::vector<RawPiece>> core_pieces;
    core_pieces.reserve(g);
    uint32_t a = 0;
    for (uint32_t j = 0; j < g; ++j) {
        const uint32_t b = a + base + (j < extra ? 1 : 0);
        std::vector<RawPiece> pieces;
        if (b > a) {
            for (uint32_t k = a / row_tiles; k <= (b - 1) / row_tiles; ++k) {
                const uint32_t lo = std::max(a, k * row_tiles);
                const uint32_t hi = std::min(b, (k + 1) * row_tiles);
                pieces.push_back({k, lo - (k * row_tiles), hi - lo, row_counts[k]});
                ++row_counts[k];
            }
        }
        core_pieces.push_back(std::move(pieces));
        a = b;
    }
    return {std::move(core_pieces), std::move(row_counts)};
}

struct SplitPlan {
    uint32_t rows_per_group, group_size, core_tiles_max;
};

std::optional<SplitPlan> split_plan(
    uint32_t total_tile_rows, uint32_t row_tiles, uint32_t num_cores, uint32_t rows_per_group) {
    if (rows_per_group == 1) {
        const uint32_t g = long_row_group_size(total_tile_rows, row_tiles, num_cores);
        if (g > 1) {
            return SplitPlan{1, g, tt::div_up(row_tiles, g)};
        }
        return std::nullopt;
    }
    if (rows_per_group < 2 || rows_per_group > std::min(total_tile_rows, GATHER_MEMBERS_PER_TILE)) {
        return std::nullopt;
    }
    const uint32_t groups = tt::div_up(total_tile_rows, rows_per_group);
    const uint32_t g = num_cores / groups;
    const uint32_t last_rows = total_tile_rows - ((groups - 1) * rows_per_group);
    if (g <= rows_per_group || last_rows * row_tiles < g) {
        return std::nullopt;
    }
    const auto [core_pieces, row_counts] = ragged_group_pieces(rows_per_group, row_tiles, g);
    uint32_t tiles = 0;
    for (const auto& cp : core_pieces) {
        uint32_t sum = 0;
        for (const auto& pc : cp) {
            sum += pc.seg_tiles;
        }
        tiles = std::max(tiles, sum);
    }
    const uint32_t max_count = *std::max_element(row_counts.begin(), row_counts.end());
    if (tiles >= row_tiles || tiles > RAGGED_MAX_CORE_TILES || max_count > RAGGED_MAX_GATHER_TILES) {
        return std::nullopt;
    }
    return SplitPlan{rows_per_group, g, tiles};
}

std::optional<SplitPlan> short_row_split_plan(
    uint32_t total_tile_rows, uint32_t row_tiles, uint32_t num_cores, uint32_t x_tile_bytes) {
    TT_FATAL(
        x_tile_bytes == FP32_TILE_BYTES || x_tile_bytes == FP32_TILE_BYTES / 2,
        "aten_softmax: no split break-even for an x tile of {} B",
        x_tile_bytes);
    const uint64_t resident_tiles = static_cast<uint64_t>(tt::div_up(total_tile_rows, num_cores)) * row_tiles;
    const uint32_t k_max = std::min(total_tile_rows, GATHER_MEMBERS_PER_TILE);
    for (uint32_t k = 1; k <= k_max; ++k) {
        const auto plan = split_plan(total_tile_rows, row_tiles, num_cores, k);
        if (plan.has_value()) {
            const uint32_t min_saved =
                k == 1 ? (x_tile_bytes == FP32_TILE_BYTES ? SPLIT_MIN_SAVED_ONE_ROW_FP32 : SPLIT_MIN_SAVED_ONE_ROW_BF16)
                       : SPLIT_MIN_SAVED_RAGGED;
            const int64_t saved = static_cast<int64_t>(resident_tiles) - static_cast<int64_t>(plan->core_tiles_max);
            if (saved >= static_cast<int64_t>(min_saved)) {
                return plan;
            }
            return std::nullopt;
        }
    }
    return std::nullopt;
}

Regime last_dim_regime(const std::vector<uint32_t>& s, uint32_t num_cores, uint32_t x_tile_bytes) {
    const Geometry geo = last_dim_geometry(s);
    if (geo.row_tiles <= LONG_ROW_TILES) {
        return short_row_split_plan(geo.total_tile_rows, geo.row_tiles, num_cores, x_tile_bytes).has_value()
                   ? Regime::LAST_SPLIT_ROW
                   : Regime::LAST_RESIDENT;
    }
    const uint32_t g = long_row_group_size(geo.total_tile_rows, geo.row_tiles, num_cores);
    return tt::div_up(geo.row_tiles, g) <= LONG_ROW_TILES ? Regime::LAST_SPLIT_ROW : Regime::LAST_STREAMING;
}

struct Piece {
    uint32_t tile_row = 0, seg_start = 0, seg_tiles = 0, gather_tile = 0, gather_row = 0, pad_tiles = 0,
             landing_row = 0;
};

struct LongCore {
    CoreCoord core;
    uint32_t start_tile_row, core_tile_rows, seg_start, seg_tiles, member_index;
    CoreCoord root;
    std::vector<Piece> pieces;
    uint32_t gather_count = 0;
};

std::pair<std::vector<CoreCoord>, CoreRangeSet> group_cores(const CoreCoord& grid, uint32_t count) {
    std::vector<CoreCoord> cores;
    std::vector<CoreRange> ranges;
    cores.reserve(count);
    ranges.reserve(count);
    for (uint32_t k = 0; k < count; ++k) {
        const CoreCoord c(k % grid.x, k / grid.x);
        cores.push_back(c);
        ranges.emplace_back(c, c);
    }
    return {std::move(cores), CoreRangeSet(ranges).merge_ranges()};
}

// ---- dim_kind / row_length tags (aten_softmax.py INPUT_TAGGERS) ----

enum class DimKind { LAST, SECOND_LAST, OUTER };

DimKind dim_kind(const PlanInputs& in) {
    const auto rank = static_cast<uint32_t>(in.shape.size());
    if (in.dim == rank - 1) {
        return DimKind::LAST;
    }
    if (in.dim + 2 == rank) {
        return DimKind::SECOND_LAST;
    }
    return DimKind::OUTER;
}

bool is_long_row(const PlanInputs& in, DimKind kind) {
    const uint32_t n = in.shape[in.dim];
    const uint32_t tiles = kind == DimKind::OUTER ? n : tt::div_up(n, TILE_W);
    return tiles > LONG_ROW_TILES;
}

Regime select_regime(const PlanInputs& in, uint32_t num_cores) {
    const DimKind kind = dim_kind(in);
    const bool long_row = is_long_row(in, kind);
    if (kind == DimKind::LAST) {
        if (in.regime.has_value()) {
            const Regime r = *in.regime;
            const bool legal = long_row ? (r == Regime::LAST_SPLIT_ROW || r == Regime::LAST_STREAMING)
                                        : (r == Regime::LAST_RESIDENT || r == Regime::LAST_SPLIT_ROW);
            TT_FATAL(legal, "aten_softmax: regime override {} is not legal for this cell", static_cast<uint32_t>(r));
            return r;
        }
        // The short-row split's break-even reads x's tile bytes (ttnn.tile_size(dtype)).
        return last_dim_regime(in.shape, num_cores, in.x_tile_bytes);
    }
    const bool second_last = kind == DimKind::SECOND_LAST;
    const Regime streaming = second_last ? Regime::SECOND_LAST_STREAMING : Regime::OUTER_STREAMING;
    const Regime natural = long_row ? streaming : (second_last ? Regime::SECOND_LAST_RESIDENT : Regime::OUTER_RESIDENT);
    if (in.regime.has_value()) {
        TT_FATAL(
            *in.regime == natural || *in.regime == streaming,
            "aten_softmax: regime override {} is not legal for this cell",
            static_cast<uint32_t>(*in.regime));
        return *in.regime;
    }
    return natural;
}

// ---- plan assembly ----

void add_cb(Plan& p, uint32_t id, CbFormat format, uint32_t page_size, uint32_t num_pages) {
    p.cbs.push_back(CbPlan{.id = id, .format = format, .page_size = page_size, .num_pages = num_pages});
}

void add_pad_cb(Plan& p, const PlanInputs& in) {
    const Padding pad = tile_padding(in.shape);
    if (pad.h_last == TILE_H && pad.w_last == TILE_W) {
        return;
    }
    add_cb(p, cbid::PAD_ZEROS, CbFormat::OUT, in.out_tile_bytes, 1);
}

void finish(Plan& p, const PlanInputs& in) {
    const Padding pad = tile_padding(in.shape);
    p.ht = pad.ht;
    p.wt = pad.wt;
    p.h_last = pad.h_last;
    p.w_last = pad.w_last;
    if (in.x_is_float32) {
        p.fp32_cbs.push_back(cbid::INPUT_TILES);
        p.fp32_cbs.push_back(cbid::INPUT_TAIL);
    }
    uint64_t total = 0;
    for (const CbPlan& cb : p.cbs) {
        total += static_cast<uint64_t>(cb.page_size) * cb.num_pages;
    }
    TT_FATAL(
        total <= in.l1_budget,
        "aten_softmax {}: CBs need {} B of L1, budget {} B",
        static_cast<uint32_t>(p.regime),
        total,
        in.l1_budget);
    p.total_cb_bytes = static_cast<uint32_t>(total);
    p.all_cores = p.all_cores.merge_ranges();
    // max_on_arrival: a resident row of >= 2 read batches folds its max as the batches land.
    p.max_on_arrival = p.block_row_tiles > p.read_batch_tiles;
}

uint64_t last_resident_fixed_bytes(
    const PlanInputs& in, uint32_t tile_bytes, uint32_t out_batch_tiles, uint32_t depth) {
    return in.scaler_tile_bytes + (static_cast<uint64_t>(depth) * out_batch_tiles + 1) * tile_bytes;
}

void plan_last_resident(const PlanInputs& in, const CoreCoord& grid, Plan& p) {
    TT_FATAL(
        !in.group_size.has_value() && !in.chunk_tiles.has_value() && !in.rows_per_group.has_value(),
        "aten_softmax: last_resident has no split knobs");
    const Geometry geo = last_dim_geometry(in.shape);
    TT_FATAL(geo.row_tiles <= LONG_ROW_TILES, "aten_softmax: last_resident needs a short row");
    const uint32_t xtb = in.x_tile_bytes;
    TileRowSplit split = tile_row_split(grid, geo.total_tile_rows);
    const uint32_t core_max = split.max_per_core;
    const uint32_t row_tiles = geo.row_tiles;
    const uint32_t out_batch = max_divisor_at_most(row_tiles, OUT_BATCH_MAX);
    // The generic op sizes this fixed part with x's tile bytes.
    const int64_t budget = static_cast<int64_t>(in.l1_budget) -
                           static_cast<int64_t>(last_resident_fixed_bytes(in, xtb, out_batch, OUT_DEPTH));
    auto rows_fit = [&](uint32_t depth) {
        return floor_div(
            budget, static_cast<int64_t>(resident_tile_row_bytes(row_tiles, xtb, depth, LAST_RESIDENT_STATS_TILES)));
    };
    uint32_t x_depth = 1;
    if (in.x_depth.has_value()) {
        x_depth = *in.x_depth;
    } else if (core_max >= 2 && rows_fit(X_DEPTH_PREFETCH) >= 1) {
        x_depth = X_DEPTH_PREFETCH;
    }
    TT_FATAL(x_depth >= 1, "aten_softmax: x_depth {} must be >= 1", x_depth);
    const int64_t fit = rows_fit(x_depth);
    uint32_t btr = 0;
    if (in.block_tile_rows.has_value()) {
        btr = *in.block_tile_rows;
    } else {
        btr = static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(fit, tt::div_up(core_max, x_depth))));
    }
    TT_FATAL(
        btr >= 1 && static_cast<int64_t>(btr) <= fit,
        "aten_softmax: (x_depth {}, block_tile_rows {}) does not fit ({} rows)",
        x_depth,
        btr,
        fit);
    uint32_t out_depth = OUT_DEPTH;
    if (core_max > btr) {
        const uint32_t whole = btr * row_tiles / out_batch;
        const int64_t room = static_cast<int64_t>(in.l1_budget) -
                             static_cast<int64_t>(last_resident_fixed_bytes(in, xtb, out_batch, whole));
        const uint64_t block_bytes = resident_tile_row_bytes(row_tiles, xtb, x_depth, LAST_RESIDENT_STATS_TILES);
        if (whole > out_depth && room >= static_cast<int64_t>(btr * block_bytes)) {
            out_depth = whole;
        }
    }
    const uint32_t block_tiles = btr * row_tiles;

    p.all_cores = split.all_cores;
    add_cb(p, cbid::INPUT_TILES, CbFormat::X, xtb, x_depth * block_tiles);
    add_cb(p, cbid::REDUCE_SCALER, CbFormat::SCALER, in.scaler_tile_bytes, 1);
    add_cb(p, cbid::ROW_MAX, CbFormat::FLOAT32, FP32_TILE_BYTES, btr);
    add_cb(p, cbid::EXP_TILES, CbFormat::FLOAT32, FP32_TILE_BYTES, block_tiles);
    add_cb(p, cbid::ROW_NORM, CbFormat::FLOAT32, FP32_TILE_BYTES, btr);
    add_cb(p, cbid::OUTPUT_TILES, CbFormat::OUT, in.out_tile_bytes, out_depth * out_batch);
    add_cb(p, cbid::LANE_SUM, CbFormat::FLOAT32, FP32_TILE_BYTES, btr);
    add_cb(p, cbid::LANE_MAX, CbFormat::FLOAT32, FP32_TILE_BYTES, btr);
    add_pad_cb(p, in);
    p.fp32_cbs = {cbid::ROW_MAX, cbid::EXP_TILES, cbid::ROW_NORM, cbid::LANE_SUM, cbid::LANE_MAX};

    const bool multi_block = core_max > btr;
    uint32_t min_rows = UINT32_MAX;
    for (const RowRange& r : split.assignment) {
        min_rows = std::min(min_rows, r.count);
    }
    const bool all_multi_block = min_rows > btr;
    const bool whole_block_ring = out_depth * out_batch >= btr * row_tiles;
    p.exp_sfpi = all_multi_block && !whole_block_ring && in.x_is_float32 && in.mode != SoftmaxMode::LOG_SOFTMAX;
    p.prezero = !multi_block;

    for (const RowRange& r : split.assignment) {
        CoreArgs a{.core = r.core};
        a.reader.assign(::aten_softmax::reader_rt::RESIDENT_COUNT, 0u);
        a.reader[::aten_softmax::reader_rt::START_TILE_ROW] = r.start;
        a.reader[::aten_softmax::reader_rt::CORE_TILE_ROWS] = r.count;
        a.reader[::aten_softmax::reader_rt::SEG_TILES] = row_tiles;
        a.writer.assign(::aten_softmax::writer_rt::RESIDENT_COUNT, 0u);
        a.writer[::aten_softmax::writer_rt::START_TILE_ROW] = r.start;
        a.writer[::aten_softmax::writer_rt::CORE_TILE_ROWS] = r.count;
        a.writer[::aten_softmax::writer_rt::SEG_TILES] = row_tiles;
        a.compute.assign(::aten_softmax::compute_rt::RESIDENT_COUNT, 0u);
        a.compute[::aten_softmax::compute_rt::CORE_TILE_ROWS] = r.count;
        a.compute[::aten_softmax::compute_rt::START_TILE_ROW] = r.start;
        p.cores.push_back(std::move(a));
    }

    p.row_tiles = row_tiles;
    p.block_row_tiles = row_tiles;
    p.block_tile_rows = btr;
    p.group_size = 1;
    p.gather_tiles = 0;
    p.out_batch_tiles = out_batch;
    p.exp_block_lanes = EXP_BLOCK_LANES;
    p.emit_lanes = emit_block_lanes(in.mode);
    p.rows_per_group = 1;
    p.out_ring_tiles = out_depth * out_batch;
    p.read_batch_tiles = read_batch_tiles_for(xtb, row_tiles);
    p.read_window_batches = READ_WINDOW_BATCHES;
    p.read_nocs = read_nocs_for(in.shape, core_max > btr);
}

void plan_last_long(const PlanInputs& in, const CoreCoord& grid, Regime selected, Plan& p) {
    TT_FATAL(
        !in.block_tile_rows.has_value() && !in.x_depth.has_value(),
        "aten_softmax: block_tile_rows / x_depth are last_resident knobs");
    const Geometry geo = last_dim_geometry(in.shape);
    const uint32_t total = geo.total_tile_rows;
    const uint32_t row_tiles = geo.row_tiles;
    const uint32_t num_cores = grid.x * grid.y;
    const uint32_t xtb = in.x_tile_bytes;

    std::optional<SplitPlan> plan;
    if (row_tiles <= LONG_ROW_TILES && !in.group_size.has_value() && !in.rows_per_group.has_value()) {
        plan = short_row_split_plan(total, row_tiles, num_cores, xtb);
    }
    uint32_t g = 0;
    uint32_t k_rows = 0;
    if (plan.has_value()) {
        g = plan->group_size;
        k_rows = plan->rows_per_group;
    } else {
        g = in.group_size.has_value() ? *in.group_size : long_row_group_size(total, row_tiles, num_cores);
        k_rows = in.rows_per_group.has_value() ? *in.rows_per_group : 1;
    }
    TT_FATAL(g >= 1 && g <= num_cores, "aten_softmax: group size {} outside [1, {}]", g, num_cores);
    const bool ragged = k_rows > 1;
    if (ragged) {
        TT_FATAL(k_rows <= GATHER_MEMBERS_PER_TILE && g > k_rows, "aten_softmax: ragged ({}, {})", k_rows, g);
        TT_FATAL(
            static_cast<uint64_t>(tt::div_up(total, k_rows)) * g <= num_cores,
            "aten_softmax: the ragged groups do not fit the grid");
    } else {
        TT_FATAL(g <= row_tiles, "aten_softmax: group size {} outside [1, {}]", g, row_tiles);
        TT_FATAL(
            g == 1 || static_cast<uint64_t>(total) * g <= num_cores,
            "aten_softmax: an exchanging one-row group owns exactly one tile row");
    }

    std::vector<LongCore> assignment;
    CoreRangeSet all_cores;
    uint32_t gather_tiles = 0;
    if (g == 1) {
        TileRowSplit split = tile_row_split(grid, total);
        all_cores = split.all_cores;
        for (const RowRange& r : split.assignment) {
            assignment.push_back(LongCore{r.core, r.start, r.count, 0, row_tiles, 0, r.core, {}, 0});
        }
    } else if (ragged) {
        const uint32_t groups = tt::div_up(total, k_rows);
        auto [cores, set] = group_cores(grid, groups * g);
        all_cores = set;
        std::vector<std::pair<std::vector<std::vector<RawPiece>>, std::vector<uint32_t>>> plans;
        for (uint32_t t = 0; t < groups; ++t) {
            const uint32_t rows = std::min(k_rows, total - (t * k_rows));
            auto gp = ragged_group_pieces(rows, row_tiles, g);
            for (const auto& cp : gp.first) {
                TT_FATAL(
                    !cp.empty() && cp.size() <= RAGGED_MAX_PIECES,
                    "aten_softmax: a ragged core holds {} pieces",
                    cp.size());
            }
            plans.push_back(std::move(gp));
        }
        for (const auto& [cp, rc] : plans) {
            gather_tiles = std::max(gather_tiles, *std::max_element(rc.begin(), rc.end()));
        }
        for (uint32_t t = 0; t < groups; ++t) {
            const auto& [core_pieces, row_counts] = plans[t];
            const uint32_t r0 = t * k_rows;
            const CoreCoord root = cores[(t * g) + g - 1];
            uint32_t gather_count = 0;
            for (const auto& cp : core_pieces) {
                gather_count += cp.size();
            }
            for (uint32_t j = 0; j < g; ++j) {
                std::vector<Piece> pieces;
                for (const RawPiece& rp : core_pieces[j]) {
                    const uint32_t pad = rp.position == row_counts[rp.k] - 1 ? gather_tiles - 1 - rp.position : 0;
                    pieces.push_back(Piece{r0 + rp.k, rp.seg_start, rp.seg_tiles, rp.position, rp.k, pad, rp.k});
                }
                const Piece first = pieces.front();
                assignment.push_back(LongCore{
                    cores[(t * g) + j],
                    first.tile_row,
                    1,
                    first.seg_start,
                    first.seg_tiles,
                    j,
                    root,
                    std::move(pieces),
                    gather_count});
            }
        }
    } else {
        auto [cores, set] = group_cores(grid, total * g);
        all_cores = set;
        const uint32_t base = row_tiles / g;
        const uint32_t extra = row_tiles % g;
        for (uint32_t t = 0; t < total; ++t) {
            const CoreCoord root = cores[(t * g) + g - 1];
            for (uint32_t j = 0; j < g; ++j) {
                const uint32_t seg_start = (j * base) + std::min(j, extra);
                const uint32_t seg = base + (j < extra ? 1 : 0);
                const Piece piece{t, seg_start, seg, j / GATHER_MEMBERS_PER_TILE, j % GATHER_MEMBERS_PER_TILE, 0, 0};
                assignment.push_back(LongCore{cores[(t * g) + j], t, 1, seg_start, seg, j, root, {piece}, g});
            }
        }
        gather_tiles = tt::div_up(g, GATHER_MEMBERS_PER_TILE);
    }

    uint32_t seg_tiles_max = 0;
    uint32_t core_tiles_max = 0;
    uint32_t max_pieces = 0;
    uint32_t tail_tiles_max = 0;
    for (const LongCore& c : assignment) {
        if (c.pieces.empty()) {
            seg_tiles_max = std::max(seg_tiles_max, c.seg_tiles);
            core_tiles_max = std::max(core_tiles_max, c.seg_tiles * c.core_tile_rows);
            max_pieces = std::max(max_pieces, 1u);
            continue;
        }
        uint32_t sum = 0;
        for (const Piece& pc : c.pieces) {
            seg_tiles_max = std::max(seg_tiles_max, pc.seg_tiles);
            sum += pc.seg_tiles;
        }
        core_tiles_max = std::max(core_tiles_max, sum);
        max_pieces = std::max(max_pieces, static_cast<uint32_t>(c.pieces.size()));
        if (c.pieces.size() > 1) {
            tail_tiles_max = std::max(tail_tiles_max, c.pieces[1].seg_tiles);
        }
    }

    // _select_regime always passes a regime, so last_long_blocking's natural fallback is never taken.
    const Regime regime = selected;
    TT_FATAL(
        regime == Regime::LAST_STREAMING || seg_tiles_max <= LONG_ROW_TILES,
        "aten_softmax: a resident segment must fit");
    TT_FATAL(regime == Regime::LAST_SPLIT_ROW || !ragged, "aten_softmax: a ragged split is resident");
    TT_FATAL(regime == Regime::LAST_STREAMING || g > 1, "aten_softmax: last_split_row exchanges: G > 1");

    const bool streamed = regime == Regime::LAST_STREAMING;
    uint32_t chunk = 0;
    uint32_t x_depth_chunks = 1;
    if (streamed) {
        const uint32_t cap = STREAM_BLOCK_BYTES / (STREAM_X_DEPTH * xtb);
        chunk = std::min({seg_tiles_max, in.chunk_tiles.has_value() ? *in.chunk_tiles : STREAM_CHUNK_TILES, cap});
        x_depth_chunks = STREAM_X_DEPTH;
    } else {
        TT_FATAL(!in.chunk_tiles.has_value(), "aten_softmax: a resident segment is one block");
        chunk = seg_tiles_max;
    }
    TT_FATAL(chunk >= 1, "aten_softmax: chunk_tiles must be >= 1");

    const uint32_t out_batch =
        g == 1 ? max_divisor_at_most(row_tiles, OUT_BATCH_MAX) : std::min(OUT_BATCH_MAX, seg_tiles_max);
    const uint32_t emit_lanes =
        streamed ? std::gcd(stream_emit_lanes(STREAM_EMIT_CHAIN_SLOTS, out_batch), chunk) : emit_block_lanes(in.mode);

    // CBs (last_long_cbs).
    p.all_cores = all_cores;
    const uint32_t exp_pages = streamed ? 1 : core_tiles_max;
    add_cb(p, cbid::INPUT_TILES, CbFormat::X, xtb, x_depth_chunks * chunk);
    add_cb(p, cbid::REDUCE_SCALER, CbFormat::SCALER, in.scaler_tile_bytes, 1);
    add_cb(p, cbid::ROW_MAX, CbFormat::FLOAT32, FP32_TILE_BYTES, 1);
    add_cb(p, cbid::EXP_TILES, CbFormat::FLOAT32, FP32_TILE_BYTES, exp_pages);
    add_cb(p, cbid::ROW_NORM, CbFormat::FLOAT32, FP32_TILE_BYTES, 1);
    add_cb(p, cbid::OUTPUT_TILES, CbFormat::OUT, in.out_tile_bytes, OUT_DEPTH * out_batch);
    add_cb(p, cbid::LANE_SUM, CbFormat::FLOAT32, FP32_TILE_BYTES, 1);
    add_cb(p, cbid::LANE_MAX, CbFormat::FLOAT32, FP32_TILE_BYTES, 1);
    p.fp32_cbs = {cbid::ROW_MAX, cbid::EXP_TILES, cbid::ROW_NORM, cbid::LANE_SUM, cbid::LANE_MAX};
    if (g > 1) {
        const uint32_t stage_bytes = (max_pieces * EXCHANGE_STATS * STATS_VECTOR_BYTES) + (2 * STATS_CHUNK_BYTES);
        add_cb(p, cbid::STATS_LOCAL, CbFormat::FLOAT32, FP32_TILE_BYTES, EXCHANGE_STATS);
        add_cb(p, cbid::GATHER_MAX, CbFormat::FLOAT32, FP32_TILE_BYTES, gather_tiles);
        add_cb(p, cbid::GATHER_SUM, CbFormat::FLOAT32, FP32_TILE_BYTES, gather_tiles);
        add_cb(p, cbid::STATS_GLOBAL_OUT, CbFormat::FLOAT32, FP32_TILE_BYTES, EXCHANGE_STATS);
        add_cb(p, cbid::GLOBAL_MAX, CbFormat::FLOAT32, FP32_TILE_BYTES, max_pieces);
        add_cb(p, cbid::GLOBAL_NORM, CbFormat::FLOAT32, FP32_TILE_BYTES, max_pieces);
        add_cb(p, cbid::STATS_LANDING, CbFormat::FLOAT32, EXCHANGE_STATS * FP32_TILE_BYTES, 1);
        add_cb(p, cbid::STATS_STAGE, CbFormat::FLOAT32, stage_bytes, 1);
        p.fp32_cbs.insert(p.fp32_cbs.end(), {cbid::GATHER_MAX, cbid::GATHER_SUM, cbid::GLOBAL_MAX, cbid::GLOBAL_NORM});
    }
    if (max_pieces > 1) {
        add_cb(p, cbid::INPUT_TAIL, CbFormat::X, xtb, tail_tiles_max);
        add_cb(p, cbid::ROW_MAX_TAIL, CbFormat::FLOAT32, FP32_TILE_BYTES, 1);
        p.fp32_cbs.push_back(cbid::ROW_MAX_TAIL);
    }
    add_pad_cb(p, in);

    // Per-core runtime args (the factory replaces slot 0 and the writer's ROOT_X / ROOT_Y).
    const bool exchange = g > 1;
    namespace rrt = ::aten_softmax::reader_rt;
    namespace wrt = ::aten_softmax::writer_rt;
    namespace crt = ::aten_softmax::compute_rt;
    for (const LongCore& c : assignment) {
        const uint32_t is_root = exchange && c.member_index == g - 1 ? 1 : 0;
        const Piece p0 = !c.pieces.empty() ? c.pieces[0] : Piece{};
        const Piece p1 = c.pieces.size() > 1 ? c.pieces[1] : Piece{};
        CoreArgs a{.core = c.core, .root = c.root};
        a.reader.assign(rrt::COUNT, 0u);
        a.reader[rrt::START_TILE_ROW] = c.start_tile_row;
        a.reader[rrt::CORE_TILE_ROWS] = c.core_tile_rows;
        a.reader[rrt::SEG_START] = c.seg_start;
        a.reader[rrt::SEG_TILES] = c.seg_tiles;
        a.reader[rrt::IS_ROOT] = is_root;
        a.reader[rrt::GATHER_COUNT] = c.gather_count;
        a.reader[rrt::LANDING_ROW] = p0.landing_row;
        a.reader[rrt::TAIL_TILE_ROW] = p1.tile_row;
        a.reader[rrt::TAIL_SEG_START] = p1.seg_start;
        a.reader[rrt::TAIL_TILES] = p1.seg_tiles;
        a.reader[rrt::TAIL_LANDING_ROW] = p1.landing_row;
        a.writer.assign(wrt::COUNT, 0u);
        a.writer[wrt::START_TILE_ROW] = c.start_tile_row;
        a.writer[wrt::CORE_TILE_ROWS] = c.core_tile_rows;
        a.writer[wrt::SEG_START] = c.seg_start;
        a.writer[wrt::SEG_TILES] = c.seg_tiles;
        a.writer[wrt::GATHER_TILE] = p0.gather_tile;
        a.writer[wrt::GATHER_ROW] = p0.gather_row;
        a.writer[wrt::PAD_TILES] = p0.pad_tiles;
        a.writer[wrt::TAIL_TILE_ROW] = p1.tile_row;
        a.writer[wrt::TAIL_SEG_START] = p1.seg_start;
        a.writer[wrt::TAIL_TILES] = p1.seg_tiles;
        a.writer[wrt::TAIL_GATHER_TILE] = p1.gather_tile;
        a.writer[wrt::TAIL_GATHER_ROW] = p1.gather_row;
        a.writer[wrt::TAIL_PAD_TILES] = p1.pad_tiles;
        a.compute.assign(crt::COUNT, 0u);
        a.compute[crt::CORE_TILE_ROWS] = c.core_tile_rows;
        a.compute[crt::SEG_TILES] = c.seg_tiles;
        a.compute[crt::IS_ROOT] = is_root;
        a.compute[crt::TAIL_TILES] = p1.seg_tiles;
        a.compute[crt::START_TILE_ROW] = c.start_tile_row;
        a.compute[crt::TAIL_TILE_ROW] = p1.tile_row;
        p.cores.push_back(std::move(a));
    }

    p.regime = regime;
    p.row_tiles = row_tiles;
    p.block_row_tiles = chunk;
    p.block_tile_rows = 1;
    p.group_size = g;
    p.gather_tiles = gather_tiles;
    p.out_batch_tiles = out_batch;
    p.exp_block_lanes = EXP_BLOCK_LANES;
    p.emit_lanes = emit_lanes;
    p.rows_per_group = k_rows;
    p.out_ring_tiles = OUT_DEPTH * out_batch;
    p.read_batch_tiles = streamed ? chunk : read_batch_tiles_for(xtb, chunk);
    p.read_window_batches = READ_WINDOW_BATCHES;
    p.read_nocs = read_nocs_for(in.shape, !streamed && g > 1 && k_rows == 1);
    p.prezero = !streamed;  // last_streaming is a pre-zero carve-out
    p.exp_sfpi = false;
}

void plan_columns(const PlanInputs& in, const CoreCoord& grid, Regime regime, Plan& p) {
    TT_FATAL(
        !in.group_size.has_value() && !in.rows_per_group.has_value(),
        "aten_softmax: the column family has no row split");
    TT_FATAL(
        !in.block_tile_rows.has_value() && !in.x_depth.has_value(),
        "aten_softmax: block_tile_rows / x_depth are last_resident knobs");
    const auto& s = in.shape;
    const auto rank = static_cast<uint32_t>(s.size());
    TT_FATAL(rank >= 2 && in.dim <= rank - 2, "aten_softmax: the column family needs dim below the last");
    const uint32_t ht = tt::div_up(s[rank - 2], TILE_H);
    const uint32_t wt = tt::div_up(s[rank - 1], TILE_W);
    const bool second_last = in.dim == rank - 2;
    uint64_t batches = 0;
    uint32_t line_tiles = 0;
    uint64_t lines_per_batch = 0;
    if (second_last) {
        batches = product(s, 0, rank - 2);
        line_tiles = ht;
        lines_per_batch = wt;
    } else {
        batches = product(s, 0, in.dim);
        line_tiles = s[in.dim];
        lines_per_batch = product(s, in.dim + 1, rank - 2) * ht * wt;
    }
    const auto total_lines = static_cast<uint32_t>(batches * lines_per_batch);
    const auto lpb = static_cast<uint32_t>(lines_per_batch);
    const uint32_t elem_page_stride = lpb;
    const uint32_t batch_page_stride = line_tiles * lpb;

    const bool streamed = regime == Regime::SECOND_LAST_STREAMING || regime == Regime::OUTER_STREAMING;
    TT_FATAL(streamed || line_tiles <= LONG_ROW_TILES, "aten_softmax: a resident line must fit (row_length short)");

    TileRowSplit split = tile_row_split(grid, total_lines);
    const uint32_t xtb = in.x_tile_bytes;
    uint32_t chunk = 0;
    uint64_t budget = 0;
    uint32_t x_depth = 0;
    uint64_t line_bytes = 0;
    if (streamed) {
        const uint32_t cap = STREAM_BLOCK_BYTES / (STREAM_X_DEPTH * xtb);
        chunk = std::min({line_tiles, in.chunk_tiles.has_value() ? *in.chunk_tiles : STREAM_CHUNK_TILES, cap});
        budget = STREAM_BLOCK_BYTES;
        x_depth = STREAM_X_DEPTH;
        const uint32_t stats = second_last ? COLUMN_STREAM_STATS_SECOND_LAST : COLUMN_STREAM_STATS_OUTER;
        line_bytes =
            (static_cast<uint64_t>(STREAM_X_DEPTH) * chunk * xtb) + (static_cast<uint64_t>(stats) * FP32_TILE_BYTES);
    } else {
        TT_FATAL(!in.chunk_tiles.has_value(), "aten_softmax: a resident line is one block");
        chunk = line_tiles;
        budget = RESIDENT_BLOCK_BYTES;
        x_depth = X_DEPTH;
        line_bytes = resident_tile_row_bytes(chunk, xtb, X_DEPTH, STATS_TILES_PER_TILE_ROW);
    }
    TT_FATAL(chunk >= 1, "aten_softmax: chunk_tiles must be >= 1");
    const auto fit =
        static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(split.max_per_core, budget / line_bytes)));
    const uint32_t block_lines = in.block_lines.has_value() ? *in.block_lines : fit;
    TT_FATAL(block_lines >= 1 && block_lines <= fit, "aten_softmax: block_lines {} outside [1, {}]", block_lines, fit);

    const uint32_t out_batch = max_divisor_at_most(std::gcd(chunk, line_tiles), OUT_BATCH_MAX);
    const uint32_t emit_lanes =
        streamed ? stream_emit_lanes(STREAM_EMIT_CHAIN_SLOTS, out_batch) : emit_block_lanes(in.mode);

    // CBs (column_cbs).
    p.all_cores = split.all_cores;
    add_cb(p, cbid::INPUT_TILES, CbFormat::X, xtb, x_depth * chunk * block_lines);
    add_cb(p, cbid::REDUCE_SCALER, CbFormat::SCALER, in.scaler_tile_bytes, 1);
    add_cb(p, cbid::ROW_NORM, CbFormat::FLOAT32, FP32_TILE_BYTES, block_lines);
    add_cb(p, cbid::OUTPUT_TILES, CbFormat::OUT, in.out_tile_bytes, OUT_DEPTH * out_batch);
    add_cb(p, cbid::LANE_SUM, CbFormat::FLOAT32, FP32_TILE_BYTES, block_lines);
    p.fp32_cbs = {cbid::ROW_NORM, cbid::LANE_SUM};
    if (!streamed) {
        add_cb(p, cbid::ROW_MAX, CbFormat::FLOAT32, FP32_TILE_BYTES, block_lines);
        add_cb(p, cbid::EXP_TILES, CbFormat::FLOAT32, FP32_TILE_BYTES, block_lines * chunk);
        p.fp32_cbs.insert(p.fp32_cbs.end(), {cbid::ROW_MAX, cbid::EXP_TILES});
    } else {
        add_cb(p, cbid::LANE_MAX, CbFormat::FLOAT32, FP32_TILE_BYTES, block_lines);
        p.fp32_cbs.push_back(cbid::LANE_MAX);
        if (second_last) {
            add_cb(p, cbid::ROW_MAX, CbFormat::FLOAT32, FP32_TILE_BYTES, block_lines);
            add_cb(p, cbid::EXP_TILES, CbFormat::FLOAT32, FP32_TILE_BYTES, block_lines);
            p.fp32_cbs.insert(p.fp32_cbs.end(), {cbid::ROW_MAX, cbid::EXP_TILES});
        }
    }
    add_pad_cb(p, in);

    namespace rcol = ::aten_softmax::reader_col_rt;
    namespace wcol = ::aten_softmax::writer_col_rt;
    namespace ccol = ::aten_softmax::compute_col_rt;
    for (const RowRange& r : split.assignment) {
        CoreArgs a{.core = r.core};
        a.reader.assign(rcol::COUNT, 0u);
        a.reader[rcol::START_LINE] = r.start;
        a.reader[rcol::CORE_LINES] = r.count;
        a.reader[rcol::LINES_PER_BATCH] = lpb;
        a.reader[rcol::ELEM_PAGE_STRIDE] = elem_page_stride;
        a.reader[rcol::BATCH_PAGE_STRIDE] = batch_page_stride;
        a.writer.assign(wcol::COUNT, 0u);
        a.writer[wcol::START_LINE] = r.start;
        a.writer[wcol::CORE_LINES] = r.count;
        a.writer[wcol::LINES_PER_BATCH] = lpb;
        a.writer[wcol::ELEM_PAGE_STRIDE] = elem_page_stride;
        a.writer[wcol::BATCH_PAGE_STRIDE] = batch_page_stride;
        a.compute.assign(ccol::COUNT, 0u);
        a.compute[ccol::CORE_LINES] = r.count;
        p.cores.push_back(std::move(a));
    }

    p.regime = regime;
    p.row_tiles = line_tiles;
    p.block_row_tiles = chunk;
    p.block_tile_rows = block_lines;
    p.group_size = 1;
    p.gather_tiles = 0;
    p.out_batch_tiles = out_batch;
    p.exp_block_lanes = EXP_BLOCK_LANES;
    p.emit_lanes = emit_lanes;
    p.rows_per_group = 1;
    p.out_ring_tiles = OUT_DEPTH * out_batch;
    p.read_batch_tiles = chunk;  // no batched resident reads: one push per chunk
    p.read_window_batches = READ_WINDOW_BATCHES;
    p.read_nocs = 1;
    p.prezero = regime != Regime::SECOND_LAST_RESIDENT;  // second_last_resident is a pre-zero carve-out
    p.exp_sfpi = false;
}

Plan solve(const PlanInputs& in) {
    TT_FATAL(!in.shape.empty(), "aten_softmax: x must have rank >= 1");
    TT_FATAL(in.dim < in.shape.size(), "aten_softmax: dim {} out of range", in.dim);
    const CoreCoord grid(in.grid_x, in.grid_y);
    const uint32_t num_cores = in.grid_x * in.grid_y;
    const Regime regime = select_regime(in, num_cores);
    Plan p;
    p.regime = regime;
    switch (regime) {
        case Regime::LAST_RESIDENT:
            TT_FATAL(!in.block_lines.has_value(), "aten_softmax: dim_kind last derives its block from the tile rows");
            plan_last_resident(in, grid, p);
            break;
        case Regime::LAST_SPLIT_ROW:
        case Regime::LAST_STREAMING:
            TT_FATAL(!in.block_lines.has_value(), "aten_softmax: dim_kind last derives its block from the tile rows");
            plan_last_long(in, grid, regime, p);
            break;
        default: plan_columns(in, grid, regime, p); break;
    }
    finish(p, in);
    return p;
}

void hash_combine(size_t& seed, size_t v) { seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2); }

template <typename T>
void hash_opt(size_t& seed, const std::optional<T>& v) {
    hash_combine(seed, v.has_value() ? 1 : 0);
    if (v.has_value()) {
        hash_combine(seed, std::hash<uint32_t>{}(static_cast<uint32_t>(*v)));
    }
}

struct PlanInputsHash {
    size_t operator()(const PlanInputs& in) const {
        size_t seed = in.shape.size();
        for (const uint32_t d : in.shape) {
            hash_combine(seed, d);
        }
        for (const uint32_t v :
             {in.dim,
              static_cast<uint32_t>(in.mode),
              static_cast<uint32_t>(in.x_is_float32),
              in.x_tile_bytes,
              in.out_tile_bytes,
              in.scaler_tile_bytes,
              in.grid_x,
              in.grid_y,
              in.l1_budget}) {
            hash_combine(seed, v);
        }
        hash_opt(seed, in.regime);
        hash_opt(seed, in.group_size);
        hash_opt(seed, in.chunk_tiles);
        hash_opt(seed, in.block_lines);
        hash_opt(seed, in.rows_per_group);
        hash_opt(seed, in.block_tile_rows);
        hash_opt(seed, in.x_depth);
        return seed;
    }
};

}  // namespace detail

const Plan& solve_plan(const PlanInputs& inputs) {
    static std::mutex mutex;
    static std::unordered_map<PlanInputs, std::unique_ptr<Plan>, detail::PlanInputsHash> memo;
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = memo.find(inputs);
    if (it != memo.end()) {
        return *it->second;
    }
    // A TT_FATAL in the solve leaves no entry: the next call solves again.
    auto plan = std::make_unique<Plan>(detail::solve(inputs));
    return *memo.emplace(inputs, std::move(plan)).first->second;
}

}  // namespace ttnn::operations::aten_softmax::planner
