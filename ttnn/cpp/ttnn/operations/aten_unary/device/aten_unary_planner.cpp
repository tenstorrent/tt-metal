// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_unary_planner.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>

#include "kernels/aten_unary_args.hpp"

namespace ttnn::operations::aten_unary::detail {

namespace {

using tt::constants::FACE_HEIGHT;
using tt::constants::TILE_HEIGHT;
using tt::constants::TILE_WIDTH;

// Blocking knobs of the Python planner (aten_unary_program_descriptor.py); the ones the source only ever set to a
// single value are folded into the code below (BANK_STAGGER, EMPTY_FACES_FROM_ZERO_PAGE, SUB_TILE_UNITS,
// SFPU_TILE_SCOPE, SFPU_ROW_SCOPE, COLUMN_TAIL_STAGING, HEAVY_CORES_BOTTOM_WEST, DM_HEAVY_CORES_WEST on;
// GRID_SYNC_CORES, EMPTY_FACES_BY_READER off).
constexpr uint32_t kMaxBlockTiles = 8;             // units per block (overlap lamp)
constexpr uint32_t kBufferDepth = 2;               // blocks in flight per streaming CB
constexpr uint32_t kReadReleaseTiles = 1;          // units per reader push
constexpr uint32_t kReadLeadTiles = 1;             // compute-heavy read lead, units
constexpr uint32_t kReadWindowTiles = 2;           // compute-heavy read window, units
constexpr uint32_t kColumnTailStagingMaxCols = 2;  // staging only for last tile-columns this narrow
constexpr uint32_t kSfpuIterationsPerFace = 8;
constexpr uint32_t kSfpuRowsPerIterationPair = 4;
constexpr uint32_t kRowScopedTileUnitsMaxIterations = 4;

bool planner_is_dm_bound(AtenUnaryOp op) {
    return op == AtenUnaryOp::NEG || op == AtenUnaryOp::ABS || op == AtenUnaryOp::RELU || op == AtenUnaryOp::SQUARE;
}

uint32_t planner_vector_mode(const TileGeometry& g) {
    const bool top = g.row_tiles == 1 && g.last_row_valid <= FACE_HEIGHT;
    const bool left = g.col_tiles == 1 && g.last_col_valid <= FACE_HEIGHT;
    if (top && left) {
        return ::aten_unary::vector_mode::FACE0;
    }
    if (top) {
        return ::aten_unary::vector_mode::R;
    }
    if (left) {
        return ::aten_unary::vector_mode::C;
    }
    return ::aten_unary::vector_mode::RC;
}

uint32_t planner_row_iterations(uint32_t mode, uint32_t row_tiles, uint32_t last_row_valid) {
    if (row_tiles != 1 || last_row_valid > FACE_HEIGHT) {
        return kSfpuIterationsPerFace;
    }
    if (mode != ::aten_unary::vector_mode::R && mode != ::aten_unary::vector_mode::FACE0) {
        return kSfpuIterationsPerFace;
    }
    return 2 * tt::div_up(last_row_valid, kSfpuRowsPerIterationPair);
}

// _unit_extent: (valid rows, valid columns) of unit `sub` of a tile with rows x cols valid.
std::array<int64_t, 2> planner_unit_extent(uint32_t shift, uint32_t sub, int64_t rows, int64_t cols) {
    const int64_t unit_rows = shift == 0 ? TILE_HEIGHT : FACE_HEIGHT;
    const int64_t unit_cols = shift == 2 ? FACE_HEIGHT : TILE_WIDTH;
    const int64_t row0 = FACE_HEIGHT * (shift == 1 ? sub : (shift == 2 ? (sub >> 1) : 0));
    const int64_t col0 = shift == 2 ? FACE_HEIGHT * (sub & 1) : 0;
    return {
        std::min(std::max<int64_t>(rows - row0, 0), unit_rows), std::min(std::max<int64_t>(cols - col0, 0), unit_cols)};
}

// _tile_subs: the units of a tile holding logical data, in order.
std::vector<uint32_t> planner_tile_subs(uint32_t shift, uint32_t rows, uint32_t cols) {
    std::vector<uint32_t> subs;
    for (uint32_t sub = 0; sub < (1u << shift); ++sub) {
        const auto [r, c] = planner_unit_extent(shift, sub, rows, cols);
        if (r > 0 && c > 0) {
            subs.push_back(sub);
        }
    }
    return subs;
}

// UnitAxis: the folded unit axis of an edge_tile_stream tensor, empty units dropped (closed form).
struct PlannerUnitAxis {
    uint32_t ht = 0, wt = 0, rl = 0, cl = 0;
    // subs[(rows == TILE ? 0 : 1)][(cols == TILE ? 0 : 1)]
    std::array<std::array<std::vector<uint32_t>, 2>, 2> subs;
    uint64_t images = 0, units_full_row = 0, units_per_image = 0, units = 0;

    PlannerUnitAxis(uint32_t shift, const TileGeometry& g) :
        ht(g.row_tiles), wt(g.col_tiles), rl(g.last_row_valid), cl(g.last_col_valid) {
        for (int ri = 0; ri < 2; ++ri) {
            for (int ci = 0; ci < 2; ++ci) {
                subs[ri][ci] = planner_tile_subs(shift, ri == 0 ? TILE_HEIGHT : rl, ci == 0 ? TILE_WIDTH : cl);
            }
        }
        if (g.tensor_tiles == 0) {
            return;  // images = 0: every count is 0 (the Python's products with 0)
        }
        images = g.tensor_tiles / (static_cast<uint64_t>(ht) * wt);
        units_full_row = row_units(0);
        units_per_image = (static_cast<uint64_t>(ht) - 1) * units_full_row + row_units(1);
        units = images * units_per_image;
    }

    const std::vector<uint32_t>& subs_of(uint32_t rows, uint32_t cols) const {
        // A last row / column with TILE valid is the full class (the Python's set dedups it).
        return subs[rows == TILE_HEIGHT ? 0 : 1][cols == TILE_WIDTH ? 0 : 1];
    }

    uint64_t row_units(int ri) const {
        const uint32_t rows = ri == 0 ? TILE_HEIGHT : rl;
        return ((static_cast<uint64_t>(wt) - 1) * subs_of(rows, TILE_WIDTH).size()) + subs_of(rows, cl).size();
    }

    // (tile page, sub, tile_row, tile_col) of the unit index `unit`.
    std::array<uint32_t, 4> locate(uint64_t unit) const {
        const uint64_t image = unit / units_per_image;
        uint64_t rem = unit % units_per_image;
        const uint64_t full_rows_units = (static_cast<uint64_t>(ht) - 1) * units_full_row;
        uint64_t row = 0;
        uint32_t rows = 0;
        if (rem < full_rows_units) {
            row = rem / units_full_row;
            rem = rem % units_full_row;
            rows = TILE_HEIGHT;
        } else {
            row = ht - 1;
            rem -= full_rows_units;
            rows = rl;
        }
        const uint64_t per_full_col = subs_of(rows, TILE_WIDTH).size();
        uint64_t col = 0;
        uint64_t k = 0;
        uint32_t cols = 0;
        if (rem < (static_cast<uint64_t>(wt) - 1) * per_full_col) {
            col = rem / per_full_col;
            k = rem % per_full_col;
            cols = TILE_WIDTH;
        } else {
            col = wt - 1;
            k = rem - ((static_cast<uint64_t>(wt) - 1) * per_full_col);
            cols = cl;
        }
        const uint64_t tile = ((image * ht + row) * wt) + col;
        return {
            static_cast<uint32_t>(tile),
            subs_of(rows, cols).at(k),
            static_cast<uint32_t>(row),
            static_cast<uint32_t>(col)};
    }
};

uint32_t planner_unit_shift(AtenUnaryOp op, const TileGeometry& g, const CoreCoord& grid) {
    const bool has_edge = g.has_edge_tiles();
    if (planner_is_dm_bound(op) || g.tensor_tiles == 0) {
        return 0;
    }
    const uint64_t grid_cores = static_cast<uint64_t>(grid.x) * grid.y;
    const uint64_t t = g.tensor_tiles;
    const bool quarters_lower_load = tt::div_up(4 * t, grid_cores) < 2 * tt::div_up(2 * t, grid_cores);
    const uint32_t shift = (quarters_lower_load && op != AtenUnaryOp::RECIPROCAL) ? 2 : 1;
    if (has_edge && PlannerUnitAxis(shift, g).units == g.tensor_tiles) {
        return 0;
    }
    const uint32_t row_iterations = planner_row_iterations(::aten_unary::vector_mode::R, g.row_tiles, g.last_row_valid);
    if (has_edge && row_iterations <= kRowScopedTileUnitsMaxIterations) {
        return 0;
    }
    return shift;
}

}  // namespace

bool TileGeometry::has_edge_tiles() const { return last_row_valid < TILE_HEIGHT || last_col_valid < TILE_WIDTH; }

TileGeometry tile_geometry(const ttnn::Shape& logical_shape) {
    const size_t rank = logical_shape.rank();
    const uint64_t h = rank >= 2 ? logical_shape[-2] : 1;
    const uint64_t w = rank >= 1 ? logical_shape[-1] : 1;
    uint64_t images = 1;
    for (size_t i = 0; i + 2 < rank; ++i) {
        images *= logical_shape[static_cast<int32_t>(i)];
    }
    TileGeometry g;
    g.row_tiles = h > 0 ? static_cast<uint32_t>(tt::div_up(h, uint64_t{TILE_HEIGHT})) : 0;
    g.col_tiles = w > 0 ? static_cast<uint32_t>(tt::div_up(w, uint64_t{TILE_WIDTH})) : 0;
    const uint64_t tiles = images * g.row_tiles * g.col_tiles;
    TT_FATAL(tiles <= UINT32_MAX, "aten_unary: {} tiles exceed the 32-bit tile index", tiles);
    g.tensor_tiles = static_cast<uint32_t>(tiles);
    g.last_row_valid = h > 0 ? static_cast<uint32_t>(h - (uint64_t{TILE_HEIGHT} * (g.row_tiles - 1))) : TILE_HEIGHT;
    g.last_col_valid = w > 0 ? static_cast<uint32_t>(w - (uint64_t{TILE_WIDTH} * (g.col_tiles - 1))) : TILE_WIDTH;
    return g;
}

AtenUnaryPlan solve_plan(AtenUnaryOp op, const ttnn::Shape& logical_shape, const CoreCoord& grid) {
    AtenUnaryPlan plan;
    const TileGeometry& g = plan.geometry = tile_geometry(logical_shape);
    plan.has_edge_tiles = g.has_edge_tiles();

    // SFPU scope + the dataflow-order levers' gate (R6).
    const bool dm_bound = planner_is_dm_bound(op);
    uint32_t mode = planner_vector_mode(g);
    const bool sfpu_pass_shrunk = !dm_bound && mode != ::aten_unary::vector_mode::RC;
    plan.compute_heavy = !dm_bound && !sfpu_pass_shrunk;

    // Work unit.
    plan.unit_shift = planner_unit_shift(op, g, grid);
    std::optional<PlannerUnitAxis> unit_axis;
    if (plan.has_edge_tiles) {
        unit_axis.emplace(plan.unit_shift, g);
        plan.tensor_units = static_cast<uint32_t>(unit_axis->units);
    } else {
        plan.tensor_units = g.tensor_tiles << plan.unit_shift;
    }
    const bool left_faces_only = g.col_tiles == 1 && g.last_col_valid <= FACE_HEIGHT;
    if (plan.unit_shift == 1) {
        mode =
            (plan.has_edge_tiles && left_faces_only) ? ::aten_unary::vector_mode::FACE0 : ::aten_unary::vector_mode::R;
    } else if (plan.unit_shift == 2) {
        mode = ::aten_unary::vector_mode::FACE0;
    }
    plan.sfpu_vector_mode = mode;
    plan.sfpu_row_iterations = planner_row_iterations(mode, g.row_tiles, g.last_row_valid);

    // Work distribution.
    uint32_t units_per_core_group_1 = 0;
    std::vector<std::pair<CoreCoord, uint32_t>> assignment;  // (core, units)
    if (plan.tensor_units == 0) {
        const CoreCoord core(0, 0);
        assignment.emplace_back(core, 0);
        plan.all_cores = CoreRangeSet(CoreRange(core, core));
    } else {
        const uint32_t grid_cores = grid.x * grid.y;
        const auto [num_cores, all_cores, group_1, group_2, units_1, units_2] = tt::tt_metal::split_work_to_cores(
            tt::tt_metal::num_cores_to_corerangeset(grid_cores, grid, true), plan.tensor_units, true);
        plan.all_cores = all_cores;
        units_per_core_group_1 = units_1;
        auto cores = tt::tt_metal::corerange_to_cores(all_cores, std::nullopt, true);
        if (plan.compute_heavy) {
            const auto key = [&](const CoreCoord& c) {
                return (static_cast<int64_t>(grid.y) - 1 - static_cast<int64_t>(c.y)) + static_cast<int64_t>(c.x);
            };
            std::stable_sort(
                cores.begin(), cores.end(), [&](const CoreCoord& a, const CoreCoord& b) { return key(a) < key(b); });
        } else if (dm_bound) {
            std::stable_sort(
                cores.begin(), cores.end(), [](const CoreCoord& a, const CoreCoord& b) { return a.x < b.x; });
        }
        const size_t heavy_cores = tt::tt_metal::corerange_to_cores(group_1, std::nullopt, true).size();
        assignment.reserve(cores.size());
        for (size_t i = 0; i < cores.size(); ++i) {
            assignment.emplace_back(cores[i], i < heavy_cores ? units_1 : units_2);
        }
    }

    // Blocking knobs.
    plan.block_tiles = std::max<uint32_t>(1, std::min(units_per_core_group_1, kMaxBlockTiles));
    const uint32_t cb_depth =
        std::min(kBufferDepth, std::max<uint32_t>(1, tt::div_up(units_per_core_group_1, plan.block_tiles)));
    plan.cb_pages = cb_depth * plan.block_tiles;
    plan.release_tiles = std::max<uint32_t>(1, std::min(kReadReleaseTiles, plan.block_tiles));
    plan.lead_tiles =
        plan.compute_heavy
            ? std::min(tt::div_up(kReadLeadTiles, plan.release_tiles) * plan.release_tiles, plan.block_tiles)
            : 0;
    plan.window_groups = plan.compute_heavy ? tt::div_up(kReadWindowTiles, plan.release_tiles) : 0;
    plan.bank_stagger = plan.block_tiles > 1;

    plan.empty_faces_from_zero_page = plan.has_edge_tiles;
    plan.empty_faces_by_reader = false;
    plan.stage_column_tails = plan.empty_faces_from_zero_page && g.last_col_valid <= kColumnTailStagingMaxCols;
    plan.has_row_tails = plan.has_edge_tiles && g.last_row_valid % FACE_HEIGHT != 0;
    plan.in_place_column_tails = plan.has_edge_tiles && g.last_col_valid % FACE_HEIGHT != 0 && !plan.stage_column_tails;

    // Per-core start positions, in the assignment order.
    plan.cores.reserve(assignment.size());
    uint32_t start = 0;
    for (const auto& [core, units] : assignment) {
        CoreWork work{.core = core, .units = units, .start_tile = start};
        if (g.tensor_tiles == 0) {
            // start_row = start_col = 0
        } else if (plan.has_edge_tiles) {
            if (units != 0) {
                const auto [tile, sub, row, col] = unit_axis->locate(start);
                work.start_tile = tile;
                work.start_sub = sub;
                work.start_row = row;
                work.start_col = col;
            } else {
                work.start_tile = 0;
            }
        } else {
            const uint32_t first_tile = start >> plan.unit_shift;
            work.start_col = first_tile % g.col_tiles;
            work.start_row = (first_tile / g.col_tiles) % g.row_tiles;
        }
        plan.cores.push_back(work);
        start += units;
    }
    TT_FATAL(start == plan.tensor_units, "aten_unary: work split covers {} of {} units", start, plan.tensor_units);
    return plan;
}

}  // namespace ttnn::operations::aten_unary::detail
