// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_gather_planner.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt_stl/indestructible.hpp>

namespace ttnn::operations::aten_gather::planner {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;

namespace {

constexpr uint32_t kTileH = tt::constants::TILE_HEIGHT;
constexpr uint32_t kTileW = tt::constants::TILE_WIDTH;
constexpr uint32_t kFaceH = tt::constants::FACE_HEIGHT;
constexpr uint32_t kFaceW = tt::constants::FACE_WIDTH;

// row_gather span realization
constexpr uint32_t kReaderMoveRows = STAGING_ROWS / 2;  // the reader moves half of a full staging page's rows
constexpr uint32_t kNocSplitMinSpans = 1280;            // span reads per call: the NoC read split's break-even
constexpr uint32_t kNocSplitMinRows = 16;               // mean valid rows per output tile for the NoC read split
constexpr uint32_t kSparseWriteMaxRows = 1;             // decode_sparse_write: rows per one-tile-row output
constexpr uint32_t kPlacementOrigin = 0;
constexpr uint32_t kPlacementNarrowCentred = 2;  // the sparse_write programs' rectangle
// row_gather column-resident realization
constexpr uint32_t kColMinReuse = 2;
constexpr uint32_t kColMinReuse4B = 4;
constexpr double kColLoaderNcFrac = 0.4;  // a loading core's NCRISC share of its tiles
// col_select
constexpr uint32_t kCsRowBudget = 768 * 1024;  // row stage: CS_STAGE_DEPTH x row bytes of L1 at most
constexpr uint32_t kCsGroupMax = 16;           // row stage: participants per group at most
constexpr uint32_t kCsMaskWords = ::aten_gather::CS_MASK_WORDS;
// gather
constexpr uint32_t kGsMaskWords = ::aten_gather::GS_MASK_WORDS;
constexpr uint32_t kGsMinRereadBytes = 8 * 1024;
constexpr uint64_t kSharedRowMinRereadBytes = 1ULL << 20U;
constexpr double kDirectMaxRatio = 1.5;
constexpr uint32_t kDirectLane = ::aten_gather::DIRECT_LANE_BYTES;  // landing bytes per element (gather_direct LANE)
constexpr uint32_t kSparseWritesMaxRows = kFaceH;
constexpr uint32_t kTriscMinOutRows = 2;
constexpr std::array<uint32_t, 5> kPickCumTrisc{51, 102, 154, 205, 256};
constexpr std::array<uint32_t, 5> kPickCum2Risc{128, 256, 256, 256, 256};

using Dims = std::vector<uint32_t>;

Dims dims_of(const ttnn::Shape& shape) {
    Dims d;
    d.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        d.push_back(shape[static_cast<int32_t>(i)]);
    }
    return d;
}

// d[-k]
uint32_t from_end(const Dims& d, size_t k) { return d[d.size() - k]; }

uint64_t prod_range(const Dims& d, size_t begin, size_t end) {
    uint64_t p = 1;
    for (size_t i = begin; i < end; ++i) {
        p *= d[i];
    }
    return p;
}

uint64_t shape_prod(const ttnn::Shape& s, size_t begin, size_t end) {
    uint64_t p = 1;
    for (size_t i = begin; i < end; ++i) {
        p *= s[static_cast<int32_t>(i)];
    }
    return p;
}

uint32_t lead_dims(const Dims& d) { return d.size() >= 2 ? static_cast<uint32_t>(d.size() - 2) : 0U; }

uint32_t tiles_along(uint32_t n, uint32_t tile) { return tt::div_up(n, tile); }

uint32_t last_valid(uint32_t n, uint32_t tile) { return n - ((tiles_along(n, tile) - 1) * tile); }

uint32_t pow2_at_least(uint32_t v) {
    uint32_t p = 1;
    while (p < v) {
        p <<= 1U;
    }
    return p;
}

std::string_view regime_name(Regime r) {
    switch (r) {
        case Regime::GatherCols: return "gather_cols_staged_row";
        case Regime::GatherRows: return "gather_rows";
        case Regime::GatherOuter: return "gather_outer";
        default: return "?";
    }
}

std::array<uint32_t, 2 * ::aten_gather::MAX_MAP_DIMS> map_args(const std::vector<std::pair<uint32_t, uint32_t>>& dims) {
    std::vector<std::pair<uint32_t, uint32_t>> merged;
    for (const auto& [size, stride] : dims) {
        if (size == 1) {
            continue;
        }
        if (!merged.empty() && merged.back().second == size * stride) {
            merged.back() = {merged.back().first * size, stride};
        } else {
            merged.emplace_back(size, stride);
        }
    }
    TT_FATAL(merged.size() <= ::aten_gather::MAX_MAP_DIMS, "aten_gather: {} map dims", merged.size());
    std::array<uint32_t, 2 * ::aten_gather::MAX_MAP_DIMS> out{};
    const size_t pad = ::aten_gather::MAX_MAP_DIMS - merged.size();
    for (size_t i = 0; i < pad; ++i) {
        out[2 * i] = 1;
        out[(2 * i) + 1] = 0;
    }
    for (size_t i = 0; i < merged.size(); ++i) {
        out[2 * (pad + i)] = merged[i].first;
        out[(2 * (pad + i)) + 1] = merged[i].second;
    }
    return out;
}

// gather_cols: whether the staged row keeps compact faces (whole faces would pass the resident budget).
bool cols_compact(uint32_t out_rows, uint32_t x_col_tiles, uint32_t face_bytes) {
    const uint32_t halves = std::min(kTileH, out_rows) > kFaceH ? 2 : 1;
    return uint64_t{halves} * x_col_tiles * 2 * face_bytes > RESIDENT_BUDGET_BYTES;
}

// _dense_picks: whether a gather_cols block is sparse in picks, so the call takes the direct realization.
bool gather_cols_direct(uint32_t out_rows, uint32_t x_col_tiles, bool compact, uint32_t index_cols) {
    const uint32_t vr = std::min(kTileH, out_rows);
    const uint32_t halves = vr > kFaceH ? 2 : 1;
    const uint32_t stage_reads = halves * x_col_tiles * (compact ? 2U : 1U);
    return !(static_cast<double>(vr) * index_cols > kDirectMaxRatio * stage_reads);
}

// gather_geometry on dims; the stage bytes also as 64-bit (the budget comparison never wraps).
std::pair<GatherGeometry, uint64_t> geometry_of(
    Regime regime, const Dims& x_shape, const Dims& index_shape, uint32_t d, uint32_t elem_bytes) {
    const auto rank = static_cast<uint32_t>(x_shape.size());
    const uint32_t lead = lead_dims(x_shape);
    const uint32_t x_rows = rank >= 2 ? from_end(x_shape, 2) : 1U;
    const uint32_t out_rows = rank >= 2 ? from_end(index_shape, 2) : 1U;
    const uint32_t x_row_tiles = tiles_along(x_rows, kTileH);
    const uint32_t x_col_tiles = tiles_along(from_end(x_shape, 1), kTileW);
    const uint32_t out_row_tiles = tiles_along(out_rows, kTileH);
    const uint32_t out_col_tiles = tiles_along(from_end(index_shape, 1), kTileW);
    const uint32_t face_row_bytes = kFaceW * elem_bytes;
    const uint32_t face_bytes = kFaceH * face_row_bytes;
    const uint32_t tile_bytes = 4 * face_bytes;
    const uint32_t x_tpm = x_row_tiles * x_col_tiles;
    const uint32_t out_tpm = out_row_tiles * out_col_tiles;
    auto x_stride = [&](uint32_t k) { return static_cast<uint32_t>(prod_range(x_shape, k + 1, lead) * x_tpm); };
    auto lead_map = [&](uint32_t b, uint32_t e) {
        std::vector<std::pair<uint32_t, uint32_t>> m;
        for (uint32_t k = b; k < e; ++k) {
            m.emplace_back(index_shape[k], x_stride(k));
        }
        return m;
    };

    GatherGeometry g;
    g.out_rows = out_rows;
    g.out_row_tiles = out_row_tiles;
    g.out_col_tiles = out_col_tiles;
    g.x_col_tiles = x_col_tiles;
    g.qt_tiles = 1;
    g.t_tiles = 1;
    g.compact = 0;
    g.num_tiles = static_cast<uint32_t>(prod_range(index_shape, 0, lead) * out_tpm);
    g.last_cols = last_valid(from_end(index_shape, 1), kTileW);
    uint64_t stage = 0;
    if (regime == Regime::GatherCols) {
        TT_FATAL(d == rank - 1, "aten_gather: gather_cols_staged_row on dim {}", d);
        g.regime = ::aten_gather::regime::COLS;
        const uint32_t vr_max = std::min(kTileH, out_rows);
        const uint32_t halves = vr_max > kFaceH ? 2 : 1;
        uint64_t face_stride = face_bytes;
        if (cols_compact(out_rows, x_col_tiles, face_bytes)) {
            g.compact = 1;
            face_stride = std::max(LANDING_ALIGN_BYTES, pow2_at_least(std::min(vr_max, kFaceH) * face_row_bytes));
        }
        g.inner = out_col_tiles;
        g.last = from_end(x_shape, 1) - 1;
        g.stage_count = x_col_tiles;
        g.stage_stride = 1;
        stage = uint64_t{halves} * x_col_tiles * 2 * face_stride;
        g.map_a = map_args(lead_map(0, lead));
        g.map_b = map_args({});
    } else if (regime == Regime::GatherRows) {
        TT_FATAL(d + 2 == rank, "aten_gather: gather_rows on dim {}", d);
        g.regime = ::aten_gather::regime::ROWS;
        g.inner = out_row_tiles;
        g.last = x_rows - 1;
        g.stage_count = x_row_tiles;
        g.stage_stride = x_col_tiles;
        stage = uint64_t{x_row_tiles} * tile_bytes;
        g.map_a = map_args(lead_map(0, lead));
        g.map_b = map_args({});
    } else {
        TT_FATAL(regime == Regime::GatherOuter && d < lead, "aten_gather: gather_outer on dim {}", d);
        g.regime = ::aten_gather::regime::OUTER;
        g.inner = index_shape[d];
        g.last = x_shape[d] - 1;
        g.stage_count = x_shape[d];
        g.stage_stride = x_stride(d);
        stage = uint64_t{x_shape[d]} * tile_bytes;
        g.map_a = map_args(lead_map(0, d));
        g.map_b = map_args(lead_map(d + 1, lead));
        g.qt_tiles = static_cast<uint32_t>(prod_range(index_shape, d + 1, lead) * out_tpm);
        g.t_tiles = out_tpm;
    }
    g.stage_bytes = static_cast<uint32_t>(std::min<uint64_t>(stage, UINT32_MAX));
    return {g, stage};
}

// select_variant's regime from the indexed dim alone (select_regime adds the resident budget).
Regime regime_of(GatherMode mode, uint32_t rank, uint32_t d) {
    const bool cols = d + 1 == rank;
    const bool rows = d + 2 == rank;
    if (mode == GatherMode::Gather) {
        return cols ? Regime::GatherCols : rows ? Regime::GatherRows : Regime::GatherOuter;
    }
    if (rows) {
        return Regime::RowGather;
    }
    if (mode == GatherMode::IndexSelect && !cols) {
        return Regime::TileGather;
    }
    if (mode == GatherMode::IndexSelect && cols) {
        return Regime::ColSelect;
    }
    TT_THROW("aten_gather: unreachable: validate() refused the cell");
}

Regime select_regime(GatherMode mode, const Dims& x_shape, const Dims& index_shape, uint32_t d, uint32_t elem_bytes) {
    const Regime regime = regime_of(mode, static_cast<uint32_t>(x_shape.size()), d);
    if (mode == GatherMode::Gather) {
        const uint64_t stage = geometry_of(regime, x_shape, index_shape, d, elem_bytes).second;
        if (stage > RESIDENT_BUDGET_BYTES) {
            throw SupportRefusal(fmt::format(
                "aten_gather: {} stages {} B per block, over the {}-B resident budget (the streamed regime is "
                "deferred)",
                regime_name(regime),
                stage,
                RESIDENT_BUDGET_BYTES));
        }
    }
    return regime;
}

// ---------------------------------------------------------------------------------------------------------------
// Placement and work split
// ---------------------------------------------------------------------------------------------------------------

std::pair<uint32_t, uint32_t> core_rectangle(uint32_t num_tiles, CoreCoord grid, bool narrow) {
    const auto grid_x = static_cast<uint32_t>(grid.x);
    const auto grid_y = static_cast<uint32_t>(grid.y);
    const uint32_t p_max = std::min(num_tiles, grid_x * grid_y);
    uint32_t bx = 1;
    uint32_t by = 1;
    for (uint32_t gy = 1; gy <= grid_y; ++gy) {
        const uint32_t gx = std::min(grid_x, p_max / gy);
        if (gx < 1) {
            continue;
        }
        const int64_t w = narrow ? -static_cast<int64_t>(gx) : static_cast<int64_t>(gx);
        const int64_t bw = narrow ? -static_cast<int64_t>(bx) : static_cast<int64_t>(bx);
        if (gx * gy > bx * by || (gx * gy == bx * by && w > bw)) {
            bx = gx;
            by = gy;
        }
    }
    return {bx, by};
}

CoreRange place_rectangle(uint32_t num_tiles, CoreCoord grid, uint32_t placement) {
    const auto [gx, gy] = core_rectangle(num_tiles, grid, placement == kPlacementNarrowCentred);
    const uint32_t x0 = placement != kPlacementOrigin ? (static_cast<uint32_t>(grid.x) - gx + 1) / 2 : 0U;
    return CoreRange(CoreCoord(x0, 0), CoreCoord(x0 + gx - 1, gy - 1));
}

bool walk_order(const CoreCoord& a, const CoreCoord& b) { return a.y > b.y || (a.y == b.y && a.x < b.x); }

// Contiguous ranges over the rectangle, rows bottom-up, x ascending; the larger per-core count first.
std::vector<CoreWork> work_assignment(const CoreRangeSet& rect, uint32_t num_tiles) {
    const auto split = tt::tt_metal::split_work_to_cores(rect, num_tiles, /*row_wise=*/true);
    std::vector<uint32_t> counts;
    const std::array<std::pair<const CoreRangeSet*, uint32_t>, 2> groups{
        std::pair{&std::get<2>(split), std::get<4>(split)}, std::pair{&std::get<3>(split), std::get<5>(split)}};
    for (const auto& [group, per_core] : groups) {
        if (per_core == 0) {
            continue;
        }
        counts.insert(counts.end(), group->num_cores(), per_core);
    }
    auto cores = tt::tt_metal::corerange_to_cores(rect, std::nullopt, /*row_wise=*/true);
    std::stable_sort(cores.begin(), cores.end(), walk_order);
    TT_FATAL(cores.size() == counts.size(), "{} cores vs {} per-core counts", cores.size(), counts.size());
    std::vector<CoreWork> out;
    out.reserve(cores.size());
    uint32_t first = 0;
    for (size_t i = 0; i < cores.size(); ++i) {
        out.push_back(CoreWork{cores[i], first, counts[i]});
        first += counts[i];
    }
    TT_FATAL(first == num_tiles, "work split covers {} of {} tiles", first, num_tiles);
    return out;
}

// Walk position k of work_assignment in closed form, over a rectangle of gx columns and num_cores <= num_tiles
// cores: its rectangle column and its units (num_tiles / num_cores each, the first num_tiles % num_cores one more).
struct WalkSlot {
    uint32_t column, first, count;
};

WalkSlot walk_slot(uint32_t k, uint32_t gx, uint32_t num_cores, uint32_t num_tiles) {
    const uint32_t per = num_tiles / num_cores;
    const uint32_t rem = num_tiles % num_cores;
    return WalkSlot{k % gx, (k * per) + std::min(k, rem), per + (k < rem ? 1U : 0U)};
}

// ---------------------------------------------------------------------------------------------------------------
// The call's inputs
// ---------------------------------------------------------------------------------------------------------------

struct Ctx {
    const AtenGatherParams& attrs;
    const Tensor& x;
    const Tensor& index;
    const Tensor& output;
    tt::tt_metal::IDevice* device;
    CoreCoord grid;
    Dims x_shape, x_padded, index_shape, index_padded, out_padded;
};

struct DtypeGeo {
    uint32_t elem_bytes, face_row_bytes, face_bytes, x_page_bytes;
    uint32_t ids_face_row_bytes, ids_face_bytes, ids_span_bytes, ids_key_bytes, index_page_bytes;
};

DtypeGeo dtype_geometry(const Ctx& c) {
    DtypeGeo g{};
    g.elem_bytes = c.x.element_size();
    g.face_row_bytes = kFaceW * g.elem_bytes;
    g.face_bytes = kFaceH * kFaceW * g.elem_bytes;
    g.x_page_bytes = static_cast<uint32_t>(c.x.buffer()->aligned_page_size());
    const uint32_t index_elem_bytes = c.index.element_size();
    g.ids_face_row_bytes = kFaceW * index_elem_bytes;
    g.ids_face_bytes = kFaceH * kFaceW * index_elem_bytes;
    g.ids_span_bytes = g.ids_face_bytes + g.ids_face_row_bytes;
    g.ids_key_bytes = 2 * g.ids_face_row_bytes;
    g.index_page_bytes = static_cast<uint32_t>(c.index.buffer()->aligned_page_size());
    TT_FATAL(g.ids_span_bytes % LANDING_ALIGN_BYTES == 0, "ids slots must stay 64-B aligned");
    return g;
}

uint32_t output_pages(const Ctx& c) { return static_cast<uint32_t>(c.output.buffer()->num_pages()); }
uint32_t output_page_bytes(const Ctx& c) { return static_cast<uint32_t>(c.output.buffer()->aligned_page_size()); }

std::pair<uint32_t, uint32_t> noc_xy(const Ctx& c, const CoreCoord& logical) {
    const CoreCoord v = c.device->worker_core_from_logical_core(logical);
    return {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)};
}

// ---------------------------------------------------------------------------------------------------------------
// row_gather
// ---------------------------------------------------------------------------------------------------------------

// The fields of _row_gather_geometry and _column_geometry that come from the shapes, x's dtype and page size,
// integers only. choose_realization reads them on every call; row_gather_geometry completes them on a miss
// (and checks num_tiles, here the product, against the output's page count).
RowGatherGeometry row_gather_counts(GatherMode mode, const Tensor& x, const Tensor& index) {
    const ttnn::Shape& xs = x.logical_shape();
    const ttnn::Shape& is = index.logical_shape();
    RowGatherGeometry g;
    g.elem_bytes = x.element_size();
    g.face_row_bytes = kFaceW * g.elem_bytes;
    g.face_bytes = kFaceH * kFaceW * g.elem_bytes;
    g.x_page_bytes = static_cast<uint32_t>(x.buffer()->aligned_page_size());
    g.table_rows = xs[-2];
    g.tensor_rows = is[-1];
    g.tensor_row_tiles = tiles_along(g.tensor_rows, kTileH);
    g.tensor_col_tiles = x.padded_shape()[-1] / kTileW;
    g.last_cols = last_valid(xs[-1], kTileW);
    if (mode == GatherMode::Embedding) {
        g.num_matrices = static_cast<uint32_t>(shape_prod(is, 0, is.rank() - 1));
        g.ids_rows = g.num_matrices;
        g.x_matrix_pages = 0;
    } else {
        g.num_matrices = static_cast<uint32_t>(shape_prod(xs, 0, xs.rank() - 2));
        g.ids_rows = 1;
        g.x_matrix_pages = tiles_along(xs[-2], kTileH) * g.tensor_col_tiles;
    }
    g.num_tiles = g.num_matrices * g.tensor_row_tiles * g.tensor_col_tiles;
    // _column_geometry
    g.x_tile_rows = tiles_along(g.table_rows, kTileH);
    g.n_x_mats = mode == GatherMode::Embedding ? 1U : g.num_matrices;
    g.mpk = g.num_matrices / g.n_x_mats;
    g.keys = g.n_x_mats * g.tensor_col_tiles;
    g.units_per_key = g.mpk * g.tensor_row_tiles;
    g.col_bytes = g.x_tile_rows * g.x_page_bytes;
    return g;
}

RowGatherGeometry row_gather_geometry(const Ctx& c) {
    const DtypeGeo dg = dtype_geometry(c);
    RowGatherGeometry g = row_gather_counts(c.attrs.mode, c.x, c.index);
    g.ids_face_row_bytes = dg.ids_face_row_bytes;
    g.ids_face_bytes = dg.ids_face_bytes;
    g.ids_span_bytes = dg.ids_span_bytes;
    g.ids_key_bytes = dg.ids_key_bytes;
    g.index_page_bytes = dg.index_page_bytes;
    const Dims& is = c.index_shape;
    TT_FATAL(from_end(c.out_padded, 1) / kTileW == g.tensor_col_tiles, "x and output share the tile columns");
    g.ids_b = is.size() >= 2 ? from_end(is, 2) : 1U;
    g.ids_row_tiles = from_end(c.index_padded, 2) / kTileH;
    g.ids_col_tiles = from_end(c.index_padded, 1) / kTileW;
    TT_FATAL(g.ids_row_tiles == tiles_along(g.ids_b, kTileH), "index padded shape {}", c.index.padded_shape());
    TT_FATAL(g.ids_col_tiles == g.tensor_row_tiles, "index padded shape {}", c.index.padded_shape());
    TT_FATAL(
        output_pages(c) == g.num_tiles,
        "row_gather: {} output pages vs {} matrices x {} x {} tiles",
        output_pages(c),
        g.num_matrices,
        g.tensor_row_tiles,
        g.tensor_col_tiles);
    g.span_bytes = g.face_bytes + g.face_row_bytes;
    uint32_t max_landing_shift = 0;
    for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t r = 0; r < kFaceH; ++r) {
            max_landing_shift =
                std::max(max_landing_shift, ((half * 2 * g.face_bytes) + (r * g.face_row_bytes)) % LANDING_ALIGN_BYTES);
        }
    }
    g.slot_bytes = tt::round_up(g.span_bytes + max_landing_shift, LANDING_ALIGN_BYTES);
    g.tile_bytes = output_page_bytes(c);
    TT_FATAL(g.keys * g.units_per_key == g.num_tiles, "row_gather: keys x units per key != output tiles");
    return g;
}

// (gw, gh, groups per grid row) of the one-key groups, or nothing when the keys do not fit the grid.
std::optional<std::array<uint32_t, 3>> grouped_plan(const RowGatherGeometry& g, CoreCoord grid) {
    std::optional<std::array<uint32_t, 3>> best;
    uint64_t best_area = 0;
    int64_t best_w = 0;
    for (uint32_t gh = 1; gh <= grid.y; ++gh) {
        for (uint32_t gw = 1; gw <= grid.x; ++gw) {
            if (gw * gh > g.units_per_key) {
                continue;
            }
            const auto nx = static_cast<uint32_t>(grid.x / gw);
            const auto ny = static_cast<uint32_t>(grid.y / gh);
            if (nx * ny < g.keys) {
                continue;
            }
            const uint64_t area = uint64_t{g.keys} * gw * gh;
            const int64_t w = -static_cast<int64_t>(gw);
            if (!best.has_value() || area > best_area || (area == best_area && w > best_w)) {
                best = std::array<uint32_t, 3>{gw, gh, nx};
                best_area = area;
                best_w = w;
            }
        }
    }
    return best;
}

bool span_rows(const RowGatherGeometry& g, CoreCoord grid) {
    const double reuse = static_cast<double>(g.mpk) * g.tensor_rows / g.x_tile_rows;
    return reuse < (g.elem_bytes == 2 ? kColMinReuse : kColMinReuse4B) || g.col_bytes > COL_BUDGET_BYTES ||
           g.x_tile_rows > NOC_MAX_TRANSACTION_ID_COUNT || !grouped_plan(g, grid).has_value();
}

// The banks x's pages interleave over: the DRAM banks, or one per worker core for an L1 x.
uint32_t read_banks(const tt::tt_metal::IDevice& device, tt::tt_metal::BufferType x_buffer_type, CoreCoord grid) {
    if (x_buffer_type == tt::tt_metal::BufferType::DRAM) {
        const CoreCoord dram = device.dram_grid_size();
        return static_cast<uint32_t>(dram.x * dram.y);
    }
    return static_cast<uint32_t>(grid.x * grid.y);
}

// _split_read_nocs over the walk of a gx x gy rectangle in closed form (walk_slot); the west half is its first
// gx / 2 columns.
bool split_read_nocs(const RowGatherGeometry& g, uint32_t gx, uint32_t gy, uint32_t num_banks) {
    const uint64_t spans = uint64_t{g.num_matrices} * g.tensor_rows * g.tensor_col_tiles;
    const double rows_per_tile = static_cast<double>(g.tensor_rows) / g.tensor_row_tiles;
    if (gx < 2 || spans < kNocSplitMinSpans || rows_per_tile < kNocSplitMinRows) {
        return false;
    }
    if (g.tensor_col_tiles % num_banks != 0) {
        return true;  // a span's bank depends on its id: every bank is read through both NoCs
    }
    // num_banks divides tensor_col_tiles, so unit u reads bank u % tensor_col_tiles % num_banks = u % num_banks
    const uint32_t num_cores = gx * gy;
    if (g.num_tiles / num_cores >= num_banks) {
        return true;  // every core reads every bank, and both halves hold cores
    }
    std::vector<bool> west(num_banks, false);
    std::vector<bool> east(num_banks, false);
    for (uint32_t k = 0; k < num_cores; ++k) {
        const WalkSlot s = walk_slot(k, gx, num_cores, g.num_tiles);
        auto& side = (s.column < gx / 2) ? west : east;
        for (uint32_t u = s.first; u < s.first + s.count; ++u) {
            side[u % num_banks] = true;
        }
    }
    for (uint32_t b = 0; b < num_banks; ++b) {
        if (west[b] && east[b]) {
            return true;
        }
    }
    return false;
}

// The span realization's DIRECT_READS_4B and _sparse_write predicates.
bool span_direct(const RowGatherGeometry& g) { return g.face_row_bytes % LANDING_ALIGN_BYTES == 0; }

bool span_sparse_write(const RowGatherGeometry& g) {
    return !span_direct(g) && g.last_cols == kTileW && g.tensor_rows <= kSparseWriteMaxRows;
}

// The span realization's NoC read split on its rectangle (the narrow one of the sparse writes).
bool span_split(const RowGatherGeometry& g, CoreCoord grid, uint32_t num_banks) {
    const auto [gx, gy] = core_rectangle(g.num_tiles, grid, span_sparse_write(g));
    return split_read_nocs(g, gx, gy, num_banks);
}

void plan_row_gather_span(const Ctx& c, const RowGatherGeometry& g, AtenGatherPlan& plan) {
    RowGatherSpanPlan sp;
    sp.g = g;
    const auto [rx, ry] = core_rectangle(g.num_tiles, c.grid, false);
    const uint32_t num_cores = rx * ry;
    sp.direct = span_direct(g);
    sp.sparse_write = span_sparse_write(g);
    const CoreRange box =
        place_rectangle(g.num_tiles, c.grid, sp.sparse_write ? kPlacementNarrowCentred : kPlacementOrigin);
    plan.rect = CoreRangeSet(box);
    plan.assignment = work_assignment(plan.rect, g.num_tiles);
    TT_FATAL(plan.assignment.size() == num_cores, "row_gather: {} cores vs {}", plan.assignment.size(), num_cores);
    const auto x0 = static_cast<uint32_t>(box.start_coord.x);
    const auto gx = static_cast<uint32_t>(box.end_coord.x - box.start_coord.x + 1);
    // span_split (choose_realization's too) reads this walk in closed form
    for (uint32_t k = 0; k < num_cores; ++k) {
        const CoreWork& w = plan.assignment[k];
        const WalkSlot s = walk_slot(k, gx, num_cores, g.num_tiles);
        TT_FATAL(
            w.core.x - x0 == s.column && w.first == s.first && w.count == s.count,
            "row_gather: walk position {} differs from its closed form",
            k);
    }
    sp.split_read_nocs = span_split(g, c.grid, read_banks(*c.device, c.x.memory_config().buffer_type(), c.grid));
    sp.staging_page_bytes = HEADER_BYTES + (STAGING_ROWS * g.slot_bytes);
    const uint32_t first_page_rows = std::min({kTileH, g.tensor_rows, STAGING_ROWS});
    sp.reader_move_rows = (first_page_rows * kReaderMoveRows / STAGING_ROWS >= 1) ? kReaderMoveRows : 0U;
    if (sp.direct || sp.sparse_write) {
        sp.reader_move_rows = 0;
    }
    if (sp.split_read_nocs && gx >= 2) {
        const uint32_t half = gx / 2;
        const auto y0 = box.start_coord.y;
        const auto y1 = box.end_coord.y;
        sp.west = CoreRangeSet(CoreRange(CoreCoord(x0, y0), CoreCoord(x0 + half - 1, y1)));
        sp.east = CoreRangeSet(CoreRange(CoreCoord(x0 + half, y0), box.end_coord));
    } else {
        sp.west = plan.rect;
    }
    plan.realization = Realization::RowGatherSpan;
    plan.detail = std::move(sp);
}

void plan_row_gather_column(const Ctx& c, const RowGatherGeometry& g, AtenGatherPlan& plan) {
    TT_FATAL(
        g.col_bytes <= COL_BUDGET_BYTES && g.x_tile_rows <= NOC_MAX_TRANSACTION_ID_COUNT,
        "row_gather: the column cannot be resident");
    const auto [gw, gh, nx] = *grouped_plan(g, c.grid);
    RowGatherColumnPlan cp;
    cp.g = g;
    struct Group {
        uint32_t x0, y0, w, h, key;
    };
    std::vector<std::pair<CoreWork, std::optional<Group>>> members;
    uint32_t used_x = 0;
    uint32_t used_y = 0;
    for (uint32_t key = 0; key < g.keys; ++key) {
        const uint32_t gx0 = (key % nx) * gw;
        const uint32_t gy0 = (key / nx) * gh;
        const uint32_t per = g.units_per_key / (gw * gh);
        const uint32_t rem = g.units_per_key % (gw * gh);
        uint32_t first = key * g.units_per_key;
        uint32_t r = 0;
        for (uint32_t j = 0; j < gh; ++j) {
            for (uint32_t i = 0; i < gw; ++i, ++r) {
                const uint32_t cnt = per + (r < rem ? 1U : 0U);
                members.emplace_back(CoreWork{CoreCoord(gx0 + i, gy0 + j), first, cnt}, Group{gx0, gy0, gw, gh, key});
                first += cnt;
            }
        }
        used_x = std::max(used_x, gx0 + gw);
        used_y = std::max(used_y, gy0 + gh);
    }
    // _column_share_args: the multicast of a group of >= 2 cores (the same for each of its cores: one row per key)
    if (gw * gh >= 2) {
        cp.mc_rows.reserve(g.keys);
        for (uint32_t key = 0; key < g.keys; ++key) {
            const uint32_t x0 = (key % nx) * gw;
            const uint32_t y0 = (key / nx) * gh;
            CoreCoord lo;
            CoreCoord hi;
            uint32_t loop = 0;
            uint32_t dests = 0;
            if (gw == 1) {  // a vertical strip, the root on top: the others form a rectangle (no loopback)
                lo = CoreCoord(x0, y0 + 1);
                hi = CoreCoord(x0, y0 + gh - 1);
                dests = gh - 1;
            } else if (gh == 1) {
                lo = CoreCoord(x0 + 1, y0);
                hi = CoreCoord(x0 + gw - 1, y0);
                dests = gw - 1;
            } else {
                lo = CoreCoord(x0, y0);
                hi = CoreCoord(x0 + gw - 1, y0 + gh - 1);
                loop = 1;
                dests = gw * gh;
            }
            const auto [ax, ay] = noc_xy(c, lo);
            const auto [bx, by] = noc_xy(c, hi);
            namespace mcw = ::aten_gather::row_gather_column::mc_row;
            auto& row = cp.mc_rows.emplace_back();
            row[mcw::X0] = ax;
            row[mcw::Y0] = ay;
            row[mcw::X1] = bx;
            row[mcw::Y1] = by;
            row[mcw::DESTS] = dests;
            row[mcw::LOOPBACK] = loop;
        }
    }
    plan.rect = CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(used_x - 1, used_y - 1)));
    std::vector<bool> taken(static_cast<size_t>(used_x) * used_y, false);
    for (const auto& m : members) {
        taken[(m.first.core.y * used_x) + m.first.core.x] = true;
    }
    for (const CoreCoord& core : tt::tt_metal::corerange_to_cores(plan.rect, std::nullopt, true)) {
        if (!taken[(core.y * used_x) + core.x]) {
            members.emplace_back(CoreWork{core, 0, 0}, std::nullopt);
        }
    }
    cp.cores.reserve(members.size());
    plan.assignment.reserve(members.size());
    for (const auto& [work, group] : members) {
        RowGatherColumnPlan::Core core;
        core.work = work;
        core.share_role = 0;
        if (group.has_value() && work.count != 0 && group->w * group->h >= 2) {
            const Group& gr = *group;
            core.share_role = (work.core.x == gr.x0 && work.core.y == gr.y0) ? 1U : 2U;
            core.mc_group = gr.key;
        }
        const uint32_t n = work.count;
        core.brisc_units = core.share_role != 2 ? n - static_cast<uint32_t>(n * kColLoaderNcFrac) : (n + 1) / 2;
        cp.cores.push_back(core);
        plan.assignment.push_back(work);
    }
    plan.realization = Realization::RowGatherColumn;
    plan.detail = std::move(cp);
}

void plan_row_gather(const Ctx& c, AtenGatherPlan& plan) {
    const RowGatherGeometry g = row_gather_geometry(c);
    if (span_rows(g, c.grid)) {
        plan_row_gather_span(c, g, plan);
    } else {
        plan_row_gather_column(c, g, plan);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// tile_gather
// ---------------------------------------------------------------------------------------------------------------

void plan_tile_gather(const Ctx& c, AtenGatherPlan& plan) {
    const Dims& xs = c.x_shape;
    const auto rank = static_cast<uint32_t>(xs.size());
    const uint32_t d = c.attrs.dim;
    TT_FATAL(d + 2 < rank, "tile_gather moves whole matrices: dim before the last two");
    const DtypeGeo dg = dtype_geometry(c);
    TileGatherPlan tp;
    tp.tiles_per_matrix = (from_end(c.x_padded, 2) / kTileH) * (from_end(c.x_padded, 1) / kTileW);
    tp.src_dim = xs[d];
    tp.num_ids = c.index_shape[0];
    tp.qt_tiles = static_cast<uint32_t>(prod_range(xs, d + 1, rank - 2) * tp.tiles_per_matrix);
    tp.num_tiles = static_cast<uint32_t>(prod_range(xs, 0, d) * tp.num_ids * tp.qt_tiles);
    TT_FATAL(output_pages(c) == tp.num_tiles, "tile_gather: {} pages vs {}", output_pages(c), tp.num_tiles);
    tp.tile_bytes = output_page_bytes(c);
    TT_FATAL(tp.tile_bytes == dg.x_page_bytes, "whole x tiles are output tiles");
    tp.page_bytes = TG_HEADER_BYTES + tp.tile_bytes;
    TT_FATAL(tp.page_bytes % LANDING_ALIGN_BYTES == 0, "tile_gather: page bytes {}", tp.page_bytes);
    tp.mat_col_tiles = from_end(c.x_padded, 1) / kTileW;
    tp.last_rows = last_valid(from_end(xs, 2), kTileH);
    tp.last_cols = last_valid(from_end(xs, 1), kTileW);
    tp.partial = (tp.last_rows < kTileH || tp.last_cols < kTileW) ? 1U : 0U;
    tp.elem_bytes = dg.elem_bytes;
    tp.ids_face_row_bytes = dg.ids_face_row_bytes;
    tp.ids_face_bytes = dg.ids_face_bytes;
    tp.ids_span_bytes = dg.ids_span_bytes;
    tp.x_page_bytes = dg.x_page_bytes;
    tp.index_page_bytes = dg.index_page_bytes;
    plan.rect = CoreRangeSet(place_rectangle(tp.num_tiles, c.grid, kPlacementOrigin));
    plan.assignment = work_assignment(plan.rect, tp.num_tiles);
    plan.realization = Realization::TileGather;
    plan.detail = tp;
}

// ---------------------------------------------------------------------------------------------------------------
// col_select
// ---------------------------------------------------------------------------------------------------------------

std::vector<uint32_t> cs_blocks(uint32_t first, uint32_t n, uint32_t out_col_tiles) {
    std::vector<uint32_t> rows;
    uint32_t u = first;
    while (u < first + n) {
        const uint32_t rt = u / out_col_tiles;
        rows.push_back(rt);
        u = (rt + 1) * out_col_tiles;
    }
    return rows;
}

bool cs_row_pays(const ColSelectPlan& g, const std::vector<CoreWork>& assignment) {
    const double t = g.x_col_tiles;
    std::vector<uint32_t> vrows;
    double dedup = 0.0;
    for (const CoreWork& w : assignment) {
        uint32_t u = w.first;
        while (u < w.first + w.count) {
            const uint32_t v = u / g.out_col_tiles;
            const uint32_t seg = std::min(w.first + w.count, (v + 1) * g.out_col_tiles) - u;
            vrows.push_back(v);
            dedup += t * (1.0 - std::pow(1.0 - (1.0 / t), static_cast<double>(kTileW * seg)));
            u += seg;
        }
    }
    std::sort(vrows.begin(), vrows.end());
    const auto distinct = static_cast<double>(std::unique(vrows.begin(), vrows.end()) - vrows.begin());
    return distinct * t <= dedup;
}

void cs_group_plan(
    ColSelectPlan& cp,
    const std::vector<CoreWork>& assignment,
    const std::vector<std::pair<uint32_t, uint32_t>>& coords) {
    constexpr uint32_t depth = ::aten_gather::CS_STAGE_DEPTH;
    constexpr uint32_t words_per = ::aten_gather::CS_BLOCK_WORDS;
    auto empty = [&](uint32_t vrow) {
        if (cp.rsplit == 1) {
            return false;
        }
        const uint32_t rt = vrow / 2;
        const uint32_t h = vrow % 2;
        const uint32_t rows = std::min(kTileH, cp.tensor_rows - ((rt % cp.tensor_row_tiles) * kTileH));
        return h == 1 && rows <= kFaceH;
    };
    std::map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> owners;
    for (uint32_t k = 0; k < assignment.size(); ++k) {
        const auto rows = cs_blocks(assignment[k].first, assignment[k].count, cp.out_col_tiles);
        for (uint32_t b = 0; b < rows.size(); ++b) {
            owners[rows[b]].emplace_back(k, b);
        }
    }
    cp.blocks.assign(assignment.size(), std::vector<uint32_t>(depth * words_per, 0));
    for (const auto& [rt, lst] : owners) {
        std::vector<std::pair<uint32_t, uint32_t>> parts;
        for (const auto& kb : lst) {
            if (kb.second < depth) {
                parts.push_back(kb);
            }
        }
        if (parts.size() < 2 || empty(rt)) {
            continue;
        }
        const auto len = static_cast<uint32_t>(parts.size());
        const uint32_t n_sub = tt::div_up(len, kCsGroupMax);
        for (uint32_t q = 0; q < n_sub; ++q) {
            const uint32_t lo = q * len / n_sub;
            const uint32_t hi = (q + 1) * len / n_sub;
            if (hi - lo < 2) {
                continue;
            }
            const uint32_t p_count = hi - lo;
            const uint32_t p0 = parts[lo].first;
            for (uint32_t i = 0; i < p_count; ++i) {
                TT_FATAL(parts[lo + i].first == p0 + i, "col_select: group participants not contiguous");
                TT_FATAL(i == 0 || parts[lo + i].second == 0, "col_select: a later participant not in slot 0");
            }
            TT_FATAL(p_count <= 32 * kCsMaskWords, "col_select: {} participants", p_count);
            const uint32_t p1 = parts[hi - 1].first + 1;
            const uint32_t first_slot = parts[lo].second;
            const uint32_t xt = cp.x_col_tiles;
            uint32_t nonempty = 0;
            for (uint32_t i = 0; i < p_count; ++i) {
                if ((i + 1) * xt / p_count > i * xt / p_count) {
                    ++nonempty;
                }
            }
            for (uint32_t i = 0; i < p_count; ++i) {
                const auto [k, b] = parts[lo + i];
                const uint32_t t0 = i * xt / p_count;
                const uint32_t t1 = (i + 1) * xt / p_count;
                std::array<uint32_t, kCsMaskWords> mask{};
                const auto [mx, my] = coords[k];
                for (uint32_t j = 0; j < p_count; ++j) {
                    const uint32_t kk = parts[lo + j].first;
                    if (kk == k) {
                        continue;
                    }
                    const auto [px, py] = coords[kk];
                    if (px < mx || (px == mx && py < my)) {
                        mask[j >> 5U] |= 1U << (j & 31U);
                    }
                }
                const uint32_t expect = nonempty - ((t1 > t0) ? 1U : 0U);
                namespace csb = ::aten_gather::cs_block;
                auto& w = cp.blocks[k];
                const uint32_t o = b * words_per;
                w[o + csb::P0] = p0;
                w[o + csb::P1] = p1;
                w[o + csb::FIRST_SLOT] = first_slot;
                w[o + csb::T0] = t0;
                w[o + csb::T1] = t1;
                w[o + csb::EXPECT] = expect;
                for (uint32_t m = 0; m < kCsMaskWords; ++m) {
                    w[o + csb::MASK + m] = mask[m];
                }
            }
        }
    }
}

void plan_col_select(const Ctx& c, AtenGatherPlan& plan) {
    const DtypeGeo dg = dtype_geometry(c);
    const Dims& xs = c.x_shape;
    ColSelectPlan cp;
    cp.elem_bytes = dg.elem_bytes;
    cp.face_row_bytes = dg.face_row_bytes;
    cp.face_bytes = dg.face_bytes;
    cp.x_page_bytes = dg.x_page_bytes;
    cp.ids_face_row_bytes = dg.ids_face_row_bytes;
    cp.ids_face_bytes = dg.ids_face_bytes;
    cp.ids_span_bytes = dg.ids_span_bytes;
    cp.index_page_bytes = dg.index_page_bytes;
    cp.tensor_rows = xs.size() >= 2 ? from_end(xs, 2) : 1U;
    cp.tensor_row_tiles = from_end(c.x_padded, 2) / kTileH;
    TT_FATAL(cp.tensor_row_tiles == tiles_along(cp.tensor_rows, kTileH), "x padded shape {}", c.x.padded_shape());
    cp.x_cols = from_end(xs, 1);
    cp.x_col_tiles = from_end(c.x_padded, 1) / kTileW;
    cp.num_ids = c.index_shape[0];
    cp.out_col_tiles = from_end(c.out_padded, 1) / kTileW;
    cp.num_tiles = output_pages(c);
    cp.tile_bytes = output_page_bytes(c);
    cp.last_cols = last_valid(cp.num_ids, kTileW);
    TT_FATAL(
        cp.num_tiles == prod_range(xs, 0, lead_dims(xs)) * cp.tensor_row_tiles * cp.out_col_tiles,
        "col_select: {} output pages",
        cp.num_tiles);
    TT_FATAL(cp.tile_bytes == cp.x_page_bytes, "x tiles and output tiles share the dtype");

    const auto cores = static_cast<uint32_t>(c.grid.x * c.grid.y);
    cp.rsplit = (2 * cp.num_tiles <= cores && cp.tensor_rows > kFaceH) ? 2U : 1U;
    plan.rect = CoreRangeSet(place_rectangle(cp.num_tiles * cp.rsplit, c.grid, kPlacementOrigin));
    plan.assignment = work_assignment(plan.rect, cp.num_tiles * cp.rsplit);
    const uint64_t full_row_bytes = uint64_t{cp.x_col_tiles} * cp.tile_bytes;
    const bool expressible = cp.x_col_tiles <= NOC_MAX_TRANSACTION_ID_COUNT &&
                             ::aten_gather::CS_STAGE_DEPTH * full_row_bytes <= kCsRowBudget;
    cp.stage_mode = (expressible && cs_row_pays(cp, plan.assignment)) ? ::aten_gather::col_select::stage::ROW
                                                                      : ::aten_gather::col_select::stage::DEDUP;
    cp.row_bytes = cp.x_col_tiles * (cp.rsplit == 1 ? cp.tile_bytes : 2 * cp.face_bytes);
    if (cp.stage_mode == ::aten_gather::col_select::stage::ROW) {
        std::vector<std::pair<uint32_t, uint32_t>> coords;
        coords.reserve(plan.assignment.size());
        for (const CoreWork& w : plan.assignment) {
            coords.push_back(noc_xy(c, w.core));
            cp.noc_table.push_back(coords.back().first | (coords.back().second << 16U));
        }
        cs_group_plan(cp, plan.assignment, coords);
    }
    plan.realization = Realization::ColSelect;
    plan.detail = std::move(cp);
}

// ---------------------------------------------------------------------------------------------------------------
// gather (staged / direct)
// ---------------------------------------------------------------------------------------------------------------

std::pair<uint32_t, uint32_t> gather_band(uint32_t vr, uint32_t b, uint32_t br) {
    const uint32_t r0 = b * br;
    const uint32_t nb = vr > r0 ? std::min(vr, r0 + br) - r0 : 0U;
    return {r0, nb};
}

// gather_cols_shared_row's per-core slices, or nothing.
std::optional<std::vector<std::array<uint32_t, 2>>> shared_row_slices(
    const GatherGeometry& g, const std::vector<CoreWork>& assignment) {
    if (g.regime != ::aten_gather::regime::COLS) {
        return std::nullopt;
    }
    const auto num_cores = static_cast<uint32_t>(assignment.size());
    const uint32_t halves = std::min(kTileH, g.out_rows) > kFaceH ? 2 : 1;
    const uint32_t units = halves * g.x_col_tiles;
    const bool one_key = g.num_tiles == g.inner;
    const uint64_t reread = uint64_t{num_cores > 0 ? num_cores - 1 : 0U} * g.stage_bytes;
    if (!one_key || num_cores < 2 || units < num_cores || reread < kSharedRowMinRereadBytes) {
        return std::nullopt;
    }
    for (const CoreWork& w : assignment) {
        TT_FATAL(w.count > 0, "every core of a shared stage owns output tiles");
    }
    const uint32_t per = units / num_cores;
    const uint32_t extra = units % num_cores;
    std::vector<std::array<uint32_t, 2>> slices;
    uint32_t first = 0;
    for (uint32_t k = 0; k < num_cores; ++k) {
        const uint32_t n = per + (k < extra ? 1U : 0U);
        slices.push_back({first, n});
        first += n;
    }
    TT_FATAL(first == units, "shared row: slices cover {} of {} units", first, units);
    return slices;
}

std::pair<CoreRangeSet, std::vector<CoreWork>> gather_band_assignment(const Ctx& c, uint32_t units) {
    const auto grid_x = static_cast<uint32_t>(c.grid.x);
    const auto grid_y = static_cast<uint32_t>(c.grid.y);
    if (units > grid_x * grid_y) {
        CoreRangeSet rect(place_rectangle(units, c.grid, kPlacementOrigin));
        auto work = work_assignment(rect, units);
        return {std::move(rect), std::move(work)};
    }
    uint32_t bx = 0;
    uint32_t by = 0;
    for (uint32_t gy = 1; gy <= grid_y; ++gy) {
        const uint32_t gx = tt::div_up(units, gy);
        if (gx <= grid_x && (bx == 0 || gx * gy < bx * by || (gx * gy == bx * by && gx > bx))) {
            bx = gx;
            by = gy;
        }
    }
    CoreRangeSet rect(CoreRange(CoreCoord(0, 0), CoreCoord(bx - 1, by - 1)));
    auto cores = tt::tt_metal::corerange_to_cores(rect, std::nullopt, true);
    std::stable_sort(cores.begin(), cores.end(), walk_order);
    std::vector<CoreWork> work;
    work.reserve(cores.size());
    for (uint32_t k = 0; k < cores.size(); ++k) {
        work.push_back(CoreWork{cores[k], std::min(k, units), k < units ? 1U : 0U});
    }
    return {std::move(rect), std::move(work)};
}

uint32_t torus_hops(
    std::pair<uint32_t, uint32_t> src,
    std::pair<uint32_t, uint32_t> dst,
    uint32_t noc,
    std::pair<int64_t, int64_t> torus) {
    const auto [w, h] = torus;
    auto mod = [](int64_t a, int64_t m) { return ((a % m) + m) % m; };
    const int64_t sx = src.first;
    const int64_t sy = src.second;
    const int64_t dx = dst.first;
    const int64_t dy = dst.second;
    if (noc == 0) {
        return static_cast<uint32_t>(mod(dx - sx, w) + mod(dy - sy, h));
    }
    return static_cast<uint32_t>(mod(sx - dx, w) + mod(sy - dy, h));
}

struct StageUnits {
    uint32_t first, units, unit_bytes;
};

StageUnits gs_stage_units(
    const GatherGeometry& g, uint32_t kp, uint32_t face_row_bytes, uint32_t tile_bytes, uint32_t bands, uint32_t br) {
    const uint32_t key = kp / bands;
    const uint32_t b = kp % bands;
    if (g.regime == ::aten_gather::regime::COLS) {
        const uint32_t r = key % g.out_row_tiles;
        const uint32_t vr = std::min(kTileH, g.out_rows - (r * kTileH));
        const uint32_t nr0 = std::min(vr, kFaceH);
        uint32_t fs = kFaceH * face_row_bytes;
        if (g.compact != 0) {
            fs = LANDING_ALIGN_BYTES;
            while (fs < nr0 * face_row_bytes) {
                fs <<= 1U;
            }
        }
        const uint32_t xt = g.x_col_tiles;
        if (bands == 1) {
            return {0, (vr > kFaceH ? 2U : 1U) * xt, 2 * fs};
        }
        const auto [r0, nb] = gather_band(vr, b, br);
        return {(r0 / kFaceH) * xt, nb != 0 ? xt : 0U, 2 * fs};
    }
    if (g.regime == ::aten_gather::regime::OUTER && bands > 1) {
        const uint32_t t = key % g.t_tiles;
        const uint32_t vr = std::min(kTileH, g.out_rows - ((t / g.out_col_tiles) * kTileH));
        const uint32_t nb = gather_band(vr, b, br).second;
        return {0, nb != 0 ? g.stage_count : 0U, tile_bytes};
    }
    return {0, g.stage_count, tile_bytes};
}

// The group-shared stage: fills sp.gs_blocks; returns whether some key has a group.
bool group_plan(
    GatherStagedPlan& sp,
    const std::vector<CoreWork>& assignment,
    const std::vector<std::pair<uint32_t, uint32_t>>& coords,
    std::pair<int64_t, int64_t> torus) {
    constexpr uint32_t words_per = ::aten_gather::GS_BLOCK_WORDS;
    const GatherGeometry& g = sp.g;
    sp.gs_blocks.assign(assignment.size(), std::vector<uint32_t>(::aten_gather::GS_BLOCKS * words_per, 0));
    std::map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> members;
    for (uint32_t k = 0; k < assignment.size(); ++k) {
        const CoreWork& w = assignment[k];
        if (w.count == 0) {
            continue;
        }
        const uint32_t k0 = w.first / g.inner;
        const uint32_t k1 = (w.first + w.count - 1) / g.inner;
        for (uint32_t j = 0; k0 + j <= k1 && j < sp.stage_depth && j < ::aten_gather::GS_BLOCKS; ++j) {
            members[k0 + j].emplace_back(k, j);
        }
    }
    bool any = false;
    for (const auto& [key, mem] : members) {
        if (mem.size() < 2) {
            continue;
        }
        const StageUnits su = gs_stage_units(g, key, sp.face_row_bytes, sp.tile_bytes, sp.bands, sp.band_rows);
        if (su.units == 0 ||
            uint64_t{static_cast<uint32_t>(mem.size()) - 1} * su.units * su.unit_bytes < kGsMinRereadBytes) {
            continue;
        }
        const auto p_count = static_cast<uint32_t>(mem.size());
        for (uint32_t i = 0; i < p_count; ++i) {
            TT_FATAL(mem[i].first == mem[0].first + i, "key {}: participants not contiguous", key);
            TT_FATAL(i == 0 || mem[i].second == 0, "key {}: a later participant not in slot 0", key);
        }
        TT_FATAL(p_count <= 32 * kGsMaskWords, "key {}: {} participants", key, p_count);
        const uint32_t p0 = mem[0].first;
        const uint32_t p1 = mem.back().first + 1;
        const uint32_t first_slot = mem[0].second;
        const uint32_t per = su.units / p_count;
        const uint32_t extra = su.units % p_count;
        uint32_t u0 = su.first;
        for (uint32_t i = 0; i < p_count; ++i) {
            const auto [k, j] = mem[i];
            const uint32_t split = per + (i < extra ? 1U : 0U);
            std::array<uint32_t, kGsMaskWords> mask{};
            uint32_t ties = 0;
            for (uint32_t q = 0; q < p_count; ++q) {
                if (q == i) {
                    continue;
                }
                const uint32_t h0 = torus_hops(coords[k], coords[mem[q].first], 0, torus);
                const uint32_t h1 = torus_hops(coords[k], coords[mem[q].first], 1, torus);
                if (h1 < h0 || (h1 == h0 && (ties % 2) != 0)) {
                    mask[q >> 5U] |= 1U << (q & 31U);
                }
                ties += (h1 == h0) ? 1U : 0U;
            }
            namespace gsb = ::aten_gather::gs_block;
            auto& w = sp.gs_blocks[k];
            const uint32_t o = j * words_per;
            w[o + gsb::P0] = p0;
            w[o + gsb::P1] = p1;
            w[o + gsb::FIRST_SLOT] = first_slot;
            w[o + gsb::U0] = u0;
            w[o + gsb::NU] = split;
            w[o + gsb::OFF] = u0 * su.unit_bytes;
            w[o + gsb::BYTES] = split * su.unit_bytes;
            for (uint32_t m = 0; m < kGsMaskWords; ++m) {
                w[o + gsb::MASK + m] = mask[m];
            }
            u0 += split;
        }
        TT_FATAL(u0 == su.first + su.units, "key {}: slices do not cover the stage", key);
        any = true;
    }
    return any;
}

void plan_gather_direct(const Ctx& c, const DtypeGeo& dg, const GatherGeometry& g, AtenGatherPlan& plan) {
    TT_FATAL(c.index_padded == c.out_padded, "the index tile of an output tile shares its page");
    TT_FATAL(output_pages(c) == g.num_tiles, "gather: {} pages vs {}", output_pages(c), g.num_tiles);
    GatherDirectPlan dp;
    dp.g = g;
    dp.elem_bytes = dg.elem_bytes;
    dp.face_row_bytes = dg.face_row_bytes;
    dp.face_bytes = dg.face_bytes;
    dp.tile_bytes = output_page_bytes(c);
    TT_FATAL(dp.tile_bytes == dg.x_page_bytes && dp.tile_bytes == 4 * dg.face_bytes, "gather: tile bytes");
    dp.x_page_bytes = dg.x_page_bytes;
    dp.ids_face_row_bytes = dg.ids_face_row_bytes;
    dp.ids_face_bytes = dg.ids_face_bytes;
    dp.index_page_bytes = dg.index_page_bytes;
    dp.slot_elems = std::min(kTileH, g.out_rows) * kFaceW;  // the writer picks face column 1
    dp.slot_bytes = tt::round_up(dp.slot_elems * (kDirectLane + 4), kDirectLane);
    dp.sparse = g.out_rows <= kSparseWritesMaxRows ? 1U : 0U;
    plan.rect = CoreRangeSet(place_rectangle(g.num_tiles, c.grid, kPlacementOrigin));
    plan.assignment = work_assignment(plan.rect, g.num_tiles);
    plan.realization = Realization::GatherDirect;
    plan.detail = dp;
}

void plan_gather(const Ctx& c, Regime regime, AtenGatherPlan& plan) {
    const DtypeGeo dg = dtype_geometry(c);
    const GatherGeometry g = geometry_of(regime, c.x_shape, c.index_shape, c.attrs.dim, dg.elem_bytes).first;
    // _dense_picks: gather_cols blocks sparse in picks take the direct realization
    if (g.regime == ::aten_gather::regime::COLS &&
        gather_cols_direct(g.out_rows, g.x_col_tiles, g.compact != 0, from_end(c.index_shape, 1))) {
        plan_gather_direct(c, dg, g, plan);
        return;
    }
    TT_FATAL(g.stage_bytes <= RESIDENT_BUDGET_BYTES, "select_variant admits resident stages only");
    TT_FATAL(c.index_padded == c.out_padded, "the index tile of an output tile shares its page");
    TT_FATAL(output_pages(c) == g.num_tiles, "gather: {} pages vs {}", output_pages(c), g.num_tiles);
    GatherStagedPlan sp;
    sp.g = g;
    sp.elem_bytes = dg.elem_bytes;
    sp.face_row_bytes = dg.face_row_bytes;
    sp.face_bytes = dg.face_bytes;
    sp.tile_bytes = output_page_bytes(c);
    TT_FATAL(sp.tile_bytes == dg.x_page_bytes && sp.tile_bytes == 4 * dg.face_bytes, "gather: tile bytes");
    sp.x_page_bytes = dg.x_page_bytes;
    sp.ids_face_row_bytes = dg.ids_face_row_bytes;
    sp.ids_face_bytes = dg.ids_face_bytes;
    sp.index_page_bytes = dg.index_page_bytes;
    sp.stage_page_bytes = tt::round_up(g.stage_bytes, LANDING_ALIGN_BYTES);

    // I9 row bands: the R5 shared row is decided on whole tiles; where it applies the program keeps whole tiles
    const CoreRangeSet tile_rect(place_rectangle(g.num_tiles, c.grid, kPlacementOrigin));
    const bool r5 = shared_row_slices(g, work_assignment(tile_rect, g.num_tiles)).has_value();
    const uint32_t vr_all = std::min(kTileH, g.out_rows);
    uint32_t br = kTileH;
    if (!r5) {
        br = vr_all > kFaceH ? kFaceH : vr_all > 8 ? 8U : vr_all > 4 ? 4U : kTileH;
    }
    sp.band_rows = br;
    sp.bands = br >= kTileH ? 1U : tt::div_up(vr_all, br);
    if (sp.bands > 1) {
        auto [rect, work] = gather_band_assignment(c, g.num_tiles * sp.bands);
        plan.rect = std::move(rect);
        plan.assignment = std::move(work);
    } else {
        plan.rect = tile_rect;
        plan.assignment = work_assignment(plan.rect, g.num_tiles);
    }
    sp.sparse = (sp.bands == 1 && g.out_rows <= kSparseWritesMaxRows) ? 1U : 0U;
    uint32_t max_blocks = 1;
    for (const CoreWork& w : plan.assignment) {
        if (w.count != 0) {
            max_blocks = std::max(max_blocks, ((w.first + w.count - 1) / g.inner) - (w.first / g.inner) + 1);
        }
    }
    sp.stage_depth = (max_blocks >= 2 && 2ULL * sp.stage_page_bytes <= RESIDENT_BUDGET_BYTES) ? 2U : 1U;
    sp.num_trisc = g.out_rows < kTriscMinOutRows ? 0U : 3U;
    sp.cum = sp.num_trisc != 0 ? kPickCumTrisc : kPickCum2Risc;

    const auto slices = sp.bands == 1 ? shared_row_slices(g, plan.assignment) : std::nullopt;
    const auto [root_x, root_y] = noc_xy(c, CoreCoord(0, 0));
    sp.root_noc = CoreCoord(root_x, root_y);
    std::vector<std::pair<uint32_t, uint32_t>> coords;
    coords.reserve(plan.assignment.size());
    for (const CoreWork& w : plan.assignment) {
        coords.push_back(noc_xy(c, w.core));
    }
    sp.gs_on = false;
    if (slices.has_value()) {
        sp.slices = *slices;
    } else {
        const std::pair<int64_t, int64_t> torus = c.device->arch() == tt::ARCH::WORMHOLE_B0
                                                      ? std::pair<int64_t, int64_t>{10, 12}
                                                      : std::pair<int64_t, int64_t>{17, 12};
        sp.gs_on = group_plan(sp, plan.assignment, coords, torus);
    }
    if (sp.gs_on) {
        for (const auto& [cx, cy] : coords) {
            sp.noc_table.push_back(cx | (cy << 16U));
        }
    }
    plan.realization = Realization::GatherStaged;
    plan.detail = std::move(sp);
}

AtenGatherPlan build_plan(const Ctx& c) {
    AtenGatherPlan plan;
    const Regime regime = select_regime(c.attrs.mode, c.x_shape, c.index_shape, c.attrs.dim, c.x.element_size());
    switch (regime) {
        case Regime::RowGather: plan_row_gather(c, plan); break;
        case Regime::TileGather: plan_tile_gather(c, plan); break;
        case Regime::ColSelect: plan_col_select(c, plan); break;
        default: plan_gather(c, regime, plan); break;
    }
    return plan;
}

void append_dims(std::vector<uint64_t>& key, const Dims& d) {
    key.push_back(d.size());
    key.insert(key.end(), d.begin(), d.end());
}

}  // namespace

GatherGeometry gather_geometry(
    Regime regime, const ttnn::Shape& x_shape, const ttnn::Shape& index_shape, uint32_t dim, uint32_t elem_bytes) {
    return geometry_of(regime, dims_of(x_shape), dims_of(index_shape), dim, elem_bytes).first;
}

Regime select_variant(
    GatherMode mode, const ttnn::Shape& x_shape, const ttnn::Shape& index_shape, uint32_t dim, uint32_t elem_bytes) {
    return select_regime(mode, dims_of(x_shape), dims_of(index_shape), dim, elem_bytes);
}

RealizationChoice choose_realization(const AtenGatherParams& attrs, const Tensor& x, const Tensor& index) {
    const ttnn::Shape& xs = x.logical_shape();
    const ttnn::Shape& is = index.logical_shape();
    const auto rank = static_cast<uint32_t>(xs.rank());
    RealizationChoice choice;
    switch (regime_of(attrs.mode, rank, attrs.dim)) {
        case Regime::RowGather: {
            const tt::tt_metal::IDevice& device = *x.device();
            const CoreCoord grid = device.compute_with_storage_grid_size();
            const RowGatherGeometry g = row_gather_counts(attrs.mode, x, index);
            if (span_rows(g, grid)) {
                const uint32_t banks = read_banks(device, x.memory_config().buffer_type(), grid);
                choice.realization = Realization::RowGatherSpan;
                choice.split_read_nocs = span_split(g, grid, banks);
            } else {
                choice.realization = Realization::RowGatherColumn;
            }
            break;
        }
        case Regime::TileGather: choice.realization = Realization::TileGather; break;
        case Regime::ColSelect: choice.realization = Realization::ColSelect; break;
        case Regime::GatherCols: {
            // geometry_of's gather_cols out_rows, x_col_tiles and compact
            const uint32_t out_rows = rank >= 2 ? is[-2] : 1U;
            const uint32_t x_col_tiles = tiles_along(xs[-1], kTileW);
            const bool compact = cols_compact(out_rows, x_col_tiles, kFaceH * kFaceW * x.element_size());
            const bool direct = gather_cols_direct(out_rows, x_col_tiles, compact, is[-1]);
            choice.realization = direct ? Realization::GatherDirect : Realization::GatherStaged;
            break;
        }
        default: choice.realization = Realization::GatherStaged; break;
    }
    return choice;
}

const AtenGatherPlan& solve_plan(
    const AtenGatherParams& attrs, const Tensor& x, const Tensor& index, const Tensor& output) {
    tt::tt_metal::IDevice* device = x.device();
    const Ctx c{
        .attrs = attrs,
        .x = x,
        .index = index,
        .output = output,
        .device = device,
        .grid = device->compute_with_storage_grid_size(),
        .x_shape = dims_of(x.logical_shape()),
        .x_padded = dims_of(x.padded_shape()),
        .index_shape = dims_of(index.logical_shape()),
        .index_padded = dims_of(index.padded_shape()),
        .out_padded = dims_of(output.padded_shape()),
    };
    std::vector<uint64_t> key{
        static_cast<uint64_t>(attrs.mode),
        attrs.dim,
        static_cast<uint64_t>(x.dtype()),
        static_cast<uint64_t>(index.dtype()),
        static_cast<uint64_t>(x.memory_config().buffer_type()),
        static_cast<uint64_t>(index.memory_config().buffer_type()),
        x.buffer()->aligned_page_size(),
        index.buffer()->aligned_page_size(),
        output.buffer()->num_pages(),
        output.buffer()->aligned_page_size(),
        static_cast<uint64_t>(device->id()),
        static_cast<uint64_t>(device->arch()),
        c.grid.x,
        c.grid.y,
    };
    append_dims(key, c.x_shape);
    append_dims(key, c.x_padded);
    append_dims(key, c.index_shape);
    append_dims(key, c.index_padded);
    append_dims(key, c.out_padded);

    static std::mutex memo_mutex;
    static ttsl::Indestructible<std::map<std::vector<uint64_t>, AtenGatherPlan>> memo;
    const std::lock_guard<std::mutex> lock(memo_mutex);
    auto& plans = memo.get();
    if (auto it = plans.find(key); it != plans.end()) {
        return it->second;
    }
    AtenGatherPlan plan = build_plan(c);
    return plans.emplace(std::move(key), std::move(plan)).first->second;
}

}  // namespace ttnn::operations::aten_gather::planner
