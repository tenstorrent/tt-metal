// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The planner of aten_scatter: aten_scatter_program_descriptor.py's solves, branch for branch, in integers (and the
// fixed-region Poisson tail in double, as the Python computes it).

#include "aten_scatter_planner.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>

namespace ttnn::operations::aten_scatter::planner {

namespace {

constexpr uint64_t PL_TILE = tt::constants::TILE_HEIGHT;  // a tile is 32 x 32 elements
constexpr uint64_t PL_FACE_ROWS = tt::constants::FACE_HEIGHT;
constexpr uint64_t PL_FACES_PER_TILE =
    tt::constants::TILE_HW / (tt::constants::FACE_HEIGHT * tt::constants::FACE_WIDTH);
// scatter_route constants (kernels/scatter_route_args.hpp, scatter_route_apply.hpp)
constexpr uint64_t PL_SC_DM_ROUTERS = ::aten_scatter::SC_DM_ROUTERS;
constexpr uint64_t PL_SC_OWNER_RISCS = 2;
constexpr uint64_t PL_SC_MAX_TRIDS = 15;
constexpr uint64_t PL_SC_ALIGN = 64;
constexpr uint64_t PL_SC_ELEM_OFFSET_BITS = 20;
constexpr uint64_t PL_SC_TILE_ELEMS_LOG2 = 10;
constexpr uint64_t PL_SC_MIN_UNIT_LOG2 = 5;
constexpr uint64_t PL_SC_COMPACT_OFFSET_BITS = 16;
constexpr uint64_t PL_SC_L1_GRANULE = 16;
constexpr uint64_t PL_SC_APPLY_SLOT_BYTES = (2 * 16) + (3 * 2 * 4);
constexpr uint64_t PL_SIGNAL_PAGE_BYTES = ::aten_scatter::SIGNAL_PAGE_BYTES;
constexpr uint64_t PL_SC_SIGNAL_PAGES = ::aten_scatter::SC_SIGNAL_PAGES;
// index_reduce constants (kernels/index_reduce_args.hpp, index_reduce_combine.hpp)
constexpr uint64_t PL_IR_SLOTS = 8;
constexpr uint64_t PL_IR_SLOT_BYTES = 64;
constexpr uint64_t PL_IR_ACC_ROW_BYTES = ::index_reduce::ACC_ROW_BYTES;
constexpr uint64_t PL_IR_LANE_BYTES = ::index_reduce::LANE_BYTES;
constexpr uint64_t PL_IR_FLAG_BYTES = ::index_reduce::FLAG_BYTES;
constexpr uint64_t PL_IR_ROW_PIECE_SLOT = ::index_reduce::ROW_PIECE_SLOT;

uint32_t pl_u32(uint64_t v) {
    TT_FATAL(v <= UINT32_MAX, "aten_scatter: planner value {} exceeds 32 bits", v);
    return static_cast<uint32_t>(v);
}

uint64_t pl_prod(const std::vector<uint32_t>& dims, size_t begin, size_t end) {
    uint64_t p = 1;
    for (size_t i = begin; i < end; ++i) {
        p *= dims[i];
    }
    return p;
}

// _last_valid: valid lines of the last tile along an extent (1..32).
uint64_t pl_last_valid(uint64_t extent) { return extent - (PL_TILE * (tt::div_up<uint64_t, uint64_t>(extent, PL_TILE) - 1)); }

// _launch_rectangle: the smallest-area w x h (w <= gx, h <= gy) holding >= needed cores; the smallest h on a tie.
std::pair<uint32_t, uint32_t> pl_launch_rectangle(uint64_t needed, uint64_t gx, uint64_t gy) {
    std::optional<std::pair<uint64_t, uint64_t>> best;
    for (uint64_t h = 1; h <= gy; ++h) {
        const uint64_t w = tt::div_up<uint64_t, uint64_t>(needed, h);
        if (w > gx) {
            continue;
        }
        if (!best.has_value() || w * h < best->first * best->second) {
            best = std::pair{w, h};
        }
    }
    TT_FATAL(best.has_value(), "aten_scatter: {} cores do not fit the {}x{} grid", needed, gx, gy);
    return {pl_u32(best->first), pl_u32(best->second)};
}

// _grid_split (without the per-core args: core_units gives them).
GridSplit pl_grid_split(const CoreCoord& grid, uint64_t total_units, uint64_t min_units_per_core) {
    const uint64_t cores = static_cast<uint64_t>(grid.x) * grid.y;
    const uint64_t needed = std::max<uint64_t>(1, std::min(cores, tt::div_up<uint64_t, uint64_t>(total_units, min_units_per_core)));
    const auto [w, h] = pl_launch_rectangle(needed, grid.x, grid.y);
    const uint64_t num_cores = static_cast<uint64_t>(w) * h;
    return GridSplit{
        .w = w,
        .h = h,
        .total_units = pl_u32(total_units),
        .max_units_per_core = pl_u32(tt::div_up<uint64_t, uint64_t>(total_units, num_cores)),
    };
}

// _tile_view: (leading dims, rows, columns); a 1-D tensor is one row.
struct TileView {
    std::vector<uint32_t> lead;
    uint64_t rows;
    uint64_t cols;
};
TileView pl_tile_view(const std::vector<uint32_t>& shape) {
    if (shape.size() == 1) {
        return {{}, 1, shape[0]};
    }
    return {std::vector<uint32_t>(shape.begin(), shape.end() - 2), shape[shape.size() - 2], shape.back()};
}

std::vector<uint64_t> pl_suffix_strides(const std::vector<uint32_t>& dims) {
    std::vector<uint64_t> strides(dims.size());
    uint64_t acc = 1;
    for (size_t k = dims.size(); k-- > 0;) {
        strides[k] = acc;
        acc *= dims[k];
    }
    return strides;
}

// _src_view's src shape: the tensor's, or for a number src the region (x's shape with len(index) at d).
std::vector<uint32_t> pl_src_shape(const PlanInputs& in) {
    if (!in.src_shape.empty()) {
        return in.src_shape;
    }
    std::vector<uint32_t> region = in.x_shape;
    region[in.dim] = in.index_shape[0];
    return region;
}

// --- index_copy rows / outer: _src_tile_program ----------------------------------------------------------------
SrcTilePlan pl_src_tile(const PlanInputs& in) {
    const bool rows = in.variant == Variant::ROWS;
    const std::vector<uint32_t>& x = in.x_shape;
    const size_t rank = x.size();
    const uint64_t n = in.index_shape[0];
    const std::vector<uint32_t> src_shape = pl_src_shape(in);
    const uint64_t tile_bytes = in.geo.tile_bytes;

    SrcTilePlan p{};
    p.n = pl_u32(n);
    p.Wt = pl_u32(tt::div_up<uint64_t, uint64_t>(x[rank - 1], PL_TILE));
    p.Wv = pl_u32(pl_last_valid(x[rank - 1]));
    uint64_t src_rows = 0;
    uint64_t value_tiles = 1;
    if (rows) {
        p.H = x[in.dim];
        p.Ht_x = pl_u32(tt::div_up<uint64_t, uint64_t>(p.H, PL_TILE));
        p.Ht_s = pl_u32(tt::div_up<uint64_t, uint64_t>(n, PL_TILE));
        src_rows = n;
        value_tiles = p.Wv == PL_TILE ? 1 : 2;
        p.partial = p.Wv < PL_TILE;
        p.whole_tiles = false;
    } else {
        p.D = x[in.dim];
        p.Ht = pl_u32(tt::div_up<uint64_t, uint64_t>(x[rank - 2], PL_TILE));
        p.Hv = pl_u32(pl_last_valid(x[rank - 2]));
        p.slice_tiles = pl_u32(pl_prod(x, in.dim + 1, rank - 2) * p.Ht * p.Wt);
        src_rows = x[rank - 2];
        value_tiles = (p.Hv == PL_TILE && p.Wv == PL_TILE) ? 1 : 4;
        p.partial = p.Hv < PL_TILE || p.Wv < PL_TILE;
        p.whole_tiles = true;
    }

    const uint64_t src_tile_rows = tt::div_up<uint64_t, uint64_t>(src_rows, PL_TILE);
    const uint64_t src_tile_cols = tt::div_up<uint64_t, uint64_t>(src_shape.back(), PL_TILE);
    const uint64_t total_src_tiles = pl_prod(src_shape, 0, src_shape.size() - 2) * src_tile_rows * src_tile_cols;
    const uint64_t min_per_core = in.src_is_value ? MIN_VALUE_TILES_PER_CORE : MIN_SRC_TILES_PER_CORE;
    p.split = pl_grid_split(in.grid, total_src_tiles, min_per_core);
    const uint64_t max_core_tiles = p.split.max_units_per_core;

    const uint64_t block = std::max<uint64_t>(1, std::min<uint64_t>(max_core_tiles, MAX_BLOCK_BYTES / tile_bytes));
    p.block_src_tiles = pl_u32(block);
    p.src_block_depth = max_core_tiles > block ? STREAMED_SRC_BLOCK_DEPTH : 1;
    if (rows) {
        p.index_pages = pl_u32(std::min<uint64_t>(p.Ht_s, tt::div_up<uint64_t, uint64_t>(block + p.Wt - 1, p.Wt)));
    } else {
        TT_FATAL(p.slice_tiles != 0, "aten_scatter: an outer index_copy slice holds no tile");
        p.index_pages = pl_u32(std::min<uint64_t>(block, ((block + p.slice_tiles - 2) / p.slice_tiles) + 1));
    }
    p.src_cb_bytes = pl_u32(in.src_is_value ? value_tiles * tile_bytes : p.src_block_depth * block * tile_bytes);
    const uint64_t max_block_writes = 2 * block * std::min<uint64_t>(src_rows, PL_TILE);
    p.split_writes = rows && !in.src_is_value && ROWS_SPLIT_WRITES && (p.src_block_depth == 1 || ROWS_SPLIT_STREAMED) &&
                     max_block_writes >= ROWS_SPLIT_MIN_WRITES;
    p.posted = rows ? ROWS_POSTED_WRITES : 0;

    p.src_rows = pl_u32(src_rows);
    p.src_tile_rows = pl_u32(src_tile_rows);
    p.src_tile_cols = pl_u32(src_tile_cols);
    p.src_cols_valid = pl_u32(pl_last_valid(src_shape.back()));
    return p;
}

// --- index_copy cols: _cols_descriptor ---------------------------------------------------------------------------
ColsPlan pl_cols(const PlanInputs& in) {
    const std::vector<uint32_t>& x = in.x_shape;
    const size_t rank = x.size();
    ColsPlan p{};
    const uint64_t B = rank > 2 ? pl_prod(x, 0, rank - 2) : 1;
    const uint64_t H = rank >= 2 ? x[rank - 2] : 1;
    const uint64_t W = x[rank - 1];
    const uint64_t Wt_x = tt::div_up<uint64_t, uint64_t>(W, PL_TILE);
    const uint64_t n = in.index_shape[0];
    const uint64_t Nt = tt::div_up<uint64_t, uint64_t>(n, PL_TILE);
    const uint64_t slot_bytes = 2ULL * in.geo.face_bytes;
    const uint64_t unit_rows = COLS_UNIT_ROWS;
    TT_FATAL(PL_FACE_ROWS % unit_rows == 0, "COLS_UNIT_ROWS must divide 16 (a unit never crosses a face-row half)");

    const uint64_t units_per_matrix = tt::div_up<uint64_t, uint64_t>(H, unit_rows);
    const uint64_t row_units = B * units_per_matrix;
    const uint64_t grid_cores = static_cast<uint64_t>(in.grid.x) * in.grid.y;
    const uint64_t want_groups = std::max<uint64_t>(1, std::min(Wt_x, grid_cores / row_units));
    const uint64_t group_cols = tt::div_up<uint64_t, uint64_t>(Wt_x, want_groups);
    const uint64_t col_groups = tt::div_up<uint64_t, uint64_t>(Wt_x, group_cols);
    const uint64_t total_units = row_units * col_groups;
    p.split = pl_grid_split(in.grid, total_units, MIN_COLS_UNITS_PER_CORE);
    const uint64_t max_core_units = p.split.max_units_per_core;

    auto block_bytes = [&](uint64_t cols) {
        return (cols * slot_bytes) + (std::min(group_cols, PL_TILE * cols) * slot_bytes);
    };
    uint64_t block_src_cols = Nt;
    while (block_src_cols > 1 && block_bytes(block_src_cols) > MAX_BLOCK_BYTES) {
        block_src_cols = tt::div_up<uint64_t, uint64_t>(block_src_cols, 2);
    }
    const uint64_t blocks = tt::div_up<uint64_t, uint64_t>(Nt, block_src_cols);
    const uint64_t x_slots = std::min(group_cols, PL_TILE * block_src_cols);
    const uint64_t src_block_depth = max_core_units * blocks > 1 ? STREAMED_SRC_BLOCK_DEPTH : 1;
    const uint64_t map_bytes = tt::div_up<uint64_t, uint64_t>(2 * group_cols, 16) * 16;
    const uint64_t plan_bytes = 16 + map_bytes + (8 * x_slots) + (12 * PL_TILE * block_src_cols);

    p.slot_bytes = pl_u32(slot_bytes);
    p.W = pl_u32(W);
    p.H = pl_u32(H);
    p.Ht = pl_u32(tt::div_up<uint64_t, uint64_t>(H, PL_TILE));
    p.Wt_x = pl_u32(Wt_x);
    p.Nt = pl_u32(Nt);
    p.n = pl_u32(n);
    p.unit_rows = pl_u32(unit_rows);
    p.units_per_matrix = pl_u32(units_per_matrix);
    p.row_units = pl_u32(row_units);
    p.group_cols = pl_u32(group_cols);
    p.block_src_cols = pl_u32(block_src_cols);
    p.x_slots = pl_u32(x_slots);
    p.plan_bytes = pl_u32(plan_bytes);
    p.src_cb_bytes = pl_u32(in.src_is_value ? slot_bytes : src_block_depth * block_src_cols * slot_bytes);
    return p;
}

// --- index_copy with a reduce: _index_reduce_descriptor ------------------------------------------------------------
struct IrRegions {
    std::array<uint32_t, ::aten_scatter::cb::IR_SYNC + 1> regions;  // by CB id (cb::IR_*)
    uint64_t unit_bytes;
};
IrRegions pl_ir_l1(
    DimKind kind,
    uint64_t E,
    uint64_t num_keys,
    uint64_t U,
    uint64_t stage_pieces,
    uint64_t R,
    uint64_t face_row_bytes,
    uint64_t stage_bufs) {
    const uint64_t xslot = tt::round_up<uint64_t, uint64_t>((R * face_row_bytes) + 32, 64);
    const uint64_t piece_slot = kind == DimKind::ROWS ? PL_IR_ROW_PIECE_SLOT : xslot;
    const uint64_t unit_bytes = xslot + (R * PL_IR_ACC_ROW_BYTES) + PL_IR_LANE_BYTES + PL_IR_FLAG_BYTES;
    namespace cb = ::aten_scatter::cb;
    IrRegions r{};
    r.regions[cb::IR_ENTRIES] = pl_u32(tt::round_up<uint64_t, uint64_t>(4 * E, 64));
    r.regions[cb::IR_BUCKETS] = pl_u32(tt::round_up<uint64_t, uint64_t>((4 * (num_keys + 1)) + (8 * E), 64));
    r.regions[cb::IR_UNITS] = pl_u32(tt::round_up<uint64_t, uint64_t>(U * unit_bytes, 64));
    r.regions[cb::IR_STAGE] = pl_u32(tt::round_up<uint64_t, uint64_t>(stage_bufs * stage_pieces * piece_slot, 64));
    r.regions[cb::IR_SYNC] = pl_u32(PL_IR_SLOTS * PL_IR_SLOT_BYTES);
    r.unit_bytes = unit_bytes;
    return r;
}

IndexReducePlan pl_index_reduce(const PlanInputs& in) {
    const std::vector<uint32_t>& x = in.x_shape;
    const size_t rank = x.size();
    const uint32_t d = in.dim;
    const DimKind kind =
        (rank == 1 || d == rank - 1) ? DimKind::COLS : (d == rank - 2 ? DimKind::ROWS : DimKind::OUTER);
    const uint64_t n = in.index_shape[0];
    const uint64_t D = x[d];
    const TileView xv = pl_tile_view(x);
    const uint64_t H = xv.rows;
    const uint64_t W = xv.cols;
    const uint64_t Ht = tt::div_up<uint64_t, uint64_t>(H, PL_TILE);
    const uint64_t Wt = tt::div_up<uint64_t, uint64_t>(W, PL_TILE);
    const uint64_t inner = kind == DimKind::OUTER ? pl_prod(x, d + 1, rank - 2) : 1;
    const uint64_t src_Ht = kind == DimKind::ROWS ? tt::div_up<uint64_t, uint64_t>(n, PL_TILE) : Ht;
    const uint64_t src_Wt = kind == DimKind::COLS ? tt::div_up<uint64_t, uint64_t>(n, PL_TILE) : Wt;
    const uint64_t x_tiles = pl_prod(xv.lead, 0, xv.lead.size()) * Ht * Wt;

    const uint64_t risc_target = REDUCE_UNITS_PER_RISC * 2ULL * in.grid.x * in.grid.y;
    uint64_t rlog = 4;
    while (rlog > 0 && PL_FACES_PER_TILE * x_tiles * (PL_FACE_ROWS >> rlog) < risc_target) {
        --rlog;
    }
    const uint64_t R = 1ULL << rlog;
    const uint64_t units = PL_FACES_PER_TILE * x_tiles * (PL_FACE_ROWS >> rlog);

    const uint64_t bands = kind == DimKind::OUTER ? D : tt::div_up<uint64_t, uint64_t>(D, kind == DimKind::ROWS ? R : 16);
    uint64_t key_shift = 0;
    while (tt::div_up<uint64_t, uint64_t>(bands, 1ULL << key_shift) > REDUCE_MAX_KEYS) {
        ++key_shift;
    }
    const uint64_t num_keys = tt::div_up<uint64_t, uint64_t>(bands, 1ULL << key_shift);
    const uint64_t entry_cap = std::max<uint64_t>(PL_TILE, REDUCE_ENTRY_BLOCK_ENTRIES / PL_TILE * PL_TILE);
    const uint64_t E = std::min(tt::round_up<uint64_t, uint64_t>(n, PL_TILE), entry_cap);
    TT_FATAL(E <= (1ULL << 16), "entry block {} exceeds the bucket list word's 16-bit entry id", E);

    IndexReducePlan p{};
    p.split = pl_grid_split(in.grid, units, REDUCE_MIN_UNITS_PER_CORE);
    const uint64_t risc_units = tt::div_up<uint64_t, uint64_t>(p.split.max_units_per_core, 2);
    const uint64_t stage_pieces = std::max<uint64_t>(1, REDUCE_STAGE_PIECES);
    const uint64_t stage_bufs = REDUCE_STAGE_BUFS;
    const uint64_t face_row_bytes = in.geo.face_row_bytes;
    const uint64_t unit_bytes = pl_ir_l1(kind, E, num_keys, 1, stage_pieces, R, face_row_bytes, stage_bufs).unit_bytes;
    const uint64_t U = std::max<uint64_t>(1, std::min(risc_units, REDUCE_UNIT_BLOCK_BYTES / unit_bytes));

    p.kind = kind;
    p.rlog = pl_u32(rlog);
    p.n = pl_u32(n);
    p.D = pl_u32(D);
    p.H = pl_u32(H);
    p.Ht = pl_u32(Ht);
    p.Wt = pl_u32(Wt);
    p.inner = pl_u32(inner);
    p.src_Ht = pl_u32(src_Ht);
    p.src_Wt = pl_u32(src_Wt);
    p.key_shift = pl_u32(key_shift);
    p.num_keys = pl_u32(num_keys);
    p.entry_block = pl_u32(E);
    p.unit_block = pl_u32(U);
    p.stage_pieces = pl_u32(stage_pieces);
    p.stage_bufs = pl_u32(stage_bufs);
    p.Wv = pl_u32(pl_last_valid(W));
    p.partial_cols = W % PL_TILE != 0;
    p.index_mcast = n <= E;
    p.region_bytes = pl_ir_l1(kind, E, num_keys, U, stage_pieces, R, face_row_bytes, stage_bufs).regions;
    return p;
}

// --- scatter: _scatter_descriptor ----------------------------------------------------------------------------------
using LeadDim = std::array<uint64_t, 3>;

// _scatter_lead_walk
std::vector<LeadDim> pl_lead_walk(
    const std::vector<uint32_t>& Li,
    const std::vector<uint32_t>& Lx,
    const std::vector<uint32_t>& Ls,
    std::optional<uint32_t> d_lead) {
    const auto sx = pl_suffix_strides(Lx);
    const auto ss = pl_suffix_strides(Ls);
    std::vector<LeadDim> walk;
    for (size_t k = 0; k < Li.size(); ++k) {
        const uint64_t e = Li[k];
        if (e == 1) {
            continue;
        }
        const LeadDim dim{e, (d_lead.has_value() && k == *d_lead) ? 0 : sx[k], ss[k]};
        if (!walk.empty() && walk.back()[1] == dim[0] * dim[1] && walk.back()[2] == dim[0] * dim[2]) {
            walk.back() = LeadDim{walk.back()[0] * dim[0], dim[1], dim[2]};
        } else {
            walk.push_back(dim);
        }
    }
    TT_FATAL(walk.size() <= SC_MAX_LEAD, "aten_scatter: {} leading dims exceed {}", walk.size(), SC_MAX_LEAD);
    return walk;
}

// _slice_tiles
uint64_t pl_slice_tiles(uint64_t p, uint64_t routers, uint64_t s_count, uint64_t unit_rows) {
    const uint64_t U = unit_rows != 0 ? s_count * unit_rows : s_count;
    const uint64_t b = tt::div_up<uint64_t, uint64_t>(p * U, routers);
    const uint64_t e = tt::div_up<uint64_t, uint64_t>((p + 1) * U, routers);
    if (e <= b) {
        return 0;
    }
    if (unit_rows == 0) {
        return e - b;
    }
    return ((e - 1) / unit_rows) - (b / unit_rows) + 1;
}

// _poisson_tail
double pl_poisson_tail(double lam, uint64_t c) {
    if (lam <= 0) {
        return 0.0;
    }
    double cdf = 0.0;
    for (uint64_t k = 0; k <= c; ++k) {
        const auto kd = static_cast<double>(k);
        cdf += std::exp(-lam + (kd * std::log(lam)) - std::lgamma(kd + 1));
    }
    return std::max(0.0, 1.0 - cdf);
}

uint64_t pl_span(uint64_t face_bytes, uint64_t face_row_bytes, uint64_t v) {
    const uint64_t face_rows = face_bytes / face_row_bytes;
    if (v >= 2 * face_rows) {
        return 4 * face_bytes;
    }
    return v <= face_rows ? face_bytes + (v * face_row_bytes) : (3 * face_bytes) + ((v - face_rows) * face_row_bytes);
}

ScatterPlan pl_scatter(const PlanInputs& in) {
    const DtypeGeometry& geo = in.geo;
    const uint64_t tile_bytes = geo.tile_bytes;
    const std::vector<uint32_t>& x_shape = in.x_shape;
    const size_t rank = x_shape.size();
    const uint32_t d = in.dim;
    const bool reduce = in.reduce != AtenScatterReduce::NONE;
    const std::vector<uint32_t>& i_shape = in.index_shape;
    const std::vector<uint32_t>& s_shape = in.src_is_value ? i_shape : in.src_shape;

    DimKind kind = DimKind::OUTER;
    std::optional<uint32_t> d_lead;
    if (rank == 1 || d == rank - 1) {
        kind = DimKind::COLS;
    } else if (d == rank - 2) {
        kind = DimKind::ROWS;
    } else {
        d_lead = d;
    }

    const TileView xv = pl_tile_view(x_shape);
    const TileView iv = pl_tile_view(i_shape);
    const TileView sv = pl_tile_view(s_shape);
    const uint64_t Ht_x = tt::div_up<uint64_t, uint64_t>(xv.rows, PL_TILE);
    const uint64_t Wt_x = tt::div_up<uint64_t, uint64_t>(xv.cols, PL_TILE);
    const uint64_t Ht_i = tt::div_up<uint64_t, uint64_t>(iv.rows, PL_TILE);
    const uint64_t Wt_i = tt::div_up<uint64_t, uint64_t>(iv.cols, PL_TILE);
    const uint64_t Ht_s = tt::div_up<uint64_t, uint64_t>(sv.rows, PL_TILE);
    const uint64_t Wt_s = tt::div_up<uint64_t, uint64_t>(sv.cols, PL_TILE);
    const auto walk = pl_lead_walk(iv.lead, xv.lead, sv.lead, d_lead);
    const uint64_t dstride_tiles = kind == DimKind::OUTER ? pl_suffix_strides(xv.lead)[d] * Ht_x * Wt_x : 0;

    const uint64_t x_tiles = pl_prod(xv.lead, 0, xv.lead.size()) * Ht_x * Wt_x;
    const uint64_t index_tiles = pl_prod(iv.lead, 0, iv.lead.size()) * Ht_i * Wt_i;
    const uint64_t index_elems = pl_prod(i_shape, 0, i_shape.size());

    // --- cores ---
    const uint64_t grid_cores = static_cast<uint64_t>(in.grid.x) * in.grid.y;
    const uint64_t reduce_bytes = reduce ? 8 * PL_TILE * PL_TILE : 0;
    uint64_t owner_cap = std::max<uint64_t>(
        2,
        std::min<uint64_t>(
            1ULL << (PL_SC_ELEM_OFFSET_BITS - 10), SCATTER_OWNER_IMAGE_BYTES / (tile_bytes + reduce_bytes)));
    const uint64_t needed =
        std::max({uint64_t{1}, tt::div_up<uint64_t, uint64_t>(index_elems, SCATTER_MIN_ELEMS_PER_CORE), tt::div_up<uint64_t, uint64_t>(x_tiles, owner_cap)});
    const auto [w, h] = pl_launch_rectangle(std::min(grid_cores, needed), in.grid.x, in.grid.y);
    const uint64_t num_cores = static_cast<uint64_t>(w) * h;
    uint64_t unit_log2 = PL_SC_TILE_ELEMS_LOG2;
    if (reduce) {
        while (unit_log2 > PL_SC_MIN_UNIT_LOG2 &&
               (x_tiles << (PL_SC_TILE_ELEMS_LOG2 - unit_log2)) < SCATTER_REDUCE_UNITS_PER_CORE * num_cores) {
            --unit_log2;
        }
    }
    const uint64_t unit_shift = PL_SC_TILE_ELEMS_LOG2 - unit_log2;
    const uint64_t x_units = x_tiles << unit_shift;
    owner_cap = std::max<uint64_t>(
        2,
        std::min(
            {uint64_t{(uint64_t{1} << PL_SC_ELEM_OFFSET_BITS) >> unit_log2},
             uint64_t{1} << 10,
             (uint64_t{SCATTER_OWNER_IMAGE_BYTES} << unit_shift) / (tile_bytes + reduce_bytes)}));
    const uint64_t owner_tiles = std::min(owner_cap, std::max<uint64_t>(2, tt::div_up<uint64_t, uint64_t>(x_units, num_cores)));
    const uint64_t num_owners = tt::div_up<uint64_t, uint64_t>(x_units, owner_tiles);
    const uint64_t rounds = tt::div_up<uint64_t, uint64_t>(num_owners, num_cores);
    TT_FATAL(x_units < (1ULL << 20), "x too large for the owner division (owner_of: unit < 2^20)");
    const uint64_t owner_magic = tt::div_up<uint64_t, uint64_t>(1ULL << 32, owner_tiles);
    const uint64_t unit_elems = 1ULL << unit_log2;
    const bool dense = !reduce && index_elems >= SCATTER_DENSE_MIN_ELEMS_PER_X_TILE * x_tiles;

    // --- senders ---
    const uint64_t q_split = index_tiles / num_cores;
    const uint64_t r_split = index_tiles % num_cores;
    std::vector<uint64_t> split_counts;  // the distinct per-core tile counts of _split
    if (r_split > 0) {
        split_counts.push_back(q_split + 1);
    }
    if (r_split < num_cores) {
        split_counts.push_back(q_split);
    }
    const uint64_t num_senders = std::min(num_cores, index_tiles);
    const uint64_t max_core_tiles = tt::div_up<uint64_t, uint64_t>(index_tiles, num_cores);
    const uint64_t v_max = std::min<uint64_t>(PL_TILE, iv.rows);
    const uint64_t core_records = max_core_tiles * PL_TILE * v_max;
    const bool compact =
        geo.face_row_bytes / PL_FACE_ROWS == 2 && owner_tiles * unit_elems <= (1ULL << PL_SC_COMPACT_OFFSET_BITS);
    const uint64_t record_bytes = compact ? 4 : 8;
    const uint64_t granule = PL_SC_L1_GRANULE / record_bytes;

    const uint64_t idx_slot = tt::round_up<uint64_t, uint64_t>(pl_span(geo.index_face_bytes, geo.index_face_row_bytes, v_max), PL_SC_ALIGN);
    const uint64_t src_slot =
        in.src_is_value ? 0 : tt::round_up<uint64_t, uint64_t>(pl_span(geo.face_bytes, geo.face_row_bytes, v_max), PL_SC_ALIGN);

    auto slicing = [&](uint64_t routers) {
        const uint64_t unit_rows = max_core_tiles >= routers ? 0 : v_max;
        uint64_t most = 0;
        for (uint64_t p = 0; p < routers; ++p) {
            for (const uint64_t count : split_counts) {
                most = std::max(most, pl_slice_tiles(p, routers, count, unit_rows));
            }
        }
        return std::pair{unit_rows, std::max<uint64_t>(1, most)};
    };

    const uint64_t block_cap = std::max<uint64_t>(1, SCATTER_SENDER_BLOCK_BYTES / (idx_slot + src_slot));
    uint64_t triscs = std::max<uint64_t>(0, std::min<uint64_t>(3, SCATTER_ROUTER_TRISCS));
    if (core_records < SCATTER_TRISC_MIN_ELEMS_PER_CORE) {
        triscs = 0;
    }
    uint64_t routers = PL_SC_DM_ROUTERS + triscs;
    auto [slice_unit_rows, slice_tiles] = slicing(routers);
    if (triscs != 0 && slice_tiles > block_cap) {
        triscs = 0;
        routers = PL_SC_DM_ROUTERS;
        std::tie(slice_unit_rows, slice_tiles) = slicing(routers);
    }
    const uint64_t block_tiles = std::min(slice_tiles, block_cap);
    const uint64_t owner_riscs = dense ? PL_SC_OWNER_RISCS : 1;
    const uint64_t appliers = owner_riscs == PL_SC_OWNER_RISCS ? std::min<uint64_t>(triscs, SCATTER_APPLY_TRISCS) : 0;
    uint64_t recv_records =
        std::max(granule, std::min(SCATTER_RECV_BYTES / record_bytes / owner_riscs, tt::round_up<uint64_t, uint64_t>(index_elems, granule)));
    recv_records -= recv_records % granule;

    // --- fixed regions: _fixed_regions ---
    const uint64_t q_tiles = std::max<uint64_t>(owner_tiles >> unit_shift, 1);
    uint64_t reach = 0;
    if (kind == DimKind::COLS) {
        reach = tt::div_up<uint64_t, uint64_t>(Wt_x, q_tiles) + 1;
    } else if (kind == DimKind::ROWS) {
        reach = std::min(Ht_x, tt::div_up<uint64_t, uint64_t>(Ht_x * Wt_x, q_tiles));
    } else {
        reach = std::min<uint64_t>(x_shape[d], tt::div_up<uint64_t, uint64_t>(x_shape[d] * dstride_tiles, q_tiles));
    }
    reach = std::max<uint64_t>(1, std::min(num_owners, reach));
    const double lam = static_cast<double>(core_records) / static_cast<double>(reach);
    const uint64_t cells = std::max<uint64_t>(1, num_senders * reach);
    uint64_t C = granule;
    while (C <= SCATTER_FIXED_MAX_RECORDS &&
           pl_poisson_tail(lam, C) * static_cast<double>(cells) > SCATTER_FIXED_TAIL) {
        C += granule;
    }
    const uint64_t regions_bytes = num_owners * (PL_SC_L1_GRANULE + (C * record_bytes));
    const bool fixed = C <= SCATTER_FIXED_MAX_RECORDS && regions_bytes <= SCATTER_FIXED_MAX_BYTES;
    const uint64_t region_records = C;
    const uint64_t region_bytes = PL_SC_L1_GRANULE + (region_records * record_bytes);
    uint64_t recv_regions = 0;
    uint64_t spill_records = 0;
    if (fixed) {
        recv_regions = std::max<uint64_t>(
            1, std::min(tt::div_up<uint64_t, uint64_t>(num_senders, owner_riscs), SCATTER_RECV_BYTES / owner_riscs / region_bytes));
        if (dense) {
            recv_records = std::max(recv_records, recv_regions * region_bytes / record_bytes);
        } else {
            spill_records =
                std::max(granule, std::min(recv_records, SCATTER_SPILL_BYTES / record_bytes) / granule * granule);
            recv_records = (recv_regions * region_bytes / record_bytes) + spill_records;
        }
    }

    // --- circular buffers (by CB id) ---
    auto scratch = [](uint64_t nbytes) { return pl_u32(tt::round_up<uint64_t, uint64_t>(std::max(nbytes, PL_SC_ALIGN), PL_SC_ALIGN)); };
    ScatterPlan p{};
    namespace cb = ::aten_scatter::cb;
    p.cb_bytes[cb::SC_INDEX_BLOCK] = scratch(routers * block_tiles * idx_slot);
    p.cb_bytes[cb::SC_SRC_BLOCK] = scratch(routers * block_tiles * src_slot);
    p.cb_bytes[cb::SC_REDUCE] = scratch((owner_tiles * reduce_bytes) >> unit_shift);
    p.cb_bytes[cb::SC_BUCKETS] = scratch(
        (fixed ? num_owners * region_bytes : 0) + ((core_records + (num_owners * (granule - 1))) * record_bytes) +
        PL_SC_L1_GRANULE);
    p.cb_bytes[cb::SC_TABLE] = scratch(fixed ? 0 : num_owners * 16);
    p.cb_bytes[cb::SC_COUNTS] = scratch(2 * routers * num_owners * 4);
    p.cb_bytes[cb::SC_SYNC_TO_WRITER] = pl_u32(PL_SC_SIGNAL_PAGES * PL_SIGNAL_PAGE_BYTES);
    p.cb_bytes[cb::SC_SYNC_TO_READER] = pl_u32(PL_SC_SIGNAL_PAGES * PL_SIGNAL_PAGE_BYTES);
    p.cb_bytes[cb::SC_IMAGE] = scratch((owner_tiles * tile_bytes) >> unit_shift);
    p.cb_bytes[cb::SC_HDR] = scratch((num_senders * (16 + (8 * owner_riscs))) + PL_SC_APPLY_SLOT_BYTES);
    p.cb_bytes[cb::SC_RECV] = scratch(owner_riscs * recv_records * record_bytes);
    p.cb_bytes[cb::SC_BITMAP] = scratch(dense ? 0 : 4 * tt::div_up<uint64_t, uint64_t>((owner_tiles * unit_elems) / PL_FACE_ROWS, 32));

    const uint64_t land_groups = std::max<uint64_t>(
        1, std::min<uint64_t>(SCATTER_TRISC_LAND_GROUPS, (PL_SC_MAX_TRIDS - 1) / std::max<uint64_t>(1, triscs)));
    const uint64_t read_groups_ahead =
        std::max<uint64_t>(1, std::min<uint64_t>(PL_SC_MAX_TRIDS - (triscs * land_groups), SCATTER_READ_GROUPS_AHEAD));

    p.w = w;
    p.h = h;
    p.num_cores = pl_u32(num_cores);
    p.index_tiles = pl_u32(index_tiles);
    p.kind = kind;
    p.unit_log2 = pl_u32(unit_log2);
    p.H_i = pl_u32(iv.rows);
    p.Ht_i = pl_u32(Ht_i);
    p.Wt_i = pl_u32(Wt_i);
    p.Ht_s = pl_u32(Ht_s);
    p.Wt_s = pl_u32(Wt_s);
    p.H_x = pl_u32(xv.rows);
    p.Ht_x = pl_u32(Ht_x);
    p.Wt_x = pl_u32(Wt_x);
    p.D = x_shape[d];
    p.dstride_tiles = pl_u32(dstride_tiles);
    p.Wv_i = pl_u32(pl_last_valid(iv.cols));
    p.x_units = pl_u32(x_units);
    p.owner_tiles = pl_u32(owner_tiles);
    p.owner_magic = pl_u32(owner_magic);
    p.num_owners = pl_u32(num_owners);
    p.rounds = pl_u32(rounds);
    p.num_senders = pl_u32(num_senders);
    p.block_tiles = pl_u32(block_tiles);
    p.idx_slot_bytes = pl_u32(idx_slot);
    p.src_slot_bytes = pl_u32(src_slot);
    p.recv_records = pl_u32(recv_records);
    p.n_lead = pl_u32(walk.size());
    p.lead.fill(0);
    for (size_t k = 0; k < walk.size(); ++k) {
        for (size_t j = 0; j < 3; ++j) {
            p.lead[(3 * k) + j] = pl_u32(walk[k][j]);
        }
    }
    p.slice_unit_rows = pl_u32(slice_unit_rows);
    p.land_groups = pl_u32(land_groups);
    p.read_groups_ahead = pl_u32(read_groups_ahead);
    p.region_records = fixed ? pl_u32(region_records) : 0;
    p.recv_regions = pl_u32(recv_regions);
    p.spill_records = pl_u32(spill_records);
    p.routers = pl_u32(routers);
    p.triscs = pl_u32(triscs);
    p.appliers = pl_u32(appliers);
    p.dense = dense;
    p.compact = compact;
    p.fixed = fixed;
    p.partial_cols = iv.cols % PL_TILE != 0;
    return p;
}

// float -> bfloat16 bits, round to nearest even (c10::BFloat16); a NaN becomes the canonical quiet NaN.
uint32_t pl_bf16_bits(float f) {
    if (std::isnan(f)) {
        return 0x7FC0U;
    }
    const auto bits = std::bit_cast<uint32_t>(f);
    return (bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16;
}

}  // namespace

Variant variant_of(const AtenScatterParams& attrs, uint32_t rank) {
    if (attrs.mode == AtenScatterMode::SCATTER) {
        return Variant::SCATTER;
    }
    if (attrs.reduce != AtenScatterReduce::NONE) {
        return Variant::INDEX_REDUCE;
    }
    if (attrs.dim == rank - 1) {
        return Variant::COLS;
    }
    if (rank >= 2 && attrs.dim == rank - 2) {
        return Variant::ROWS;
    }
    return Variant::OUTER;
}

CoreUnits core_units(const GridSplit& split, uint32_t core_index) {
    const uint32_t n = split.num_cores();
    const uint32_t q = split.total_units / n;
    const uint32_t r = split.total_units % n;
    return CoreUnits{
        .begin = (core_index * q) + std::min(core_index, r),
        .count = q + (core_index < r ? 1U : 0U),
    };
}

Plan plan_aten_scatter(const PlanInputs& inputs) {
    TT_FATAL(!inputs.x_shape.empty() && !inputs.index_shape.empty(), "aten_scatter: the planner needs x and the index");
    switch (inputs.variant) {
        case Variant::ROWS:
        case Variant::OUTER: return pl_src_tile(inputs);
        case Variant::COLS: return pl_cols(inputs);
        case Variant::INDEX_REDUCE: return pl_index_reduce(inputs);
        case Variant::SCATTER: return pl_scatter(inputs);
    }
    TT_THROW("aten_scatter: unknown variant");
}

uint32_t value_bits_of(tt::tt_metal::DataType dtype, const AtenScatterSource& value) {
    using tt::tt_metal::DataType;
    TT_FATAL(!std::holds_alternative<Tensor>(value), "aten_scatter: value_bits_of takes a number src");
    if (dtype == DataType::INT32) {
        int64_t v = 0;
        if (const auto* b = std::get_if<bool>(&value)) {
            v = *b ? 1 : 0;
        } else if (const auto* i = std::get_if<int64_t>(&value)) {
            v = *i;
        } else {
            v = static_cast<int64_t>(std::get<double>(value));  // truncation toward zero
        }
        return static_cast<uint32_t>(static_cast<int32_t>(v));
    }
    float f = 0.0F;
    if (const auto* b = std::get_if<bool>(&value)) {
        f = *b ? 1.0F : 0.0F;
    } else if (const auto* i = std::get_if<int64_t>(&value)) {
        f = static_cast<float>(*i);
    } else {
        f = static_cast<float>(std::get<double>(value));
    }
    if (dtype == DataType::BFLOAT16) {
        return pl_bf16_bits(f);
    }
    TT_FATAL(dtype == DataType::FLOAT32, "aten_scatter: x's dtype {} has no number conversion", dtype);
    return std::bit_cast<uint32_t>(f);
}

}  // namespace ttnn::operations::aten_scatter::planner
