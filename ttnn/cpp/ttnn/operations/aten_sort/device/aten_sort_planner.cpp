// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_sort_planner.hpp"

#include <algorithm>
#include <bit>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>
#include <tt_stl/assert.hpp>

namespace ttnn::operations::aten_sort::plan {

namespace {

using tt::tt_metal::DataType;

constexpr uint32_t TILE = tt::constants::TILE_WIDTH;
constexpr uint32_t WORD_TILE_BYTES = tt::constants::TILE_HW * sizeof(uint32_t);  // ttnn.tile_size(int32)
constexpr uint32_t TOPK_RUN = SLAB_TILES * TILE;
constexpr uint32_t SPLIT_MIN_TILES = SLAB_TILES;
constexpr uint32_t DENSE_ROW_MAX_LINE = SLAB_TILES * TILE * TILE;
constexpr double DENSE_ROUND_US = 25.0;
constexpr double DENSE_ROUND_BF16_LONG_US = 34.0;

uint64_t cdiv(uint64_t a, uint64_t b) { return (a + b - 1) / b; }
uint64_t rnd_up(uint64_t v, uint64_t a) { return cdiv(v, a) * a; }
uint32_t bit_length(uint64_t v) { return static_cast<uint32_t>(std::bit_width(v)); }
// Python _next_pow2 (v >= 1)
uint64_t next_pow2(uint64_t v) { return uint64_t{1} << bit_length(v - 1); }
uint64_t pow2_at_least(uint64_t v) { return std::max<uint64_t>(SLAB_TILES, next_pow2(std::max<uint64_t>(1, v))); }

uint64_t prod(const std::vector<uint32_t>& s, size_t begin, size_t end) {
    uint64_t p = 1;
    for (size_t i = begin; i < end; ++i) {
        p *= s[i];
    }
    return p;
}

uint32_t select_chunk_tiles(uint32_t tensor_line_tiles) {
    return std::min<uint32_t>(SELECT_CHUNK_TILES, cdiv(tensor_line_tiles, 2));
}

uint32_t log2_line_of(uint32_t ltp) { return bit_length(uint64_t{TILE} * ltp) - 1; }

double resident_round_us(uint32_t tp) {
    switch (tp) {
        case 4: return 30.0;
        case 8: return 66.0;
        case 16: return 155.0;
        case 32: return 377.0;
        case 64: return 920.0;
        default: TT_THROW("aten_sort: no resident round cost for {} padded tiles", tp);
    }
}

double tournament_round_us(uint32_t tp) {
    switch (tp) {
        case 4: return 25.0;
        case 8: return 45.0;
        case 16: return 86.0;
        case 32: return 164.0;
        case 64: return 324.0;
        default: TT_THROW("aten_sort: no tournament round cost for {} padded tiles", tp);
    }
}

Geometry sort_geometry(const std::vector<uint32_t>& shape, uint32_t d, const PlanInputs& in, bool int_keys) {
    const size_t rank = shape.size();
    const DimKind kind = d == rank - 1 ? DimKind::Last : (d + 2 == rank ? DimKind::SecondLast : DimKind::Outer);
    Geometry g;
    g.n = shape[d];
    g.is_topk = in.is_topk;
    g.out_n = in.is_topk ? in.k : g.n;
    g.dim_kind = kind;
    g.matrix_rows = rank >= 2 ? shape[rank - 2] : 1;
    g.matrix_tile_rows = cdiv(g.matrix_rows, TILE);
    g.matrix_tile_cols = cdiv(shape[rank - 1], TILE);
    const uint64_t batch = rank >= 2 ? prod(shape, 0, rank - 2) : 1;
    if (kind == DimKind::Outer) {
        g.tensor_line_tiles = g.n;
        g.out_line_tiles = g.out_n;
        const uint64_t stride = prod(shape, d + 1, rank - 2) * g.matrix_tile_rows * g.matrix_tile_cols;
        g.unit_stride = static_cast<uint32_t>(stride);
        g.units = static_cast<uint32_t>(prod(shape, 0, d) * stride);
    } else {
        g.tensor_line_tiles = cdiv(g.n, TILE);
        g.out_line_tiles = cdiv(g.out_n, TILE);
        g.unit_stride = kind == DimKind::SecondLast ? g.matrix_tile_cols : 1;
        g.units =
            static_cast<uint32_t>(batch * (kind == DimKind::SecondLast ? g.matrix_tile_cols : g.matrix_tile_rows));
    }
    g.line_tiles_padded = std::max<uint64_t>(SLAB_TILES, next_pow2(g.tensor_line_tiles));
    TT_FATAL(
        g.n < MAX_LINE_POSITIONS, "aten_sort: a line of {} elements exceeds {} positions", g.n, MAX_LINE_POSITIONS);
    const bool topk = in.is_topk;
    if (g.tensor_line_tiles >= LONG_PATH_MIN_LINE_TILES && kind != DimKind::Last) {
        g.regime = Regime::LongMergeSplit;
    } else if (g.tensor_line_tiles >= LONG_PATH_MIN_LINE_TILES) {
        g.regime = topk && in.k <= TOPK_RUN ? Regime::LongLineTopk : Regime::LongLineSort;
    } else if (kind == DimKind::Outer) {
        TT_FATAL(g.n <= ACROSS_MAX_LINE, "aten_sort: an outer-dim line of {} exceeds {}", g.n, ACROSS_MAX_LINE);
        g.regime = Regime::AcrossTiles;
    } else if (topk && in.k <= SELECT_RUN && !int_keys) {
        g.regime = Regime::TopkSelect;
        const uint32_t chunk = select_chunk_tiles(g.tensor_line_tiles);
        g.line_tiles_padded = cdiv(cdiv(g.tensor_line_tiles, 2), chunk) * chunk;
    } else if (g.line_tiles_padded == SLAB_TILES) {
        g.regime = Regime::SlabSort;
    } else if (!topk) {
        g.regime = Regime::ResidentSort;
    } else {
        g.regime = in.k <= TOPK_RUN ? Regime::TopkTournament : Regime::TopkViaSort;
    }
    g.last_tile_cols = rank >= 2 ? shape[rank - 1] - TILE * (g.matrix_tile_cols - 1) : TILE;
    g.tensor_tile_rows = static_cast<uint32_t>(batch * g.matrix_tile_rows);
    g.log2_line = log2_line_of(g.line_tiles_padded);
    g.resident =
        g.regime == Regime::LongMergeSplit || (g.regime != Regime::TopkSelect && g.line_tiles_padded > SLAB_TILES);
    return g;
}

uint32_t split_topk_tiles(const Geometry& g) {
    if (!g.is_topk) {
        return 0;
    }
    const uint64_t run = std::max<uint64_t>(SLAB_TILES, next_pow2(g.out_line_tiles));
    return run <= SPLIT_MAX_TILES ? static_cast<uint32_t>(run) : 0;
}

SplitPlan split_geometry(const Geometry& g, uint32_t grid_cores) {
    const uint64_t line_tiles = g.line_tiles_padded;
    const uint64_t units = g.units;
    const uint32_t topk_tiles = split_topk_tiles(g);
    const uint64_t max_group = uint64_t{1} << (bit_length(grid_cores) - 1);
    const uint64_t finest =
        std::max<uint64_t>({SPLIT_MIN_TILES, topk_tiles, next_pow2(cdiv(units * line_tiles, grid_cores))});
    const uint64_t split_tiles =
        std::min(line_tiles, std::max<uint64_t>(std::min<uint64_t>(finest, SPLIT_MAX_TILES), line_tiles / max_group));
    if (split_tiles > SPLIT_MAX_TILES) {
        throw std::invalid_argument(fmt::format(
            "aten_sort: a line of {} elements along dim kind {} needs {} tiles, more than {} cores x {} tiles of L1 "
            "each",
            g.n,
            g.dim_kind == DimKind::SecondLast ? "second_last" : (g.dim_kind == DimKind::Outer ? "outer" : "last"),
            line_tiles,
            max_group,
            SPLIT_MAX_TILES));
    }
    SplitPlan sp;
    sp.split_tiles = static_cast<uint32_t>(split_tiles);
    sp.topk_tiles = topk_tiles;
    sp.group = static_cast<uint32_t>(line_tiles / split_tiles);
    sp.partner_bits = bit_length(sp.group) - 1;
    sp.num_groups = static_cast<uint32_t>(std::min<uint64_t>(units, grid_cores / sp.group));
    return sp;
}

Geometry as_split(const Geometry& geom) {
    Geometry g = geom;
    const uint32_t ltp = std::max<uint64_t>(SLAB_TILES, next_pow2(g.tensor_line_tiles));
    g.line_tiles_padded = ltp;
    g.log2_line = log2_line_of(ltp);
    if (g.dim_kind != DimKind::Last) {
        g.regime = Regime::LongMergeSplit;
    } else if (g.is_topk && g.out_n <= TOPK_RUN) {
        g.regime = Regime::LongLineTopk;
    } else {
        g.regime = Regime::DenseRow;
    }
    g.resident = g.regime == Regime::LongMergeSplit;
    return g;
}

double ltopk_round_us(uint32_t k) { return 10.0 + k / 6.0; }
double select_unit_us(uint32_t line_tiles) { return 0.45 * line_tiles; }

Geometry route_short_lines(const Geometry& geom, uint32_t grid_cores, bool bf16) {
    if (geom.regime == Regime::LongLineSort || geom.regime == Regime::LongLineTopk ||
        geom.regime == Regime::LongMergeSplit) {
        return geom;
    }
    const uint32_t tiles = geom.tensor_line_tiles;
    const uint32_t tp = std::max<uint64_t>(SLAB_TILES, next_pow2(tiles));
    if (tp == SLAB_TILES) {
        return geom;
    }
    const uint64_t units = geom.units;
    const Geometry split = as_split(geom);
    if (geom.dim_kind != DimKind::Last) {
        if (geom.regime == Regime::TopkSelect) {
            return geom;
        }
        if (2 * units > grid_cores) {
            return geom;
        }
        const SplitPlan sg = split_geometry(split, grid_cores);
        return sg.group >= 2 && sg.num_groups >= units ? split : geom;
    }
    const uint64_t lines = uint64_t{geom.tensor_tile_rows / geom.matrix_tile_rows} * geom.matrix_rows;
    const double split_rounds = static_cast<double>(cdiv(lines, grid_cores));
    bool wins = false;
    if (geom.regime == Regime::TopkSelect) {
        wins = ltopk_round_us(geom.out_n) * split_rounds <
               select_unit_us(tiles) * static_cast<double>(cdiv(2 * units, grid_cores));
    } else if (geom.regime == Regime::TopkTournament) {
        wins = ltopk_round_us(geom.out_n) * split_rounds <
               tournament_round_us(tp) * static_cast<double>(cdiv(units, grid_cores));
    } else {
        const double dense_us = bf16 && geom.n > 1024 ? DENSE_ROUND_BF16_LONG_US : DENSE_ROUND_US;
        wins = dense_us * split_rounds < resident_round_us(tp) * static_cast<double>(cdiv(units, grid_cores));
    }
    return wins ? split : geom;
}

uint64_t lines_of(const std::vector<uint32_t>& shape) {
    return shape.size() >= 2 ? prod(shape, 0, shape.size() - 1) : 1;
}

uint32_t zero_units_of(const std::vector<uint32_t>& shape, const Geometry& g, uint32_t out_line_tiles) {
    if (g.matrix_rows % TILE == 0) {
        return 0;
    }
    const uint64_t batch = shape.size() >= 2 ? prod(shape, 0, shape.size() - 2) : 1;
    return static_cast<uint32_t>(batch * out_line_tiles);
}

struct Groups {
    uint32_t group;
    std::vector<uint32_t> starts;
    uint64_t lines;
    uint32_t num_groups;
};

Groups long_groups(
    const std::vector<uint32_t>& shape,
    const Geometry& g,
    uint32_t grid_cores,
    uint32_t slice_tiles,
    uint32_t min_group) {
    const uint64_t line_tiles = g.tensor_line_tiles;
    Groups r;
    r.lines = lines_of(shape);
    r.group = static_cast<uint32_t>(
        std::min<uint64_t>({std::max<uint64_t>(min_group, cdiv(line_tiles, slice_tiles)), grid_cores, line_tiles}));
    r.starts.resize(r.group + 1);
    for (uint32_t j = 0; j <= r.group; ++j) {
        r.starts[j] = static_cast<uint32_t>(j * line_tiles / r.group);
    }
    r.num_groups = static_cast<uint32_t>(std::min<uint64_t>(r.lines, grid_cores / r.group));
    return r;
}

void plan_long_sort(Plan& p, const std::vector<uint32_t>& shape, uint32_t grid_cores) {
    const Geometry& g = p.geom;
    const uint64_t n = g.n;
    const Groups split = long_groups(shape, g, grid_cores, LONG_SLICE_TILES, 2);
    const uint32_t group = split.group;
    LongSortPlan& ls = p.long_sort;
    ls.group = group;
    ls.starts = split.starts;
    ls.lines = static_cast<uint32_t>(split.lines);
    ls.num_groups = split.num_groups;
    const uint64_t slice_tiles = cdiv(g.tensor_line_tiles, group);
    ls.block_a = static_cast<uint32_t>(pow2_at_least(cdiv(slice_tiles, TILE)));
    uint64_t min_elems = UINT64_MAX;
    uint64_t max_elems = 0;
    for (uint32_t j = 0; j < group; ++j) {
        const uint64_t e = std::min<uint64_t>(uint64_t{TILE} * ls.starts[j + 1], n) - uint64_t{TILE} * ls.starts[j];
        min_elems = std::min(min_elems, e);
        max_elems = std::max(max_elems, e);
    }
    TT_FATAL(min_elems >= LONG_SAMPLES, "every slice must hold LONG_SAMPLES distinct samples");
    ls.block_s = SLAB_TILES;
    const uint64_t block_elems = uint64_t{ls.block_s} * TILE * TILE;
    ls.sorters = uint64_t{group} * LONG_SAMPLES <= block_elems ? 1 : 2;
    const uint64_t half = cdiv(group, ls.sorters);
    TT_FATAL(half * LONG_SAMPLES <= block_elems, "at most two sorters' blocks of samples");
    const uint64_t samples =
        std::min<uint64_t>({LONG_SAMPLES_MAX, block_elems / half, min_elems}) / LONG_GRANULE * LONG_GRANULE;
    TT_FATAL(samples >= LONG_SAMPLES, "aten_sort: {} samples per core, fewer than {}", samples, LONG_SAMPLES);
    TT_FATAL(group * max_elems < (uint64_t{1} << 32), "the reader steps sample ranks in 32 bits");
    ls.samples = static_cast<uint32_t>(samples);
    const uint64_t bound =
        (samples + group) * cdiv(max_elems, samples) + (TILE - 1) + uint64_t{LONG_GRANULE - 1} * group;
    ls.land_cap = static_cast<uint32_t>(pow2_at_least(cdiv(bound, uint64_t{TILE} * TILE)));
    ls.half = ls.sorters == 2 ? static_cast<uint32_t>(half) : group;
    ls.work_cap = std::max({ls.block_a, ls.block_s, ls.land_cap});
    p.num_cores = group * ls.num_groups;

    // scratch layout
    ls.table_stride = rnd_up(group + 1, LONG_GRANULE);
    ls.split_stride = rnd_up(group, LONG_GRANULE);
    ls.table_off = 0;
    ls.split_off = rnd_up(ls.table_off + uint64_t{group} * ls.table_stride * 4, 64);
    ls.stage_off = rnd_up(ls.split_off + uint64_t{2} * ls.split_stride * 4, 64);
    ls.inbox_off = rnd_up(ls.stage_off + (uint64_t{2} * ls.samples + ls.table_stride) * 4, 64);
    ls.zero_off = rnd_up(ls.inbox_off + uint64_t{2} * 2 * TILE * 4, 64);
    ls.plan_off = rnd_up(ls.zero_off + WORD_TILE_BYTES, 64);
    ls.gate_off = rnd_up(ls.plan_off + uint64_t{group} * 4 * 4, 64);
    ls.pull_off = ls.gate_off + 64;
    ls.checkin_off = ls.gate_off + 128;
    ls.scratch_bytes = ls.checkin_off + 64;
    ls.zero_units = zero_units_of(shape, g, cdiv(g.out_n, TILE));

    // the program's circular buffers per core (the Python's l1_bytes sum)
    const uint64_t t = WORD_TILE_BYTES;
    uint64_t l1 = 0;
    l1 += uint64_t{SLAB_TILES} * IN_DEPTH_SLABS * t;                 // x
    l1 += 2 * uint64_t{ls.work_cap} * t;                             // work keys, pos
    l1 += 2 * (2 * uint64_t{ls.block_a} * t);                        // run keys, pos
    l1 += 2 * uint64_t{ls.land_cap} * t;                             // land keys, pos
    l1 += 4 * uint64_t{ls.block_s} * t;                              // samples x4
    l1 += CTRL_PAGE_BYTES;                                           // ctrl
    l1 += 2 * t;                                                     // sentinel
    l1 += 2 * uint64_t{ls.land_cap} * t;                             // values, indices out
    l1 += uint64_t{NAN_FETCH_SLOTS + 1} * NAN_FETCH_ROW_BYTES;       // nan fetch
    l1 += CTRL_PAGE_BYTES;                                           // wctrl
    l1 += ls.scratch_bytes;                                          // scratch
    l1 += CTRL_PAGE_BYTES + uint64_t{SLAB_TILES} * CTRL_PAGE_BYTES;  // half go / done (split reads)
    if (ls.sorters == 2) {
        l1 += 2 * 2 * uint64_t{ls.block_s} * t;  // pool
    }
    l1 += 2 * uint64_t{CTRL_PAGE_BYTES};  // task, task done (writer assist)
    l1 += CTRL_PAGE_BYTES;                // zero go
    l1 += 4 * uint64_t{ls.block_a} * t;   // run lin
    if (l1 > LONG_L1_BUDGET_BYTES) {
        throw std::invalid_argument(fmt::format(
            "aten_sort: a line of {} elements needs {} B of L1 per core on {} cores (budget {} B)",
            g.n,
            l1,
            group,
            LONG_L1_BUDGET_BYTES));
    }
}

void plan_dense_row(Plan& p, const std::vector<uint32_t>& shape, uint32_t grid_cores) {
    const Geometry& g = p.geom;
    TT_FATAL(g.n <= DENSE_ROW_MAX_LINE, "aten_sort: dense_row line of {} exceeds {}", g.n, DENSE_ROW_MAX_LINE);
    DenseRowPlan& dr = p.dense_row;
    const uint64_t lines = lines_of(shape);
    dr.lines = static_cast<uint32_t>(lines);
    dr.num_cores = static_cast<uint32_t>(std::min<uint64_t>(lines, grid_cores));
    dr.zero_units = zero_units_of(shape, g, cdiv(g.out_n, TILE));
    dr.inbox_off = 0;
    dr.zero_off = rnd_up(dr.inbox_off + uint64_t{2} * 2 * TILE * 4, 64);
    dr.zfront_off = dr.zero_off + WORD_TILE_BYTES;
    dr.pull_off = dr.zfront_off + 64;
    dr.checkin_off = dr.pull_off + 64;
    dr.scratch_bytes = dr.checkin_off + 64;
    p.num_cores = dr.num_cores;
}

void plan_long_topk(Plan& p, const std::vector<uint32_t>& shape, uint32_t grid_cores) {
    const Geometry& g = p.geom;
    const Groups split = long_groups(shape, g, grid_cores, LONG_TOPK_SLICE_TILES, 1);
    LongTopkPlan& lt = p.long_topk;
    lt.group = split.group;
    lt.starts = split.starts;
    lt.lines = static_cast<uint32_t>(split.lines);
    const uint32_t group = split.group;
    const uint64_t slab_source_tiles = uint64_t{SLAB_TILES} * TILE;
    const uint64_t k = g.out_n;
    lt.run_stride = rnd_up(k, LONG_GRANULE);
    const uint64_t slot_bytes = 2 * uint64_t{lt.run_stride} * 4;
    const uint64_t out_ranks = rnd_up(k, TILE);
    lt.land_off = 0;
    lt.tags_off = rnd_up(lt.land_off + 2 * uint64_t{group} * slot_bytes, 64);
    lt.tickets_off = rnd_up(lt.tags_off + uint64_t{2} * group * 4 * 2, 16);
    lt.ret_off = lt.tickets_off + 16 * 2;
    lt.stage_off = rnd_up(lt.ret_off + 16 * 2, 64);
    lt.co_off = rnd_up(lt.stage_off + 2 * slot_bytes, 64);
    lt.out_off = rnd_up(lt.co_off + 16 + 12 * k + 16, 64);
    lt.zero_off = rnd_up(lt.out_off + 2 * out_ranks * 4, 64);
    lt.scratch_bytes = lt.zero_off + WORD_TILE_BYTES;
    lt.slabs.resize(group);
    for (uint32_t j = 0; j < group; ++j) {
        lt.slabs[j] = static_cast<uint32_t>(cdiv(lt.starts[j + 1] - lt.starts[j], slab_source_tiles));
    }

    const uint64_t lines = split.lines;
    uint32_t num_groups = split.num_groups;
    lt.walk = group >= k;
    bool dedc = lt.walk && group + 1 <= grid_cores;
    if (dedc) {
        auto rounds_of = [&](uint64_t cores_per_group) {
            return cdiv(lines, std::min<uint64_t>(lines, grid_cores / cores_per_group));
        };
        dedc = rounds_of(group + 1) <= rounds_of(group);
    }
    lt.dedicated_collector = dedc;
    lt.cores_per_group = dedc ? group + 1 : group;
    if (dedc) {
        num_groups = static_cast<uint32_t>(std::min<uint64_t>(lines, grid_cores / lt.cores_per_group));
    }
    lt.num_groups = num_groups;
    lt.zero_units = zero_units_of(shape, g, cdiv(g.out_n, TILE));
    p.num_cores = lt.cores_per_group * num_groups;
}

uint32_t block_tile_rows_for(const Geometry& g, uint32_t max_rows) {
    if (!g.resident) {
        return 1;
    }
    const uint64_t l1_cap = WORK_L1_BUDGET_BYTES / (2 * uint64_t{g.line_tiles_padded} * WORD_TILE_BYTES);
    TT_FATAL(
        l1_cap >= 1,
        "a line of {} padded tiles does not fit the resident work area ({} B): long lines need the line-split regimes",
        g.line_tiles_padded,
        WORK_L1_BUDGET_BYTES);
    return static_cast<uint32_t>(std::min<uint64_t>(max_rows, l1_cap));
}

void plan_short(Plan& p, uint32_t grid_cores, bool io16) {
    const Geometry& g = p.geom;
    ShortPlan& sp = p.short_plan;
    const bool is_select = g.regime == Regime::TopkSelect;
    sp.io16 = io16;
    if (g.regime == Regime::LongMergeSplit) {
        p.split = split_geometry(g, grid_cores);
        sp.work_units = g.units;
        sp.local_tiles = p.split.split_tiles;
        sp.block_tile_rows = 1;
        p.num_cores = p.split.group * p.split.num_groups;
    } else {
        sp.work_units = is_select ? 2 * g.units : g.units;
        sp.local_tiles = g.line_tiles_padded;
        // split_work_to_cores: the larger group's units per core is ceil(units / cores used)
        const uint32_t cores = std::min(sp.work_units, grid_cores);
        p.num_cores = cores;
        const uint32_t max_rows = cores == 0 ? 0 : static_cast<uint32_t>(cdiv(sp.work_units, cores));
        sp.block_tile_rows = block_tile_rows_for(g, max_rows);
    }
    sp.gen_pos_base = g.dim_kind == DimKind::Last && !is_select;
    sp.x_push_tiles = is_select ? select_chunk_tiles(g.tensor_line_tiles) : SLAB_TILES;
    sp.x_depth = is_select ? IN_DEPTH_CHUNKS : IN_DEPTH_SLABS;
}

Plan solve(const PlanInputs& in) {
    TT_FATAL(
        !in.shape.empty() && in.dim < in.shape.size(), "aten_sort: dim {} out of rank {}", in.dim, in.shape.size());
    Plan p;
    switch (in.dtype) {
        case DataType::FLOAT32: p.value_kind = 0; break;
        case DataType::BFLOAT16: p.value_kind = 1; break;
        case DataType::INT32: p.value_kind = 2; break;
        default: TT_THROW("aten_sort: unsupported dtype {}", in.dtype);
    }
    const uint32_t grid_cores = static_cast<uint32_t>(in.grid.x * in.grid.y);
    const bool bf16 = in.dtype == DataType::BFLOAT16;
    p.geom = sort_geometry(in.shape, in.dim, in, p.value_kind == 2);
    p.geom = route_short_lines(p.geom, grid_cores, bf16);
    switch (p.geom.regime) {
        case Regime::DenseRow: plan_dense_row(p, in.shape, grid_cores); break;
        case Regime::LongLineSort: plan_long_sort(p, in.shape, grid_cores); break;
        case Regime::LongLineTopk: plan_long_topk(p, in.shape, grid_cores); break;
        default: plan_short(p, grid_cores, bf16); break;
    }
    return p;
}

}  // namespace

const Plan& solve_plan(const PlanInputs& inputs) {
    using Key = std::tuple<std::vector<uint32_t>, uint32_t, uint32_t, bool, tt::tt_metal::DataType, size_t, size_t>;
    static std::mutex memo_mutex;
    static std::map<Key, std::unique_ptr<Plan>> memo;
    Key key{inputs.shape, inputs.dim, inputs.k, inputs.is_topk, inputs.dtype, inputs.grid.x, inputs.grid.y};
    const std::lock_guard<std::mutex> lock(memo_mutex);
    auto it = memo.find(key);
    if (it == memo.end()) {
        it = memo.emplace(std::move(key), std::make_unique<Plan>(solve(inputs))).first;
    }
    return *it->second;
}

}  // namespace ttnn::operations::aten_sort::plan
