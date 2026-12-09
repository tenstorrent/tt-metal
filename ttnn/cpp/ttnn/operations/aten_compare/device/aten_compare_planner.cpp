// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_compare_planner.hpp"

#include <algorithm>
#include <map>
#include <mutex>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>

namespace ttnn::operations::aten_compare {

namespace {

using namespace ::aten_compare;
using tt::tt_metal::DataType;

// ---- blocking-model knobs (aten_compare_program_descriptor.py; measured values, see its comments) ----
// row1_gather programs
constexpr uint32_t BLOCK_TILES_MAX = 2;    // output tiles per block
constexpr uint32_t CB_DEPTH = 4;           // blocks resident per streaming CB
constexpr uint32_t READ_AHEAD_BLOCKS = 3;  // blocks of reads in flight (NoC transaction ids)
// tile_stream programs
constexpr uint32_t STREAM_BLOCK_TILES_MAX = 1;
constexpr uint32_t STREAM_CB_DEPTH = 5;
constexpr uint32_t STREAM_READ_AHEAD_BLOCKS = 4;
constexpr uint32_t MIN_TILES_PER_CORE = 1;
constexpr uint32_t MIN_TILES_PER_CORE_BCAST = 2;  // tile_stream with a resident operand
constexpr uint32_t MIN_BLOCKS_PER_CORE = 2;
// row1_gather
constexpr uint32_t GATHER_TILES_MAX = 32;
constexpr uint32_t STAGING_TILES = 16;
constexpr uint32_t STAGING_BATCH = 8;
constexpr uint32_t DRAM_READ_ALIGNMENT = 64;  // bytes: l1 % 64 == dram % 64 on Blackhole DRAM reads
constexpr uint32_t FACE_ROW_ELEMS = 16;       // elements in one face row
constexpr NocShare GATHER_NOC0_WRITE_SHARE{1, 3};
constexpr NocShare GATHER_NOC1_READ_SHARE{1, 2};
constexpr NocShare RESIDENT_NOC1_READ_SHARE{0, 1};
constexpr NocShare INVARIANT_NOC1_READ_SHARE{1, 2};
constexpr uint32_t WRITE_FLUSH_BLOCKS = 1;
constexpr NocShare STREAM_NOC1_READ_SHARE{1, 2};
constexpr NocShare STREAM_NOC0_WRITE_SHARE{1, 3};
constexpr uint32_t STREAM_SPLIT_MIN_TILES_PER_CORE = 2;
constexpr uint32_t MAX_TRANSACTION_ID = 15;
constexpr NocShare NO_SHARE{0, 1};

constexpr uint32_t LEAD_DIMS = WALK_DIMS - 2;

bool planner_fp32_dest(DataType holder) { return holder == DataType::FLOAT32 || holder == DataType::INT32; }

uint32_t planner_elem_bytes(DataType holder) { return holder == DataType::BFLOAT16 ? 2 : 4; }

bool planner_resident(uint32_t expand) {
    return expand == EXPAND_ROWS || expand == EXPAND_COLS || expand == EXPAND_BOTH;
}

uint32_t planner_tiles(uint32_t n, uint32_t tile) { return tt::div_up(n, tile); }

struct PlannerGeometry {
    std::array<uint32_t, LEAD_DIMS> lead{};
    uint32_t h = 1;
    uint32_t w = 1;
};

// _geometry: lead dims (ones first), H, W of `shape` left-padded to the output's rank (rank 1: (1, W)).
PlannerGeometry planner_geometry(const std::vector<uint32_t>& shape, size_t out_rank) {
    TT_FATAL(shape.size() <= out_rank && !shape.empty(), "aten_compare: shape rank {} vs {}", shape.size(), out_rank);
    std::vector<uint32_t> s(out_rank - shape.size(), 1);
    s.insert(s.end(), shape.begin(), shape.end());
    PlannerGeometry g;
    if (out_rank > 1) {
        g.h = s[out_rank - 2];
        g.w = s[out_rank - 1];
    } else {
        g.w = s[0];
    }
    const size_t lead_len = out_rank > 2 ? out_rank - 2 : 0;
    TT_FATAL(lead_len <= LEAD_DIMS, "aten_compare: {} leading dims exceed {}", lead_len, LEAD_DIMS);
    g.lead.fill(1);
    for (size_t i = 0; i < lead_len; ++i) {
        g.lead[LEAD_DIMS - lead_len + i] = s[i];
    }
    return g;
}

WalkArray planner_deltas(const WalkArray& strides, const WalkArray& ext) {
    WalkArray out{};
    for (uint32_t d = 0; d < WALK_DIMS; ++d) {
        uint32_t wrap = 0;
        for (uint32_t j = d + 1; j < WALK_DIMS; ++j) {
            wrap += (ext[j] - 1) * strides[j];
        }
        out[d] = strides[d] - wrap;  // mod 2^32
    }
    return out;
}

// Strides along (lead..., ht, wt) of a tensor with these lead dims and tile counts.
WalkArray planner_axis_strides(const std::array<uint32_t, LEAD_DIMS>& lead, uint32_t ht, uint32_t wt) {
    WalkArray st{};
    for (uint32_t i = 0; i < LEAD_DIMS; ++i) {
        uint32_t prod = 1;
        for (uint32_t j = i + 1; j < LEAD_DIMS; ++j) {
            prod *= lead[j];
        }
        st[i] = lead[i] > 1 ? prod * ht * wt : 0;
    }
    st[LEAD_DIMS] = ht > 1 ? wt : 0;
    st[LEAD_DIMS + 1] = wt > 1 ? 1 : 0;
    return st;
}

void planner_solve(const PlanInputs& in, AtenComparePlan& p) {
    const uint32_t tile_h = tt::constants::TILE_HEIGHT;
    const uint32_t tile_w = tt::constants::TILE_WIDTH;
    const size_t out_rank = in.out_shape.size();

    // ---- operand kinds (operand_kinds) ----
    const bool wide = planner_fp32_dest(in.a_holder) || (!in.b_is_number && planner_fp32_dest(in.b_holder));
    auto own_kind = [](DataType h) {
        return h == DataType::BFLOAT16 ? KIND_BF16_WIDE : h == DataType::FLOAT32 ? KIND_FLOAT32 : KIND_INT32;
    };
    const bool logical = in.op_code == LOGICAL_AND || in.op_code == LOGICAL_OR || in.op_code == LOGICAL_XOR;
    if (!wide) {
        p.domain = HOLDER_BF16_AS_UINT16;
        p.a_kind = p.b_kind = KIND_BF16_SM16;
    } else if (in.compare_dtype == CompareDtype::INT32) {
        p.domain = HOLDER_INT32;
        p.a_kind = p.b_kind = KIND_INT32;
    } else {
        p.domain = HOLDER_FLOAT32;
        const uint32_t int_kind =
            in.compare_dtype == CompareDtype::FLOAT32 ? KIND_INT32_TO_FLOAT32 : KIND_INT32_TO_BF16;
        auto kind = [&](DataType h) { return (!logical && h == DataType::INT32) ? int_kind : own_kind(h); };
        p.a_kind = kind(in.a_holder);
        p.b_kind = in.b_is_number ? p.a_kind : kind(in.b_holder);
    }
    p.fp32_dest = p.domain != HOLDER_BF16_AS_UINT16;

    // ---- walk plan (_WalkPlan) ----
    const PlannerGeometry og = planner_geometry(in.out_shape, out_rank);
    const uint32_t out_ht = planner_tiles(og.h, tile_h);
    const uint32_t out_wt = planner_tiles(og.w, tile_w);
    std::array<uint32_t, 2> expand{};
    std::array<WalkArray, 2> axis_strides{};
    for (uint32_t k = 0; k < 2; ++k) {
        if (k == 1 && in.b_is_number) {
            expand[k] = EXPAND_ABSENT;
            continue;
        }
        const PlannerGeometry g = planner_geometry(k == 0 ? in.a_shape : in.b_shape, out_rank);
        const bool rows = g.h == 1 && og.h > 1;
        const bool cols = g.w == 1 && og.w > 1;
        expand[k] = rows && cols ? EXPAND_BOTH : rows ? EXPAND_ROWS : cols ? EXPAND_COLS : EXPAND_NONE;
        axis_strides[k] = planner_axis_strides(g.lead, planner_tiles(g.h, tile_h), planner_tiles(g.w, tile_w));
    }
    const WalkArray out_axis_strides = planner_axis_strides(og.lead, out_ht, out_wt);
    std::array<bool, 2> invariant{};
    for (uint32_t k = 0; k < 2; ++k) {
        const bool any_stride =
            std::any_of(axis_strides[k].begin(), axis_strides[k].end(), [](uint32_t s) { return s != 0; });
        invariant[k] = planner_resident(expand[k]) && !any_stride;
    }
    const bool walked_rows = (expand[0] == EXPAND_ROWS && !invariant[0]) || (expand[1] == EXPAND_ROWS && !invariant[1]);
    p.ht_fastest = walked_rows && expand[0] != EXPAND_COLS && expand[1] != EXPAND_COLS;
    std::array<uint32_t, WALK_DIMS> order{0, 1, 2, LEAD_DIMS, LEAD_DIMS + 1};
    if (p.ht_fastest) {
        std::swap(order[LEAD_DIMS], order[LEAD_DIMS + 1]);
    }
    const WalkArray axis_ext{og.lead[0], og.lead[1], og.lead[2], out_ht, out_wt};
    std::array<WalkArray, 2> op_strides{};
    p.num_tiles = 1;
    for (uint32_t d = 0; d < WALK_DIMS; ++d) {
        p.ext[d] = axis_ext[order[d]];
        p.out_strides[d] = out_axis_strides[order[d]];
        op_strides[0][d] = axis_strides[0][order[d]];
        op_strides[1][d] = axis_strides[1][order[d]];
        if (order[d] == LEAD_DIMS) {
            p.ht_level = d;
        }
        p.num_tiles *= p.ext[d];
    }
    p.a_strides = op_strides[0];
    p.b_strides = op_strides[1];
    p.out_deltas = planner_deltas(p.out_strides, p.ext);
    p.a_deltas = planner_deltas(p.a_strides, p.ext);
    p.b_deltas = planner_deltas(p.b_strides, p.ext);
    p.last_row_valid_rows = og.h - (tile_h * (out_ht - 1));
    p.last_col_valid_cols = og.w - (tile_w * (out_wt - 1));
    p.has_padding = p.last_row_valid_rows < tile_h || p.last_col_valid_cols < tile_w;

    bool plan_linear = !p.has_padding && !p.ht_fastest;
    for (uint32_t k = 0; k < 2 && plan_linear; ++k) {
        if (expand[k] == EXPAND_NONE && op_strides[k] != p.out_strides) {
            plan_linear = false;
        }
        if (planner_resident(expand[k]) && !invariant[k]) {
            plan_linear = false;
        }
    }

    // ---- regime and blocking ----
    p.gather = og.h == 1;
    p.any_resident = planner_resident(expand[0]) || planner_resident(expand[1]);
    p.linear = plan_linear && !p.gather;
    p.invariant_resident = p.linear && p.any_resident;
    uint32_t block_tiles_max = STREAM_BLOCK_TILES_MAX;
    p.cb_depth = STREAM_CB_DEPTH;
    p.read_ahead = STREAM_READ_AHEAD_BLOCKS;
    if (p.gather) {
        block_tiles_max = BLOCK_TILES_MAX;
        p.cb_depth = CB_DEPTH;
        p.read_ahead = READ_AHEAD_BLOCKS;
    }
    const uint32_t min_tiles =
        p.any_resident && !p.gather ? std::max(MIN_TILES_PER_CORE, MIN_TILES_PER_CORE_BCAST) : MIN_TILES_PER_CORE;

    // ---- work split (_work_split) ----
    const CoreCoord grid{in.grid_x, in.grid_y};
    const uint32_t grid_cores = in.grid_x * in.grid_y;
    const uint32_t target = std::min(grid_cores, tt::div_up(p.num_tiles, min_tiles));
    const auto pool = tt::tt_metal::num_cores_to_corerangeset(target, grid, true);
    const auto [num_cores, all_cores, group_1, group_2, g1, g2] =
        tt::tt_metal::split_work_to_cores(pool, p.num_tiles, true);
    p.num_cores = num_cores;
    p.all_cores = all_cores;
    p.core_group_1 = group_1;
    p.core_group_2 = group_2;
    p.tiles_per_core_g1 = g1;
    p.tiles_per_core_g2 = g2;

    p.a_expand = expand[0];
    p.b_expand = expand[1];
    if (p.gather) {
        TT_FATAL(
            !p.ht_fastest && expand[0] != EXPAND_ROWS && expand[1] != EXPAND_ROWS && expand[0] != EXPAND_BOTH &&
                expand[1] != EXPAND_BOTH,
            "aten_compare: row1_gather expansion modes ({}, {})",
            expand[0],
            expand[1]);
        p.a_expand = p.a_expand == EXPAND_COLS ? EXPAND_BOTH : p.a_expand;
        p.b_expand = p.b_expand == EXPAND_COLS ? EXPAND_BOTH : p.b_expand;
        auto stride_of = [](DataType h) {
            return std::max<uint32_t>(1, DRAM_READ_ALIGNMENT / (FACE_ROW_ELEMS * planner_elem_bytes(h)));
        };
        p.row_stride = std::max(stride_of(in.a_holder), stride_of(in.b_holder));
        p.gather_tiles = std::min(GATHER_TILES_MAX, tile_h / p.row_stride);
        p.block_tiles = 1;
        TT_FATAL(
            p.gather_tiles >= 1 && STAGING_TILES % STAGING_BATCH == 0,
            "aten_compare: gather_tiles {}, staging {} / {}",
            p.gather_tiles,
            STAGING_TILES,
            STAGING_BATCH);
        TT_FATAL(STAGING_TILES / STAGING_BATCH <= MAX_TRANSACTION_ID, "one write transaction id per staging batch");
        p.noc0_share = GATHER_NOC0_WRITE_SHARE.first != 0 ? GATHER_NOC0_WRITE_SHARE : NO_SHARE;
        p.noc1_share = GATHER_NOC1_READ_SHARE.first != 0 ? GATHER_NOC1_READ_SHARE : NO_SHARE;
        TT_FATAL(
            p.read_ahead + 1 + (STAGING_TILES / STAGING_BATCH) <= MAX_TRANSACTION_ID,
            "aten_compare: transaction ids overlap");
        TT_FATAL(
            p.noc0_share.first <= p.noc0_share.second && p.noc1_share.first <= p.noc1_share.second,
            "aten_compare: NoC shares");
    } else {
        p.row_stride = 1;
        p.gather_tiles = 0;
        p.block_tiles = std::min(block_tiles_max, tt::div_up(p.tiles_per_core_g1, MIN_BLOCKS_PER_CORE));
        const bool in_window = STREAM_SPLIT_MIN_TILES_PER_CORE <= p.tiles_per_core_g1 &&
                               p.tiles_per_core_g1 <= p.read_ahead * p.block_tiles;
        const bool burst = in_window && (!p.any_resident || p.invariant_resident);
        p.noc0_share = burst ? STREAM_NOC0_WRITE_SHARE : NO_SHARE;
        p.noc1_share = burst ? STREAM_NOC1_READ_SHARE : NO_SHARE;
        p.noc0_share = p.noc0_share.first != 0 ? p.noc0_share : NO_SHARE;
        p.noc1_share = p.noc1_share.first != 0 ? p.noc1_share : NO_SHARE;
        TT_FATAL(
            p.noc1_share.first <= p.noc1_share.second && (2 * p.read_ahead) + 1 <= MAX_TRANSACTION_ID,
            "aten_compare: NoC1 share / read-ahead");
        TT_FATAL(p.noc0_share.first <= p.noc0_share.second, "aten_compare: NoC0 share");
    }
    p.stream_pages = p.block_tiles * p.cb_depth;
    p.resident_pages = (p.read_ahead * p.block_tiles) + 1;
    p.write_flush_blocks = std::min(WRITE_FLUSH_BLOCKS, p.cb_depth);
    p.a_pages = p.a_expand == EXPAND_NONE ? p.stream_pages : p.resident_pages;
    p.b_pages = p.b_expand == EXPAND_NONE ? p.stream_pages : p.resident_pages;

    // bcast_site_compute + BCAST_DIM
    auto bcast = [&](uint32_t e, DataType holder) -> uint32_t {
        if (!planner_resident(e) || !(planner_fp32_dest(holder) || !p.fp32_dest)) {
            return BCAST_NONE;
        }
        return e == EXPAND_ROWS ? BCAST_ROW : e == EXPAND_COLS ? BCAST_COL : BCAST_SCALAR;
    };
    p.a_bcast = bcast(p.a_expand, in.a_holder);
    p.b_bcast = bcast(p.b_expand, in.b_holder);

    const NocShare res = p.invariant_resident ? INVARIANT_NOC1_READ_SHARE : RESIDENT_NOC1_READ_SHARE;
    p.res_share = (res.first != 0 && p.any_resident && !p.gather) ? res : NO_SHARE;
    p.gather_breaks = static_cast<uint32_t>(p.gather && (planner_resident(p.a_expand) || planner_resident(p.b_expand)));
    p.staging_tiles = STAGING_TILES;
    p.staging_batch = STAGING_BATCH;
    p.dynamic_noc = p.noc0_share.first != 0 || p.noc1_share.first != 0 || p.res_share.first != 0;
    p.linear_stride = p.linear ? p.num_cores : 1;  // LINEAR_SPLIT_CYCLIC
    TT_FATAL(
        p.read_ahead >= 1 && p.read_ahead <= p.cb_depth,
        "aten_compare: read_ahead {} cb_depth {}",
        p.read_ahead,
        p.cb_depth);
}

}  // namespace

const AtenComparePlan& plan_for(const PlanInputs& inputs) {
    static std::mutex mutex;
    static std::map<PlanInputs, AtenComparePlan> memo;
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = memo.find(inputs);
    if (it != memo.end()) {
        return it->second;
    }
    AtenComparePlan plan;
    planner_solve(inputs, plan);  // throws before inserting: a refused input leaves no entry
    return memo.emplace(inputs, std::move(plan)).first->second;
}

WalkArray walk_position(const AtenComparePlan& plan, uint32_t walk_index) {
    WalkArray ctr{};
    for (uint32_t d = WALK_DIMS; d-- > 0;) {
        TT_FATAL(plan.ext[d] != 0, "aten_compare: empty walk level {}", d);
        ctr[d] = walk_index % plan.ext[d];
        walk_index /= plan.ext[d];
    }
    return ctr;
}

uint32_t walk_page(const WalkArray& ctr, const WalkArray& strides) {
    uint32_t page = 0;
    for (uint32_t d = 0; d < ::aten_compare::WALK_DIMS; ++d) {
        page += ctr[d] * strides[d];
    }
    return page;
}

}  // namespace ttnn::operations::aten_compare
