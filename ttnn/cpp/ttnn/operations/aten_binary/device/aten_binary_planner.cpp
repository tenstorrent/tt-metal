// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_binary_planner.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt_stl/indestructible.hpp>

namespace ttnn::operations::aten_binary::planner {

namespace {

namespace args = ::aten_binary;

// (lead dims, H, W) of a TILE tensor: H = shape[-2] (1 at rank 1), W = shape[-1] (split_geometry).
struct Geometry {
    Dims leads;
    uint32_t h = 1;
    uint32_t w = 1;
};

Geometry split_geometry(const Dims& shape) {
    TT_FATAL(!shape.empty(), "aten_binary: a must have rank >= 1");
    if (shape.size() >= 2) {
        return {Dims(shape.begin(), shape.end() - 2), shape[shape.size() - 2], shape.back()};
    }
    return {Dims{}, 1, shape.back()};
}

uint32_t tile_count_h(uint32_t h) { return tt::div_up(h, tt::constants::TILE_HEIGHT); }
uint32_t tile_count_w(uint32_t w) { return tt::div_up(w, tt::constants::TILE_WIDTH); }

uint32_t b_source_for(const RegimeChoice& choice) {
    switch (choice.regime) {
        case Regime::STREAM_NONE:
        case Regime::STREAM_BCAST_INDEX: return args::b_source::PAGED;
        case Regime::STREAM_BCAST_EXPANDED:
            return choice.expand_mode == args::bcast::ROW ? args::b_source::PAGED : args::b_source::HELD;
        case Regime::SCALAR_ARG: return args::b_source::NONE;
    }
    return args::b_source::PAGED;
}

// _row_col_walk
bool row_col_walk(uint32_t expand_mode, uint32_t tile_rows, uint32_t elem_bytes, uint32_t tiles_per_core) {
    if (expand_mode != args::bcast::ROW || tile_rows == 1) {
        return false;
    }
    if (tiles_per_core < kRowColWalkMinTilesPerCore) {
        return false;
    }
    return !(elem_bytes == 4 && tiles_per_core > kRowColWalk32BitMaxTilesPerCore);
}

// _noc_split
bool noc_split_for(uint32_t elem_bytes, uint32_t b_source, uint32_t tiles_per_core) {
    return !(
        elem_bytes == 4 && b_source == args::b_source::PAGED && tiles_per_core > kNocSplit32BitPagedMaxTilesPerCore);
}

using PlanKey = std::vector<uint32_t>;

PlanKey plan_key(const PlanInputs& in) {
    PlanKey key;
    key.reserve(in.a_shape.size() + (in.b_shape ? in.b_shape->size() : 0) + 12);
    key.push_back(static_cast<uint32_t>(in.a_shape.size()));
    key.insert(key.end(), in.a_shape.begin(), in.a_shape.end());
    key.push_back(in.b_shape.has_value() ? 1u : 0u);
    if (in.b_shape.has_value()) {
        key.push_back(static_cast<uint32_t>(in.b_shape->size()));
        key.insert(key.end(), in.b_shape->begin(), in.b_shape->end());
    }
    key.push_back(in.b_num_pages);
    key.push_back(in.a_num_pages);
    key.push_back(in.page_size);
    key.push_back(static_cast<uint32_t>(in.dtype));
    key.push_back(static_cast<uint32_t>(in.op));
    key.push_back(in.has_alpha ? 1u : 0u);
    key.push_back(static_cast<uint32_t>(in.grid.x));
    key.push_back(static_cast<uint32_t>(in.grid.y));
    return key;
}

Plan solve(const PlanInputs& in) {
    Plan plan;
    plan.regime = select_regime(in.a_shape, in.b_shape);
    plan.b_source = b_source_for(plan.regime);
    plan.b_is_tensor = plan.regime.regime != Regime::SCALAR_ARG;
    plan.b_held = plan.b_source == args::b_source::HELD;

    const Geometry a_geo = split_geometry(in.a_shape);
    plan.tile_rows = tile_count_h(a_geo.h);
    plan.tile_cols = tile_count_w(a_geo.w);
    uint32_t image_count = 1;
    for (uint32_t d : a_geo.leads) {
        image_count *= d;
    }
    plan.tensor_flat_tiles = image_count * plan.tile_rows * plan.tile_cols;
    TT_FATAL(
        plan.tensor_flat_tiles == in.a_num_pages,
        "aten_binary: a geometry -> {} tiles, buffer has {}",
        plan.tensor_flat_tiles,
        in.a_num_pages);

    // Broadcast walker (_b_walker); scalar_arg keeps the zero-step defaults.
    plan.lead_ext.fill(1);
    plan.lead_stride.fill(0);
    if (plan.b_is_tensor) {
        const Dims bs = pad_b_shape(in.a_shape, *in.b_shape);
        const Geometry b_geo = split_geometry(bs);
        const uint32_t b_tile_rows = tile_count_h(b_geo.h);
        const uint32_t b_tile_cols = tile_count_w(b_geo.w);
        plan.b_row_step = b_geo.h == a_geo.h ? 1 : 0;
        plan.b_col_step = b_geo.w == a_geo.w ? 1 : 0;
        plan.b_tile_cols = b_tile_cols;
        TT_FATAL(plan.b_row_step != 0 || b_tile_rows == 1, "aten_binary: b broadcast rows span more than one tile");
        TT_FATAL(plan.b_col_step != 0 || b_tile_cols == 1, "aten_binary: b broadcast cols span more than one tile");
        uint32_t b_leads = 1;
        for (uint32_t d : b_geo.leads) {
            b_leads *= d;
        }
        TT_FATAL(
            b_leads * b_tile_rows * b_tile_cols == in.b_num_pages,
            "aten_binary: b geometry disagrees with b's {} pages",
            in.b_num_pages);

        const std::vector<LeadGroup> groups = merged_lead_groups(in.a_shape, *in.b_shape);
        TT_FATAL(groups.size() <= MAX_B_LEAD_GROUPS, "aten_binary: more than {} lead groups", MAX_B_LEAD_GROUPS);
        std::vector<uint32_t> strides(groups.size(), 0);
        uint32_t running = b_tile_rows * b_tile_cols;
        for (size_t k = groups.size(); k-- > 0;) {
            if (!groups[k].b_broadcast) {
                strides[k] = running;
                running *= groups[k].extent;
            }
        }
        const size_t pad = MAX_B_LEAD_GROUPS - groups.size();
        for (size_t k = 0; k < groups.size(); ++k) {
            plan.lead_ext[pad + k] = groups[k].extent;
            plan.lead_stride[pad + k] = strides[k];
        }
    }

    // Compute-chain variant (the FPU variant is parked off).
    const bool is_bf16 = in.dtype == tt::tt_metal::DataType::BFLOAT16;
    plan.use_fused_rne = is_bf16 && !in.has_alpha && in.op != BinaryOp::DIV;
    plan.trim_rows = (plan.tile_rows == 1 && a_geo.h < tt::constants::TILE_HEIGHT && !plan.b_held) ? a_geo.h : 0;
    plan.sync_quantum = in.has_alpha ? kSyncQuantumAlpha : kSyncQuantumBinary;

    TT_FATAL(plan.tensor_flat_tiles > 0, "aten_binary: a has no tiles");
    const auto [num_cores, all_cores, group_1, group_2, per_core_1, per_core_2] =
        tt::tt_metal::split_work_to_cores(in.grid, plan.tensor_flat_tiles, /*row_wise=*/true);

    plan.page_size = in.page_size;
    plan.elem_bytes = in.page_size / tt::constants::TILE_HW;

    plan.col_walk = row_col_walk(plan.regime.expand_mode, plan.tile_rows, plan.elem_bytes, per_core_1);
    if (plan.col_walk) {
        TT_FATAL(plan.b_row_step == 0 && plan.trim_rows == 0, "aten_binary: the column walk is ROW's");
        plan.b_source = args::b_source::HELD;
        plan.b_held = true;
    }
    plan.noc_split = noc_split_for(plan.elem_bytes, plan.b_source, per_core_1);
    if (plan.col_walk) {
        plan.run_len = plan.tile_rows;  // a run is a tile column of one image
    } else if (plan.b_held) {
        // _held_run: COL, an a tile row; SCALAR, an image times the innermost lead group when b broadcasts over it.
        const uint32_t inner = plan.lead_stride[MAX_B_LEAD_GROUPS - 1] == 0 ? plan.lead_ext[MAX_B_LEAD_GROUPS - 1] : 1;
        plan.run_len =
            plan.regime.expand_mode == args::bcast::COL ? plan.tile_cols : plan.tile_rows * plan.tile_cols * inner;
    }

    plan.block_tiles = std::min(kBlockTilesCap, per_core_1);
    plan.subblock_tiles = std::min(kHandoffTilesCap, plan.block_tiles);
    const uint32_t compute_group = std::min(plan.subblock_tiles, plan.sync_quantum);
    TT_FATAL(
        per_core_1 <= plan.block_tiles || plan.block_tiles % compute_group == 0,
        "aten_binary: block {} is not a multiple of the compute group {}",
        plan.block_tiles,
        compute_group);
    const uint32_t max_blocks_per_core = tt::div_up(per_core_1, plan.block_tiles);
    plan.cb_pages = std::min(kBufferDepth, max_blocks_per_core) * plan.block_tiles;

    plan.num_cores = num_cores;
    plan.all_cores = all_cores;
    for (const auto& [group, per_core] : {std::pair{group_1, per_core_1}, std::pair{group_2, per_core_2}}) {
        if (per_core == 0) {
            continue;
        }
        const auto group_cores = tt::tt_metal::corerange_to_cores(group, std::nullopt, /*row_wise=*/true);
        plan.cores.insert(plan.cores.end(), group_cores.begin(), group_cores.end());
        plan.counts.insert(plan.counts.end(), group_cores.size(), per_core);
    }
    // EXTRA_TILE_CORES_LAST: the cores carrying the extra tile are the last ones.
    std::reverse(plan.counts.begin(), plan.counts.end());
    return plan;
}

}  // namespace

Dims pad_b_shape(const Dims& a_shape, const Dims& b_shape) {
    Dims padded(a_shape.size() - std::min(a_shape.size(), b_shape.size()), 1);
    padded.insert(padded.end(), b_shape.begin(), b_shape.end());
    return padded;
}

std::vector<LeadGroup> merged_lead_groups(const Dims& a_shape, const Dims& b_shape) {
    const Geometry a_geo = split_geometry(a_shape);
    const Dims b_padded = pad_b_shape(a_shape, b_shape);
    std::vector<LeadGroup> groups;
    for (size_t i = 0; i < a_geo.leads.size(); ++i) {
        const uint32_t ad = a_geo.leads[i];
        if (ad == 1) {
            continue;
        }
        const bool bcast = b_padded[i] == 1;
        if (!groups.empty() && groups.back().b_broadcast == bcast) {
            groups.back().extent *= ad;
        } else {
            groups.push_back({ad, bcast});
        }
    }
    return groups;
}

RegimeChoice select_regime(const Dims& a_shape, const std::optional<Dims>& b_shape) {
    if (!b_shape.has_value()) {
        return {Regime::SCALAR_ARG, args::bcast::NONE};
    }
    const Dims bs = pad_b_shape(a_shape, *b_shape);
    if (bs == a_shape) {
        return {Regime::STREAM_NONE, args::bcast::NONE};
    }
    const Geometry a_geo = split_geometry(a_shape);
    const Geometry b_geo = split_geometry(bs);
    const bool intra_row = b_geo.h == 1 && a_geo.h > 1;
    const bool intra_col = b_geo.w == 1 && a_geo.w > 1;
    if (!intra_row && !intra_col) {
        return {Regime::STREAM_BCAST_INDEX, args::bcast::NONE};
    }
    const uint32_t mode =
        (intra_row && intra_col) ? args::bcast::SCALAR : (intra_row ? args::bcast::ROW : args::bcast::COL);
    return {Regime::STREAM_BCAST_EXPANDED, mode};
}

const Plan& solve_plan(const PlanInputs& inputs) {
    static ttsl::Indestructible<std::map<PlanKey, Plan>> memo;
    static ttsl::Indestructible<std::mutex> memo_mutex;
    PlanKey key = plan_key(inputs);
    const std::lock_guard<std::mutex> lock(memo_mutex.get());
    auto& plans = memo.get();
    if (auto it = plans.find(key); it != plans.end()) {
        return it->second;
    }
    return plans.emplace(std::move(key), solve(inputs)).first->second;
}

CoreStart core_start(const Plan& plan, uint32_t start_tile) {
    CoreStart s;
    const uint32_t image_tiles = plan.tile_rows * plan.tile_cols;
    uint32_t img = 0;
    if (plan.col_walk) {
        // _core_col_walk_start: r is the fastest index.
        s.r0 = start_tile % plan.tile_rows;
        s.c0 = (start_tile / plan.tile_rows) % plan.tile_cols;
        img = start_tile / image_tiles;
        s.a_page0 = (img * image_tiles) + (s.r0 * plan.tile_cols) + s.c0;
    } else {
        // _core_walker_start
        s.c0 = start_tile % plan.tile_cols;
        s.r0 = (start_tile / plan.tile_cols) % plan.tile_rows;
        img = start_tile / image_tiles;
        s.a_page0 = start_tile;
    }
    uint32_t rem = img;
    for (size_t k = MAX_B_LEAD_GROUPS; k-- > 0;) {
        s.lead_idx0[k] = rem % plan.lead_ext[k];
        rem /= plan.lead_ext[k];
    }
    uint32_t b_page = 0;
    for (size_t k = 0; k < MAX_B_LEAD_GROUPS; ++k) {
        b_page += s.lead_idx0[k] * plan.lead_stride[k];
    }
    if (plan.col_walk) {
        s.b_page0 = b_page + (plan.b_col_step * s.c0);
        s.run_pos0 = s.r0;
    } else {
        s.b_page0 = b_page + (plan.b_row_step * s.r0 * plan.b_tile_cols) + (plan.b_col_step * s.c0);
        if (plan.b_held) {
            s.run_pos0 = start_tile % plan.run_len;  // _held_run
        }
    }
    return s;
}

}  // namespace ttnn::operations::aten_binary::planner
