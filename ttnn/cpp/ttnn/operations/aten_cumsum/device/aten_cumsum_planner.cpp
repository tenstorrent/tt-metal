// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cumsum_planner.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/work_split.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::operations::aten_cumsum {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t ROW0_COMPACT_MIN_W_TILES = tt::constants::TILE_WIDTH;
constexpr uint32_t SLAB_FACE_ROWS = tt::constants::FACE_HEIGHT;  // R = a face
constexpr uint32_t SLAB_HALF_FACE_ROWS = SLAB_FACE_ROWS / 2;     // R = half a face
constexpr uint32_t SLAB_FACES_PER_TILE = tt::constants::TILE_HW / tt::constants::FACE_HW;  // positions x face units

// One DEST acquire, in tiles, under the compute config the factory gives the kernels (FP32_DEST_ACC_EN,
// DST_FULL_SYNC_EN): the overlap cap's floor and the outer slab's window.
uint32_t dest_window_tiles() {
    ttnn::ComputeKernelConfig config;
    config.fp32_dest_acc_en = FP32_DEST_ACC_EN;
    config.dst_full_sync_en = DST_FULL_SYNC_EN;
    return ttnn::get_dest_reg_count(config);
}

struct ScanGeometry {
    uint32_t units, unit_stride, scan_tiles, w_tiles, h_tiles, w_tail, h_tail;
};

// _scan_geometry
ScanGeometry plan_scan_geometry(const std::vector<uint32_t>& shape, DimKind dim_kind, uint32_t dim) {
    const size_t rank = shape.size();
    const uint32_t tile = tt::constants::TILE_WIDTH;
    const uint32_t w = shape[rank - 1];
    const uint32_t h = rank > 1 ? shape[rank - 2] : 1;
    uint32_t lead = 1;
    for (size_t i = 0; i + 2 < rank; ++i) {
        lead *= shape[i];
    }
    const uint32_t w_tiles = tt::div_up(w, tile);
    const uint32_t h_tiles = tt::div_up(h, tt::constants::TILE_HEIGHT);
    const uint32_t w_tail = w - ((w_tiles - 1) * tile);
    const uint32_t h_tail = h - ((h_tiles - 1) * tt::constants::TILE_HEIGHT);
    if (dim_kind == DimKind::Last) {
        return {lead * h_tiles, 1, w_tiles, w_tiles, h_tiles, w_tail, h_tail};
    }
    if (dim_kind == DimKind::SecondLast) {
        return {lead * w_tiles, w_tiles, h_tiles, w_tiles, h_tiles, w_tail, h_tail};
    }
    TT_FATAL(rank >= 2 && dim + 2 < rank, "aten_cumsum: outer dim {} of a rank-{} x", dim, rank);
    uint32_t inner = h_tiles * w_tiles;
    for (size_t i = dim + 1; i + 2 < rank; ++i) {
        inner *= shape[i];
    }
    uint32_t outer_lead = 1;
    for (size_t i = 0; i < dim; ++i) {
        outer_lead *= shape[i];
    }
    return {outer_lead * inner, inner, shape[dim], w_tiles, h_tiles, w_tail, h_tail};
}

// _block_geometry
std::pair<uint32_t, uint32_t> plan_block_geometry(
    uint32_t scan_tiles, uint32_t units_per_core_max, bool positions, uint32_t max_tiles) {
    const uint32_t dest_window = dest_window_tiles();
    const uint32_t core_tiles = units_per_core_max * scan_tiles;
    const uint32_t overlap_cap = std::max(dest_window, tt::div_up(core_tiles, CB_DEPTH));
    const uint32_t block_cap = std::min(max_tiles, overlap_cap);
    if (positions) {
        const uint32_t block_units = std::max(1u, std::min(block_cap, units_per_core_max));
        const uint32_t steps_to_fill = std::max(1u, dest_window / block_units);
        return {block_units, std::max(1u, std::min({scan_tiles, block_cap / block_units, steps_to_fill}))};
    }
    const uint32_t block_scan = std::min(scan_tiles, block_cap);
    const uint32_t block_units =
        scan_tiles >= block_cap ? 1u : std::max(1u, std::min(block_cap / scan_tiles, units_per_core_max));
    return {block_units, block_scan};
}

// _row_split_chunks
uint32_t plan_row_split_chunks(
    DimKind dim_kind, uint32_t units, uint32_t scan_tiles, uint32_t grid_cores, uint32_t tiles_per_page) {
    if (dim_kind != DimKind::Last) {
        return 1;
    }
    const uint32_t min_chunk = tiles_per_page > 1 ? ROW0_COMPACT_MIN_CHUNK_TILES : MIN_CHUNK_TILES;
    const uint32_t chunks = std::min(grid_cores / units, scan_tiles / min_chunk);
    if (chunks < 2 || tt::div_up(scan_tiles, chunks * tiles_per_page) > RESIDENT_CHUNK_TILES_MAX) {
        return 1;
    }
    return chunks;
}

// split_work_to_cores + _ordered_cores, with the Python's order check.
void plan_work_split(AtenCumsumPlan& plan, const CoreCoord& grid, uint32_t work_items) {
    const auto [num_cores, all_cores, group_1, group_2, items_1, items_2] =
        split_work_to_cores(grid, work_items, /*row_wise=*/true);
    plan.num_cores = num_cores;
    plan.all_cores = all_cores;
    plan.num_g1 = group_1.num_cores();
    plan.items_1 = items_1;
    plan.items_2 = items_2;
    TT_FATAL(
        plan.num_g1 + (items_2 > 0 ? group_2.num_cores() : 0) == num_cores,
        "aten_cumsum: split_work_to_cores' core groups do not add up to its {} cores",
        num_cores);
    plan.cores = grid_to_cores(num_cores, grid.x, grid.y, /*row_wise=*/true);
    for (uint32_t i = 0; i < plan.cores.size(); ++i) {
        TT_FATAL(
            i < plan.num_g1 ? group_1.contains(plan.cores[i]) : group_2.contains(plan.cores[i]),
            "aten_cumsum: grid_to_cores order does not match split_work_to_cores' core groups");
    }
}

// _outer_slab_program_descriptor's plan.
void plan_outer_slab(AtenCumsumPlan& plan, const ScanGeometry& g, const CoreCoord& grid) {
    const uint32_t grid_cores = grid.x * grid.y;
    const uint32_t positions = g.units;
    const uint32_t d = g.scan_tiles;
    const uint32_t r = positions * SLAB_FACES_PER_TILE >= grid_cores ? SLAB_FACE_ROWS : SLAB_HALF_FACE_ROWS;
    const uint32_t s = SLAB_IMAGE_ROWS / r;
    plan_work_split(plan, grid, positions * s);
    plan.slab_rows = r;
    plan.slabs_per_tile = s;
    const uint32_t dest_window = dest_window_tiles();
    plan.slab_tiles = tt::div_up(d, s);
    plan.slab_carry = plan.slab_tiles > dest_window;
    if (plan.slab_carry) {
        TT_FATAL(r <= SLAB_FACE_ROWS, "carry mode holds R / 2 <= 8 vectors per half of the carry tile");
        plan.slab_upw = 1;
        plan.slab_wsteps = OUTER_SLAB_CARRY_WINDOW_TILES * s;
        plan.slab_block_tiles = OUTER_SLAB_CARRY_WINDOW_TILES;
    } else {
        plan.slab_upw = std::max(1u, std::min(dest_window / plan.slab_tiles, plan.items_1));
        plan.slab_wsteps = d;
        plan.slab_block_tiles = plan.slab_upw * plan.slab_tiles;
    }
    const bool slab_major = r < SLAB_FACE_ROWS && s > 1;
    plan.slab_order = slab_major ? positions : 0;
    uint32_t start = 0;
    plan.assignments.reserve(plan.num_cores);
    for (uint32_t i = 0; i < plan.num_cores; ++i) {
        const uint32_t n = i < plan.num_g1 ? plan.items_1 : plan.items_2;
        plan.assignments.push_back(CoreAssignment{.start_unit = start, .core_units = n});
        start += n;
    }
    TT_FATAL(start == positions * s, "aten_cumsum: slab units {} != {}", start, positions * s);
}

// create_program_descriptor's plan (the stream program).
void plan_stream(AtenCumsumPlan& plan, const PlanInputs& in, const ScanGeometry& g, const CoreCoord& grid) {
    const size_t rank = in.shape.size();
    const bool one_row = rank == 1 || in.shape[rank - 2] == 1;
    const bool compact_eligible =
        in.dim_kind == DimKind::Last && one_row && g.w_tiles >= ROW0_COMPACT_MIN_W_TILES && in.x_wide && in.out_wide;
    plan.rows_per_page = compact_eligible ? tt::constants::TILE_HEIGHT : 1;
    plan.num_chunks = plan_row_split_chunks(in.dim_kind, g.units, g.scan_tiles, grid.x * grid.y, plan.rows_per_page);
    const bool row_split = plan.num_chunks > 1;
    if (row_split) {
        plan.regime = Regime::RowSplit;
    } else if (in.dim_kind == DimKind::Last) {
        plan.regime = Regime::Rows;
    } else if (in.dim_kind == DimKind::SecondLast) {
        plan.regime = Regime::Columns;
    } else {
        plan.regime = Regime::Outer;
    }
    plan.compact = row_split && compact_eligible;
    plan.alt_read_period = row_split && !plan.compact ? ROW_SPLIT_ALT_READ_PERIOD : 0;
    plan.alt_write_period = row_split && !plan.compact ? ROW_SPLIT_ALT_WRITE_PERIOD : 0;

    const uint32_t work_items = g.units * plan.num_chunks;
    plan_work_split(plan, grid, work_items);

    uint32_t units_per_core_max = 0;
    uint32_t scan_per_core_max = 0;
    plan.assignments.reserve(plan.num_cores);
    if (row_split) {
        TT_FATAL(plan.items_1 == 1 && plan.num_cores == work_items, "aten_cumsum: row split needs one item per core");
        const uint32_t chunk_base = g.scan_tiles / plan.num_chunks;
        const uint32_t chunk_extra = g.scan_tiles % plan.num_chunks;
        const uint32_t chunk_max = chunk_base + (chunk_extra != 0 ? 1 : 0);
        for (uint32_t c = 0; c < plan.num_cores; ++c) {
            const uint32_t u = c / plan.num_chunks;
            const uint32_t k = c % plan.num_chunks;
            plan.assignments.push_back(CoreAssignment{
                .start_unit = u,
                .core_units = 1,
                .start_s = (k * chunk_base) + std::min(k, chunk_extra),
                .core_s = chunk_base + (k < chunk_extra ? 1 : 0),
                .chunk = k});
        }
        units_per_core_max = 1;
        scan_per_core_max = tt::div_up(chunk_max, plan.rows_per_page);
    } else {
        uint32_t start_unit = 0;
        for (uint32_t i = 0; i < plan.num_cores; ++i) {
            const uint32_t core_units = i < plan.num_g1 ? plan.items_1 : plan.items_2;
            plan.assignments.push_back(CoreAssignment{
                .start_unit = start_unit, .core_units = core_units, .start_s = 0, .core_s = g.scan_tiles});
            start_unit += core_units;
        }
        TT_FATAL(start_unit == g.units, "aten_cumsum: assigned units {} != {}", start_unit, g.units);
        units_per_core_max = plan.items_1;
        scan_per_core_max = g.scan_tiles;
    }

    uint32_t block_cap = BLOCK_TILES_MAX;
    if (row_split) {
        block_cap = plan.compact ? ROW0_COMPACT_BLOCK_PAGES_MAX : ROW_SPLIT_BLOCK_TILES_MAX;
    }
    const auto [block_units, block_scan] =
        plan_block_geometry(scan_per_core_max, units_per_core_max, plan.regime == Regime::Outer, block_cap);
    plan.block_units = block_units;
    plan.block_scan = block_scan;
    plan.block_tiles = block_units * block_scan;
    plan.cb_pages = CB_DEPTH * plan.block_tiles;
    if (row_split) {
        plan.local_pages = tt::div_up(scan_per_core_max, block_scan) * plan.block_tiles;
    }
}

AtenCumsumPlan plan_solve(const PlanInputs& in) {
    TT_FATAL(!in.shape.empty(), "aten_cumsum: x must have rank >= 1");
    const ScanGeometry g = plan_scan_geometry(in.shape, in.dim_kind, in.dim);
    const CoreCoord grid(in.grid_x, in.grid_y);
    AtenCumsumPlan plan;
    plan.units = g.units;
    plan.unit_stride = g.unit_stride;
    plan.scan_tiles = g.scan_tiles;
    plan.w_tiles = g.w_tiles;
    plan.h_tiles = g.h_tiles;
    plan.w_tail = g.w_tail;
    plan.h_tail = g.h_tail;
    if (in.dim_kind == DimKind::Outer && g.units < OUTER_LEGACY_MIN_GRID_FILLS * in.grid_x * in.grid_y) {
        plan.regime = Regime::OuterSlab;
        plan_outer_slab(plan, g, grid);
    } else {
        plan_stream(plan, in, g, grid);
    }
    return plan;
}

std::vector<uint32_t> plan_key(const PlanInputs& in) {
    std::vector<uint32_t> key(in.shape);
    key.push_back(in.dim);
    key.push_back(static_cast<uint32_t>(in.dim_kind));
    key.push_back(in.x_wide ? 1u : 0u);
    key.push_back(in.out_wide ? 1u : 0u);
    key.push_back(in.grid_x);
    key.push_back(in.grid_y);
    key.push_back(static_cast<uint32_t>(in.shape.size()));
    return key;
}

}  // namespace

const AtenCumsumPlan& solve_plan(const PlanInputs& inputs) {
    static std::mutex mutex;
    static std::map<std::vector<uint32_t>, AtenCumsumPlan> memo;
    auto key = plan_key(inputs);
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = memo.find(key);
    if (it == memo.end()) {
        it = memo.emplace(std::move(key), plan_solve(inputs)).first;
    }
    return it->second;
}

std::vector<std::array<PadRun, 2>> row0_pad_runs(
    tt::tt_metal::distributed::MeshDevice* device, const std::vector<CoreCoord>& cores, const Tensor& out) {
    const auto total_pages = static_cast<uint32_t>(out.buffer()->num_pages());
    const auto num_cores = static_cast<uint32_t>(cores.size());
    TT_FATAL(num_cores > 0, "row0_compact: no cores");
    const PadRun none{0, 1, 0};
    std::vector<std::array<PadRun, 2>> runs(num_cores, {none, none});
    if (out.memory_config().buffer_type() != BufferType::DRAM) {
        uint32_t start = 0;
        const uint32_t per = total_pages / num_cores;
        const uint32_t extra = total_pages % num_cores;
        for (uint32_t i = 0; i < num_cores; ++i) {
            const uint32_t count = per + (i < extra ? 1 : 0);
            const uint32_t half = count * ROW0_L1_READER_PAD_PCT / 100;
            runs[i] = {PadRun{start, 1, count - half}, PadRun{start + count - half, 1, half}};
            start += count;
        }
        return runs;
    }
    const auto banks = static_cast<uint32_t>(device->allocator()->get_num_banks(BufferType::DRAM));
    const auto anchors = device->get_optimal_dram_bank_to_logical_worker_assignment(
        NOC::NOC_1, ttnn::MeshCoordinate::zero_coordinate(device->shape().dims()));
    TT_FATAL(anchors.size() == banks, "row0_compact: {} DRAM anchors for {} banks", anchors.size(), banks);
    std::set<uint32_t> col_set;
    for (uint32_t b = 0; b < banks; ++b) {
        TT_FATAL(anchors.contains(b), "row0_compact: no DRAM anchor for bank {}", b);
        col_set.insert(anchors.at(b).x);
    }
    const std::vector<uint32_t> cols(col_set.begin(), col_set.end());
    std::vector<std::vector<uint32_t>> groups(banks);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord& core = cores[i];
        uint32_t col = cols.front();
        for (const uint32_t c : cols) {
            if (c <= core.x) {
                col = c;
            }
        }
        std::vector<std::pair<uint32_t, uint32_t>> side;  // (y, bank), sorted
        for (uint32_t b = 0; b < banks; ++b) {
            if (anchors.at(b).x == col) {
                side.emplace_back(anchors.at(b).y, b);
            }
        }
        std::sort(side.begin(), side.end());
        uint32_t bank = side.front().second;
        for (const auto& [y, b] : side) {
            if (y <= core.y) {
                bank = b;
            }
        }
        groups[bank].push_back(i);
    }
    while (true) {
        auto empty = std::find_if(groups.begin(), groups.end(), [](const auto& m) { return m.empty(); });
        if (empty == groups.end()) {
            break;
        }
        auto donor = groups.begin();
        for (auto g = groups.begin(); g != groups.end(); ++g) {
            if (g->size() > donor->size()) {
                donor = g;
            }
        }
        TT_FATAL(donor->size() > 1, "row0_compact: fewer cores than DRAM banks");
        empty->push_back(donor->back());
        donor->pop_back();
    }
    uint64_t assigned = 0;
    for (uint32_t b = 0; b < banks; ++b) {
        const auto& members = groups[b];
        const uint32_t pages_b = total_pages > b ? tt::div_up(total_pages - b, banks) : 0;
        const auto group_size = static_cast<uint32_t>(members.size());
        const uint32_t per = pages_b / group_size;
        const uint32_t extra = pages_b % group_size;
        uint32_t s0 = 0;
        for (uint32_t gi = 0; gi < group_size; ++gi) {
            const uint32_t count = per + (gi < extra ? 1 : 0);
            runs[members[gi]] = {PadRun{b + (banks * s0), banks, count}, none};
            s0 += count;
            assigned += count;
        }
    }
    TT_FATAL(assigned == total_pages, "row0_compact: padding runs cover {} of {} pages", assigned, total_pages);
    return runs;
}

}  // namespace ttnn::operations::aten_cumsum
