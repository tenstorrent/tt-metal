// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_layer_norm_planner.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt-metalium/work_split.hpp>

namespace ttnn::operations::aten_layer_norm::detail {

using tt::tt_metal::BufferType;
using tt::tt_metal::DataType;

namespace {

constexpr const char* kRegimeRowResident = "row_resident";
constexpr const char* kRegimeWidthSplitCombine = "width_split_combine";
constexpr uint32_t kExactDestSlots = 4;  // fp32 DEST, half sync: the exact path's DEST tiles

// (input depth blocks, output depth, write batch tiles) of a TILE input without a residual.
struct PlannerKnobs {
    uint32_t input_depth = 0;
    uint32_t output_depth = 0;
    uint32_t write_batch = 0;
};

// tensor_geometry / group_geometry.
struct PlannerGeometry {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t tile_rows = 0;
    uint32_t width_tiles = 0;
    uint32_t partial_width = 0;
    uint32_t elements = 0;
    uint32_t group_width_tiles = 0;
};

// exact_split_geometry.
struct PlannerSplitGeometry {
    uint32_t group = 0;
    uint32_t slice_tiles = 0;
    uint32_t last_slice_tiles = 0;
    uint32_t groups = 0;
    uint32_t rows_per_group = 0;
};

struct PlannerFootprint {
    int64_t row_bytes = 0;
    int64_t fixed_bytes = 0;
};

uint64_t planner_product(const std::vector<uint32_t>& shape, size_t first, size_t last) {
    uint64_t product = 1;
    for (size_t i = first; i < last; ++i) {
        product *= shape[i];
    }
    return product;
}

PlannerGeometry planner_geometry(const std::vector<uint32_t>& shape, uint32_t norm_dims) {
    TT_FATAL(!shape.empty(), "aten_layer_norm: rank 0 input is not supported");
    const size_t rank = shape.size();
    PlannerGeometry g;
    g.width = shape[rank - 1];
    g.height = rank >= 2 ? shape[rank - 2] : 1;
    const uint64_t num_images = rank >= 2 ? planner_product(shape, 0, rank - 2) : 1;
    g.tile_rows = static_cast<uint32_t>(num_images * tt::div_up(g.height, tt::constants::TILE_HEIGHT));
    g.width_tiles = tt::div_up(g.width, tt::constants::TILE_WIDTH);
    g.partial_width = g.width % tt::constants::TILE_WIDTH;
    g.elements = g.width;
    if (norm_dims >= 2) {
        TT_FATAL(norm_dims <= rank, "aten_layer_norm: normalized_dims={} for an input of rank {}", norm_dims, rank);
        const uint64_t matrices = planner_product(shape, rank - norm_dims, rank - 2);
        const uint32_t matrix_width_tiles = tt::div_up(g.width, tt::constants::TILE_WIDTH);
        g.tile_rows = static_cast<uint32_t>(planner_product(shape, 0, rank - norm_dims));
        g.width_tiles =
            static_cast<uint32_t>(matrices * tt::div_up(g.height, tt::constants::TILE_HEIGHT) * matrix_width_tiles);
        g.elements = static_cast<uint32_t>(planner_product(shape, rank - norm_dims, rank));
        g.group_width_tiles = matrix_width_tiles;
    }
    return g;
}

bool planner_exact_input(DataType dtype) { return dtype == DataType::FLOAT32; }

// The output ring depth is the candidate's: every call the entry plans has x's dtype on w / b (exact).
PlannerKnobs planner_tile_knobs(DataType dtype, uint32_t depth) {
    return PlannerKnobs{
        kInputDepthBlocks, depth, planner_exact_input(dtype) ? kWriteBatchTilesFloat32 : kWriteBatchTiles};
}

uint32_t planner_statistics_out_pages() { return kStatisticsOutTiles * std::max<uint32_t>(1, kExactStatisticsOutRows); }

// footprint_terms of the exact path (no residual, TILE, resident block in the input's format).
PlannerFootprint planner_exact_footprint(
    uint32_t block_width_tiles,
    int64_t in_tile,
    int64_t mid_tile,
    int64_t aff_tile,
    uint32_t n_affine,
    int64_t mask_tile,
    const PlannerKnobs& knobs,
    bool statistics,
    bool packed_affine) {
    PlannerFootprint f;
    f.row_bytes = int64_t{block_width_tiles} * knobs.input_depth * in_tile;
    f.fixed_bytes =
        (int64_t{block_width_tiles} * aff_tile * n_affine) +
        (int64_t{knobs.output_depth} * knobs.write_batch * in_tile) + mask_tile +
        (int64_t{kExactStatsPages} * mid_tile) +
        (n_affine != 0 && packed_affine ? int64_t{tt::div_up(block_width_tiles, kExactAffineTilesPerPacked)} * aff_tile
                                        : 0) +
        (statistics ? int64_t{planner_statistics_out_pages()} * int64_t{tt::tt_metal::tile_size(DataType::FLOAT32)}
                    : 0);
    return f;
}

int64_t planner_resident_rows(const PlannerFootprint& f) {
    TT_FATAL(f.row_bytes > 0, "aten_layer_norm: a tile-row of zero bytes");
    return f.fixed_bytes <= int64_t{kL1BudgetBytes} ? (int64_t{kL1BudgetBytes} - f.fixed_bytes) / f.row_bytes : 0;
}

PlannerSplitGeometry planner_split_geometry(
    uint32_t tile_rows, uint32_t width_tiles, uint32_t grid_cores, uint32_t group) {
    PlannerSplitGeometry s;
    s.slice_tiles = tt::div_up(width_tiles, group);
    s.group = tt::div_up(width_tiles, s.slice_tiles);
    s.last_slice_tiles = width_tiles - ((s.group - 1) * s.slice_tiles);
    s.groups = std::max<uint32_t>(1, std::min(tile_rows, grid_cores / s.group));
    s.rows_per_group = tt::div_up(tile_rows, s.groups);
    TT_FATAL(s.rows_per_group != 0, "aten_layer_norm: the exact width split of an input with no tile-rows");
    s.groups = tt::div_up(tile_rows, s.rows_per_group);
    return s;
}

uint32_t planner_isqrt(uint32_t value) {
    auto root = static_cast<uint64_t>(std::sqrt(static_cast<double>(value)));
    while (root * root > value) {
        --root;
    }
    while ((root + 1) * (root + 1) <= value) {
        ++root;
    }
    return static_cast<uint32_t>(root);
}

// exact_split_group (EXACT_SPLIT = 0: the cost model's group).
uint32_t planner_split_group(uint32_t tile_rows, uint32_t width_tiles, uint32_t grid_cores) {
    const uint32_t limit = std::max<uint32_t>(
        1, std::min({width_tiles, kExactSplitMaxGroup, grid_cores / std::max<uint32_t>(1, tile_rows)}));
    if (uint64_t{tile_rows} * kExactSplitGridShare > grid_cores || width_tiles < kExactSplitMinWidthTiles) {
        return 1;
    }
    return std::max<uint32_t>(1, std::min(planner_isqrt(width_tiles), limit));
}

// exact_split_wide_groups: 2 .. limit by (cost, group).
std::vector<uint32_t> planner_wide_groups(uint32_t tile_rows, uint32_t width_tiles, uint32_t grid_cores) {
    const uint32_t limit = std::max<uint32_t>(1, std::min({width_tiles, kExactSplitMaxGroup, grid_cores}));
    std::vector<std::pair<uint64_t, uint32_t>> scored;
    for (uint32_t g = 2; g <= limit; ++g) {
        const PlannerSplitGeometry s = planner_split_geometry(tile_rows, width_tiles, grid_cores, g);
        scored.emplace_back(uint64_t{s.rows_per_group} * (s.slice_tiles + s.group), g);
    }
    std::sort(scored.begin(), scored.end());
    std::vector<uint32_t> groups;
    groups.reserve(scored.size());
    for (const auto& entry : scored) {
        groups.push_back(entry.second);
    }
    return groups;
}

uint32_t planner_broadcast_min_cores(BufferType buffer_type) {
    if (buffer_type == BufferType::DRAM) {
        return kAffineBroadcastMinCoresDram;
    }
    if (buffer_type == BufferType::L1) {
        return kAffineBroadcastMinCoresL1;
    }
    return std::max(kAffineBroadcastMinCoresDram, kAffineBroadcastMinCoresL1);
}

uint32_t planner_read_waves(const Plan& plan, BufferType buffer_type, DataType dtype, uint32_t n_affine) {
    if (plan.exact_split > 1 || buffer_type != BufferType::DRAM || plan.max_core_tile_rows != 1) {
        return 1;
    }
    uint32_t waves = 1;
    uint32_t cores_per_wave = 0;
    if (n_affine == 0) {
        waves = kReadWavesNoAffine;
        cores_per_wave = kReadWavesNoAffineMinCores;
    } else if (planner_exact_input(dtype)) {
        waves = kReadWavesFloat32Affine;
        cores_per_wave = kReadWavesFloat32AffineMinCores;
    } else {
        return 1;
    }
    return waves >= 2 && plan.num_cores >= waves * cores_per_wave ? waves : 1;
}

uint32_t planner_normalize_window(uint32_t n_affine, uint32_t norm_dims) {
    uint32_t limit = kExactDestSlots - 1 - (n_affine != 0 ? 1 : 0);
    if (n_affine != 0) {
        limit = std::min(limit, kExactAffineTilesPerPacked);
    }
    if (n_affine != 0 && norm_dims >= 2) {
        limit = 1;
    }
    return std::max<uint32_t>(1, std::min(kExactNormalizeWindow, limit));
}

uint32_t planner_truncated_intakes(DataType dtype, bool has_weight, DataType weight_dtype) {
    if (!planner_exact_input(dtype)) {
        return 0;
    }
    if (!has_weight) {
        return 2;
    }
    return weight_dtype == DataType::FLOAT32 ? 4 : 3;
}

CoreRangeSet planner_ranges(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const CoreCoord& core : cores) {
        ranges.emplace_back(core, core);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

std::vector<CoreCoord> planner_grid_cores(uint32_t grid_x, uint32_t grid_y) {
    const CoreRangeSet grid(CoreRange(CoreCoord(0, 0), CoreCoord(grid_x - 1, grid_y - 1)));
    return tt::tt_metal::corerange_to_cores(grid, std::nullopt, /*row_wise=*/true);
}

// _work_split (whole rows) on the reversed or row-wise line.
void planner_place_whole_rows(Plan& plan) {
    const CoreCoord grid(plan.grid_x, plan.grid_y);
    const auto [num_cores, all_cores, group_1, group_2, rows_1, rows_2] =
        tt::tt_metal::split_work_to_cores(grid, plan.tensor_tile_rows, /*row_wise=*/true);
    TT_FATAL(
        num_cores == plan.num_cores && rows_1 == plan.max_core_tile_rows,
        "aten_layer_norm: the work split ({} cores, {} tile-rows) is not the plan's ({}, {})",
        num_cores,
        rows_1,
        plan.num_cores,
        plan.max_core_tile_rows);
    uint32_t first = 0;
    for (const auto& [group, rows] : {std::pair{group_1, rows_1}, std::pair{group_2, rows_2}}) {
        if (rows == 0) {
            continue;
        }
        for (const CoreCoord& core : tt::tt_metal::corerange_to_cores(group, std::nullopt, /*row_wise=*/true)) {
            CoreWork work;
            work.core = core;
            work.first_tile_row = first;
            work.tile_rows = rows;
            plan.cores.push_back(work);
            first += rows;
        }
    }
    TT_FATAL(
        first == plan.tensor_tile_rows && plan.cores.size() == plan.num_cores,
        "aten_layer_norm: the work split covers {} of {} tile-rows on {} cores",
        first,
        plan.tensor_tile_rows,
        plan.cores.size());
    if (plan.reversed_line) {
        std::vector<CoreCoord> line = planner_grid_cores(plan.grid_x, plan.grid_y);
        std::reverse(line.begin(), line.end());
        for (size_t i = 0; i < plan.cores.size(); ++i) {
            plan.cores[i].core = line[i];
        }
    }
}

// _exact_split_assignment (the row-wise line).
void planner_place_split(Plan& plan) {
    std::vector<CoreCoord> line = planner_grid_cores(plan.grid_x, plan.grid_y);
    if (plan.reversed_line) {
        std::reverse(line.begin(), line.end());
    }
    TT_FATAL(line.size() >= plan.num_cores, "aten_layer_norm: the exact width split needs more cores than the grid");
    for (uint32_t g = 0; g < plan.split_groups; ++g) {
        const uint32_t first = g * plan.max_core_tile_rows;
        const uint32_t rows = std::min(plan.max_core_tile_rows, plan.tensor_tile_rows - first);
        for (uint32_t member = 0; member < plan.exact_split; ++member) {
            CoreWork work;
            work.core = line[(g * plan.exact_split) + member];
            work.first_tile_row = first;
            work.tile_rows = rows;
            work.member = member;
            work.first_width_tile = member * plan.block_width_tiles;
            work.group = g;
            plan.cores.push_back(work);
        }
    }
    TT_FATAL(plan.cores.size() == plan.num_cores, "aten_layer_norm: the exact width split's assignment is incomplete");
}

// The kernel variants and the descriptor's kernel slots (_build_row_resident's loop, noc_swapped).
void planner_kernels(Plan& plan) {
    std::vector<CoreCoord> all;
    all.reserve(plan.cores.size());
    for (const CoreWork& work : plan.cores) {
        all.push_back(work.core);
    }
    plan.all_cores = planner_ranges(all);

    const bool split_rows = plan.exact_split > 1;
    const uint32_t body_count = plan.block_width_tiles * tt::constants::TILE_WIDTH;
    const uint32_t last_count = split_rows ? plan.width - ((plan.exact_split - 1) * body_count) : 0;
    for (uint32_t i = 0; i < plan.cores.size(); ++i) {
        const CoreWork& work = plan.cores[i];
        KernelVariant key;
        if (split_rows) {
            key.last_member = work.member == plan.exact_split - 1;
            key.width_tiles = key.last_member ? plan.split_last_tiles : plan.block_width_tiles;
            key.partial_width = key.last_member ? plan.partial_width : 0;
            key.emits_statistics = plan.emit_statistics && work.member == 0;
            key.elements = key.last_member ? last_count : body_count;
        } else {
            key.width_tiles = plan.block_width_tiles;
            key.partial_width = plan.partial_width;
            key.emits_statistics = plan.emit_statistics;
            key.elements = plan.elements;
        }
        auto found = std::find_if(plan.variants.begin(), plan.variants.end(), [&](const KernelVariant& v) {
            return v.width_tiles == key.width_tiles && v.partial_width == key.partial_width &&
                   v.emits_statistics == key.emits_statistics && v.last_member == key.last_member;
        });
        if (found == plan.variants.end()) {
            plan.variants.push_back(key);
            found = std::prev(plan.variants.end());
        }
        found->core_indices.push_back(i);
        plan.cores[i].variant = static_cast<uint32_t>(std::distance(plan.variants.begin(), found));
    }

    const CoreCoord injector = plan.cores[kAffineInjectorIndex].core;
    const auto swapped_core = [&](const CoreCoord& core) {
        return plan.exact_statistics && core.x + kNocSwapColumns >= plan.grid_x && core != injector;
    };
    const auto ranges_of = [&](const std::vector<uint32_t>& indices) {
        std::vector<CoreCoord> cores;
        cores.reserve(indices.size());
        for (const uint32_t index : indices) {
            cores.push_back(plan.cores[index].core);
        }
        return planner_ranges(cores);
    };
    // Grouped by role (every compute, then every reader, then the writers in the readers' order): a cache hit finds
    // each kernel's role from that layout alone.
    std::vector<KernelSlot> computes;
    std::vector<KernelSlot> readers;
    std::vector<KernelSlot> writers;
    for (uint32_t v = 0; v < plan.variants.size(); ++v) {
        KernelVariant& variant = plan.variants[v];
        variant.ranges = plan.variants.size() == 1 ? plan.all_cores : ranges_of(variant.core_indices);
        std::vector<uint32_t> unswapped;
        std::vector<uint32_t> swapped;
        for (const uint32_t index : variant.core_indices) {
            (swapped_core(plan.cores[index].core) ? swapped : unswapped).push_back(index);
        }
        std::vector<std::pair<std::vector<uint32_t>, bool>> subsets;
        if (swapped.empty()) {
            subsets.emplace_back(variant.core_indices, false);
        } else {
            subsets.emplace_back(unswapped, false);
            subsets.emplace_back(swapped, true);
        }
        const bool one_subset = subsets.size() == 1;
        for (const auto& [subset, swap] : subsets) {
            if (subset.empty()) {
                continue;
            }
            KernelSlot slot;
            slot.variant = v;
            slot.noc_swap = swap;
            slot.core_indices = subset;
            slot.ranges = one_subset ? variant.ranges : ranges_of(subset);
            slot.role = KernelRole::READER;
            readers.push_back(slot);
            slot.role = KernelRole::WRITER;
            writers.push_back(std::move(slot));
        }
        KernelSlot compute;
        compute.role = KernelRole::COMPUTE;
        compute.variant = v;
        compute.core_indices = variant.core_indices;
        compute.ranges = variant.ranges;
        computes.push_back(std::move(compute));
    }
    plan.kernels.reserve(computes.size() + readers.size() + writers.size());
    for (std::vector<KernelSlot>* role : {&computes, &readers, &writers}) {
        std::move(role->begin(), role->end(), std::back_inserter(plan.kernels));
    }
}

Plan solve_uncached(const PlanInputs& in) {
    const PlannerGeometry geometry = planner_geometry(in.shape, in.norm_dims);
    const bool matrices = in.norm_dims >= 2;
    const uint32_t grid_cores = in.grid_x * in.grid_y;

    Plan plan;
    plan.grid_x = in.grid_x;
    plan.grid_y = in.grid_y;
    plan.norm_dims = in.norm_dims;
    plan.width = geometry.width;
    plan.height = geometry.height;
    plan.partial_width = geometry.partial_width;
    plan.elements = geometry.elements;
    plan.group_width_tiles = geometry.group_width_tiles;
    plan.exact_input = planner_exact_input(in.dtype);
    plan.tensor_tile_rows = geometry.tile_rows;
    plan.tensor_width_tiles = geometry.width_tiles;
    plan.num_cores = std::min(geometry.tile_rows, grid_cores);
    plan.max_core_tile_rows = plan.num_cores != 0 ? tt::div_up(geometry.tile_rows, plan.num_cores) : 0;
    plan.exact_normalize_window = planner_normalize_window(in.n_affine, in.norm_dims);
    plan.truncated_intakes = planner_truncated_intakes(in.dtype, in.has_weight, in.affine_dtype);
    plan.statistics_out_pages = planner_statistics_out_pages();

    const int64_t in_tile = tt::tt_metal::tile_size(in.dtype);
    const int64_t mid_tile = tt::tt_metal::tile_size(DataType::FLOAT32);  // fp32 DEST intermediates
    const int64_t aff_tile = in.n_affine != 0 ? int64_t{tt::tt_metal::tile_size(in.affine_dtype)} : 0;
    const int64_t mask_tile = in_tile;
    const uint32_t block_width_tiles = geometry.width_tiles;
    const bool exact = (in.dtype == DataType::BFLOAT16 || in.dtype == DataType::FLOAT32) && in.affine_dtype == in.dtype;

    std::vector<uint32_t> depths =
        exact ? std::vector<uint32_t>{kExactOutputDepth, kOutputDepth} : std::vector<uint32_t>{kOutputDepth};
    PlannerKnobs knobs;
    int64_t max_resident_tile_rows = 0;
    for (const uint32_t depth : depths) {
        knobs = planner_tile_knobs(in.dtype, depth);
        const PlannerFootprint f = planner_exact_footprint(
            block_width_tiles, in_tile, mid_tile, aff_tile, in.n_affine, mask_tile, knobs, in.statistics, !matrices);
        max_resident_tile_rows = planner_resident_rows(f);
        if (max_resident_tile_rows >= 1) {
            break;
        }
    }

    const bool exact_split_shape = exact && !matrices && geometry.width_tiles >= 2;
    const bool wide_exact = exact_split_shape && max_resident_tile_rows < 1 && plan.num_cores > 0;
    const bool resident = (max_resident_tile_rows >= 1 || wide_exact) && (!matrices || exact);
    if (max_resident_tile_rows < 1 && plan.num_cores != 0 && !matrices && !wide_exact) {
        plan.regime = kRegimeWidthSplitCombine;  // the engine's logical split: not exact, refused
        return plan;
    }
    if (!resident) {
        plan.regime = kRegimeWidthSplitCombine;
        return plan;
    }
    plan.regime = kRegimeRowResident;
    plan.block_height =
        static_cast<uint32_t>(std::min<int64_t>(plan.max_core_tile_rows, std::max<int64_t>(max_resident_tile_rows, 0)));
    plan.block_width_tiles = block_width_tiles;
    plan.output_depth = knobs.output_depth;
    plan.write_batch_tiles = knobs.write_batch;
    plan.read_batch_tiles = block_width_tiles;
    plan.affine_broadcast = in.n_affine > 0 && plan.num_cores >= planner_broadcast_min_cores(in.input_buffer_type);
    plan.exact_statistics = exact;
    plan.emit_statistics = in.statistics && exact;

    if (plan.exact_statistics && exact_split_shape) {
        std::vector<std::pair<uint32_t, PlannerKnobs>> candidates;
        if (wide_exact) {
            for (const uint32_t group : planner_wide_groups(geometry.tile_rows, geometry.width_tiles, grid_cores)) {
                candidates.emplace_back(group, planner_tile_knobs(in.dtype, kExactOutputDepth));
                candidates.emplace_back(group, planner_tile_knobs(in.dtype, kOutputDepth));
            }
        } else {
            candidates.emplace_back(planner_split_group(geometry.tile_rows, geometry.width_tiles, grid_cores), knobs);
        }
        for (const auto& [split_group, split_knobs] : candidates) {
            const PlannerSplitGeometry s =
                planner_split_geometry(geometry.tile_rows, geometry.width_tiles, grid_cores, split_group);
            if (s.group < 2) {
                continue;
            }
            PlannerFootprint f = planner_exact_footprint(
                s.slice_tiles, in_tile, mid_tile, aff_tile, in.n_affine, mask_tile, split_knobs, in.statistics, true);
            f.fixed_bytes +=
                (int64_t{kExactSplitPartialPages} + (int64_t{kExactSplitDepth} * tt::div_up(s.group, 2u))) * mid_tile;
            const int64_t split_rows = planner_resident_rows(f);
            if (split_rows < 1) {
                continue;
            }
            plan.block_height = static_cast<uint32_t>(std::min<int64_t>(s.rows_per_group, split_rows));
            plan.block_width_tiles = s.slice_tiles;
            plan.num_cores = s.groups * s.group;
            plan.max_core_tile_rows = s.rows_per_group;
            plan.output_depth = split_knobs.output_depth;
            plan.write_batch_tiles = split_knobs.write_batch;
            plan.read_batch_tiles = s.slice_tiles;
            plan.affine_broadcast = false;
            plan.exact_split = s.group;
            plan.split_last_tiles = s.last_slice_tiles;
            plan.split_groups = s.groups;
            break;
        }
    }
    if (wide_exact && plan.exact_split < 2) {
        // No slice of the row fits one core on this grid: the engine's logical split (not exact: refused).
        plan.regime = kRegimeWidthSplitCombine;
        plan.exact_statistics = false;
        plan.emit_statistics = false;
        plan.block_width_tiles = geometry.width_tiles;
        return plan;
    }
    plan.reversed_line = plan.exact_statistics && plan.exact_split <= 1;  // core_line_for
    plan.read_waves = planner_read_waves(plan, in.input_buffer_type, in.dtype, in.n_affine);
    plan.packed_affine_broadcast = plan.exact_statistics && plan.affine_broadcast && in.norm_dims < 2 &&
                                   plan.exact_split <= 1 && (in.has_weight || in.has_bias);
    plan.input_push_tiles = input_push_tiles_for(plan, plan.block_width_tiles);

    if (!plan.exact_statistics || plan.num_cores == 0) {
        return plan;  // refused, or a zero-volume x: nothing is placed
    }
    if (plan.exact_split > 1) {
        planner_place_split(plan);
    } else {
        planner_place_whole_rows(plan);
    }
    planner_kernels(plan);
    return plan;
}

}  // namespace

PlanInputs plan_inputs(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    bool statistics,
    uint32_t norm_dims) {
    PlanInputs in;
    const auto& shape = input.logical_shape();
    in.shape.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        in.shape.push_back(shape[static_cast<int32_t>(i)]);
    }
    in.dtype = input.dtype();
    const std::optional<Tensor>& present = weight.has_value() ? weight : bias;
    in.affine_dtype = present.has_value() ? present->dtype() : input.dtype();
    in.has_weight = weight.has_value();
    in.has_bias = bias.has_value();
    in.n_affine = (in.has_weight ? 1 : 0) + (in.has_bias ? 1 : 0);
    in.input_buffer_type = input.memory_config().buffer_type();
    in.statistics = statistics;
    in.norm_dims = norm_dims;
    const CoreCoord grid = input.device()->compute_with_storage_grid_size();
    in.grid_x = grid.x;
    in.grid_y = grid.y;
    return in;
}

const Plan& solve_plan(const PlanInputs& inputs) {
    static std::mutex memo_mutex;
    static std::map<PlanInputs, std::unique_ptr<Plan>> memo;
    const std::lock_guard<std::mutex> lock(memo_mutex);
    auto found = memo.find(inputs);
    if (found != memo.end()) {
        return *found->second;
    }
    auto plan = std::make_unique<Plan>(solve_uncached(inputs));
    return *memo.emplace(inputs, std::move(plan)).first->second;
}

uint32_t input_push_tiles_for(const Plan& plan, uint32_t block_width_tiles) {
    // SFPU sums only (the exact path, or a float32 input); a TILE input without residual or rolling ids.
    if (!plan.exact_statistics && !plan.exact_input) {
        return 0;
    }
    return std::max(kInputPushTiles, tt::div_up(block_width_tiles, kNocTransactionIds));
}

}  // namespace ttnn::operations::aten_layer_norm::detail
