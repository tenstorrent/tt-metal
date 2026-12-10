// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

//
// Contains utility functions for partitioning work between multiple cores.
//

#pragma once

#include <cmath>
#include <optional>
#include <set>

#include <tt_stl/assert.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/tensor/types.hpp"

namespace ttnn {

namespace operations::core::work_split {

struct BlockSplit {
    uint32_t ncores;
    tt::tt_metal::CoreRangeSet all_cores;
    tt::tt_metal::CoreRangeSet core_range;
    tt::tt_metal::CoreRangeSet core_range_cliff;
    uint32_t nblocks_per_core;
    uint32_t nblocks_per_core_cliff;
};

struct BlockSplitWH {
    uint32_t ncores = 0;
    tt::tt_metal::CoreRangeSet all_cores;
    tt::tt_metal::CoreRangeSet core_range;
    tt::tt_metal::CoreRangeSet cliff_row_core_range;
    tt::tt_metal::CoreRangeSet cliff_col_core_range;
    tt::tt_metal::CoreRangeSet cliff_col_row_core_range;
    uint32_t nblocks_per_core = 0;
    uint32_t single_block_size = 0;
    uint32_t single_block_size_cliff_row = 0;
    uint32_t single_block_size_cliff_col = 0;
    bool has_cliff_row = false;
    bool has_cliff_col = false;
    uint32_t full_cores_per_row = 0;
    uint32_t full_cores_per_col = 0;
    uint32_t single_sub_block_size = 0;
};

struct NcoresWH {
    uint32_t ncores = 0;
    uint32_t nblocks_per_core = 0;
    uint32_t total_blocks_width = 0;
    uint32_t total_blocks_height = 0;
    uint32_t single_block_size = 0;
};

struct NcoresWHsb {
    uint32_t ncores = 0;
    uint32_t nblocks_per_core = 0;
    uint32_t total_blocks_width = 0;
    uint32_t total_blocks_height = 0;
    uint32_t single_block_size = 0;
    uint32_t single_sub_block_size = 0;
};
inline std::pair<int, int> closest_square_larger_than_b(int b, int width, int height, int ref) {
    if (ref <= 0) {
        return {1, 1};
    }

    int sqrt_b = static_cast<int>(std::sqrt(b));

    // Check if b is a perfect square and if it meets the condition using integer arithmetic for ceiling.
    if (sqrt_b * sqrt_b == b) {
        int numX = (width + sqrt_b - 1) / sqrt_b;   // equivalent to ceil(width / sqrt_b)
        int numY = (height + sqrt_b - 1) / sqrt_b;  // equivalent to ceil(height / sqrt_b)
        if (numX * numY < ref) {
            return {b, sqrt_b};
        }
    }

    // Iterate over candidate values, starting from sqrt_b + 1,
    // and check the condition using integer arithmetic.
    for (int candidate = sqrt_b + 1; candidate <= width * height; ++candidate) {
        int square = candidate * candidate;
        int numX = (width + candidate - 1) / candidate;   // equivalent to ceil(width / candidate)
        int numY = (height + candidate - 1) / candidate;  // equivalent to ceil(height / candidate)
        if (numX * numY < ref) {
            return {square, candidate};
        }
    }

    return {1, 1};
}

inline NcoresWH compute_ncores_wh(size_t grid_area, uint32_t nblocks, uint32_t width_tiles, uint32_t height_tiles) {
    // Compute grid area and initial blocks-per-core using integer math.
    uint32_t nblocks_per_core = (grid_area == 0) ? 1 : (nblocks + grid_area - 1) / grid_area;

    // Find the closest square larger than nblocks_per_core
    auto [adjusted_nblocks_per_core, single_block_size] =
        closest_square_larger_than_b(nblocks_per_core, width_tiles, height_tiles, grid_area);
    nblocks_per_core = adjusted_nblocks_per_core;

    const uint32_t total_blocks_width = tt::div_up(width_tiles, single_block_size);
    const uint32_t total_blocks_height = tt::div_up(height_tiles, single_block_size);
    const uint32_t total_blocks = total_blocks_width * total_blocks_height;
    const uint32_t ncores = (nblocks_per_core == 0) ? nblocks : total_blocks;
    return NcoresWH{ncores, nblocks_per_core, total_blocks_width, total_blocks_height, single_block_size};
}

// Non-throwing: returns nullopt when no sub-block assignment satisfies the L1-derived
// single_block_size_limit (or the limit is invalid). The throwing wrapper below is the
// factory entry point; hash-time callers must use this so a tight-L1 miss does not
// TT_FATAL / backtrace on every dispatch.
inline std::optional<NcoresWHsb> try_compute_ncores_wh_sb(
    size_t grid_area,
    uint32_t nblocks,
    uint32_t width_tiles,
    uint32_t height_tiles,
    uint32_t single_block_size_limit) noexcept {
    if (single_block_size_limit < 1) {
        return std::nullopt;
    }
    // Compute grid area and initial blocks-per-core using integer math.
    uint32_t nblocks_per_core = (grid_area == 0) ? 1 : (nblocks + grid_area - 1) / grid_area;
    // Calculate ncores using single_block_size_limit.
    uint32_t total_blocks_width = tt::div_up(width_tiles, single_block_size_limit);
    uint32_t total_blocks_height = tt::div_up(height_tiles, single_block_size_limit);
    uint32_t total_blocks = total_blocks_width * total_blocks_height;
    uint32_t ncores = total_blocks;
    // If ncores is smaller than grid_area, return an NcoresWH constructed using these values.
    if (ncores < grid_area) {
        return NcoresWHsb{
            ncores,
            nblocks_per_core,
            total_blocks_width,
            total_blocks_height,
            single_block_size_limit,
            single_block_size_limit};
    }
    // single_block_size = n * single_sub_block_size
    // Conditions: (1) single_sub_block_size < single_block_size_limit
    //             (2) Maximize total_blocks_sb (computed by single_block_size)
    //             (3) Minimize n (prefer smaller n for tie-breaker)
    //             (4) cliff_nblocks_row < single_block_size_limit
    uint32_t single_block_size = 0;
    uint32_t opt_n = 0;
    uint32_t single_sub_block_size = 0;
    uint32_t opt_ncores_sb = 0;
    for (uint32_t candidate_sub_block_size = single_block_size_limit - 1; candidate_sub_block_size >= 1;
         --candidate_sub_block_size) {
        uint32_t max_n = tt::div_up(width_tiles, candidate_sub_block_size);
        for (uint32_t n = 2; n <= max_n; ++n) {
            uint32_t tmp_single_block_size = n * candidate_sub_block_size;
            uint32_t total_blocks_width_sb = tt::div_up(width_tiles, tmp_single_block_size);
            uint32_t total_blocks_height_sb = tt::div_up(height_tiles, tmp_single_block_size);
            uint32_t total_blocks_sb = total_blocks_width_sb * total_blocks_height_sb;
            uint32_t full_cores_per_row = width_tiles / tmp_single_block_size;
            uint32_t cliff_nblocks_row = width_tiles - full_cores_per_row * tmp_single_block_size;
            // Select for max total_blocks_sb, for tie-break: prefer smaller n
            if (total_blocks_sb <= grid_area && cliff_nblocks_row < single_block_size_limit &&
                (opt_n == 0 || total_blocks_sb > opt_ncores_sb || (total_blocks_sb == opt_ncores_sb && n < opt_n))) {
                opt_n = n;
                opt_ncores_sb = total_blocks_sb;
                single_sub_block_size = candidate_sub_block_size;
                single_block_size = tmp_single_block_size;
            }
        }
    }

    if (opt_n == 0) {
        return std::nullopt;
    }

    total_blocks_width = tt::div_up(width_tiles, single_block_size);
    total_blocks_height = tt::div_up(height_tiles, single_block_size);
    total_blocks = total_blocks_width * total_blocks_height;
    ncores = (nblocks_per_core == 0) ? nblocks : total_blocks;
    return NcoresWHsb{
        ncores, nblocks_per_core, total_blocks_width, total_blocks_height, single_block_size, single_sub_block_size};
}

inline NcoresWHsb compute_ncores_wh_sb(
    size_t grid_area, uint32_t nblocks, uint32_t width_tiles, uint32_t height_tiles, uint32_t single_block_size_limit) {
    TT_FATAL(single_block_size_limit >= 1, "single_block_size_limit must be at least 1");
    auto result = try_compute_ncores_wh_sb(grid_area, nblocks, width_tiles, height_tiles, single_block_size_limit);
    TT_FATAL(result.has_value(), "No solution found for single_block_size");
    return *result;
}

inline BlockSplitWH split_blocks_for_tilize_wh(
    tt::tt_metal::CoreRangeSet& grid,
    uint32_t nblocks,
    uint32_t width_tiles,
    uint32_t height_tiles,
    std::optional<uint32_t> single_block_size_limit = std::nullopt) {
    // Compute grid area and initial blocks-per-core using integer math.
    const uint32_t grid_area = grid.num_cores();
    auto grid_cores = corerange_to_cores(grid);
    auto [ncores, nblocks_per_core, total_blocks_width, total_blocks_height, single_block_size] =
        compute_ncores_wh(grid_area, nblocks, width_tiles, height_tiles);
    uint32_t single_sub_block_size = single_block_size;
    if (single_block_size_limit.has_value() && single_block_size > single_block_size_limit.value()) {
        auto result =
            compute_ncores_wh_sb(grid_area, nblocks, width_tiles, height_tiles, single_block_size_limit.value());
        ncores = result.ncores;
        nblocks_per_core = result.nblocks_per_core;
        total_blocks_width = result.total_blocks_width;
        total_blocks_height = result.total_blocks_height;
        single_block_size = result.single_block_size;
        single_sub_block_size = result.single_sub_block_size;
    }
    // Sets to hold different core ranges.
    std::set<tt::tt_metal::CoreRange> core_range, cliff_col_core_range, cliff_row_core_range, cliff_col_row_core_range;
    std::set<tt::tt_metal::CoreRange> all_cores;
    const uint32_t full_cores_per_row = width_tiles / single_block_size;
    const bool has_cliff_row = (full_cores_per_row < total_blocks_width);
    const uint32_t full_cores_per_col = height_tiles / single_block_size;
    const bool has_cliff_col = (full_cores_per_col < total_blocks_height);
    const uint32_t single_block_size_cliff_row = width_tiles - (full_cores_per_row * single_block_size);
    const uint32_t single_block_size_cliff_col = height_tiles - (full_cores_per_col * single_block_size);
    // Coordinates for assigning cores sequentially.
    uint32_t core_index = 0;
    auto addCore = [&](std::set<tt::tt_metal::CoreRange>& targetSet) {
        tt::tt_metal::CoreRange range{grid_cores.at(core_index), grid_cores.at(core_index)};
        targetSet.insert(range);
        all_cores.insert(range);
        // Update core coordinates in a cyclic row-wise manner.
        core_index++;
    };
    // Distribute cores over full rows (each row may have an extra "cliff" block at the end).
    for (uint32_t row = 0; row < full_cores_per_col; row++) {
        for (uint32_t col = 0; col < full_cores_per_row; col++) {
            addCore(core_range);
        }
        if (has_cliff_row) {
            addCore(cliff_row_core_range);
        }
    }
    // Add the cliff column if present.
    if (has_cliff_col) {
        for (uint32_t col = 0; col < full_cores_per_row; col++) {
            addCore(cliff_col_core_range);
        }
        if (has_cliff_row) {
            addCore(cliff_col_row_core_range);
        }
    }
    return BlockSplitWH{
        ncores,
        all_cores,
        core_range,
        cliff_row_core_range,
        cliff_col_core_range,
        cliff_col_row_core_range,
        nblocks_per_core,
        single_block_size,
        single_block_size_cliff_row,
        single_block_size_cliff_col,
        has_cliff_row,
        has_cliff_col,
        full_cores_per_row,
        full_cores_per_col,
        single_sub_block_size};
}

inline BlockSplitWH split_blocks_for_tilize_wh(
    tt::tt_metal::CoreCoord grid_size,
    uint32_t nblocks,
    uint32_t width_tiles,
    uint32_t height_tiles,
    std::optional<uint32_t> single_block_size_limit = std::nullopt) {
    // Compute grid area and initial blocks-per-core using integer math.
    const uint32_t grid_area = grid_size.x * grid_size.y;
    auto [ncores, nblocks_per_core, total_blocks_width, total_blocks_height, single_block_size] =
        compute_ncores_wh(grid_area, nblocks, width_tiles, height_tiles);
    uint32_t single_sub_block_size = single_block_size;
    if (single_block_size_limit.has_value() && single_block_size > single_block_size_limit.value()) {
        auto result =
            compute_ncores_wh_sb(grid_area, nblocks, width_tiles, height_tiles, single_block_size_limit.value());
        ncores = result.ncores;
        nblocks_per_core = result.nblocks_per_core;
        total_blocks_width = result.total_blocks_width;
        total_blocks_height = result.total_blocks_height;
        single_block_size = result.single_block_size;
        single_sub_block_size = result.single_sub_block_size;
    }
    // Sets to hold different core ranges.
    std::set<tt::tt_metal::CoreRange> core_range, cliff_col_core_range, cliff_row_core_range, cliff_col_row_core_range;
    std::set<tt::tt_metal::CoreRange> all_cores;
    const uint32_t full_cores_per_row = width_tiles / single_block_size;
    const bool has_cliff_row = (full_cores_per_row < total_blocks_width);
    const uint32_t full_cores_per_col = height_tiles / single_block_size;
    const bool has_cliff_col = (full_cores_per_col < total_blocks_height);
    const uint32_t single_block_size_cliff_row = width_tiles - (full_cores_per_row * single_block_size);
    const uint32_t single_block_size_cliff_col = height_tiles - (full_cores_per_col * single_block_size);
    // Coordinates for assigning cores sequentially.
    uint32_t i_x = 0;
    uint32_t i_y = 0;
    auto addCore = [&](std::set<tt::tt_metal::CoreRange>& targetSet) {
        tt::tt_metal::CoreRange range{tt::tt_metal::CoreCoord{i_x, i_y}, tt::tt_metal::CoreCoord{i_x, i_y}};
        targetSet.insert(range);
        all_cores.insert(range);
        // Update core coordinates in a cyclic row-wise manner.
        if (i_x == grid_size.x - 1) {
            i_x = 0;
            i_y++;
        } else {
            i_x++;
        }
    };
    // Distribute cores over full rows (each row may have an extra "cliff" block at the end).
    for (uint32_t row = 0; row < full_cores_per_col; row++) {
        for (uint32_t col = 0; col < full_cores_per_row; col++) {
            addCore(core_range);
        }
        if (has_cliff_row) {
            addCore(cliff_row_core_range);
        }
    }
    // Add the cliff column if present.
    if (has_cliff_col) {
        for (uint32_t col = 0; col < full_cores_per_row; col++) {
            addCore(cliff_col_core_range);
        }
        if (has_cliff_row) {
            addCore(cliff_col_row_core_range);
        }
    }
    return BlockSplitWH{
        ncores,
        all_cores,
        core_range,
        cliff_row_core_range,
        cliff_col_core_range,
        cliff_col_row_core_range,
        nblocks_per_core,
        single_block_size,
        single_block_size_cliff_row,
        single_block_size_cliff_col,
        has_cliff_row,
        has_cliff_col,
        full_cores_per_row,
        full_cores_per_col,
        single_sub_block_size};
}

inline std::tuple<uint32_t, uint32_t> compute_ncores(size_t grid_area, uint32_t nblocks) {
    const uint32_t nblocks_per_core = grid_area == 0 ? 1 : std::ceil(static_cast<float>(nblocks) / grid_area);
    const uint32_t ncores = nblocks_per_core == 0 ? nblocks : std::ceil(static_cast<float>(nblocks) / nblocks_per_core);
    return {ncores, nblocks_per_core};
}

inline BlockSplit split_blocks_for_tilize(const tt::tt_metal::CoreRangeSet& grid, uint32_t nblocks) {
    size_t grid_area = grid.num_cores();
    auto grid_cores = corerange_to_cores(grid);
    auto [ncores, nblocks_per_core] = compute_ncores(grid_area, nblocks);
    const uint32_t nblocks_per_core_cliff = nblocks_per_core == 0 ? 0 : nblocks % nblocks_per_core;
    const uint32_t ncores_no_cliff = nblocks_per_core_cliff == 0 ? ncores : ncores - 1;

    std::set<tt::tt_metal::CoreRange> core_range, cliff_core_range;
    std::optional<tt::tt_metal::CoreCoord> cliff_core;

    // Top non-cliff range
    for (uint32_t core_id = 0; core_id < ncores_no_cliff; core_id++) {
        tt::tt_metal::CoreRange range{grid_cores.at(core_id), grid_cores.at(core_id)};
        core_range.insert(range);
    }

    if (nblocks_per_core_cliff > 0) {
        // Last partial row (excluding last core) and single cliff core
        tt::tt_metal::CoreRange range{grid_cores.at(ncores_no_cliff), grid_cores.at(ncores_no_cliff)};
        cliff_core = grid_cores.at(ncores_no_cliff);
    }

    std::set<tt::tt_metal::CoreRange> all_cores = core_range;

    if (cliff_core.has_value()) {
        cliff_core_range.insert(tt::tt_metal::CoreRange{*cliff_core, *cliff_core});
        all_cores.insert(tt::tt_metal::CoreRange{*cliff_core, *cliff_core});
    }

    return BlockSplit{ncores, all_cores, core_range, cliff_core_range, nblocks_per_core, nblocks_per_core_cliff};
}

inline BlockSplit split_blocks_for_tilize(tt::tt_metal::CoreCoord grid_size, uint32_t nblocks) {
    size_t grid_area = grid_size.x * grid_size.y;
    auto [ncores, nblocks_per_core] = compute_ncores(grid_area, nblocks);
    const uint32_t nblocks_per_core_cliff = nblocks_per_core == 0 ? 0 : nblocks % nblocks_per_core;
    const uint32_t ncores_x = grid_size.x;
    const uint32_t ncores_y = ncores_x == 0 ? 0 : std::ceil(static_cast<float>(ncores) / ncores_x);
    const uint32_t ncores_x_cliff = ncores - ((ncores_y - 1) * ncores_x);

    std::set<tt::tt_metal::CoreRange> core_range, cliff_core_range;
    std::optional<tt::tt_metal::CoreCoord> cliff_core;

    // Top non-cliff range (full rows)
    const uint32_t top_range_end_y = ncores_y - (ncores_x_cliff < ncores_x || nblocks_per_core_cliff > 0);

    if (top_range_end_y > 0) {
        auto range = tt::tt_metal::CoreRange{
            tt::tt_metal::CoreCoord{0, 0}, tt::tt_metal::CoreCoord{ncores_x - 1, top_range_end_y - 1}};
        core_range.insert(range);
    }

    if (ncores_x_cliff < ncores_x && nblocks_per_core_cliff == 0) {
        // Last partial row (non-cliff)
        auto range = tt::tt_metal::CoreRange{
            tt::tt_metal::CoreCoord{0, ncores_y - 1}, tt::tt_metal::CoreCoord{ncores_x_cliff - 1, ncores_y - 1}};
        core_range.insert(range);
    } else if (nblocks_per_core_cliff > 0) {
        // Last partial row (excluding last core) and single cliff core
        if (ncores_x_cliff > 1) {  // Add range only if there are cores before the cliff core
            auto range = tt::tt_metal::CoreRange{
                tt::tt_metal::CoreCoord{0, ncores_y - 1}, tt::tt_metal::CoreCoord{ncores_x_cliff - 2, ncores_y - 1}};
            core_range.insert(range);
        }
        cliff_core = tt::tt_metal::CoreCoord{ncores_x_cliff - 1, ncores_y - 1};
    }

    std::set<tt::tt_metal::CoreRange> all_cores = core_range;

    if (cliff_core.has_value()) {
        cliff_core_range.insert(tt::tt_metal::CoreRange{*cliff_core, *cliff_core});
        if (all_cores.size() == 1) {
            // Cliff core is in a new row, insert it into all_cores
            all_cores.insert(cliff_core_range.begin(), cliff_core_range.end());
        } else {
            // Cliff core is in the same row as the last core range, increment its end
            auto last_range = *all_cores.rbegin();
            auto node = all_cores.extract(last_range);
            node.value().end_coord = *cliff_core;
            all_cores.insert(std::move(node));
        }
    }

    return BlockSplit{ncores, all_cores, core_range, cliff_core_range, nblocks_per_core, nblocks_per_core_cliff};
}

// BlockRep represents a repeated sequence of data blocks, mixed blocks, and padding blocks.
// It is convenient to pass to the device kernels because a single data structure made of 4 ints
// can represent pure data rows, pure padding rows or a mixture thereof.
struct BlockRep {
    // number of data blocks
    uint32_t n_data;
    // number of mixed data rows in a mixed block, 0 means no mixed block
    uint32_t n_mixed;
    // number of padding blocks
    uint32_t n_pads;
    // total repeat times
    uint32_t times;

    BlockRep(uint32_t n_data, uint32_t n_mixed, uint32_t n_pads, uint32_t times) :
        n_data(n_data), n_mixed(n_mixed), n_pads(n_pads), times(times) {
        if (this->n_data == 0 && this->n_mixed == 0) {
            this->n_pads *= this->times;
            this->times = 1;
        } else if (this->n_pads == 0 && this->n_mixed == 0) {
            this->n_data *= this->times;
            this->times = 1;
        }
    }

    bool has_mixed_block() const { return n_mixed > 0; }

    uint32_t single_rep() const { return n_data + has_mixed_block() + n_pads; }

    uint32_t block_count() const { return single_rep() * times; }

    uint32_t data_row_count() const { return (n_data * 32 + n_mixed) * times; }

    std::pair<std::vector<BlockRep>, std::vector<BlockRep>> split_at(uint32_t idx) const {
        // TT_ASSERT(idx <= block_count());

        std::vector<BlockRep> first;
        std::vector<BlockRep> second;
        first.reserve(2);
        second.reserve(2);

        int rep_idx = idx / single_rep();
        if (rep_idx > 0) {
            first.emplace_back(n_data, n_mixed, n_pads, rep_idx);
        }

        int within_rep_idx = idx % single_rep();
        bool is_within_rep = within_rep_idx > 0;
        if (is_within_rep) {
            if (within_rep_idx <= n_data) {
                first.emplace_back(within_rep_idx, 0, 0, 1);
                second.emplace_back(n_data - within_rep_idx, n_mixed, n_pads, 1);
            } else if (within_rep_idx == n_data + 1 && has_mixed_block()) {
                first.emplace_back(n_data, n_mixed, 0, 1);
                second.emplace_back(0, 0, n_pads, 1);
            } else {
                within_rep_idx -= n_data + has_mixed_block();
                first.emplace_back(n_data, n_mixed, within_rep_idx, 1);
                second.emplace_back(0, 0, n_pads - within_rep_idx, 1);
            }
        }

        int remaining_times = times - rep_idx - is_within_rep;
        if (remaining_times > 0) {
            second.emplace_back(n_data, n_mixed, n_pads, remaining_times);
        }

        return {std::move(first), std::move(second)};
    }
};

// FullRep is a repeated sequence of data rows followed by pure padding. It represents the row
// pattern seen from the outer-most dimension of a 4D tensor when padding is added to the second
// or the third dimension.
struct FullRep {
    BlockRep rep;
    BlockRep pad;
    uint32_t times_total;

    FullRep(
        uint32_t n_rows,
        uint32_t n_pads,
        uint32_t times,
        uint32_t pads_mul,
        uint32_t times_total,
        uint32_t tile_height) :
        rep{n_rows / tile_height, n_rows % tile_height, n_pads / tile_height, times},
        pad{0, 0, (n_rows + n_pads) * pads_mul / tile_height, 1},
        times_total(times_total) {
        TT_FATAL(
            (n_rows + n_pads) % tile_height == 0,
            "Total rows ({}) must be divisible by tile height ({})",
            n_rows + n_pads,
            tile_height);
    }

    std::vector<BlockRep> to_block_reps() const {
        if (pad.n_pads == 0) {
            return std::vector<BlockRep>(times_total, rep);
        }

        std::vector<BlockRep> block_reps;
        block_reps.reserve(2 * times_total);

        for (int i = 0; i < times_total; ++i) {
            block_reps.push_back(rep);
            block_reps.push_back(pad);
        }

        return block_reps;
    }
};

inline bool compare_assignments(const BlockRep& el0, const BlockRep& el1) {
    return (
        el0.n_data == el1.n_data && el0.n_mixed == el1.n_mixed && el0.n_pads == el1.n_pads && el0.times == el1.times);
}

inline std::vector<std::vector<BlockRep>> distribute_work(
    const ttnn::Shape& logical_shape,
    const ttnn::Shape& padded_shape,
    uint32_t num_cores,
    uint32_t blocks_per_core,
    bool has_cliff,
    uint32_t nblocks_per_core_cliff,
    uint32_t tile_height) {
    auto input_w = logical_shape[-4];
    auto input_z = logical_shape[-3];
    auto input_y = logical_shape[-2];

    auto padding_w = padded_shape[-4] - input_w;
    auto padding_z = padded_shape[-3] - input_z;
    auto padding_y = padded_shape[-2] - input_y;

    // total work is a full rep followed by a padding.
    auto full_rep_blocks = FullRep(input_y, padding_y, input_z, padding_z, input_w, tile_height).to_block_reps();
    std::deque<BlockRep> total_work(full_rep_blocks.begin(), full_rep_blocks.end());
    total_work.emplace_back(0, 0, (input_y + padding_y) * (input_z + padding_z) * padding_w, 1);

    std::vector<std::vector<BlockRep>> core_assignments;
    core_assignments.reserve(num_cores);

    for (int i = 0; i < num_cores; i++) {
        int blocks_to_process = blocks_per_core;
        if (i == num_cores - 1 && has_cliff) {
            blocks_to_process = nblocks_per_core_cliff;
        }

        // Assign blocks to cores
        std::vector<BlockRep> core_blocks;
        int core_blocks_count = 0;
        while (core_blocks_count < blocks_to_process) {
            if (total_work.empty()) {
                break;
            }

            int remaining_core_blocks = blocks_to_process - core_blocks_count;
            auto& first = total_work.front();
            if (first.block_count() <= remaining_core_blocks) {
                core_blocks.push_back(first);
                core_blocks_count += first.block_count();
                total_work.pop_front();
            } else {
                auto [head, tail] = first.split_at(remaining_core_blocks);
                for (auto& el : head) {
                    core_blocks.push_back(el);
                    core_blocks_count += el.block_count();
                }
                total_work.pop_front();
                total_work.insert(total_work.begin(), tail.begin(), tail.end());
            }
        }

        core_assignments.push_back(std::move(core_blocks));
    }

    return core_assignments;
}

// A shape-free tilize or untilize program gives every core of the grid this
// many varargs, five words per run of equal BlockReps (see distribute_work). A
// core's blocks are one contiguous range of the row pattern, which is a repeat
// of one BlockRep. The shape-free check admits padding in the last two dims
// only, and at most 4D shapes (read as 4D, padded with ones). So a core has at
// most two pieces of a split rep at either end, one run of whole reps between
// them and the empty trailing pad entry, which makes six runs. The cap leaves
// two runs of margin.
constexpr uint32_t SHAPE_FREE_MAX_RUNS = 8;
constexpr uint32_t SHAPE_FREE_WORDS_PER_RUN = 5;

// Returns the cores a program may use: sub_core_grids when given, otherwise
// the whole grid of grid_size.
inline tt::tt_metal::CoreRangeSet available_cores_or_grid(
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids, const tt::tt_metal::CoreCoord& grid_size) {
    if (sub_core_grids.has_value()) {
        return sub_core_grids.value();
    }
    return tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1}));
}

}  // namespace operations::core::work_split

using namespace operations::core::work_split;

}  // namespace ttnn
