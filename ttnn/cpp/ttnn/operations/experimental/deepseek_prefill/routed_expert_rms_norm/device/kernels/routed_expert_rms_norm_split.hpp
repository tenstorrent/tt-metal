// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The work split, derived on every core from the device counts and its own position, so the
// reader, compute and writer agree without a host sync or per-core runtime args.
//
// Local expert e owns ceil(count / TILE_HEIGHT) tile-rows: count = counts[idx[e]]. The experts'
// tile-rows are laid end to end in local expert order and cut evenly over the grid, so a core
// takes one contiguous run that may span experts, and a core with an empty run does nothing.
//
// Include after the kernel's API header, which supplies the logical coordinates.

#pragma once

#include <cstdint>

#include "api/tile_constants.h"

struct RoutedExpertRmsNormRows {
    uint32_t first;  // first tile-row within the expert's region
    uint32_t count;  // tile-rows this core takes
};

// The split, from the named compile-time args every kernel of the op gets.
struct RoutedExpertRmsNormSplit {
    static constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    static constexpr uint32_t grid_x = get_named_compile_time_arg_val("grid_x");
    static constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");

    static uint32_t expert_tile_rows(
        const volatile tt_l1_ptr uint32_t* counts, const volatile tt_l1_ptr uint32_t* idx, uint32_t expert) {
        return (counts[idx[expert]] + tt::constants::TILE_HEIGHT - 1) / tt::constants::TILE_HEIGHT;
    }

    // This core's tile-rows of local expert `expert`.
    static RoutedExpertRmsNormRows core_rows(
        const volatile tt_l1_ptr uint32_t* counts, const volatile tt_l1_ptr uint32_t* idx, uint32_t expert) {
        uint32_t total = 0;
        uint32_t before = 0;
        for (uint32_t e = 0; e < num_experts; ++e) {
            const uint32_t rows = expert_tile_rows(counts, idx, e);
            before += e < expert ? rows : 0;
            total += rows;
        }
        const uint32_t core = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
        const uint32_t begin = total * core / num_cores;
        const uint32_t end = total * (core + 1) / num_cores;
        const uint32_t expert_end = before + expert_tile_rows(counts, idx, expert);
        const uint32_t first = begin > before ? begin : before;
        const uint32_t last = end < expert_end ? end : expert_end;
        return {.first = first - before, .count = last > first ? last - first : 0};
    }
};
