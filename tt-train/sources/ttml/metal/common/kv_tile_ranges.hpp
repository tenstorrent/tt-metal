// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// Per-row key ranges for the SDPA kernels: each row (a query tile in the forward and dQ ops, a key tile in the dK/dV
// op) visits at most two half-open ranges of tiles on the other side, written as 4 runtime arguments per row of the
// core (the forward op, whose work items hold several query tile rows, gets them per item: row_block_step_ranges).
// A core holds at most kMaxRangeRows rows or items so the arguments stay within the per-core runtime-argument limit.
// Every token row in a query tile with a restricted range must have at least one unmasked key inside its range; for a
// query tile containing a fully masked token row, cover all key tiles [0, Kt) to match full-mask finite-(-1e9) output.
inline constexpr uint32_t kRangeValuesPerRow = 4U;
inline constexpr uint32_t kMaxRangeRows = 64U;

// Validates that `tile_ranges` holds 4 values per row tile (`num_rows` rows) describing two ordered, disjoint
// half-open spans [s0, e0) and [s1, e1) within `max_tiles` whose combined length is non-zero.
inline void validate_tile_ranges(
    const std::vector<uint32_t>& tile_ranges, uint32_t num_rows, uint32_t max_tiles, const char* op_name) {
    TT_FATAL(
        tile_ranges.size() == kRangeValuesPerRow * num_rows,
        "{}: tile_ranges must hold 4 values per row tile ({} tiles), got {}",
        op_name,
        num_rows,
        tile_ranges.size());
    for (uint32_t t = 0; t < num_rows; ++t) {
        const uint32_t* r = &tile_ranges[kRangeValuesPerRow * t];
        TT_FATAL(
            r[0] <= r[1] && r[1] <= r[2] && r[2] <= r[3] && r[3] <= max_tiles && (r[1] - r[0]) + (r[3] - r[2]) > 0U,
            "{}: row tile {}: tile_ranges [{}, {}) [{}, {}) must be ordered, disjoint, within {} tiles and not both "
            "empty",
            op_name,
            t,
            r[0],
            r[1],
            r[2],
            r[3],
            max_tiles);
    }
}

// Row `tile`'s two ranges (4 values, in tiles) as ranges of `chunk`-tile chunks: starts round down, ends round up, and
// two ranges that touch after rounding merge into the first (the second becomes empty). Wider chunks only add tiles
// the mask zeroes.
inline std::array<uint32_t, 4> chunk_ranges(const std::vector<uint32_t>& tile_ranges, uint32_t tile, uint32_t chunk) {
    const uint32_t* r = &tile_ranges[kRangeValuesPerRow * tile];
    std::array<uint32_t, 4> c = {r[0] / chunk, (r[1] + chunk - 1U) / chunk, r[2] / chunk, (r[3] + chunk - 1U) / chunk};
    if (c[0] == c[1]) {  // empty first range: move the second one up
        c = {c[2], c[3], c[3], c[3]};
    }
    if (c[2] < c[3] && c[2] <= c[1]) {
        c[1] = std::max(c[1], c[3]);
        c[2] = c[3] = c[1];
    }
    return c;
}

// The union of rows' ranges as two ranges like chunk_ranges: rows [first_row, first_row + num_rows), row r using the
// ranges of row r % rows_per_sequence, in `step`-tile chunks out of `num_steps`. The union is covered by its first run
// and one range from the next run to its last chunk; the chunks in a gap only add tiles the mask zeroes.
inline std::array<uint32_t, 4> union_chunk_ranges(
    const std::vector<uint32_t>& tile_ranges,
    uint32_t first_row,
    uint32_t num_rows,
    uint32_t rows_per_sequence,
    uint32_t step,
    uint32_t num_steps) {
    std::vector<bool> visited(num_steps, false);
    for (uint32_t row = first_row; row < first_row + num_rows; ++row) {
        const auto c = chunk_ranges(tile_ranges, row % rows_per_sequence, step);
        std::fill(visited.begin() + c[0], visited.begin() + c[1], true);
        std::fill(visited.begin() + c[2], visited.begin() + c[3], true);
    }
    uint32_t s0 = 0U;
    while (s0 < num_steps && !visited[s0]) {
        ++s0;
    }
    uint32_t e0 = s0;
    while (e0 < num_steps && visited[e0]) {
        ++e0;
    }
    uint32_t s1 = e0;
    while (s1 < num_steps && !visited[s1]) {
        ++s1;
    }
    if (s1 == num_steps) {
        return {s0, e0, e0, e0};
    }
    uint32_t e1 = num_steps;
    while (!visited[e1 - 1U]) {
        --e1;
    }
    return {s0, e0, s1, e1};
}

// The K/V steps (`step` key tiles each, `num_steps` in all) that query tile rows [first_row, first_row + num_rows)
// of one sequence visit (union_chunk_ranges).
inline std::array<uint32_t, 4> row_block_step_ranges(
    const std::vector<uint32_t>& tile_ranges,
    uint32_t first_row,
    uint32_t num_rows,
    uint32_t step,
    uint32_t num_steps) {
    return union_chunk_ranges(tile_ranges, first_row, num_rows, first_row + num_rows, step, num_steps);
}

// SDPA backward dK/dV under key tile ranges: a key row's query heads are split into up to this many pieces (a power of
// two dividing heads_per_group, at most 4), each piece's partial sums written to its own slot and the slots summed.
inline uint32_t kv_partial_slots(uint32_t heads_per_group) {
    uint32_t slots = 1U;
    while (slots < 4U && heads_per_group % (2U * slots) == 0U) {
        slots *= 2U;
    }
    return slots;
}

inline uint32_t range_length(const std::array<uint32_t, 4>& c) {
    return (c[1] - c[0]) + (c[3] - c[2]);
}

// Appends, for rows [start_row, start_row + num_rows) of a core, each row's chunk ranges (4 values) to `reader_args`
// and each row's chunk count to `compute_args`. A row's position in its sequence is `row % rows_per_sequence`.
inline void append_range_args(
    const std::vector<uint32_t>& tile_ranges,
    uint32_t chunk,
    uint32_t start_row,
    uint32_t num_rows,
    uint32_t rows_per_sequence,
    std::vector<uint32_t>& reader_args,
    std::vector<uint32_t>& compute_args) {
    TT_FATAL(
        num_rows <= kMaxRangeRows,
        "SDPA key ranges: a core holds {} rows, more than the {} its runtime arguments fit",
        num_rows,
        kMaxRangeRows);
    for (uint32_t i = 0; i < num_rows; ++i) {
        const auto c = chunk_ranges(tile_ranges, (start_row + i) % rows_per_sequence, chunk);
        reader_args.insert(reader_args.end(), c.begin(), c.end());
        compute_args.push_back(range_length(c));
    }
}

// Overwrites the range arguments appended by append_range_args, starting at `reader_base` / `compute_base`.
inline void write_range_args(
    const std::vector<uint32_t>& tile_ranges,
    uint32_t chunk,
    uint32_t start_row,
    uint32_t num_rows,
    uint32_t rows_per_sequence,
    tt::tt_metal::RuntimeArgsData& reader_args,
    uint32_t reader_base,
    tt::tt_metal::RuntimeArgsData& compute_args,
    uint32_t compute_base) {
    for (uint32_t i = 0; i < num_rows; ++i) {
        const auto c = chunk_ranges(tile_ranges, (start_row + i) % rows_per_sequence, chunk);
        for (uint32_t k = 0; k < kRangeValuesPerRow; ++k) {
            reader_args[reader_base + kRangeValuesPerRow * i + k] = c[k];
        }
        compute_args[compute_base + i] = range_length(c);
    }
}

// The dK/dV op's ranges: for each key tile, the query tiles whose ranges hold it, as up to two runs (more runs are
// covered by widening the second; the extra query tiles see the key tile only through the mask). A key tile no query
// tile visits gets query tile 0, whose fully masked scores add exact zeros, so every row still produces its output.
inline std::vector<uint32_t> transpose_tile_ranges(
    const std::vector<uint32_t>& tile_ranges, uint32_t q_tiles, uint32_t k_tiles) {
    std::vector<std::vector<uint32_t>> seen(k_tiles);
    for (uint32_t q = 0; q < q_tiles; ++q) {
        const uint32_t* r = &tile_ranges[kRangeValuesPerRow * q];
        for (uint32_t k = r[0]; k < r[1]; ++k) {
            seen[k].push_back(q);
        }
        for (uint32_t k = r[2]; k < r[3]; ++k) {
            seen[k].push_back(q);
        }
    }
    std::vector<uint32_t> out(kRangeValuesPerRow * k_tiles);
    for (uint32_t k = 0; k < k_tiles; ++k) {
        uint32_t* o = &out[kRangeValuesPerRow * k];
        const auto& qs = seen[k];  // ascending
        if (qs.empty()) {
            o[0] = 0U, o[1] = 1U, o[2] = o[3] = 1U;
            continue;
        }
        o[0] = qs.front(), o[1] = qs.front() + 1U, o[2] = o[3] = o[1];
        for (size_t i = 1; i < qs.size(); ++i) {
            const uint32_t q = qs[i];
            if (o[2] == o[3]) {  // still in the first run
                if (q == o[1]) {
                    o[1] = o[2] = o[3] = q + 1U;  // the empty second range stays at the first's end
                } else {
                    o[2] = q, o[3] = q + 1U;
                }
            } else {
                o[3] = q + 1U;  // extend the second run over any gap
            }
        }
    }
    return out;
}

}  // namespace ttml::metal
