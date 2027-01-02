// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "metal/common/sdpa_range_args.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// Tile ranges for the SDPA kernels: each row (a query tile in the forward and dQ ops, a key tile in the dK/dV op)
// visits at most two half-open ranges of tiles on the other side, 4 values per row. The kernels still apply the mask to
// every visited tile, so a range may be wider than needed but must hold every tile the mask leaves visible.
// ops::SpanMask derives the mask and the ranges from the same key spans. A query tile with a fully masked row visits
// every key tile, which gives the same output as the full mask.
inline constexpr uint32_t kRangeValuesPerRow = sdpa_range_args::kValuesPerRow;
// Rows or items a core's runtime arguments hold. The forward and dQ ops visit every tile when a core has more.
inline constexpr uint32_t kMaxRangeRows = 64U;

// One list of ranges that every mesh device uses, or one per device in row-major mesh order. Empty: every tile.
using DeviceTileRanges = std::vector<std::vector<uint32_t>>;

// The list every device uses (empty without ranges).
inline const std::vector<uint32_t>& shared_tile_ranges(const DeviceTileRanges& ranges) {
    static const std::vector<uint32_t> none;
    return ranges.empty() ? none : ranges.front();
}

inline const std::vector<uint32_t>& tile_ranges_of_device(
    const DeviceTileRanges& ranges,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate,
    const tt::tt_metal::distributed::MeshShape& mesh_shape) {
    TT_FATAL(mesh_coordinate.has_value(), "SDPA with tile ranges per device needs the program's mesh coordinate");
    TT_FATAL(
        ranges.size() == mesh_shape.mesh_size(),
        "SDPA tile ranges: got {} lists for {} devices",
        ranges.size(),
        mesh_shape.mesh_size());
    return ranges[mesh_coordinate->to_linear_index(mesh_shape)];
}

// What the program hash keeps of the ranges: whether there are any and whether they are per device. The values are
// runtime arguments.
inline DeviceTileRanges hashed_tile_ranges(const DeviceTileRanges& ranges) {
    return DeviceTileRanges(std::min<size_t>(ranges.size(), 2U));
}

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

// validate_tile_ranges for the shared list or for every device's.
inline void validate_device_tile_ranges(
    const DeviceTileRanges& ranges, size_t num_devices, uint32_t num_rows, uint32_t max_tiles, const char* op_name) {
    TT_FATAL(
        ranges.size() == 1U || ranges.size() == num_devices,
        "{}: tile_ranges must be one list or one per device ({}), got {}",
        op_name,
        num_devices,
        ranges.size());
    for (const auto& list : ranges) {
        validate_tile_ranges(list, num_rows, max_tiles, op_name);
    }
}

// Row `row`'s two ranges as ranges of `chunk`-wide chunks: starts round down, ends round up, and two ranges that touch
// after rounding merge into the first. An empty second range sits at the first one's end.
inline std::array<uint32_t, 4> chunk_ranges(std::span<const uint32_t> ranges, uint32_t row, uint32_t chunk) {
    const auto r = ranges.subspan(static_cast<size_t>(kRangeValuesPerRow) * row, kRangeValuesPerRow);
    const auto rounded = [&](uint32_t start, uint32_t end) {
        return start < end ? std::array<uint32_t, 2>{start / chunk, (end + chunk - 1U) / chunk}
                           : std::array<uint32_t, 2>{0U, 0U};
    };
    auto first = rounded(r[0], r[1]);
    auto second = rounded(r[2], r[3]);
    if (first[0] == first[1]) {
        std::swap(first, second);
    }
    if (second[0] < second[1] && second[0] <= first[1]) {
        first[1] = std::max(first[1], second[1]);
        second = {0U, 0U};
    }
    if (second[0] == second[1]) {
        second = {first[1], first[1]};
    }
    return {first[0], first[1], second[0], second[1]};
}

// The union of rows' ranges as two ranges like chunk_ranges: rows [first_row, first_row + num_rows), row r using the
// ranges of row r % rows_per_sequence, in `step`-tile chunks out of `num_steps`. The union is covered by its first run
// and one range from the next run to its last chunk; the chunks in a gap only add tiles the mask zeroes.
inline std::array<uint32_t, 4> union_chunk_ranges(
    std::span<const uint32_t> tile_ranges,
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
    std::span<const uint32_t> tile_ranges, uint32_t first_row, uint32_t num_rows, uint32_t step, uint32_t num_steps) {
    return union_chunk_ranges(tile_ranges, first_row, num_rows, first_row + num_rows, step, num_steps);
}

inline uint32_t range_length(const std::array<uint32_t, 4>& c) {
    return (c[1] - c[0]) + (c[3] - c[2]);
}

// The dQ op's range arguments (sdpa_range_args.hpp) for rows [start_row, start_row + num_rows) of a core. A row's
// position in its sequence is `row % rows_per_sequence`. Args is a vector on a program cache miss and the program's
// RuntimeArgsData on a hit.
template <typename ReaderArgs, typename ComputeArgs>
void write_q_range_args(
    const std::vector<uint32_t>& key_tile_ranges,
    uint32_t start_row,
    uint32_t num_rows,
    uint32_t rows_per_sequence,
    ReaderArgs& reader_args,
    ComputeArgs& compute_args) {
    for (uint32_t i = 0; i < num_rows; ++i) {
        const auto c = chunk_ranges(key_tile_ranges, (start_row + i) % rows_per_sequence, 1U);
        for (uint32_t k = 0; k < kRangeValuesPerRow; ++k) {
            reader_args[sdpa_range_args::kQReaderFixedArgs + kRangeValuesPerRow * i + k] = c[k];
        }
        compute_args[sdpa_range_args::kQComputeFixedArgs + i] = range_length(c);
    }
}

// Key tile ranges of `num_rows` query rows from their key spans: 4 values per row, [start0, end0, start1, end1) in key
// rows. A query tile's ranges cover its rows' spans; with a fully masked row they are every key tile (see the top).
inline std::vector<uint32_t> tile_ranges_from_key_spans(
    std::span<const uint32_t> key_spans, uint32_t num_rows, uint32_t num_keys) {
    constexpr uint32_t tile = tt::constants::TILE_HEIGHT;
    const uint32_t k_tiles = num_keys / tile;
    std::vector<uint32_t> out;
    out.reserve(static_cast<size_t>(kRangeValuesPerRow) * (num_rows / tile));
    for (uint32_t first = 0; first < num_rows; first += tile) {
        bool fully_masked_row = false;
        for (uint32_t row = first; row < first + tile; ++row) {
            const auto r = key_spans.subspan(static_cast<size_t>(kRangeValuesPerRow) * row, kRangeValuesPerRow);
            fully_masked_row |= r[0] == r[1] && r[2] == r[3];
        }
        const auto c = fully_masked_row ? std::array<uint32_t, 4>{0U, k_tiles, k_tiles, k_tiles}
                                        : row_block_step_ranges(key_spans, first, tile, tile, k_tiles);
        out.insert(out.end(), c.begin(), c.end());
    }
    return out;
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
