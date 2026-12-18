// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime COLUMNS at stride 2 (the host's conv2d_codegen_columns_s2.cpp): what its kernels share
// beside the column streams' own (conv2d_lanes.hpp, conv2d_columns_store.hpp).
//
// THE CALL. A 1x1 window at stride 2 without padding on an input in tile layout in L1, height-sharded in whole
// tile-rows on the grid's first cores, whose weights (every call's, from DRAM) are far more than a cluster's interface
// takes in the time the banks need to give them. So, as in regime COLUMNS (conv2d_columns.hpp), the output's channel
// tiles are dealt to the grid's columns, a weight stream each, and the output's tile-rows to a column's clusters, a
// PART each:
//
//   every core of a column            COMPUTES: its NEOs take its part's tile-rows on the column's channel tiles, a
//                                     pair of them a sweep along K that follows its group of the column's stream;
//   the core in the grid's last row   is the column's INJECTOR too (conv2d_lanes_read.cpp, conv2d_lanes_send.cpp);
//   the cores of the input's shards   HOLDERS: a holder's NEOs first copy the even sticks of its shard row-major into
//                                     the store's TWIN (conv2d_s2_pass.hpp: the pass; twin stick e = the shard's stick
//                                     2 e), since output position p = (image n, row oh, column ow) reads the stick of
//                                     input row 2 oh, column 2 ow: an even stick of its shard.
//
// A core's band (conv2d_columns_store.hpp) is ONE stick for each position of its part, in the positions' order, so a
// window tile of a tile-row is 32 consecutive sticks of the band. One of its harts gathers it with columns::gather
// and names the runs: the positions of an image row that lie in one shard are consecutive sticks of that holder's
// twin. The staging holds the part's output tiles, tile-row i of the part and channel tile d of the column at tile
// i * column_tiles + d (sweep u's pair is tiles 2 u and 2 u + 1); every output tile-row is a whole tile-row of the
// output's shard of its own, so a staged tile goes home whole.

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_columns_grid.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_columns_store.hpp"

namespace columns_s2 {

constexpr uint32_t kTile = conv2d_columns::kTile;
constexpr uint32_t batch = get_arg(args::batch);
constexpr uint32_t in_h = get_arg(args::in_h);  // the input's image height H and width W
constexpr uint32_t in_w = get_arg(args::in_w);
constexpr uint32_t out_h = in_h / 2, out_w = in_w / 2;
static_assert(in_h % 2 == 0 && in_w % 2 == 0 && out_h >= 1 && out_w >= 1, "even image sides");
constexpr uint32_t positions = batch * out_h * out_w;            // the output's positions
constexpr uint32_t tile_rows = (positions + kTile - 1) / kTile;  // and its tile-rows
// The sticks of a shard of the input, and those of one parity that the twin has room for.
constexpr uint32_t shard_sticks = get_arg(args::in_shard_sticks);
static_assert(shard_sticks % kTile == 0 && shard_sticks >= kTile, "a shard of whole tile-rows");
constexpr uint32_t twin_sticks = columns::twin_tiles / columns::stick_tiles * columns::kSticks;
static_assert(2 * twin_sticks >= shard_sticks, "a twin stick for every even stick of a shard");

constexpr uint32_t parts = get_arg(args::parts);         // the clusters of a column
constexpr uint32_t sweep_tiles = lanes::part_tiles;      // a sweep's channel tiles: a pair
constexpr uint32_t sweeps = lanes::stream_groups;        // a NEO's sweeps along K: the stream's groups
constexpr uint32_t column_tiles = sweeps * sweep_tiles;  // a column's channel tiles
static_assert(lanes::streams == 1 && lanes::part_banks == lanes::num_banks, "a column: one stream of both banks");
static_assert(lanes::k_tiles == columns::stick_tiles, "a 1x1 window: K tile = the input's channel tile");
static_assert(sweeps <= lanes::packed_count_mask, "a NEO's count of its packed sweeps in its field");

// Part `part`: its first tile-row of the output and its tile-rows.
constexpr uint32_t part_first(uint32_t part) { return conv2d_columns::dealt_first(tile_rows, parts, part); }
constexpr uint32_t part_rows(uint32_t part) { return conv2d_columns::dealt_count(tile_rows, parts, part); }
// The most tile-rows of a part: its band and its output tiles fit the store's regions.
constexpr uint32_t most_rows = part_rows(0);
static_assert(most_rows * kTile * columns::stick_bytes <= columns::band_tiles * columns::tile_bytes, "a part's band");
static_assert(most_rows * column_tiles <= columns::stage_tiles, "the largest part's output tiles");
// A NEO's tile-rows of a part of `rows` tile-rows: consecutive, NEO t's first one and its count: one pass.
constexpr uint32_t neo_most_rows = 4;
static_assert(sweep_tiles == 2, "a NEO walks its tile-rows on a pair of channel tiles");
static_assert(conv2d_columns::dealt_count(most_rows, columns::neos, 0) <= neo_most_rows, "a NEO's rows: one pass");
constexpr uint32_t neo_rows(uint32_t rows, uint32_t t) { return conv2d_columns::dealt_count(rows, columns::neos, t); }
constexpr uint32_t neo_first(uint32_t rows, uint32_t t) { return conv2d_columns::dealt_first(rows, columns::neos, t); }

// The input stick of the first position of the output's image row `row` (of batch * out_h, image after image): two
// input rows on from the row before, also across images (an image's rows are even in number).
constexpr uint32_t row_stick(uint32_t row) { return 2 * in_w * row; }
// The positions [first, second) of part `part` that exist (the last tile-row's rows behind the output's end do not).
struct Range {
    uint32_t first, second;
};
constexpr Range part_positions(uint32_t part) {
    const uint32_t p0 = part_first(part) * kTile, p1 = p0 + part_rows(part) * kTile;
    return {p0 < positions ? p0 : positions, p1 < positions ? p1 : positions};
}
// The input stick of position p.
constexpr uint32_t stick_of(uint32_t p) { return row_stick(p / out_w) + 2 * (p % out_w); }
// The holders (shards of the input) a part's band reads from: the first, and their count.
constexpr Range part_holders(uint32_t part) {
    const Range at = part_positions(part);
    if (at.first >= at.second) {
        return {0, 0};
    }
    const uint32_t first = stick_of(at.first) / shard_sticks;
    return {first, stick_of(at.second - 1) / shard_sticks + 1 - first};
}
constexpr uint32_t most_holders() {
    uint32_t most = 0;
    for (uint32_t part = 0; part < parts; ++part) {
        const uint32_t holders = part_holders(part).second;
        most = holders > most ? holders : most;
    }
    return most;
}

}  // namespace columns_s2
