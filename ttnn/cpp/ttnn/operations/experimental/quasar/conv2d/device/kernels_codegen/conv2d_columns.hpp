// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime COLUMNS (the host's conv2d_codegen_columns.cpp): what its kernels share.
//
// The call is a 3x3 convolution with one zero of padding, at stride 1 or (below) 2, whose input lies in L1 in tile
// layout, in shards of whole tile-rows on the grid's first cores, row by row (at stride 1 a tile-row a shard), and
// whose weights (every call's, from DRAM) are far more than a cluster's interface takes in the time the banks need to
// give them. So the output's channel tiles are dealt to the grid's COLUMNS, a part of the weight stream each
// (conv2d_lanes.hpp: a column's program), and the padded output positions (conv2d_columns_grid.hpp) to the column's
// clusters, a PART of the padded tile-rows each:
//
//   every core of a column                        COMPUTES: its NEOs take its part's tile-rows on the column's channel
//                                                 tiles, in one sweep along K that follows the stream's slots as they
//                                                 become whole in its store (conv2d_columns_compute.cpp);
//   the core of a column in the grid's last row   is the column's INJECTOR too: its reader hart reads the column's
//                                                 weight tiles of every K tile from the banks into its store, its
//                                                 sender hart sends each slot to the column's other cores, or to
//                                                 the next one, whose own sender hart sends it on (the host's
//                                                 ColumnsDelivery; conv2d_lanes_read.cpp, conv2d_lanes_send.cpp);
//   the cores of the input's shards               HOLDERS: a holder's NEOs first copy its tile-row of the input
//                                                 row-major into the TWIN.
//
// A core's mover harts (conv2d_columns_move.cpp) gather the part's BAND from the holders' twins before the sweeps;
// after them the real rows go home: the movers of a core that holds a shard of the output read that shard's rows
// from the stagings of the cores that computed them.
//
// The store's regions, the words that say a twin is written and a band whole, and the gather itself are those of any
// plan on column streams (conv2d_columns_store.hpp). This regime's own: the band of a part is the padded grid's
// sticks from the part's first one on, zeros where the grid is padding (conv2d_columns_grid.hpp); a NEO sums the
// column's channel tiles a pair at a time, in as many SWEEPS along K as the column has pairs, each sweep following
// its own group of the stream; the staging holds the part's output tiles, tile-row i of the part and channel tile d
// of the column at tile i * column_tiles + d (sweep u's pair is tiles 2 u and 2 u + 1); and the NEOs count their
// tiles as packed in lanes::Signal::packed (a field a NEO), once after the last sweep: the movers that take rows
// out of a staging wait for it, those of another core by asking.
//
// AT STRIDE 2 (even image sides) the grid is the OUTPUT's and only the input's side differs. Output position
// q = (image n, row i, column j) reads the input's rows 2 i - 1 .. 2 i + 1 and columns 2 j - 1 .. 2 j + 1: a tap's
// stick has one parity of row and of column, whatever the position. So the store has four BANDS, a parity class of
// the input each, laid out on the padded output grid one behind the other, in the order the taps first need them
// (band_parity): band X's stick g holds X[q] of padded position q = g - halo() from the part's first one, where
//   OO[q] = in(2 i + 1, 2 j + 1), OE[q] = in(2 i + 1, 2 j), EO[q] = in(2 i, 2 j + 1), EE[q] = in(2 i, 2 j)
// for a real q and zero elsewhere, and tap (a, b) of a position is a fixed number of sticks back in one band
// (tap_first): the row above is wp() sticks back, the column before one, and the grid's zero row and column are the
// window's padding. The taps reach back only, so a band has a halo ahead of its part's first position and none
// behind. A holder's NEOs copy BOTH parities of its shard's sticks into the twin (conv2d_s2_pass.hpp with two
// exports: twin stick e = the shard's stick 2 e, twin stick export_sticks + e = its stick 2 e + 1), so the sticks of
// an image row that a band takes are consecutive sticks of one export. The bands are filled in their order, and a
// tap's tiles are loaded once the blocks of its band are whole (conv2d_columns_store.hpp: a chain's count).

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_columns_grid.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_columns_store.hpp"

namespace columns {

constexpr uint32_t stride = get_arg(args::stride);  // the window's stride: 1, or 2 (the head of this file)
constexpr uint32_t in_h = get_arg(args::in_h), in_w = get_arg(args::in_w);  // the input's image
static_assert(stride == 1 || (stride == 2 && in_h % 2 == 0 && in_w % 2 == 0), "stride 1, or 2 on even image sides");
// The padded grid of the OUTPUT's positions (at stride 1 the input's are the same).
constexpr conv2d_columns::Grid grid{get_arg(args::batch), in_h / stride, in_w / stride};
constexpr uint32_t parts = get_arg(args::parts);         // the clusters of a column
constexpr uint32_t sweep_tiles = lanes::part_tiles;      // a sweep's channel tiles: a pair
constexpr uint32_t sweeps = lanes::stream_groups;        // a NEO's sweeps along K: the stream's groups
constexpr uint32_t column_tiles = sweeps * sweep_tiles;  // a column's channel tiles
static_assert(lanes::streams == 1 && lanes::part_banks == lanes::num_banks, "a column: one stream of both banks");
static_assert(lanes::k_tiles == conv2d_columns::kWindow * conv2d_columns::kWindow * stick_tiles, "K tile = (tap, c)");
static_assert(conv2d_columns::kTile == kSticks, "a tile-row of the grid is a twin's sticks");

// The most tile-rows of a part: its band and its output tiles fit the store's regions.
constexpr uint32_t most_rows = conv2d_columns::dealt_count(grid.tile_rows(), parts, 0);
// A chain (conv2d_columns_store.hpp): the sticks of a block of the band region, or 0 where every core gathers its
// band from the holders (stride 1). At stride 2 the bands come down a chain, and a tap's tiles wait for the blocks
// of its band.
constexpr uint32_t chain_block_sticks = get_arg(args::chain_block_sticks);
static_assert(
    (stride == 2) == (chain_block_sticks != 0),
    "the bands at stride 2 come down a chain, block by block; at stride 1 every core gathers its band");
// The bands of a part's store: one at stride 1, a parity class each at stride 2. A band of a part of `rows`
// tile-rows: its sticks; band x lies band_at(x) sticks into the band region (the same place for every part; with a
// chain at a block's first stick, so that a band is whole blocks: band_blocks of them).
constexpr uint32_t bands = stride == 2 ? 4 : 1;
constexpr uint32_t band_len(uint32_t rows) {
    return stride == 2 ? rows * conv2d_columns::kTile + grid.halo() : grid.band_sticks(rows);
}
constexpr uint32_t band_blocks = chain_block_sticks == 0 ? 1 : chain_blocks(band_len(most_rows), chain_block_sticks);
constexpr uint32_t band_pitch = chain_block_sticks == 0 ? band_len(most_rows) : band_blocks * chain_block_sticks;
constexpr uint32_t band_at(uint32_t x) { return x * band_pitch; }
// The sticks of a part's band region that its bands take: the last band's end.
constexpr uint32_t bands_sticks(uint32_t rows) { return band_at(bands - 1) + band_len(rows); }
static_assert(bands_sticks(most_rows) * stick_bytes <= band_tiles * tile_bytes, "the largest part's bands");
static_assert(most_rows * column_tiles <= stage_tiles, "the largest part's output tiles");
// At stride 2: band x's parity of the input's rows and of its columns (the bands in the order the taps of a
// window, row by row, first need them: OO, OE, EO, EE), and the band of a row parity and a column parity.
constexpr uint32_t band_row_parity(uint32_t x) { return x < 2 ? 1 : 0; }
constexpr uint32_t band_column_parity(uint32_t x) { return x % 2 == 0 ? 1 : 0; }
constexpr uint32_t band_of(uint32_t row_parity, uint32_t column_parity) {
    return (row_parity ? 0 : 2) + (column_parity ? 0 : 1);
}
// Tap (a, b): its band, and the band region's stick that its tile of the part's first tile-row starts at (a
// tile-row further on, kTile sticks more).
constexpr uint32_t tap_band(uint32_t a, uint32_t b) { return stride == 2 ? band_of(a != 1, b != 1) : 0; }
constexpr uint32_t tap_first(uint32_t a, uint32_t b) {
    // (at stride 2 the row above the window's middle row is the odd row of the output row before, wp() sticks
    // back, and the column before its middle column the odd column of the position before)
    return stride == 2 ? band_at(tap_band(a, b)) + grid.halo() - (a == 0 ? grid.wp() : 0) - (b == 0 ? 1 : 0)
                       : grid.tap(a, b);
}
// The sticks of a shard of the input, and at stride 2 those of one parity that an export of the twin has room for.
constexpr uint32_t shard_sticks = get_arg(args::in_shard_sticks);
static_assert(shard_sticks % conv2d_columns::kTile == 0 && shard_sticks >= conv2d_columns::kTile, "whole tile-rows");
constexpr uint32_t export_sticks = stride == 2 ? twin_tiles / stick_tiles * kSticks / 2 : 0;
static_assert(
    stride == 2 ? (twin_tiles / stick_tiles) % 2 == 0 && 2 * export_sticks >= shard_sticks
                : shard_sticks == kSticks && twin_tiles == stick_tiles,
    "the twin: a shard's one tile-row at stride 1, an export of each parity of its sticks at stride 2");
// A chain: the blocks of tap (a, b)'s band and of every band before it, which a line takes before any other.
constexpr uint32_t tap_blocks(uint32_t a, uint32_t b) { return (tap_band(a, b) + 1) * band_blocks; }
// A NEO's accumulators, its tile-rows of the part on the column's channel tiles, are one pass: half of DEST at most.
constexpr uint32_t neo_most_rows = 4;
static_assert(sweep_tiles == 2, "a NEO walks its tile-rows on a pair of channel tiles");
static_assert(conv2d_columns::dealt_count(most_rows, neos, 0) <= neo_most_rows, "a NEO's tile-rows are one pass");

// A NEO's tile-rows of a part of `rows` tile-rows: consecutive, NEO t's first one and its count.
constexpr uint32_t neo_rows(uint32_t rows, uint32_t t) { return conv2d_columns::dealt_count(rows, neos, t); }
constexpr uint32_t neo_first(uint32_t rows, uint32_t t) { return conv2d_columns::dealt_first(rows, neos, t); }

}  // namespace columns
