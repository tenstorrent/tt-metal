// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES at stride 2 (the host's conv2d_codegen_lanes_s2.cpp): what its kernels share
// beside the lanes' own (conv2d_lanes.hpp).
//
// THE CALL. A 1x1 window without padding at stride 2 on an input in tile layout in L1, height-sharded in whole
// tile-rows; the output goes to the native op's shards, whose cores and tile-rows are not the input's. So the sticks a
// core computes on lie mostly in other cores, and inside a tile-row a stick is two pieces of 32 bytes in each of the
// row's tiles. Output position p = (image n, row oh, column ow) reads the stick of input row 2 oh, column 2 ow.
//
// THE EXPORT. A stick's parity in its shard is its column's (the images' sides are even and a shard is whole
// tile-rows), and the sticks of one parity of a tile are every second row of its faces: a fixed pattern, whatever the
// image's width. A core that holds a shard of the input is a SOURCE. Its NEOs copy every even stick, the ones the
// window reads, into the EXPORT of the core's store: export row e = the shard's stick 2 e, its channels back to back
// as in a row-major tensor (conv2d_lanes_s2_compute.cpp: the pass).
//
// THE BAND. A core that holds tile-rows of the output is a HOLDER. One of its harts gathers sticks from the exports
// of the sources that hold them into the BAND of its own store (conv2d_lanes_s2_gather.cpp), a row-major tensor whose
// row n is the stick of the core's n-th position, so that an input tile of the lanes' passes is 32 rows of the band,
// loaded by one tilizing unpack. The sticks of an image row that lie in one shard are consecutive export rows, so
// they come as runs.
//
// THE STORE. Behind the lanes' part (conv2d_lanes.hpp: lanes::store_tiles tiles) every core's store holds
//
//   store + words_at      a page of words, each on a line of its own (Words)
//   store + export_at     the export
//   store + band_at       the band
//
// THE WORDS. A NEO's READY word takes ready_word(nonce) when every row it copies is written; the cluster's when all
// four have theirs. A holder's hart reads a source's cluster word over the NoC before its first read of that source's
// rows. The holder's PROGRESS word takes progress_word(nonce, n) when the first n UNITS of its band are in (a unit:
// the band's rows of the tile-rows of one row group of the passes): the hart stores it once the reads of those are
// acknowledged, and a NEO's unpack thread waits for it before it loads a tile of the unit. The nonce is the launch's
// own (conv2d_lanes.hpp).

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes.hpp"

namespace lanes_s2 {

constexpr uint32_t in_w = get_arg(args::in_w);  // the input's image width W and height H
constexpr uint32_t in_h = get_arg(args::in_h);
constexpr uint32_t out_w = in_w / 2;
static_assert(in_w % 2 == 0 && in_h % 2 == 0 && in_w >= 2 && in_h >= 2, "even image sides");
constexpr uint32_t shard_sticks = get_arg(args::in_shard_sticks);  // the sticks of a shard of the input
constexpr uint32_t tile_rows = 32;                                 // the sticks of a tile-row, the positions of one
static_assert(shard_sticks % tile_rows == 0 && shard_sticks >= tile_rows, "a shard of whole tile-rows");
constexpr uint32_t row_tiles = lanes::in_row_tiles;           // a row's width in tiles: the input's channel tiles
constexpr uint32_t tile_width_bytes = 64;                     // a tile's width: 32 channels
constexpr uint32_t row_bytes = row_tiles * tile_width_bytes;  // a row: every channel of one stick
static_assert(lanes::tile_bytes == tile_rows * tile_width_bytes, "32 rows one tile wide are a tile's bytes");

// The window is one tap: a K tile is a channel tile of the input.
static_assert(lanes::k_tiles == lanes::in_row_tiles, "a 1x1 window");

// The export: the even sticks of a shard, in whole pairs of tile-rows.
constexpr uint32_t export_rows = get_arg(args::export_rows);
static_assert(export_rows % tile_rows == 0 && 2 * export_rows >= shard_sticks, "an export row a stick of its parity");

// The band: a row a position of the most tile-rows of a holder.
constexpr uint32_t out_rows = get_arg(args::out_rows);
constexpr uint32_t band_rows = get_arg(args::band_rows);
static_assert(band_rows == out_rows * tile_rows, "the host sized the band for another layout");

// Offsets from the store's start.
constexpr uint32_t words_at = lanes::store_tiles * lanes::tile_bytes;
constexpr uint32_t export_at = words_at + lanes::tile_bytes;
constexpr uint32_t band_at = export_at + export_rows * row_bytes;
constexpr uint32_t store_tiles = lanes::store_tiles + 1 + (export_rows + band_rows) / tile_rows * row_tiles;
static_assert(get_arg(args::s2_store_tiles) == store_tiles, "the host sized the store for another layout");

// The lanes' passes as conv2d_lanes_walk.hpp walks them (the compute kernel checks these against it): a NEO's channel
// tiles of a pass, and the most tile-rows of one.
constexpr uint32_t kPairTiles = 2;
constexpr uint32_t kMostRows = 4;

// The words (offsets from the store's start).
constexpr uint32_t kNeos = 4;
constexpr uint32_t kMostSources = 4;  // the sources a holder's sticks lie in, at most: a line of the page each
struct Words {
    static constexpr uint32_t line = 64;
    static constexpr uint32_t ready = words_at;  // the cluster's READY word
    static constexpr uint32_t neo_ready(uint32_t neo) { return words_at + (1 + neo) * line; }
    static constexpr uint32_t progress = words_at + (1 + kNeos) * line;
    // where a holder's hart reads another core's READY word to: a line a source
    static constexpr uint32_t ready_of(uint32_t source) { return words_at + (2 + kNeos + source) * line; }
};
static_assert(Words::ready_of(kMostSources) <= export_at, "the words fit their page");

constexpr uint32_t kReadyMagic = 0x52000000u;
constexpr uint32_t kProgressMagic = 0x50000000u;
constexpr uint32_t ready_word(uint32_t nonce) { return kReadyMagic | ((nonce & 0xFFFFu) << 8) | 1u; }
constexpr uint32_t progress_word(uint32_t nonce, uint32_t whole) {
    return kProgressMagic | ((nonce & 0xFFFFu) << 8) | whole;
}
// The units a PROGRESS word says are whole, if it is one of this launch; else none.
constexpr uint32_t whole_by(uint32_t nonce, uint32_t word) {
    return (word & 0xFFFFFF00u) == (kProgressMagic | ((nonce & 0xFFFFu) << 8)) ? (word & 0xFFu) : 0;
}

// The row groups of a holder's `rows` tile-rows, as the lanes' passes cut them (conv2d_lanes_compute.cpp): the
// fewest of up to four tile-rows with which a stream's turns are as many for each NEO that shares them; the first
// `tall` of them hold a tile-row more. The NEOs of a holder start on `step` row groups at once (a row group every
// turn_step NEOs), and where every NEO keeps to its own row groups (by_rows) they move on together.
//
// THE UNITS and their order. The hart gathers the band row group after row group: a unit is a row group's rows, and
// PROGRESS counts the row groups that are whole, so a count says which are.
struct RowGroups {
    uint32_t count, rows, tall, step;
    constexpr uint32_t first(uint32_t g) const { return g * rows + (g < tall ? g : tall); }
    constexpr uint32_t height(uint32_t g) const { return rows + (g < tall ? 1 : 0); }
    constexpr bool by_rows() const { return count % step == 0; }
};
constexpr RowGroups row_groups(uint32_t rows, uint32_t stream_groups, uint32_t turn_step, uint32_t most_rows) {
    uint32_t count = (rows + most_rows - 1) / most_rows;
    while (stream_groups * count % turn_step != 0) {
        ++count;
    }
    return RowGroups{count, rows / count, rows % count, turn_step};
}
static_assert(out_rows < 0xFF, "a count of units in a progress word's low byte");

}  // namespace lanes_s2
