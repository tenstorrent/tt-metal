// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES at stride 2, a 3x3 window COMPUTED WHERE THE INPUT LIES (the host's
// conv2d_codegen_lanes_s2p.cpp): what its kernels share beside the lanes' own (conv2d_lanes.hpp).
//
// THE CALL. A 3x3 window with a padding of 1 at stride 2 on even image sides, its input in tile layout in L1,
// height-sharded in whole tile-rows; the output goes to the native op's shards, whose cores and tile-rows are not the
// input's. A core's output is a quarter of the input it reads, so every core that holds a shard of the input computes
// the output rows whose window centres lie about its shard, and the output travels to the cores of its shards.
//
// THE PADDED GRID of a core. A core computes a run of consecutive output rows (the host's deal: its runtime
// arguments), with a zero row where the run crosses from an image into the next. Its positions are laid out wp to a
// row, wp = 32 or 16: the row's out_w real positions first, `pad` positions behind them that compute nothing of the
// output; local row r, column j is position r * wp + j, and a tile-row of 32 positions is one row or two.
//
// THE BANDS. Position (r, j) of image row i reads, for tap (a, b), the input's row 2 i - 1 + a and column
// 2 j - 1 + b: a stick of one parity of row and of column, whatever the position. The store has a BAND for each
// parity class, OO, OE, EO, EE (row parity, column parity; odd first), each on the core's padded grid with one tile
// of 32 sticks ahead (the halo: the output row above the core's first):
//   band X, stick 32 (1 + t) + i * wp + j   holds X(r, j) for local row r = t * rows_per_tile + i
//   OO(r, j) = in(2 i + 1, 2 j + 1), OE = in(2 i + 1, 2 j), EO = in(2 i, 2 j + 1), EE = in(2 i, 2 j)
// and tap (a, b) of a position is a fixed number of sticks back in one band (tap_band, tap_back): the row above is
// wp sticks back, the column before one. A row's last pad stick is zero in EO and OO: it is the column before the
// next row's first position, the window's left padding; a zero row, or a halo of zeros, is the row above an image's
// first row, its top padding. So the input tile of (tile-row, tap, channel tile) is 32 consecutive sticks of one band,
// one tilizing unpack, and nothing is patched.
//
// WHO WRITES A BAND TILE (32 sticks: the rows of one tile-row, or the halo). The NEOs first copy every stick of the
// core's shard into two EXPORTS, row-major (conv2d_s2_pass.hpp: export row e of the even one = the shard's stick 2 e,
// of the odd one 2 e + 1), so the sticks a band row takes of an input row are out_w consecutive rows of one export.
// Then, band after band:
//   - the NEOs write every tile of the band (the NEO that owns the tile column): in a second pass a NEO unpacks the
//     export rows of the tile's rows into the register (a row with a stick in the core's own shard: its other sticks
//     come out as what lies about the exports; a row with none, or a row of zeros: the zero block), a row of the zero
//     block over the last pad stick (EO, OO), copies the register to DEST and packs it untilized: the tile's 32
//     sticks. Each NEO then counts the band (ready2);
//   - the core's data-movement hart, once every NEO's count has the band, reads over the tiles the sticks that lie
//     in the shards before and after the core's (those of the row above the core's first too, in the halo), each run
//     from the export where it lies, and counts the band when its reads are acknowledged (progress).
// A tile's sticks are the NEOs' first and the hart's after, never the other way, and nothing else zeroes or copies
// any of a band.
//
// THE OUTPUT. A NEO packs a sweep's accumulators untilized into the STAGING: row = the core's position, the output's
// width. The hart of a core that holds a shard of the output reads each output row's real positions from the staging
// of the core that computed it into the HOME buffer, row-major in the shard's own order, and the core's NEOs tilize
// the buffer's tile-rows into the shard, each when it is whole: tile column n by NEO n % 4.
//
// THE STORE. Behind the lanes' part (conv2d_lanes.hpp: lanes::store_tiles tiles) every core's store holds
//
//   store + words_at     a page of words, each kind on a line of its own (Words)
//   store + export_at    the exports, the even one first
//   store + zero_at      the zero block: 32 rows of the input's width (packed by the core's last NEO)
//   store + band_at      the bands OO, OE, EO, EE, band_sticks sticks each
//   store + stage_at     the staging
//   store + home_at      the home buffer
//
// THE WORDS, each lanes::count_word of the launch's nonce:
//   ready1[t]   NEO t's export rows (and the last NEO's zero block) are written;
//   ready2[t]   the bands whose tiles NEO t has written, counted in the store's order;
//   progress    the bands that are whole, counted in the store's order: the hart stores it once every NEO's ready2
//               has the band and its own reads over the band's tiles are acknowledged;
//   home        the tile-rows of the home buffer that are whole, counted in the order they become so: every read
//               into them is acknowledged. The order is the hart's to know (the rounds of the sources' sweeps, and
//               in a round the shard's own order): it writes it behind the word, a byte a tile-row, before the first
//               count (home_order).
// The sweeps a NEO has packed into the staging are counted in the lanes' own field (lanes::Signal::packed).

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes.hpp"

namespace lanes_s2p {

constexpr uint32_t kTile = 32;  // the sticks of a tile-row, the positions of one
constexpr uint32_t kNeos = 4;
constexpr uint32_t in_w = get_arg(args::in_w);  // the input's image width W and height H
constexpr uint32_t in_h = get_arg(args::in_h);
constexpr uint32_t out_w = in_w / 2, out_h = in_h / 2;
static_assert(in_w % 2 == 0 && in_h % 2 == 0 && out_w >= 1 && out_h >= 1, "even image sides");
constexpr uint32_t shard_sticks = get_arg(args::in_shard_sticks);  // the sticks of a shard of the input
static_assert(shard_sticks % kTile == 0 && shard_sticks >= kTile, "a shard of whole tile-rows");
constexpr uint32_t in_tiles = lanes::in_row_tiles;    // a stick's width in tiles: the input's channel tiles
constexpr uint32_t out_tiles = lanes::out_row_tiles;  // an output row's width in tiles
constexpr uint32_t tile_width_bytes = 64;             // a tile's width: 32 channels
constexpr uint32_t stick_bytes = in_tiles * tile_width_bytes;
constexpr uint32_t out_row_bytes = out_tiles * tile_width_bytes;
static_assert(lanes::tile_bytes == kTile * tile_width_bytes, "32 rows one tile wide are a tile's bytes");
static_assert(lanes::neos == kNeos, "a word a NEO");
static_assert(lanes::k_tiles == 9 * in_tiles, "a 3x3 window: K tile (tap, channel tile)");

// The padded grid.
constexpr uint32_t wp = out_w + 1 > kTile / 2 ? kTile : kTile / 2;  // the positions of a padded row
static_assert(out_w + 1 <= wp, "a padded row is one tile-row at most");
constexpr uint32_t rows_per_tile = kTile / wp;
constexpr uint32_t pad = wp - out_w;
constexpr uint32_t cap_rows = get_arg(args::cap_rows);  // the most tile-rows a core computes
// A band: its tiles of 32 sticks (the halo, then one for each tile-row) and its sticks.
constexpr uint32_t band_tiles = 1 + cap_rows;
constexpr uint32_t band_sticks = band_tiles * kTile;
enum Band : uint32_t { OO = 0, OE, EO, EE, kBands };
constexpr uint32_t row_parity(uint32_t band) { return band == OO || band == OE ? 1 : 0; }
constexpr uint32_t column_parity(uint32_t band) { return band == OO || band == EO ? 1 : 0; }
// Tap t = 3 a + b of the window: its band, and the sticks back from the position's own.
constexpr uint32_t kTaps = 9;
constexpr uint32_t tap_band(uint32_t tap) {
    const uint32_t a = tap / 3, b = tap % 3;
    return a == 1 ? (b == 1 ? EE : EO) : (b == 1 ? OE : OO);
}
constexpr uint32_t tap_back(uint32_t tap) { return (tap / 3 == 0 ? wp : 0) + (tap % 3 == 0 ? 1 : 0); }
// The same for a thread that takes the taps one after the other, as words of bits: no table in L1 and no division.
constexpr uint32_t kTapBands = [] {  // two bits a tap: its band
    uint32_t bits = 0;
    for (uint32_t tap = 0; tap < kTaps; ++tap) {
        bits |= tap_band(tap) << (2 * tap);
    }
    return bits;
}();
constexpr uint32_t kTapsColumnBack = [] {  // a bit a tap: the column before
    uint32_t bits = 0;
    for (uint32_t tap = 0; tap < kTaps; ++tap) {
        bits |= (tap % 3 == 0 ? 1u : 0u) << tap;
    }
    return bits;
}();
constexpr uint32_t kTapsRowBack = 3;  // the taps under this one read the row above
// (the bands become whole in the store's order, which is the order a sweep along K first reads them in)
constexpr bool bands_in_the_order_of_first_use() {
    uint32_t next = 0;
    for (uint32_t tap = 0; tap < kTaps; ++tap) {
        if (tap_band(tap) > next) {
            return false;
        }
        next = tap_band(tap) == next ? next + 1 : next;
    }
    return next == kBands;
}
static_assert(bands_in_the_order_of_first_use(), "a tap's band is whole when the count has it");

// Offsets from the store's start.
constexpr uint32_t export_rows = get_arg(args::export_rows);  // the rows of one export
static_assert(export_rows % kTile == 0 && 2 * export_rows >= shard_sticks, "an export row a stick of its parity");
constexpr uint32_t out_rows = get_arg(args::out_rows);  // the tile-rows of a shard of the output
constexpr uint32_t zero_rows = kTile;
constexpr uint32_t words_at = lanes::store_tiles * lanes::tile_bytes;
constexpr uint32_t export_at = words_at + lanes::tile_bytes;
constexpr uint32_t zero_at = export_at + 2 * export_rows * stick_bytes;
constexpr uint32_t band_at = zero_at + zero_rows * stick_bytes;
constexpr uint32_t stage_at = band_at + kBands * band_sticks * stick_bytes;
constexpr uint32_t home_at = stage_at + cap_rows * kTile * out_row_bytes;
constexpr uint32_t store_bytes = home_at + out_rows * kTile * out_row_bytes;
static_assert(
    store_bytes == get_arg(args::s2p_store_tiles) * lanes::tile_bytes, "the host sized the store for another layout");
// A tap's stick of the first position of the core's first tile-row, in sticks from the zero block's first: the zero
// block lies ahead of the bands, and a tap of the first tile-row reads a stick before its band's first.
constexpr uint32_t tap_first_stick(uint32_t tap) {
    const uint32_t band = (kTapBands >> (2 * tap)) & (kBands - 1);
    const uint32_t back = (tap < kTapsRowBack ? wp : 0) + ((kTapsColumnBack >> tap) & 1);
    return zero_rows + band * band_sticks + kTile - back;
}
constexpr bool taps_by_bits() {
    for (uint32_t tap = 0; tap < kTaps; ++tap) {
        if (tap_first_stick(tap) != zero_rows + tap_band(tap) * band_sticks + kTile - tap_back(tap)) {
            return false;
        }
    }
    return true;
}
static_assert(taps_by_bits(), "the words of bits are the taps' bands and steps back");

// The words (offsets from the store's start). A core's four ready words of a kind are 16 bytes: one read brings them.
struct Words {
    static constexpr uint32_t line = 64;
    static constexpr uint32_t ready1 = words_at;
    static constexpr uint32_t ready2 = words_at + line;
    static constexpr uint32_t progress = words_at + 2 * line;
    static constexpr uint32_t home = words_at + 3 * line;
    static constexpr uint32_t home_order = home + 2 * sizeof(uint32_t);  // a byte a tile-row, two doublewords
    // where a hart's asks of other cores' words land: a line an ask
    static constexpr uint32_t ask(uint32_t slot) { return words_at + (4 + slot) * line; }
};
constexpr uint32_t kMostHomeRows = 2 * sizeof(uint64_t);
static_assert(out_rows <= kMostHomeRows && Words::home_order + kMostHomeRows <= Words::home + Words::line);
constexpr uint32_t ask_bytes = kNeos * sizeof(uint32_t);
constexpr uint32_t kMostAsks = 5;  // the cores before and after (their ready1), three sources of a home (their packed)
static_assert(Words::ask(kMostAsks) <= export_at, "the words fit their page");
static_assert(lanes::neos * lanes::packed_field_bytes <= ask_bytes, "an ask brings a core's packed fields");

// A core's rows as its kernels take them (runtime arguments): `rows` padded rows, the local row `zero_row` a zero
// row (kNoRow: none), and `stick0`: the first stick of the input row that the window's middle row reads for local
// row 0, counted from the first stick of the core's own shard (it may lie before the shard, or behind it).
constexpr uint32_t kNoRow = 0xFF;
struct Rows {
    uint32_t rows;
    uint32_t zero_row;
    int32_t stick0;
    bool halo;  // the output row above local row 0 is a row of the same image (else padding)
    constexpr uint32_t tile_rows() const { return (rows + rows_per_tile - 1) / rows_per_tile; }
};
constexpr int32_t kNoStick = -0x40000000;
// The first even-column stick, from the first stick of the core's shard, of the input row that band row r of row
// parity `rp` reads; kNoStick for a row of zeros. Row -1 is the halo's; a row past the core's is zeros.
constexpr int32_t row_stick(const Rows& core, int32_t r, uint32_t rp) {
    const int32_t row_sticks = static_cast<int32_t>(in_w);
    if (r == -1) {
        // (a band of even rows is never read a row up)
        return core.halo && rp != 0 ? core.stick0 - row_sticks : kNoStick;
    }
    if (r < 0 || r >= static_cast<int32_t>(core.rows) || r == static_cast<int32_t>(core.zero_row)) {
        return kNoStick;
    }
    const int32_t real = core.zero_row != kNoRow && r > static_cast<int32_t>(core.zero_row) ? r - 1 : r;
    return core.stick0 + 2 * row_sticks * real + static_cast<int32_t>(rp) * row_sticks;
}
// Band tile u: its rows of the core (the halo: the rows above local row 0), row i of the tile.
constexpr int32_t tile_row(uint32_t u, uint32_t i) {
    return (static_cast<int32_t>(u) - 1) * static_cast<int32_t>(rows_per_tile) + static_cast<int32_t>(i);
}
// The row groups of a core's `tile_rows` tile-rows, as the lanes' passes cut them (conv2d_lanes_compute.cpp): the
// fewest of up to `most_rows` tile-rows with which a stream's turns are as many for each NEO that shares them; the
// first `tall` of them hold a tile-row more. The NEOs take them `step` at a time, a ROUND: row group g is computed
// in round g / step, by every NEO in its turns (round, group of the stream).
struct RowGroups {
    uint32_t count, rows, tall, step;
    constexpr uint32_t first(uint32_t g) const { return g * rows + (g < tall ? g : tall); }
    constexpr uint32_t height(uint32_t g) const { return rows + (g < tall ? 1 : 0); }
    constexpr uint32_t rounds() const { return count / step; }
    constexpr uint32_t round_of_tile_row(uint32_t t) const {
        uint32_t g = 0;
        while (g + 1 < count && t >= first(g + 1)) {
            ++g;
        }
        return g / step;
    }
};
constexpr RowGroups row_groups(uint32_t tile_rows, uint32_t stream_groups, uint32_t turn_step, uint32_t most_rows) {
    uint32_t count = (tile_rows + most_rows - 1) / most_rows;
    while (count == 0 || stream_groups * count % turn_step != 0 || count % turn_step != 0) {
        ++count;
    }
    return RowGroups{count, tile_rows / count, tile_rows % count, turn_step};
}
// The lanes' passes: a NEO's channel tiles of a pass, the most tile-rows of one, and the NEOs that share a pair's
// turns.
constexpr uint32_t kPairTiles = 2;
constexpr uint32_t kMostRows = 4;
constexpr uint32_t pairs = lanes::part_tiles / kPairTiles;
constexpr uint32_t stream_neos = lanes::neos / lanes::streams;
constexpr uint32_t turn_step = stream_neos / pairs;
static_assert(pairs >= 1 && pairs * kPairTiles == lanes::part_tiles, "a part is whole pairs of tiles");
static_assert(stream_neos * lanes::streams == lanes::neos, "the streams have as many NEOs each");
static_assert(turn_step >= 1 && turn_step * pairs == stream_neos, "the pairs have as many NEOs each");
// The sweeps a NEO has packed once round `round` is through: its count in lanes::Signal::packed.
constexpr uint32_t packed_by(uint32_t round) { return (round + 1) * lanes::stream_groups; }
static_assert(
    packed_by((cap_rows + kMostRows - 1) / kMostRows + turn_step) <= lanes::packed_count_mask,
    "a NEO's count of packed sweeps fits its field");

}  // namespace lanes_s2p
