// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES at stride 2, a 3x3 window computed where the input lies (conv2d_lanes_s2p.hpp
// has the call, the padded grid, the bands and the store): the data-movement hart of a core that computes or holds a
// shard of the output. One hart; it zeroes and copies nothing.
//
// THE SEAMS (a core that computes). The core's NEOs write every tile of the bands from the core's own exports
// (conv2d_lanes_s2p_compute.cpp); the sticks of a band row that lie in the shard of the core before or after are the
// hart's: band after band, once every NEO's ready2 word has the band, it reads each such run over the NEOs' tiles
// from the export where it lies, one read (the row above the core's first one too, into the halo). Nothing is read
// from a neighbour's export before the four ready1 words of that core are this launch's: the hart asks for them (a
// read of the words into its own page, looked at once the read is acknowledged). When a band's reads are
// acknowledged the hart counts the band in the progress word: never a count of reads asked for. It looks for that
// between the reads of the bands after.
//
// THE WAY HOME (a core with a shard of the output: `home` positions from output row `home_row`, column `home_col`
// on). Each output row was computed by one core, a source: the row's real positions are consecutive rows of that
// core's staging, one read (a PIECE; laid out once, while the sweeps run). Round by round of the sources' sweeps the
// hart waits for its own NEOs' count of packed sweeps, asks the other sources for theirs, and reads the round's
// pieces into the home buffer, at the positions' place in the shard. The reads go in GROUPS (a round's pieces that
// start in one tile-row of the shard), consecutive groups on the hart's ids in turn and a group only when the group
// that had its id before is acknowledged: so an id's count is of one group, and the hart knows group after group
// that its pieces are in. A tile-row of the shard is whole when the last piece of it is in; the hart counts the whole
// tile-rows in the home word, in the order they become so (round after round, in a round the shard's own), which it
// writes behind the word before the first count. The core's NEOs tilize a tile-row when the count has it.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes_s2p.hpp"

namespace {

// This hart's transaction ids. The ids are a core's, and the runtime leaves a kernel those up to USER_TXN_ID_MAX:
// the hart takes the ids that a stream's harts leave, for the core may inject a stream too (conv2d_lanes.hpp).
constexpr uint32_t kAskTrid = 5;
// The reads of a group of the way home: so many ids behind the asks' one, taken in turn, so that as many groups are in
// flight with an id each.
constexpr uint32_t kFirstReadTrid = kAskTrid + 1, kReadTrids = 2;
inline uint32_t trid_of(uint32_t turn) { return kFirstReadTrid + turn % kReadTrids; }
inline uint32_t outstanding_of(uint32_t turn) { return lanes::outstanding(trid_of(turn)); }
// The reads of a band of the seams: the same in turn, and the asks' id with them, for the seams' asks are
// acknowledged before the first band's reads are issued, and the way home's follow the last band's count.
constexpr uint32_t kBandTrids = kReadTrids + 1;
static_assert(lanes_s2p::kBands <= 2 * kBandTrids, "a band's place among the ids without a division");
inline uint32_t band_trid(uint32_t band) { return kAskTrid + (band < kBandTrids ? band : band - kBandTrids); }
inline uint32_t band_outstanding(uint32_t band) { return lanes::outstanding(band_trid(band)); }
static_assert(
    lanes::free_trids(kAskTrid, kBandTrids), "transaction ids of the hart's own: a stream's harts leave them");
constexpr uint32_t kMostSources = 3;  // the cores that computed the rows of a shard of the output, at most

// A core's coordinates from a byte each of an argument word, as the lanes' kernels take them: x << 16 | y.
inline uint32_t xy_of(uint32_t word, uint32_t shift) {
    return (((word >> shift) & 0xFF) << 16) | ((word >> (shift + 8)) & 0xFF);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t kTile = lanes_s2p::kTile;
    constexpr uint32_t kNeos = lanes_s2p::kNeos;
    constexpr uint32_t wp = lanes_s2p::wp;
    constexpr uint32_t out_w = lanes_s2p::out_w;
    constexpr uint32_t stick_bytes = lanes_s2p::stick_bytes;
    constexpr uint32_t out_row_bytes = lanes_s2p::out_row_bytes;
    constexpr int32_t shard_sticks = static_cast<int32_t>(lanes_s2p::shard_sticks);
    static_assert(out_w * stick_bytes <= NOC_OVERLAY_MAX_BYTES_IN_PACKET, "a band row's sticks are one packet");
    static_assert(out_w * out_row_bytes <= NOC_OVERLAY_MAX_BYTES_IN_PACKET, "an output row is one packet");
    static_assert(lanes_s2p::ask_bytes == 2 * sizeof(uint64_t), "an answer is two doublewords");

    const uint32_t nonce = get_arg(args::nonce);
    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = lanes::l1_address(store_tensor);
    // The cores this one reads from: itself, and the cores of the shards before and after its own.
    const uint32_t cores = get_arg(args::cores);  // own x | y << 8 | before x << 16 | y << 24
    const uint32_t after = get_arg(args::after);  // after x | y << 8
    const uint32_t own_xy = xy_of(cores, 0);
    const uint32_t done = lanes::count_word(nonce, 1);
    const uint64_t done2 = (static_cast<uint64_t>(done) << 32) | done;

    // Asks the core at `xy` for the 16 bytes at `offset` of its store, into ask slot `slot`.
    auto ask = [&](uint32_t xy, uint32_t offset, uint32_t slot) __attribute__((always_inline)) {
        lanes::read(lanes::noc_address(xy, store + offset), store + lanes_s2p::Words::ask(slot), lanes_s2p::ask_bytes);
    };

    // --- the seams ---
    const uint32_t shape = get_arg(args::shape);  // rows | zero_row << 8 | (halo, the shards read) << 16
    const lanes_s2p::Rows core{
        shape & 0xFF, (shape >> 8) & 0xFF, static_cast<int32_t>(get_arg(args::stick0)), ((shape >> 16) & 1) != 0};
    if (core.rows != 0) {
        // (where the rows' sticks outside the core's shard lie: in the shard before, in the shard after)
        const bool ask_before = ((shape >> 17) & 1) != 0, ask_after = ((shape >> 18) & 1) != 0;
        const uint32_t before_xy = xy_of(cores, 16), after_xy = xy_of(after, 0);

        // The exports the hart reads from: the ready1 words of the cores before and after, asked for until an answer
        // is this launch's.
        lanes::read_trid(kAskTrid);
        for (uint32_t waiting = (ask_before ? 1u : 0u) | (ask_after ? 2u : 0u); waiting != 0;) {
            if (waiting & 1u) {
                ask(before_xy, lanes_s2p::Words::ready1, 0);
            }
            if (waiting & 2u) {
                ask(after_xy, lanes_s2p::Words::ready1, 1);
            }
            while (lanes::outstanding(kAskTrid) != 0) {
            }
            for (uint32_t slot = 0; slot < 2; ++slot) {
                volatile uint64_t* const answer = lanes::shared_doubleword(store + lanes_s2p::Words::ask(slot));
                if ((waiting & (1u << slot)) && answer[0] == done2 && answer[1] == done2) {
                    waiting &= ~(1u << slot);
                }
            }
        }

        // Whether every NEO of the core has written its tiles of the band (its count of written bands has it).
        volatile uint64_t* const own_ready2 = lanes::shared_doubleword(store + lanes_s2p::Words::ready2);
        const auto written = [&](uint32_t band) __attribute__((always_inline)) {
            const uint64_t first = own_ready2[0], second = own_ready2[1];
            return lanes::count_of(nonce, static_cast<uint32_t>(first)) > band &&
                   lanes::count_of(nonce, static_cast<uint32_t>(first >> 32)) > band &&
                   lanes::count_of(nonce, static_cast<uint32_t>(second)) > band &&
                   lanes::count_of(nonce, static_cast<uint32_t>(second >> 32)) > band;
        };
        // The bands the progress word counts: a band is whole when the hart's reads over its tiles are acknowledged.
        // `issued` bands have all their reads issued, and a band's id carries no other band's reads then: the band
        // that takes the id after it is issued only once it is counted.
        volatile uint32_t* const progress = lanes::shared_word(store + lanes_s2p::Words::progress);
        uint32_t counted = 0;
        const auto count_bands = [&](uint32_t issued) __attribute__((noinline)) {
            while (counted < issued && band_outstanding(counted) == 0) {
                *progress = lanes::count_word(nonce, ++counted);
            }
        };
        // A band row's sticks that lie outside the core's shard: the row's sticks `stick` + cp + 2 j, j < out_w,
        // counted from the shard's first stick, are a run in the shard before, in the core's own (the NEOs' to write)
        // or in the shard after.
        const auto read_row = [&](uint32_t band, int32_t r, int32_t stick) __attribute__((noinline)) {
            const uint32_t cp = lanes_s2p::column_parity(band);
            // (the row's place in the band: the halo tile's rows first)
            const uint32_t place = static_cast<uint32_t>(r + static_cast<int32_t>(lanes_s2p::rows_per_tile));
            const uint32_t to = store + lanes_s2p::band_at +
                                (band * lanes_s2p::band_sticks + place / lanes_s2p::rows_per_tile * kTile +
                                 place % lanes_s2p::rows_per_tile * wp) *
                                    stick_bytes;
            for (uint32_t j = 0; j < out_w;) {
                const int32_t at = stick + static_cast<int32_t>(cp + 2 * j);
                const uint32_t in_shard = static_cast<uint32_t>(
                    at < 0               ? at + shard_sticks
                    : at >= shard_sticks ? at - shard_sticks
                                         : at);
                uint32_t n = (lanes_s2p::shard_sticks - in_shard + 1) / 2;
                n = n < out_w - j ? n : out_w - j;
                if (at < 0 || at >= shard_sticks) {
                    lanes::read(
                        lanes::noc_address(
                            at < 0 ? before_xy : after_xy,
                            store + lanes_s2p::export_at + (cp * lanes_s2p::export_rows + in_shard / 2) * stick_bytes),
                        to + j * stick_bytes,
                        n * stick_bytes);
                    count_bands(band);
                }
                j += n;
            }
        };
        // A band's rows with such sticks, from the row above the core's first on: a row begins the further on the
        // later it is, so those that begin before the shard are the first ones and those that end behind it the
        // last ones; the rows between lie in the core's own shard.
        const auto read_band = [&](uint32_t band) __attribute__((noinline)) {
            const uint32_t rp = lanes_s2p::row_parity(band), cp = lanes_s2p::column_parity(band);
            const int32_t rows = static_cast<int32_t>(core.rows);
            int32_t r = -1;
            for (; r < rows; ++r) {
                const int32_t stick = lanes_s2p::row_stick(core, r, rp);
                if (stick == lanes_s2p::kNoStick) {
                    continue;
                }
                if (stick + static_cast<int32_t>(cp) >= 0) {
                    break;
                }
                read_row(band, r, stick);
            }
            for (int32_t last = rows - 1; last >= r; --last) {
                const int32_t stick = lanes_s2p::row_stick(core, last, rp);
                if (stick == lanes_s2p::kNoStick) {
                    continue;
                }
                if (stick + static_cast<int32_t>(cp + 2 * (out_w - 1)) < shard_sticks) {
                    break;
                }
                read_row(band, last, stick);
            }
        };
        for (uint32_t band = 0; band < lanes_s2p::kBands; ++band) {
            // The NEOs' tiles of the band first: the hart's reads go over them. (And the band that had this band's
            // id is counted before the id carries another band's reads.)
            while (!written(band) || counted + kBandTrids <= band) {
                count_bands(band);
            }
            lanes::read_trid(band_trid(band));
            read_band(band);
            count_bands(band + 1);
        }
        while (counted < lanes_s2p::kBands) {
            count_bands(lanes_s2p::kBands);
        }
    }

    // --- the way home ---
    const uint32_t home = get_arg(args::home);  // the shard's positions | its first position's column << 16
    const uint32_t home_positions = home & 0xFFFF;
    if (home_positions != 0) {
        // The sources, in the order of their rows: where each lies, its first output row, its rows and its zero row.
        const uint32_t sources01 = get_arg(args::sources01), sources2 = get_arg(args::sources2);
        const uint32_t source_xy[kMostSources] = {xy_of(sources01, 0), xy_of(sources01, 16), xy_of(sources2, 0)};
        const uint32_t source_rows[kMostSources] = {
            get_arg(args::source_rows0), get_arg(args::source_rows1), get_arg(args::source_rows2)};
        const uint32_t n_sources = (sources2 >> 16) & 0xFF;
        // (word: first output row | padded rows << 16 | zero row << 24)
        auto first_row = [&](uint32_t k) __attribute__((always_inline)) { return source_rows[k] & 0xFFFF; };
        uint32_t rounds = 0;
        lanes_s2p::RowGroups groups[kMostSources];
        for (uint32_t k = 0; k < n_sources; ++k) {
            const uint32_t tile_rows =
                (((source_rows[k] >> 16) & 0xFF) + lanes_s2p::rows_per_tile - 1) / lanes_s2p::rows_per_tile;
            groups[k] =
                lanes_s2p::row_groups(tile_rows, lanes::stream_groups, lanes_s2p::turn_step, lanes_s2p::kMostRows);
            rounds = groups[k].rounds() > rounds ? groups[k].rounds() : rounds;
        }

        // The pieces: the shard's output rows in their order, each row's real positions from its column on, to the
        // row's end or the shard's, where they lie in the staging of the source that computed the row.
        constexpr uint32_t kMostRows = lanes_s2p::kMostHomeRows;
        constexpr uint32_t kMostPieces = (lanes_s2p::out_rows * kTile + out_w - 1) / out_w + 1;
        static_assert(kMostPieces <= 0xFF && out_w * out_row_bytes <= 0xFFFF, "a piece's fields");
        struct Piece {
            uint64_t from;  // its first position in the source's staging: the NoC address
            uint32_t to;    // its place in the home buffer
            uint16_t bytes;
            uint8_t round;     // the round of its source's sweeps that computes it
            uint8_t tile_row;  // the shard's tile-row its first position lies in
        };
        Piece piece[kMostPieces];
        uint32_t pieces = 0;
        const uint32_t home_rows = (home_positions + kTile - 1) / kTile;  // the shard's tile-rows
        uint8_t row_round[kMostRows] = {};  // a tile-row: the last round a piece of it comes in
        uint8_t row_piece[kMostRows] = {};  // a tile-row: its last piece in the reads' order, counted from 1
        {
            const uint32_t to = store + lanes_s2p::home_at;
            uint32_t row = get_arg(args::home_row), column = home >> 16, k = 0;
            for (uint32_t at = 0; at < home_positions; ++row, column = 0) {
                uint32_t n = out_w - column;
                n = n < home_positions - at ? n : home_positions - at;
                while (k + 1 < n_sources && row >= first_row(k + 1)) {
                    ++k;
                }
                // (the row's place among the source's padded rows: a zero row lies before the rows behind it)
                const uint32_t real = row - first_row(k), zero_row = source_rows[k] >> 24;
                const uint32_t r = zero_row != lanes_s2p::kNoRow && real >= zero_row ? real + 1 : real;
                const uint32_t round = groups[k].round_of_tile_row(r / lanes_s2p::rows_per_tile);
                piece[pieces++] = Piece{
                    lanes::noc_address(source_xy[k], store + lanes_s2p::stage_at + (r * wp + column) * out_row_bytes),
                    to + at * out_row_bytes,
                    static_cast<uint16_t>(n * out_row_bytes),
                    static_cast<uint8_t>(round),
                    static_cast<uint8_t>(at / kTile)};
                for (uint32_t y = at / kTile; y <= (at + n - 1) / kTile; ++y) {
                    row_round[y] = row_round[y] > round ? row_round[y] : static_cast<uint8_t>(round);
                }
                at += n;
            }
            // The reads' order: round after round, and in a round the shard's own.
            uint32_t in_order = 0;
            for (uint32_t round = 0; round < rounds; ++round) {
                for (uint32_t i = 0; i < pieces; ++i) {
                    if (piece[i].round != round) {
                        continue;
                    }
                    ++in_order;
                    const uint32_t first = (piece[i].to - to) / out_row_bytes;
                    const uint32_t last = first + piece[i].bytes / out_row_bytes - 1;
                    for (uint32_t y = first / kTile; y <= last / kTile; ++y) {
                        row_piece[y] = static_cast<uint8_t>(in_order);
                    }
                }
            }
        }
        // The order the tile-rows become whole in: round after round, in a round the shard's own; tile-row order[i]
        // is whole once the first need[i] pieces of the reads' order are in. The NEOs take the order from the store.
        uint8_t need[kMostRows];
        {
            uint64_t order[kMostRows / sizeof(uint64_t)] = {};
            uint32_t ordered = 0;
            for (uint32_t round = 0; round < rounds; ++round) {
                for (uint32_t y = 0; y < home_rows; ++y) {
                    if (row_round[y] == round) {
                        need[ordered] = row_piece[y];
                        order[ordered / sizeof(uint64_t)] |= static_cast<uint64_t>(y)
                                                             << (8 * (ordered % sizeof(uint64_t)));
                        ++ordered;
                    }
                }
            }
            volatile uint64_t* const home_order = lanes::shared_doubleword(store + lanes_s2p::Words::home_order);
            home_order[0] = order[0];
            home_order[1] = order[1];
        }

        // The groups of reads: `issued` of them, the first `landed` known to be in; group g ends with piece
        // group_end[g] of the reads' order. The home word counts `whole` tile-rows.
        volatile uint32_t* const home_word = lanes::shared_word(store + lanes_s2p::Words::home);
        uint8_t group_end[kMostPieces];
        uint32_t issued = 0, landed = 0, whole = 0;
        const auto settle = [&]() __attribute__((noinline)) {
            while (landed < issued && outstanding_of(landed) == 0) {
                ++landed;
            }
            const uint32_t in = landed == 0 ? 0 : group_end[landed - 1];
            uint32_t now = whole;
            while (now < home_rows && need[now] <= in) {
                ++now;
            }
            if (now != whole) {
                whole = now;
                *home_word = lanes::count_word(nonce, whole);
            }
        };

        volatile uint64_t* const own_packed = lanes::shared_doubleword(store + lanes::Signal::packed);
        uint32_t asked = 0;  // the pieces asked for so far, in the reads' order
        for (uint32_t round = 0; round < rounds; ++round) {
            // This core's own NEOs first (the other cores' sweeps end about then; the reads of the round before are
            // seen in meanwhile), then the other sources: every NEO's count of packed sweeps has the round (a source
            // of fewer rounds: all its own).
            uint32_t waiting = (1u << n_sources) - 1;
            if (core.rows != 0) {
                const lanes_s2p::RowGroups own_groups = lanes_s2p::row_groups(
                    core.tile_rows(), lanes::stream_groups, lanes_s2p::turn_step, lanes_s2p::kMostRows);
                const uint32_t own_round = round < own_groups.rounds() ? round : own_groups.rounds() - 1;
                while (!lanes::all_packed(nonce, *own_packed, lanes_s2p::packed_by(own_round))) {
                    settle();
                }
                for (uint32_t k = 0; k < n_sources; ++k) {
                    if (source_xy[k] == own_xy) {
                        waiting &= ~(1u << k);
                    }
                }
            }
            lanes::read_trid(kAskTrid);
            while (waiting != 0) {
                for (uint32_t k = 0; k < n_sources; ++k) {
                    if (waiting & (1u << k)) {
                        ask(source_xy[k], lanes::Signal::packed, 2 + k);
                    }
                }
                while (lanes::outstanding(kAskTrid) != 0) {
                }
                for (uint32_t k = 0; k < n_sources; ++k) {
                    const uint32_t source_round = round < groups[k].rounds() ? round : groups[k].rounds() - 1;
                    if ((waiting & (1u << k)) && lanes::all_packed(
                                                     nonce,
                                                     *lanes::shared_doubleword(store + lanes_s2p::Words::ask(2 + k)),
                                                     lanes_s2p::packed_by(source_round))) {
                        waiting &= ~(1u << k);
                    }
                }
            }
            // The round's pieces, group after group.
            for (uint32_t i = 0; i < pieces;) {
                if (piece[i].round != round) {
                    ++i;
                    continue;
                }
                // (the group that had this group's id: it is in first)
                while (landed + kReadTrids <= issued) {
                    settle();
                }
                lanes::read_trid(trid_of(issued));
                const uint32_t tile_row = piece[i].tile_row;
                for (; i < pieces && piece[i].round == round && piece[i].tile_row == tile_row; ++i) {
                    lanes::read(piece[i].from, piece[i].to, piece[i].bytes);
                    ++asked;
                }
                group_end[issued++] = static_cast<uint8_t>(asked);
                settle();
            }
        }
        while (landed < issued) {
            settle();
        }
    }
    lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer
}
