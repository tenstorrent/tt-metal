// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime COLUMNS (conv2d_columns.hpp): the movers of a core, `move_threads` harts: the threads of
// one kernel, or a kernel of one thread each (thread `move_thread` of them).
//
// THE BAND (thread 0). The core's NEOs tilize their window tiles from the band of the core's part: the padded grid's
// sticks from the part's first one on (conv2d_columns_grid.hpp). The thread gathers it with columns::gather
// (conv2d_columns_store.hpp: it asks the holders, zeroes the band, reads the runs and says when the band is whole) and
// names the runs: the real sticks of an image row, cut where they leave a twin and at the band's ends.
// The walk over the image rows starts `band_turn` of `band_turns` of the way round: the cores of a grid row gather the
// same band, and a holder sends its answers to all its readers one at a time.
// At stride 2 (conv2d_columns.hpp) the band region is four bands, a parity class of the input each, and a run is the
// sticks of one export of a holder's twin that an image row of the output takes of one band. The bands come down a
// CHAIN (`chain_block_sticks`; conv2d_columns_store.hpp): the thread fills them with columns::chain_band instead,
// from the holders where the core is the head of its line along the grid's row, else from the bands of the core
// before it in that line (`band_source`), block by block in the line's order, and tells the core after it
// (`band_next`) the blocks it has whole; the thread names a block's runs, or the sticks a copy of it takes.
//
// THE WAY HOME (every thread of a core that holds a shard of the output: `holder` names it; where the bands come
// down a chain every thread but thread 0, which they take for as long as the stream runs). The NEOs of every core
// pack their part's output tiles into the core's staging on the padded grid; the real rows go from there into the
// output's shards as PIECES (conv2d_columns::Piece: consecutive real rows that lie in one face on both sides, rows of
// 16 values being contiguous in a face). The core of an output shard reads its tile-row's real rows from the stagings
// where they lie: a piece is one read for each of the tile's two column faces, each of a column's channel tiles and
// each column, out of the staging of that column's core of the piece's part into the shard, where it lies in this
// core's L1. Reads, not writes by the cores that computed: what is on its way in the fabric while engines still
// follow the stream is then the stream alone.
// A staging holds a core's tiles only once its NEOs have counted them as packed (lanes::Signal::packed), and the
// columns' streams do not end together. So a shard comes home a COLUMN at a time: the reads from a column's cores
// (its core of each part the shard's rows lie in) are dealt to the threads in turn, a thread works its own out into
// a table while the sweeps run, and every thread issues its share of a column once the column's NOTE is set: a
// field of the call on this core's signal page (columns::Signal::plan, lanes::packed_field: the nonce over a count),
// stored by the thread that ASKS the column. The columns are the way home's threads' to ask in turn: a 16-byte read of
// each of its cores' fields into an ask slot of its own, looked at once every request the thread has issued is
// acknowledged (an answer is in this core's L1 only then), and asked again until every core of the column says
// "packed". The asks begin when a late slot of the stream is whole in the core's own store: no column's cores have
// packed long before. The kernel ends when every read is acknowledged.
//
// Nothing of this kernel lies in its zeroed or copied data: a launch pays for every byte of those before the first
// ask, and the band is what the engines wait for.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_columns.hpp"

namespace {

using conv2d_columns::kFace;
using conv2d_columns::kTile;

// The first tile-row and the tile-rows of part `part`, and the part of padded tile-row p.
constexpr uint32_t part_first(uint32_t part) {
    return conv2d_columns::dealt_first(columns::grid.tile_rows(), columns::parts, part);
}
constexpr uint32_t part_rows(uint32_t part) {
    return conv2d_columns::dealt_count(columns::grid.tile_rows(), columns::parts, part);
}
constexpr uint32_t part_of(uint32_t p) { return conv2d_columns::part_of(columns::grid, columns::parts, p); }

// The input sticks [first, second) that the bands of part `part` hold, or a range that holds them: at stride 2 every
// stick of the input's rows under the output's image rows that the bands hold positions of.
struct Sticks {
    uint32_t first, second;
};
constexpr Sticks band_sticks_of(uint32_t part) {
    constexpr auto& grid = columns::grid;
    const uint32_t g0 = grid.band_first(part_first(part)), g1 = g0 + columns::band_len(part_rows(part));
    const uint32_t q0 = g0 > grid.halo() ? g0 - grid.halo() : 0;
    const uint32_t q1 = g1 - grid.halo() < grid.positions() ? g1 - grid.halo() : grid.positions();
    const uint32_t o0 = grid.reals_below(q0), o1 = grid.reals_below(q1);
    if (columns::stride == 1 || o1 <= o0) {
        return {o0, o1};
    }
    constexpr uint32_t row_sticks = columns::stride * columns::in_w;  // the input's sticks under an output row
    return {o0 / grid.w * row_sticks, ((o1 - 1) / grid.w + 1) * row_sticks};
}
// The holders of those sticks: the first, and their count.
constexpr Sticks band_holders_of(uint32_t part) {
    const Sticks sticks = band_sticks_of(part);
    if (sticks.second <= sticks.first) {
        return {0, 0};
    }
    const uint32_t first = sticks.first / columns::shard_sticks;
    return {first, (sticks.second - 1) / columns::shard_sticks - first + 1};
}

// The most holders a part's band reads from.
constexpr uint32_t most_holders() {
    uint32_t most = 0;
    for (uint32_t part = 0; part < columns::parts; ++part) {
        const uint32_t holders = band_holders_of(part).second;
        most = holders > most ? holders : most;
    }
    return most;
}

// The padded tile-rows [first, second] in which the real rows of the output's tile-row `shard` lie.
using conv2d_columns::TileRows;
constexpr TileRows home_rows(uint32_t shard) { return conv2d_columns::home_rows(columns::grid, shard); }
// The pieces of the output's tile-row `shard`, and the most of any shard.
constexpr uint32_t home_pieces(uint32_t shard) {
    const TileRows rows = home_rows(shard);
    uint32_t pieces = 0;
    conv2d_columns::for_pieces(
        columns::grid, rows.first, rows.second - rows.first + 1, [&](const conv2d_columns::Piece& piece, uint32_t) {
            pieces += piece.out_row / kTile == shard ? 1 : 0;
        });
    return pieces;
}
constexpr uint32_t most_home_pieces(uint32_t first, uint32_t count) {
    uint32_t most = 0;
    for (uint32_t shard = first; shard < first + count; ++shard) {
        most = home_pieces(shard) > most ? home_pieces(shard) : most;
    }
    return most;
}

// THE WAY HOME'S TRANSACTION IDS (`home_trids`: a hexadecimal digit a thread of the kernel's cores, thread 0's the
// lowest). The ids are a core's, and the host deals a way-home thread one that no other hart of its core carries
// meanwhile: an id of the kernel's own (1 to USER_TXN_ID_MAX), another for each thread, and none that a stream's
// harts carry on the kernel's cores (`stream_harts`: 2 where the cores inject their columns, a reader and a
// sender; 1 where they pass a column's stream on, a sender; 0 where they do neither). An id that the band's reads
// carry may be a way-home thread's: it is the thread's once the band is whole (kernel_main).
constexpr uint32_t kHomeTrids = get_arg(args::home_trids);
constexpr uint32_t home_trid(uint32_t thread) { return (kHomeTrids >> (4 * thread)) & 0xF; }
constexpr bool home_trids_dealt(uint32_t first, uint32_t threads, uint32_t stream_harts) {
    uint32_t seen = 0;
    for (uint32_t t = first; t < threads; ++t) {
        const uint32_t trid = home_trid(t);
        const bool streams = (stream_harts >= 1 && trid == lanes::kSendTrid0) ||
                             (stream_harts >= 2 && (trid == lanes::kReadTrid0 || trid == lanes::kReadTrid1));
        if (trid == 0 || trid > USER_TXN_ID_MAX || ((seen >> trid) & 1) || streams) {
            return false;
        }
        seen |= 1u << trid;
    }
    return true;
}

// (thread 0, stride 2) Fills the core's bands down a chain (columns::chain_band, conv2d_columns_store.hpp): from the
// holders where `source` is columns::kChainNone, else from the bands of the store's shard `source`; `next` is the
// shard of the core that copies from this one, and `start` the line's first block of a band.
// Band x's stick g is the stick of the band's parities under padded position g - halo of the part's: every second
// stick of an input row, which are consecutive sticks of one export of the twin of their shard. A block of band x is
// the band's sticks [lo, hi): the real sticks of the padded rows it crosses. A head reads them as runs of the twins;
// a core that copies reads the block's sticks from its first real one to its last out of the band before it (a zero
// stick between two rows comes with them).
__attribute__((always_inline)) inline void chain_bands(
    const LocalTensorAccessor<uint32_t>& store_tensor,
    uint32_t nonce,
    uint32_t part,
    uint32_t source,
    uint32_t next,
    uint32_t start) {
    constexpr auto& grid = columns::grid;
    constexpr uint32_t shard = columns::shard_sticks;
    constexpr uint32_t wp = grid.wp(), hp = grid.hp();
    constexpr uint32_t halo = grid.halo();
    const uint32_t rows = part_rows(part);
    const Sticks holders = band_holders_of(part);
    const columns::Band band{holders.first, holders.second, columns::bands_sticks(rows)};
    const uint32_t g0 = grid.band_first(part_first(part)), g1 = g0 + columns::band_len(rows);
    const uint32_t g_end = grid.positions() + halo < g1 ? grid.positions() + halo : g1;
    auto block_runs =
        [&](const auto& read, uint32_t x, uint32_t lo, uint32_t hi, bool head) __attribute__((always_inline)) {
            const uint32_t a0 = g0 + lo > halo ? g0 + lo : halo, b0 = g0 + hi < g_end ? g0 + hi : g_end;
            uint32_t span_a = ~0u, span_b = 0;
            if (a0 >= b0) {
                return;
            }
            for (uint32_t pr = (a0 - halo) / wp; pr * wp + halo < b0; ++pr) {
                const uint32_t i = pr % hp;
                if (i >= grid.h) {
                    continue;  // an image's zero row
                }
                const uint32_t g = pr * wp + halo;  // the padded row's first stick
                const uint32_t a = g > a0 ? g : a0;
                const uint32_t b = g + grid.w < b0 ? g + grid.w : b0;
                if (a >= b) {
                    continue;
                }
                if (!head) {
                    span_a = a < span_a ? a : span_a;
                    span_b = b;
                    continue;
                }
                const uint32_t row = pr / hp * grid.h + i;  // the image row of the output
                uint32_t to_stick = columns::band_at(x) + (a - g0);
                uint32_t left = b - a;
                // the run's first input stick: the row's first of the band's parities, two a position
                uint32_t stick = (row * 2 + columns::band_row_parity(x)) * columns::in_w +
                                 columns::band_column_parity(x) + 2 * (a - g);
                while (left != 0) {
                    const uint32_t in = stick % shard;
                    const uint32_t there = (shard - in + 1) / 2;  // the shard's sticks of that parity on
                    const uint32_t here = left < there ? left : there;
                    read(stick / shard, in / 2 + (in & 1) * columns::export_sticks, to_stick, here);
                    stick += 2 * here;
                    to_stick += here;
                    left -= here;
                }
            }
            if (!head && span_a < span_b) {
                read(0, 0, columns::band_at(x) + (span_a - g0), span_b - span_a);
            }
        };
    static_assert(columns::bands * columns::band_blocks <= 0xFF, "a count of blocks in a byte");
    columns::chain_band<most_holders(), columns::band_blocks>(
        store_tensor,
        TensorAccessor(tensor::store),
        nonce,
        band,
        columns::bands,
        source,
        next,
        start,
        [&](uint32_t b, bool head, const auto& read) __attribute__((always_inline)) {
            const uint32_t x = b / columns::band_blocks;
            const uint32_t lo = (b - x * columns::band_blocks) * columns::chain_block_sticks;
            const uint32_t len = columns::band_len(rows);
            if (lo < len) {
                const uint32_t hi = lo + columns::chain_block_sticks < len ? lo + columns::chain_block_sticks : len;
                block_runs(read, x, lo, hi, head);
            }
        });
}

}  // namespace

void kernel_main() {
    constexpr uint32_t threads = get_arg(args::move_threads);
    // The most bytes of a thread's table of the way home, which lies on its stack (a data-movement hart's stack is
    // what its thread-local block leaves of its local memory).
    constexpr uint32_t kTableBytes = 768;
    constexpr uint32_t turns = get_arg(args::band_turns);
    constexpr uint32_t cols = get_arg(args::grid_columns);  // the grid's columns: a part's cores
    // The ids are a core's. The band's reads carry kBandTrid (a chain's bands columns::kChainTrid0 and kChainTrid1),
    // and thread t's requests of the way home home_trid(t), as the host deals them (above).
    constexpr uint32_t kBandTrid = columns::kChainTrid0;
    // The way home's threads: every thread, or where the bands come down a chain every thread but thread 0, which
    // the bands take for as long as the stream runs: the way home does not wait for it.
    constexpr uint32_t kHomeFirst = columns::chain_block_sticks != 0 ? 1 : 0;
    static_assert(threads > kHomeFirst, "a thread for the way home");
    static_assert(
        home_trids_dealt(kHomeFirst, threads, get_arg(args::stream_harts)),
        "the way home's transaction ids: a kernel's own, one a thread, none of a stream's harts on these cores");
    constexpr uint32_t tile_bytes = columns::tile_bytes;
    constexpr uint32_t face_bytes = tile_bytes / 4;
    constexpr uint32_t face_row_bytes = face_bytes / kFace;
    constexpr uint32_t out_row_tiles = get_arg(args::out_c_tiles);  // the tiles of a tile-row of the output
    static_assert(lanes::run_tiles == 1, "a column's channel tiles are one of each bank: neighbours in a tile-row");
    static_assert(cols * columns::column_tiles == out_row_tiles, "the columns' channel tiles are the output's");

    const uint32_t t = get_arg(args::move_thread) + get_my_thread_id();
    const uint32_t part = get_arg(args::part);
    const uint32_t nonce = get_arg(args::nonce);
    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = lanes::l1_address(store_tensor);
    constexpr auto& grid = columns::grid;
    const uint32_t first = part_first(part);
    const uint32_t rows = part_rows(part);

    if (t == 0) {
        if constexpr (columns::chain_block_sticks != 0) {
            // --- the bands at stride 2 --- (columns::chain_band: the zeros, the blocks, the counts, band_ready)
            chain_bands(
                store_tensor,
                nonce,
                part,
                get_arg(args::band_source),
                get_arg(args::band_next),
                // (the line's first block of a band: `band_turn` of `turns` of the way round it)
                columns::band_blocks * get_arg(args::band_turn) / turns);
        } else {
            // --- the band --- (columns::gather: the asks, the zeros, the runs, band_ready)
            const Sticks sticks = band_sticks_of(part);
            const uint32_t holder0 = sticks.first / kTile;
            const columns::Band band{
                holder0,
                sticks.second > sticks.first ? (sticks.second - 1) / kTile - holder0 + 1 : 0,
                grid.band_sticks(rows)};
            // The runs, an image row after the other from the walk's start on and round: band stick g is the input
            // stick of padded position g - halo, and input stick s is stick s % kTile of the twin of tile-row
            // s / kTile.
            const uint32_t g0 = grid.band_first(first), g1 = g0 + grid.band_sticks(rows);
            const uint32_t halo = grid.halo();
            const uint32_t q0 = g0 > halo ? g0 - halo : 0;
            const uint32_t q1 = g1 - halo < grid.positions() ? g1 - halo : grid.positions();
            const uint32_t j0 = (q0 / grid.image()) * grid.h;
            const uint32_t j1 = ((q1 + grid.image() - 1) / grid.image()) * grid.h;
            const uint32_t start = j0 + (j1 - j0) * get_arg(args::band_turn) / turns;
            columns::gather<most_holders()>(
                store_tensor, TensorAccessor(tensor::store), nonce, kBandTrid, band, [&](const auto& read) {
                    auto read_rows = [&](uint32_t from, uint32_t to) __attribute__((noinline)) {
                        for (conv2d_columns::RowWalk at = conv2d_columns::row_at(grid, from); at.row < to;
                             at.step(grid)) {
                            const uint32_t g = at.q + halo;
                            const uint32_t a = g > g0 ? g : g0;
                            const uint32_t b = g + grid.w < g1 ? g + grid.w : g1;
                            if (a >= b) {
                                continue;
                            }
                            uint32_t stick = at.row * grid.w + (a - g);  // the run's first input stick
                            uint32_t to_stick = a - g0;
                            uint32_t left = b - a;
                            while (left != 0) {
                                const uint32_t in = stick % kTile;
                                const uint32_t here = left < kTile - in ? left : kTile - in;
                                read(stick / kTile, in, to_stick, here);
                                stick += here;
                                to_stick += here;
                                left -= here;
                            }
                        }
                    };
                    read_rows(start, j1);
                    read_rows(j0, start);
                });
        }
    }

    // --- the way home ---
    constexpr uint32_t kNoHolder = ~0u;
    const uint32_t holder = get_arg(args::holder);  // the output's shard this core holds, or none
    if (holder == kNoHolder) {
        return;
    }
    // The way home's threads (kHomeFirst and up): this thread is `mine` of `home_threads`.
    constexpr uint32_t home_threads = threads - kHomeFirst;
    if constexpr (kHomeFirst != 0) {
        if (t < kHomeFirst) {
            return;
        }
    }
    const uint32_t mine = t - kHomeFirst;
    // The cores the shard reads from: every column's core of the parts its tile-row's real rows lie in; core s of
    // them is column s % cols of part part0 + s / cols. No tile-row of the output has more than kMostParts parts
    // (the host's rule refuses the call where one has: conv2d_columns_grid.hpp): the thread has a source and an ask
    // slot for each, and a read's word one bit for a piece's part.
    constexpr uint32_t kMostParts = conv2d_columns::kMostHomeParts;
    static_assert(
        conv2d_columns::most_home_parts(grid, columns::parts) <= kMostParts,
        "the real rows of a tile-row of the output lie in two parts at most");
    const TileRows home = home_rows(holder);
    const uint32_t part0 = part_of(home.first);
    const uint32_t sources = (part_of(home.second) - part0 + 1) * cols;
    constexpr uint32_t kMostSources = kMostParts * cols;
    const auto acc_store = TensorAccessor(tensor::store);
    // A read's place in a store is kept in kOffsetBits bits, from the store's HOME on: its start, or where the store
    // is larger than those bits reach (the four bands of stride 2) its staging's.
    constexpr uint32_t kOffsetBits = 21;
    constexpr uint32_t kHome =
        columns::store_tiles * tile_bytes <= (1u << kOffsetBits) ? 0 : columns::stage_tile * tile_bytes;
    static_assert(
        (columns::stage_tile + columns::stage_tiles) * tile_bytes - kHome <= (1u << kOffsetBits),
        "a read's place in a store, from its home on");
    uint64_t source_noc[kMostSources];
    for (uint32_t s = 0; s < sources; ++s) {
        // (the store's shards go row by row over the grid: part p's cores are shards p * cols and up)
        source_noc[s] = acc_store.get_shard_noc_addr(part0 * cols + s) + kHome;
    }
    // The shard's pieces: where a piece's rows lie in a staged tile of its part's cores (from a store's home), where
    // they go in this core's L1, their bytes and the piece's part (among the shard's).
    struct HomePiece {
        uint32_t staged, to, bytes_part;
    };
    constexpr uint32_t kPartShift = 16;
    // (the most pieces of a shard on the kernel's cores, which hold the output's shards home_first and up: the host
    // gives a core of the kernel no other `holder`, conv2d_codegen_columns.cpp)
    constexpr uint32_t kMostPieces = most_home_pieces(get_arg(args::home_first), get_arg(args::home_count));
    const LocalTensorAccessor<uint32_t> output_tensor(tensor::output);
    const uint32_t out = lanes::l1_address(output_tensor);
    HomePiece pieces[kMostPieces];
    uint32_t piece_count = 0;
    conv2d_columns::for_pieces(
        grid, home.first, home.second - home.first + 1, [&](const conv2d_columns::Piece& piece, uint32_t i) {
            if (piece.out_row / kTile != holder) {
                return;
            }
            const uint32_t p = home.first + i;
            const uint32_t from_part = part_of(p);
            // A row's place in a tile: its face of the tile's first column of faces, and its row of that face.
            const uint32_t src_in = (piece.src_row / kFace) * 2 * face_bytes + (piece.src_row % kFace) * face_row_bytes;
            const uint32_t out_in = piece.out_row % kTile;
            pieces[piece_count++] = {
                (columns::stage_tile + (p - part_first(from_part)) * columns::column_tiles) * tile_bytes + src_in -
                    kHome,
                out + (out_in / kFace) * 2 * face_bytes + (out_in % kFace) * face_row_bytes,
                piece.rows * face_row_bytes | (from_part - part0) << kPartShift};
        });

    // (an id is a constant where a hart asks for its count)
    auto outstanding = [&]() __attribute__((always_inline)) {
        switch (t) {
            case 0: return lanes::outstanding(home_trid(0));
            case 1: return lanes::outstanding(home_trid(1));
            case 2: return lanes::outstanding(home_trid(2));
            case 3: return lanes::outstanding(home_trid(3));
            case 4: return lanes::outstanding(home_trid(4));
            default: return lanes::outstanding(home_trid(5));
        }
    };
    static_assert(threads <= 6, "a count by its own id for each thread");

    // The thread's reads, column after column: read q = (piece, channel tile, column face) of column c is the
    // thread's where (q + c) % home_threads is its index. A read: its bytes and its piece's part over where it lies in
    // a staging (from a store's home), and where it goes.
    struct Read {
        uint32_t from, to;
    };
    constexpr uint32_t kBytesShift = kOffsetBits + 1;
    static_assert(kMostParts <= 2, "a piece's part among its shard's: the one bit between a read's place and bytes");
    static_assert(face_bytes < (1u << (32 - kBytesShift)), "a piece's bytes, a face's at most");
    constexpr uint32_t column_reads = columns::column_tiles * 2;  // (channel tile, column face) of a piece and column
    constexpr uint32_t table_reads = cols * ((kMostPieces * column_reads + home_threads - 1) / home_threads);
    static_assert(table_reads * sizeof(Read) <= kTableBytes, "a thread's table on its stack");
    Read table[table_reads > 0 ? table_reads : 1];
    uint8_t first_read[cols + 1];
    static_assert(table_reads < 256, "a read's index in a byte");
    {
        uint32_t n = 0;
        for (uint32_t c = 0; c < cols; ++c) {
            first_read[c] = static_cast<uint8_t>(n);
            for (uint32_t i = 0; i < piece_count; ++i) {
                const uint32_t bytes_part = pieces[i].bytes_part;
                for (uint32_t k = (mine + home_threads - (i * column_reads + c) % home_threads) % home_threads;
                     k < column_reads;
                     k += home_threads) {
                    const uint32_t in_column = (k / 2) * tile_bytes + (k % 2) * face_bytes;
                    table[n++] = {
                        (bytes_part & ((1u << kPartShift) - 1)) << kBytesShift |
                            (bytes_part >> kPartShift) << kOffsetBits | (pieces[i].staged + in_column),
                        pieces[i].to + c * columns::column_tiles * tile_bytes + in_column};
                }
            }
        }
        first_read[cols] = static_cast<uint8_t>(n);
    }

    // A column's note: a field of the call (the doublewords of the notes are one load each for four columns). The
    // thread's ask slots: for its m-th column, a slot for the column's core of each of the shard's parts, behind the
    // band's slots and the other threads'.
    constexpr uint32_t kMostMine = (cols + home_threads - 1) / home_threads;
    constexpr uint32_t kBandSlots = most_holders();
    static_assert(
        kBandSlots + home_threads * kMostMine * kMostParts <= columns::most_asks,
        "an ask slot of its own for every core a thread asks");
    static_assert(
        cols * lanes::packed_field_bytes <= columns::Signal::line && cols < 32,
        "a note a column, and a bit of a word that the loops over the columns shift by a column's index");
    const uint32_t shard_parts = sources / cols;
    const uint32_t noted = lanes::packed_field(nonce, 1);
    volatile uint64_t* const note_loads = lanes::shared_doubleword(store + columns::Signal::plan);
    volatile uint16_t* const notes = reinterpret_cast<volatile uint16_t*>(note_loads);
    static_assert(sizeof(*notes) == lanes::packed_field_bytes, "a note is a field");
    constexpr uint32_t kLoadNotes = sizeof(uint64_t) / lanes::packed_field_bytes;
    const uint32_t answers =
        store + columns::Signal::asks + (kBandSlots + mine * kMostMine * kMostParts) * columns::ask_bytes;

    // The asks begin when a late slot of the stream is whole here (this core's own NEOs then have kEarlySlots K
    // tiles to go, and so about have every other core's).
    constexpr uint32_t kEarlySlots = 12;
    constexpr uint32_t early = lanes::usable_mark(lanes::end_slot > kEarlySlots ? lanes::end_slot - kEarlySlots : 0);
    while (*lanes::shared_word(store + lanes::mark_at(0, early)) != lanes::mark_word(nonce, early)) {
    }
    // The thread's id. One that the band's reads carry is the thread's once the band is whole, behind which the band
    // has no request on it: the thread that gathered the band has stored band_ready itself, a thread beside a
    // chain's waits for the word.
    const uint32_t my_trid = home_trid(t);
    if (my_trid == kBandTrid || (columns::chain_block_sticks != 0 && my_trid == columns::kChainTrid1)) {
        while (*lanes::shared_word(store + columns::Signal::band_ready) != columns::done_word(nonce)) {
        }
    }
    lanes::read_trid(my_trid);
    constexpr uint32_t kInFlight = 24;  // the most requests of the thread on their way
    uint32_t to_ask = 0;                // the thread's columns whose note it has not stored yet
    for (uint32_t c = mine; c < cols; c += home_threads) {
        to_ask |= 1u << c;
    }
    for (uint32_t to_read = (1u << cols) - 1; to_read != 0;) {
        // The thread's columns: a column whose cores all say "packed" gets its note; the others are asked again.
        // An answer is looked at only once the ask that brought it is acknowledged: every request the thread has
        // issued so far.
        while (to_ask != 0 && outstanding() != 0) {
        }
        for (uint32_t c = mine; (to_ask >> c) != 0; c += home_threads) {
            if (((to_ask >> c) & 1) == 0) {
                continue;
            }
            const uint32_t slots = answers + (c / home_threads) * kMostParts * columns::ask_bytes;
            bool whole = true;
            for (uint32_t part_index = 0; part_index < shard_parts; ++part_index) {
                const uint32_t slot = slots + part_index * columns::ask_bytes;
                if (!lanes::all_packed(nonce, *lanes::shared_doubleword(slot), 1)) {
                    whole = false;
                    while (outstanding() > kInFlight) {
                    }
                    // (a core's signal page: from its store's start)
                    lanes::read(
                        source_noc[part_index * cols + c] + lanes::Signal::packed - kHome, slot, columns::ask_bytes);
                }
            }
            if (whole) {
                notes[c] = static_cast<uint16_t>(noted);
                to_ask &= ~(1u << c);
            }
        }
        // Every column whose note is set (a load brings four columns' notes): the thread's reads of it.
        uint64_t seen = 0;
        for (uint32_t c = 0; (to_read >> c) != 0; ++c) {
            if (c % kLoadNotes == 0) {
                seen = note_loads[c / kLoadNotes];
            }
            if (((to_read >> c) & 1) == 0 ||
                ((seen >> (c % kLoadNotes * 8 * lanes::packed_field_bytes)) & lanes::packed_field_mask) != noted) {
                continue;
            }
            while (outstanding() > kInFlight) {
            }
            for (uint32_t n = first_read[c]; n < first_read[c + 1]; ++n) {
                const Read& read = table[n];
                lanes::read(
                    source_noc[((read.from >> kOffsetBits) & 1) * cols + c] + (read.from & ((1u << kOffsetBits) - 1)),
                    read.to,
                    read.from >> kBytesShift);
            }
            to_read &= ~(1u << c);
        }
    }
    while (outstanding() != 0) {
    }
    lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer
}
