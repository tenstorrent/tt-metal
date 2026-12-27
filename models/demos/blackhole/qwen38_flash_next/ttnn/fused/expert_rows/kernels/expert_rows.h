// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows: the MoE half of up to 16 rows as one program per chip.  Roles (logical coordinates):
// - rectangle (0..9, 0..7), core i = 10 y + x.  Router helper (x < 8; h = 8 y + x): the hidden's K quarter h / 16 times
//   router column h % 16.  Then every core: units of an expert guessed before the router's result is known, and a share
//   of the work units (expert of the rows' union less the guessed ones, intermediate tile column j of 5).  A unit: gate
//   column j and up column j, h_j = silu(x Wg_j) * (x Wu_j) * w_row, and h_j times row j of Wd for all 80 output
//   columns; its summed partial tiles go once to the reducers.  Reducer: output column i = the sum of every sender's
//   tile i.
// - scan cores 0..15.  Core c sums the K quarters of router column c (32 experts) and hands every row's 32 logits to
// the
//   row's core; core r < rows takes row r's top 10 of the 512.  Core 0 leads: the union, the rows' softmax, the record.
// - shared cores (0..4, 8): shared expert intermediate column j with its own sigmoid gate, as one more sender each.
// Buffers other cores write into (declared first, so they have one L1 address on every core): CB_LAND, CB_KSUM, CB_ROW,
// CB_TOP, CB_SHIFT, CB_REC.  No core writes into another before that core has started the program (the started counts).
#pragma once
#include <cstdint>

constexpr uint32_t CB_LAND = 0, CB_KSUM = 1, CB_ROW = 2, CB_TOP = 3, CB_SHIFT = 4, CB_REC = 5;
constexpr uint32_t CB_X = 6, CB_W = 7, CB_WD = 8, CB_GU = 9, CB_SCORE = 10, CB_H = 11, CB_PART = 12, CB_DONE = 13;
constexpr uint32_t CB_RW = 14, CB_RP = 15, CB_OUT = 16, CB_CTL = 17, CB_LOG = 18;
constexpr uint32_t CB_WTS = 22, CB_SCRATCH = 23, CB_WS = 24, CB_WDS = 25, CB_SIG = 26;
constexpr uint32_t CB_GUESS = 27;
constexpr uint32_t SEM_PARTIALS = 0, SEM_OPEN = 1, SEM_GO = 2, SEM_LOGITS = 3, SEM_ROWS = 4, SEM_ROUTE = 5;
constexpr uint32_t SEM_SHARED = 7, SEM_HALF = 8, SEM_REST = 9;
constexpr uint32_t SEM_GUESS = 10;                 // local: the guess core's expert + 1
constexpr uint32_t SEM_LANDED = 11;                // local: the gate/up chunks in L1
constexpr uint32_t SEM_AHEAD = 12, SEM_STOP = 13;  // a core that reads ahead may start / must not go on (EXPERT_AHEAD)
constexpr uint32_t SEM_READ = 14;                  // the leader: rectangle cores whose units are all in L1

constexpr uint32_t RECT_X = 10, RECT_CORES = 80, SCAN_CORES = 16, SHARED_CORES = 5, TOP_K = 10, K_QUARTERS = 4;
constexpr uint32_t OUT_TILES = 80, K_TILES = 80, RUN_TILES = 20, GU_ROWS = 5, INTER_TILES = 5, BANKS = 8;
constexpr uint32_t DOWN_STREAM = EXPERT_DOWN_STREAM;        // tiles of a shared core's down buffer
constexpr uint32_t SHARED_COLUMNS = EXPERT_SHARED_COLUMNS;  // of its gate, up and scalar columns, the ones in L1
// a unit's gate/up chunk: the four K quarters of its gate column, then of its up column
constexpr uint32_t GU_CHUNK = 2 * K_TILES, GU_DEPTH = EXPERT_DEPTH;
// the columns of one expert that a core multiplies at once
constexpr uint32_t PIECE = EXPERT_PIECE;
// a down chunk: 16 output columns, tile (b, s) = column 8 (2 c + s) + b, PIECE pages each, the first `width` of them
// the K tiles of the columns the core has of the expert; a core's part of one expert fills the buffer once
constexpr uint32_t DOWN_CHUNKS = 5, DOWN_PAIR = 2, DOWN_COLUMNS = BANKS * DOWN_PAIR;
constexpr uint32_t DOWN_CHUNK = DOWN_COLUMNS * PIECE;
// The rows' tiles are EXPERT_TILE_ROWS x 32 (16, 8 for up to 8 rows, or 4 for up to 4 staged ones: the rows of face 0,
// then of face 1): less to unpack, less L1 and less to land than 32-row tiles.
#ifndef EXPERT_TILE_ROWS
#define EXPERT_TILE_ROWS 16
#endif
constexpr uint32_t TILE_ROWS = EXPERT_TILE_ROWS;
constexpr uint32_t TILE_BF4 = 576, TILE_BF8 = 1088, TILE_BF16 = TILE_ROWS * 64, TILE_FP32 = 4096;
constexpr uint32_t ROW_BF16 = 32, ROW_FP32 = 64;
constexpr uint32_t FACE_BF16 = TILE_ROWS * ROW_BF16;        // face 1 of the rows' tiles
constexpr uint32_t PAGE_FACE_BF16 = 512, FACE_FP32 = 1024;  // face 1 of 32-row tiles
// Define EXPERT_STAGED: the program before this one left the hidden rows (as TILE_ROWS x 32 tiles) and every helper's
// router weights in L1, where CB_X and CB_RW are.
#if defined(EXPERT_STAGED)
constexpr bool staged = true;
#else
constexpr bool staged = false;
#endif
constexpr uint32_t MARK = 0x5E47A11Du;     // the word after a landed tile, written with it
constexpr uint32_t SLOT = TILE_BF16 + 16;  // CB_PART and CB_LAND pages: a tile and its mark
constexpr uint32_t PADDING = 0xF149F2CAu;  // -1e30f: exp 0 in the softmax

// The record, in three multicasts, each ending in its mark (a packet lands in order; a rectangle core clears the marks
// before the leader learns that it runs):
// - every row's experts, the experts to stream and, as the mark, their number + 1;
// - the rows' softmax weights (a row of the leader's CB_WTS tile each);
// - the cores' landing slots: word REC_SLOT + i the active cores before core i, entry RECT_CORES all of them.  The
// units
//   are 5 u + j over the record's union.
constexpr uint32_t REC_IDS = 0, REC_STRIDE = 12, REC_UNION = REC_IDS + 16 * REC_STRIDE, REC_COUNT = REC_UNION + 160;
constexpr uint32_t REC_WEIGHTS = 368, REC_WEIGHT_STRIDE = 16, REC_SLOT = REC_WEIGHTS + 17 * REC_WEIGHT_STRIDE;
constexpr uint32_t REC_SLOTTED = REC_SLOT + RECT_CORES + 1, REC_BYTES = 4096;
constexpr uint32_t rec_weighed(uint32_t rows) { return REC_WEIGHTS + rows * REC_WEIGHT_STRIDE; }
static_assert(REC_WEIGHTS % 16 == 0 && REC_COUNT < REC_WEIGHTS && (REC_SLOTTED + 1) * 4 <= REC_BYTES);

// The guess: the experts the last passes of this layer selected most often, a page the leader rewrites every pass:
// GUESSES ids, then a byte of votes per expert (and predict.h's scale).  Cores read and multiply units of them before
// the router's result is known, when DRAM is otherwise idle: while the router runs, or (LOADED) in the program before
// this one, straight into CB_W and CB_WD (preload.cpp).  The rows' weights for such an expert come with the record like
// any other's: all zero if no row selected it, so a wrong guess costs a read and changes nothing.  Which core holds
// what is the host's table: a rectangle core's runtime args are {entry of the guess, first unit, units (0: none),
// LOADED or not, share before it, share after it}.
constexpr uint32_t GUESSES = EXPERT_GUESSES, GUESS_BYTES = (GUESSES * 4 + 63) / 64 * 64, EXPERTS = 512;
constexpr uint32_t PAGE_BYTES = GUESS_BYTES + EXPERTS;
constexpr uint32_t ARG_ENTRY = 0, ARG_FIRST = 1, ARG_UNITS = 2, ARG_LOADED = 3, ARG_SHARE = 4;
// EXPERT_AHEAD: cores of this program, and idle ones, read the next program's weight (gdn_in/kernels/weight_ahead.h):
// AHEAD_BLOCKS blocks while the router runs, the others from when AHEAD_AFTER cores of the rectangle have read their
// units (the leader says so; earlier it would hold up the other cores' reads) until the output columns are complete: a
// rectangle core's own, or for any other core that of the rectangle core which names it (ARG_PARTNER: present or not,
// NoC x, y).
constexpr uint32_t ARG_AHEAD = 6, ARG_PARTNER = ARG_AHEAD + 3;

// The leader shares out the 5 U units of the union (less the guesses): core i has the units between its two shares of
// SHARES.  The NoC serves the reads of the last rows first and those of row 0 last, so with equal shares the last rows
// end early and DRAM idles behind the others: the host weighs the rows.
constexpr uint32_t SHARES = EXPERT_SHARES, SHARE_BITS = 24, SHARE_PRE = 10, SHARE_ONE = (1u << SHARE_BITS) / SHARES + 1;
constexpr uint32_t unit_at(uint32_t share, uint32_t units) {
    return (share * SHARE_ONE >> SHARE_PRE) * units >> (SHARE_BITS - SHARE_PRE);
}
// The next piece of units [u, last): columns of one expert, at most PIECE.
constexpr uint32_t piece_at(uint32_t u, uint32_t last) {
    const uint32_t room = INTER_TILES - u % INTER_TILES, left = last - u < room ? last - u : room;
    return left < PIECE ? left : PIECE;
}
static_assert(unit_at(SHARES, 5 * 160) == 5 * 160 && unit_at(SHARES, 5) == 5, "every unit has a core");
constexpr uint32_t HOLDS_GUESS = 0x8000;  // in the leader's table of shares: the core has units of a guess

constexpr uint32_t down_column(uint32_t tile) {
    const uint32_t chunk = tile / DOWN_COLUMNS, at = tile % DOWN_COLUMNS;
    return BANKS * (DOWN_PAIR * chunk + at % DOWN_PAIR) + at / DOWN_PAIR;
}

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/bulk_read.h"
#include "../../kernels/settle.h"
#include "../../kernels/started.h"

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
FORCE_INLINE volatile tt_l1_ptr uint32_t* flag(uint32_t semaphore) { return words(get_semaphore(semaphore)); }
// A NoC coordinate table in the common runtime args: core k at args first + 2 k.
FORCE_INLINE uint64_t core_addr(uint32_t first, uint32_t k, uint32_t addr) {
    return get_noc_addr(
        get_common_arg_val<uint32_t>(first + 2 * k), get_common_arg_val<uint32_t>(first + 2 * k + 1), addr);
}
// The stores before it are in L1 before the NoC or another RISC reads them.
FORCE_INLINE void fence() {
    asm volatile("" ::: "memory");
    invalidate_l1_cache();
}
// The GUESSES experts with the highest scores, distinct ones, into `guess`; `holders[s]` experts have score s < bins.
template <uint32_t bins>
FORCE_INLINE void choose(const uint8_t* scores, const uint16_t* holders, uint32_t* guess) {
    uint32_t least = bins - 1, above = 0;  // `above` experts have a higher score than `least`: fewer than GUESSES
    while (above + holders[least] < GUESSES) {
        above += holders[least--];
    }
    uint32_t found = 0, last = GUESSES - above;
    for (uint32_t e = 0; found < GUESSES; ++e) {
        if (scores[e] > least || (scores[e] == least && last != 0 && last--)) {
            guess[found++] = e;
        }
    }
}
constexpr uint32_t bf16_rne(uint32_t bits) { return (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16; }
// Row r of the bf16 tile at `tile` (faces 0 and 1) set to one value.
FORCE_INLINE void fill_row(uint32_t tile, uint32_t r, uint32_t value) {
    const uint32_t pair = (value << 16) | value;
    volatile tt_l1_ptr uint32_t* at = words(tile + r * ROW_BF16);
#pragma GCC unroll 8
    for (uint32_t w = 0; w < ROW_BF16 / 4; ++w) {
        at[w] = pair;
        at[FACE_BF16 / 4 + w] = pair;
    }
}
// Hidden tiles a core has in flight: all the cores read the same tiles, and with all of them in flight the replies
// block each other in the NoC.
constexpr uint32_t HIDDEN_BATCH = 8;
// Rows 0 .. rows - 1 of hidden tiles [first, first + count) at their places in CB_X, starting `rotate` tiles in (the
// cores read the same tiles: each starts elsewhere).
template <typename Hidden>
FORCE_INLINE void read_hidden(
    const Hidden& hidden, uint32_t rows, uint32_t base, uint32_t first, uint32_t count, uint32_t rotate) {
    for (uint32_t k = 0, t = count == 0 ? 0 : rotate % count; k < count; ++k, t = t + 1 == count ? 0 : t + 1) {
        const uint32_t to = base + (first + t) * TILE_BF16;
        if (rows == 16 && TILE_ROWS == 16) {
            noc_async_read(hidden.get_noc_addr(first + t), to, 2 * FACE_BF16);
        } else {
            noc_async_read(hidden.get_noc_addr(first + t), to, rows * ROW_BF16);
            noc_async_read(hidden.get_noc_addr(first + t, PAGE_FACE_BF16), to + FACE_BF16, rows * ROW_BF16);
        }
        if (k % HIDDEN_BATCH == HIDDEN_BATCH - 1) {
            noc_async_read_barrier();
        }
    }
}
#if defined(EXPERT_AHEAD)
#include "../../gdn_in/kernels/weight_ahead.h"
FORCE_INLINE bool ahead_stopped() {
    invalidate_l1_cache();
    return *flag(SEM_STOP) != 0;
}
FORCE_INLINE void stop_ahead() {
    *flag(SEM_STOP) = 1;
    if (get_arg_val<uint32_t>(ARG_PARTNER)) {
        noc_semaphore_inc(
            get_noc_addr(
                get_arg_val<uint32_t>(ARG_PARTNER + 1),
                get_arg_val<uint32_t>(ARG_PARTNER + 2),
                get_semaphore(SEM_STOP)),
            1);
    }
}
// The core's reading, its region (0: none), bank and address at args `first`: what comes beside the router,
// and the rest.  That ends after both flags: they are written into this program's semaphores.
FORCE_INLINE void start_ahead(uint32_t first) {
    if (const uint32_t to = get_arg_val<uint32_t>(first); to != 0) {
        weight_ahead::start(get_arg_val<uint32_t>(first + 1), get_arg_val<uint32_t>(first + 2), to, AHEAD_BLOCKS);
    }
}
FORCE_INLINE void read_ahead(uint32_t first) {
    if (const uint32_t to = get_arg_val<uint32_t>(first); to != 0) {
        noc_semaphore_wait_min(flag(SEM_AHEAD), 1);
        weight_ahead::load(
            get_arg_val<uint32_t>(first + 1), get_arg_val<uint32_t>(first + 2), to, AHEAD_BLOCKS, ahead_stopped);
        noc_semaphore_wait_min(flag(SEM_STOP), 1);
    }
}
#endif
// The mark at `at` once the multicast that ends in it has landed.
FORCE_INLINE uint32_t marked(volatile tt_l1_ptr uint32_t* at) {
    uint32_t mark;
    do {
        invalidate_l1_cache();
        mark = *at;
    } while (mark == 0);
    return mark;
}
// `bytes` at `from` to `addr` on every core of `rects` rectangles, five common args each from `first`: the
// NoC corners and the core count.  Each rectangle is a run of Tensix columns: a multicast must not cross another
// column.
FORCE_INLINE void cast_to(uint32_t first, uint32_t rects, uint32_t from, uint32_t addr, uint32_t bytes) {
    for (uint32_t r = 0; r < rects; ++r, first += 5) {
        const uint32_t x0 = get_common_arg_val<uint32_t>(first), y0 = get_common_arg_val<uint32_t>(first + 1);
        const uint32_t x1 = get_common_arg_val<uint32_t>(first + 2), y1 = get_common_arg_val<uint32_t>(first + 3);
        const uint64_t to = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                                           : get_noc_multicast_addr(x1, y1, x0, y0, addr);
        noc_async_write_barrier();
        noc_async_write_multicast(from, to, bytes, get_common_arg_val<uint32_t>(first + 4));
    }
    noc_async_write_barrier();
}
// The sender of a core's partial tiles, 80 pages of CB_PART in compute's down order: the marks, which compute's packer
// leaves alone, and the reducers' NoC coordinates are ready before the tiles are.
struct Partials {
    uint32_t reducer[OUT_TILES];

    FORCE_INLINE void prepare(uint32_t rect_first) {
        const uint32_t part = get_write_ptr(CB_PART);
        for (uint32_t t = 0; t < OUT_TILES; ++t) {
            words(part + t * SLOT + TILE_BF16)[0] = MARK;
            reducer[t] = core_addr(rect_first, down_column(t), 0) >> NOC_ADDR_COORD_SHIFT;
        }
        settle(part + (OUT_TILES - 1) * SLOT + TILE_BF16);
    }
    // Tiles [t, t + count) to the reducers' landing slot at `to`, starting `rotate` in.
    FORCE_INLINE void send(uint32_t part, uint32_t t, uint32_t count, uint32_t rotate, uint32_t to) const {
        noc_async_write_one_packet_set_state(static_cast<uint64_t>(reducer[t]) << NOC_ADDR_COORD_SHIFT | to, SLOT);
        for (uint32_t k = 0, at = t + rotate; k < count; ++k, at = at + 1 == t + count ? t : at + 1) {
            while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            }
            NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, reducer[at]);
            noc_async_write_one_packet_with_state(part + at * SLOT, to);
        }
    }
};
// The 80 partial tiles at `part` (compute's down order), each with its mark, to the reducers' landing slot `slot`.
FORCE_INLINE void send_partials(uint32_t part, uint32_t land, uint32_t slot, uint32_t rect_first, uint32_t start) {
    for (uint32_t t = 0; t < OUT_TILES; ++t) {
        words(part + t * SLOT + TILE_BF16)[0] = MARK;
    }
    settle(part + (OUT_TILES - 1) * SLOT + TILE_BF16);
    for (uint32_t k = 0; k < OUT_TILES; ++k) {
        const uint32_t t = start + k < OUT_TILES ? start + k : start + k - OUT_TILES;
        noc_async_write(part + t * SLOT, core_addr(rect_first, down_column(t), land + slot * SLOT), SLOT);
    }
    noc_async_write_barrier();
}

// Unit j's gate/up chunk of an expert to `to`, not awaited (or every `at_once` of its eight reads); the cores start at
// different banks.
template <uint32_t bank_rows, uint32_t at_once = 0>
FORCE_INLINE void read_gate_up(uint32_t weights, uint32_t expert, uint32_t j, uint32_t to, uint32_t core) {
    constexpr uint32_t run_bytes = RUN_TILES * TILE_BF4;
    for (uint32_t i = 0; i < 2 * K_QUARTERS; ++i) {
        // piece q = 4 column + quarter sits in bank q % 8, bank row q / 8
        const uint32_t run = (i + core) % (2 * K_QUARTERS), column = run / K_QUARTERS * INTER_TILES + j;
        const uint32_t q = K_QUARTERS * column + run % K_QUARTERS;
        bulk_read(
            get_noc_addr_from_bank_id<true>(q % BANKS, weights + (expert * bank_rows + q / BANKS) * run_bytes),
            to + run * run_bytes,
            run_bytes);
        if constexpr (at_once != 0) {
            if (i % at_once == at_once - 1) {
                noc_async_read_barrier();
            }
        }
    }
}
// K tiles j0 .. j0 + width - 1 of the expert's down columns of chunk c, at their places in the buffer at `base`.
FORCE_INLINE void read_down(uint32_t weights, uint32_t expert, uint32_t j0, uint32_t width, uint32_t c, uint32_t base) {
    constexpr uint32_t bank_rows = DOWN_CHUNKS * DOWN_PAIR;  // the split weight layout of eight banks
    for (uint32_t at = 0; at < DOWN_COLUMNS; ++at) {
        const uint32_t m = down_column(c * DOWN_COLUMNS + at);
        bulk_read(
            get_noc_addr_from_bank_id<true>(
                m % BANKS, weights + ((expert * bank_rows + m / BANKS) * INTER_TILES + j0) * TILE_BF4),
            base + (c * DOWN_CHUNK + at * PIECE) * TILE_BF4,
            width * TILE_BF4);
    }
}
#endif
