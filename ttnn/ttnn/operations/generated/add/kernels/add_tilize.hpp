// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, regime row_major_tilize (a row-major operand beside a tile one; or two row-major
// operands, or one beside a number, with a row-major result; add_program_artifacts.py, _tilize_artifacts):
// what the readers and the writer share.
//
// The unit is a chunk of one tile-row of the result, cw tiles wide (cw divides Wt):
//     unit u = g * chunks + c: tile-row g (image g / Ht, row g % Ht of it), chunk c (tiles c*cw .. c*cw + cw - 1)
// Units go to NEOs in rounds of C: round q gives unit q*C + t to NEO t, and the call's last unit again where the
// last round runs out (padding: the NEO recomputes it, the writer stores it again).
//
// - A tile ring (the tile operand's, cb_out_tiles) carries tile j of round q's NEO t as entry (q*cw + j)*C + t
//   (STRIDED: NEO t's slice holds its units' tiles in order). Hart `first` of `step` takes NEOs first, first+step, ...
//   of each j, so its k-th entry is entry first + k*step of the ring, as the ring deals them.
// - The row-major ring (cb_X_rows) carries one entry per unit: the unit's 32 rows of cw*32 elements, row-major, the
//   block compute_kernel_lib::tilize turns into the unit's cw tiles (a column operand: 32 x 32, one tile).
// - A row-major result (both operands row-major, or one beside a number) leaves the NEO as one entry
//   of cb_out_rows per unit, the unit's sum untilized: 32 rows of cw*32 elements, which write_rows scatters to the
//   result's pages.

#pragma once

#include <cstdint>

#include "add_shard.hpp"  // noc_l1

namespace add_tilize {

constexpr uint32_t TILE = 32;

struct Units {
    uint32_t count;   // units of the call
    uint32_t chunks;  // units per tile-row (Wt / cw)
    uint32_t cw;      // tiles per unit
    uint32_t Ht;      // tile-rows per image
    uint32_t Wt;      // tiles per row

    // the unit of NEO t in round q (the last unit again past the end)
    uint32_t of(uint32_t q, uint32_t C, uint32_t t) const {
        const uint32_t u = q * C + t;
        return u < count ? u : count - 1;
    }
    // the tile page of the unit's first tile in the result's (and the tile operand's) page order
    uint32_t first_page(uint32_t u) const { return (u / chunks) * Wt + (u % chunks) * cw; }
};

// Calls f(page) for this hart's entries of a tile ring over the cluster's rounds, in ring order.
template <class F>
inline void for_each_tile(
    const Units& units, uint32_t start_round, uint32_t num_rounds, uint32_t C, uint32_t first, uint32_t step, F&& f) {
    for (uint32_t q = start_round; q < start_round + num_rounds; ++q) {
        for (uint32_t j = 0; j < units.cw; ++j) {
            for (uint32_t t = first; t < C; t += step) {
                f(units.first_page(units.of(q, C, t)) + j);
            }
        }
    }
}

// A row-major tensor (an operand, or the result): H rows per image and W elements per row of the
// result (the unit's valid rows and columns), page_elems elements per page (a row, or a shard's piece of one),
// elem_bytes bytes per element; Hx rows per image and Wx elements per row of the tensor itself. An operand of the
// result's H and W is gathered as it is; one with Hx == 1 beside a taller result broadcasts its row (every row of the
// unit reads the same row: the broadcast is the address); one with Wx == 1 beside a wider result is a column operand
// (COL: its entry is one tile wide, element 0 of each row, which the NEO adds with a column broadcast). Its image
// for result image i is walk.operand_image(i) (add_broadcast.hpp: the leading-dim broadcast is the address too).
struct RowGeometry {
    uint32_t H;
    uint32_t W;
    uint32_t page_elems;
    uint32_t elem_bytes;
    uint32_t Hx;
    uint32_t Wx;
};

// Where a unit's rows are in a row-major tensor: the first row's first piece (page, byte offset in it), the bytes of
// the unit's columns in a row, and the pages from one row to the next (0: a broadcast row).
struct RowSpan {
    uint32_t rows;       // valid rows of the unit (the last tile-row of an image has fewer)
    uint32_t row_page;   // page of the first row's first piece
    uint32_t off0;       // byte offset of the unit's first column in that page
    uint32_t span;       // bytes of the unit's columns in one row
    uint32_t row_step;   // pages from one row to the next
    bool padded;         // the entry has padding (rows past H, columns past W)
};

template <bool col>
inline RowSpan row_span(const Units& units, const RowGeometry& geo, uint32_t u, uint32_t x_img) {
    const uint32_t unit_elems = units.cw * TILE;
    const uint32_t pages_per_row = (geo.Wx + geo.page_elems - 1) / geo.page_elems;
    const uint32_t g = u / units.chunks;
    const uint32_t h = g % units.Ht;
    RowSpan s{};
    s.rows = geo.H - h * TILE < TILE ? geo.H - h * TILE : TILE;
    const uint32_t xrow0 = geo.Hx == 1 ? 0u : h * TILE;  // a broadcast row: row 0 of the operand's image
    s.row_step = geo.Hx == 1 ? 0u : pages_per_row;
    if constexpr (col) {
        // element 0 of each row (its first page)
        s.row_page = (x_img * geo.Hx + xrow0) * pages_per_row;
        s.off0 = 0;
        s.span = geo.elem_bytes;
        s.padded = false;  // only column 0 of the tile is read (BroadcastDim Col)
    } else {
        // The unit's pieces of a row are the same in every row (the columns e0 .. e1): the first piece's page k0 and
        // offset off0 are found once per unit, and the row loop only adds (no division per row: the gather is bound by
        // its per-read issue cost).
        const uint32_t e0 = (u % units.chunks) * unit_elems;
        const uint32_t e1 = geo.W - e0 < unit_elems ? geo.W : e0 + unit_elems;
        const uint32_t k0 = e0 / geo.page_elems;
        s.row_page = (x_img * geo.Hx + xrow0) * pages_per_row + k0;
        s.off0 = (e0 - k0 * geo.page_elems) * geo.elem_bytes;
        s.span = (e1 - e0) * geo.elem_bytes;
        s.padded = s.rows < TILE || e1 - e0 < unit_elems;
    }
    return s;
}

// Bank runs (direct mode, every tensor interleaved alike with unpadded row pages, no broadcast): with
// banks > 0 a unit is 32 consecutive pages of one bank, which lie back to back there (page k + banks * i is at
// i * page_bytes of bank k), so one transfer moves them. Unit u is chunk u % chunks of bank u / chunks (Units::chunks:
// ceil(ceil(pages / banks) / 32)); the add is elementwise, so which rows share a unit is free. Kept out of Units:
// two more fields there slow the tile-row paths, so only direct mode reads them.
struct BankRuns {
    uint32_t banks;  // 0: tile-row units
    uint32_t pages;  // the tensor's pages (rows)
};

// A bank-run unit (BankRuns::banks > 0): its valid rows (0 .. 32: a bank's last chunk is short, and one past its run
// is empty), its first page, and all of its rows as one span of consecutive bytes from that page: rows * page_bytes
// (the pages are packed in the bank and in the block alike; a block row of cw*32 elements is longer where W is not a
// multiple of 32, and the block's tail past the rows is padding).
inline RowSpan bank_span(const Units& units, const BankRuns& br, uint32_t u, uint32_t page_bytes) {
    const uint32_t k = u / units.chunks;
    const uint32_t first = (u % units.chunks) * TILE;  // the chunk's first row in the bank's run
    const uint32_t run = br.pages > k ? (br.pages - k + br.banks - 1) / br.banks : 0u;
    RowSpan s{};
    s.rows = run > first ? (run - first < TILE ? run - first : TILE) : 0u;
    s.row_page = k + br.banks * first;
    s.off0 = 0;
    s.span = s.rows * page_bytes;
    s.row_step = 0;
    s.padded = s.rows < TILE;
    return s;
}

// Calls f(local byte offset in the block, page, byte offset in the page, bytes) for the unit's parts: a bank-run
// unit's rows as one part (its offsets run past the first page into the bank's next ones), else each piece of each
// row (for_each_piece).
template <class F>
inline void for_each_part(const BankRuns& br, const RowSpan& s, uint32_t page_bytes, uint32_t row_bytes, F&& f) {
    if (br.banks) {
        if (s.span) {
            f(0u, s.row_page, 0u, s.span);
        }
        return;
    }
    for_each_piece(s, page_bytes, row_bytes, f);
}

// Where a byte of a unit's block (32 rows x row_bytes, row-major) lies in L1. Tilize mode: one ring entry holds the
// whole block (`tile_bytes` = 0: no split). Direct mode (ADD_ROWS_DIRECT: two row-major operands, or one
// beside a number, no column operand): the block is cut into pseudo-tiles of tile_bytes consecutive bytes, one ring
// entry each, and the NEO adds them as tiles. The add is elementwise and a tile's unpack and pack keep each element's
// place, so the sum of two pseudo-tiles is the pseudo-tile of the sums: no tilize and no untilize. A NEO's entries of a
// STRIDED ring are C slots apart (slot k of this NEO's reservation at base + k * stride, stride = C * tile_bytes; the
// ring holds a whole number of units per NEO, so a reservation of a unit never wraps).
struct Slots {
    uint32_t base;
    uint32_t tile_bytes;  // 0: one entry per unit; else a power of two
    uint32_t stride;
    uint32_t part_mask;   // a part ends where (at & part_mask) wraps: a pseudo-tile, or a run of back-to-back ones

    // `quantum` entries per piece (a power of two where a unit has more than one piece): parts are cut at pseudo-tiles
    // where a NEO's entries are C apart, at pieces where they are back to back (C = 1), not at all for one piece then.
    // No division: the gather issues a part per row, and a division per row piece would slow every one of them.
    static Slots of(uint32_t base, uint32_t tile_bytes, uint32_t stride, uint32_t quantum, uint32_t pieces) {
        uint32_t part_mask = tile_bytes - 1;
        if (tile_bytes && stride == tile_bytes) {
            part_mask = pieces == 1 ? 0xFFFFFFFFu : (tile_bytes * quantum) - 1;
        }
        return Slots{base, tile_bytes, stride, part_mask};
    }

    // Calls f(L1 address, bytes, pseudo-tile) for the parts of [at, at + n) of the block (tilize mode: one part,
    // pseudo-tile 0).
    template <class F>
    void split(uint32_t at, uint32_t n, F&& f) const {
        if (tile_bytes == 0) {
            f(base + at, n, 0u);
            return;
        }
        const uint32_t tile_shift = __builtin_ctz(tile_bytes);
        while (n > 0) {
            const uint32_t k = at >> tile_shift;
            const uint32_t left = part_mask - (at & part_mask) + 1;  // 0: no cut (one piece, back to back)
            const uint32_t m = left != 0 && left < n ? left : n;
            f(base + k * stride + (at & (tile_bytes - 1)), m, k);
            at += m;
            n -= m;
        }
    }
};

// The handshake quantum of a unit: a unit's entries move between a DM hart and its NEO in pieces of
// `push` entries, piece p's transfers tagged with user transaction id p % PIECE_TRIDS, at most PIECE_TRIDS pieces in
// flight. The block is row-major and a piece is a run of consecutive bytes of it, so the row walk meets the pieces in
// order: a piece is posted (reader) or retired (writer) as soon as its transfers are done, and the NEO adds piece p
// while the hart still moves piece p + 1. One piece per unit (push = the unit's entries) is the whole unit at once,
// on trid 0. Only where the hart serves one NEO (its threads = C): a DM side of a STRIDED ring
// with several NEOs steps to the next NEO's counter at every push_back / pop_front, so a part of a unit cannot be
// posted there.
constexpr uint32_t PIECE_TRIDS = 8;  // the user transaction ids, 0 .. 7 (DataflowBuffer.md: [8, 31] are the rings')
constexpr uint32_t PIECE_TRID_MASK = PIECE_TRIDS - 1;

// push: a power of two (the host's tilize_push_for), else the whole unit
inline uint32_t piece_quantum(uint32_t push, uint32_t entries, uint32_t C, uint32_t step) {
    return step == C && push > 0 && (push & (push - 1)) == 0 && push < entries && entries % push == 0 ? push : entries;
}

// Calls f(local byte offset of the piece in the entry row, page, byte offset in the page, bytes) for each piece of
// each of the span's rows, row r of the entry at r * row_bytes.
template <class F>
inline void for_each_piece(const RowSpan& s, uint32_t page_bytes, uint32_t row_bytes, F&& f) {
    uint32_t row_page = s.row_page;
    for (uint32_t rr = 0, at = 0; rr < s.rows; ++rr, at += row_bytes, row_page += s.row_step) {
        uint32_t page = row_page, off = s.off0;
        for (uint32_t done = 0; done < s.span; ++page, off = 0) {
            const uint32_t n = page_bytes - off < s.span - done ? page_bytes - off : s.span - done;
            f(at + done, page, off, n);
            done += n;
        }
    }
}

// The producer end of a row-major operand's ring (explicit sync, every transfer tagged with the user transaction id 0):
// for each of this hart's units, the unit's block of 32 rows x cw*32 elements (a column operand: 32 x 32, element 0 of
// each row) gathered from the operand's pages: in tilize mode one entry of cb_X_rows (a full entry with padding, rows
// past H or columns past W, zeroed first, so the tile padding the tilize produces holds 0); in direct mode cw
// pseudo-tile entries of cb_X_tiles (tile_bytes > 0; padding is never written back, so it is left as it is). A row is
// ceil(Wx / page_elems) pages, page k of row s being page s * pages_per_row + k of the accessor; each piece is read at
// its byte offset, straight to its place (the NoC of this part needs no alignment). `walk` maps the result's image to
// the operand's (add_broadcast::ImageWalk).
template <bool col, bool direct, class Ring, class Acc, class Walk>
inline void read_rows(
    const Noc& noc,
    Ring& ring,
    const Acc& acc,
    const Units& units,
    const RowGeometry& geo,
    const Walk& walk,
    uint32_t start_round,
    uint32_t num_rounds,
    uint32_t C,
    uint32_t first,
    uint32_t step,
    uint32_t tile_bytes = 0,
    uint32_t push = 0,
    BankRuns br = {0, 0}) {
    const uint32_t row_bytes = (col ? TILE : units.cw * TILE) * geo.elem_bytes;
    const uint32_t page_bytes = geo.page_elems * geo.elem_bytes;
    const uint32_t entries = tile_bytes ? units.cw : 1u;
    const uint32_t quantum = piece_quantum(push, entries, C, step);  // entries per push (piece)
    if constexpr (!direct) {
        // tilize mode: the whole unit in one entry, every read on the constant id 0, compiled
        // apart from direct mode's pieces and bank runs below, whose code in the same loop slows this path
        for (uint32_t q = start_round; q < start_round + num_rounds; ++q) {
            for (uint32_t t = first; t < C; t += step) {
                const uint32_t u = units.of(q, C, t);
                const RowSpan s = row_span<col>(units, geo, u, walk.operand_image(u / units.chunks / units.Ht));
                ring.reserve_back(entries);
                if (s.padded && tile_bytes == 0) {
                    noc.async_write_zeros(ring, TILE * row_bytes);
                    noc.write_zeros_l1_barrier();
                }
                const Slots slots = Slots::of(add_shard::noc_l1(ring.get_write_ptr()), tile_bytes, C * tile_bytes, 1, 1);
                for_each_piece(s, page_bytes, row_bytes, [&](uint32_t at, uint32_t page, uint32_t off, uint32_t n) {
                    slots.split(at, n, [&](uint32_t dst, uint32_t m, uint32_t) {
                        noc.async_read<NocOptions::TXN_ID>(
                            acc, CoreLocalMem<uint32_t>(dst), m, {.page_id = page, .offset_bytes = off}, {}, {.trid = 0});
                        off += m;
                    });
                });
                noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 0});
                ring.push_back(entries);
            }
        }
        return;
    }
    const uint32_t pieces = entries / quantum;
    const uint32_t piece_shift = pieces == 1 ? 31u : __builtin_ctz(quantum);  // pseudo-tile -> piece (k < 2^31)
    for (uint32_t q = start_round; q < start_round + num_rounds; ++q) {
        for (uint32_t t = first; t < C; t += step) {
            const uint32_t u = units.of(q, C, t);
            const RowSpan s = br.banks
                                  ? bank_span(units, br, u, page_bytes)
                                  : row_span<col>(units, geo, u, walk.operand_image(u / units.chunks / units.Ht));
            ring.reserve_back(entries);  // the whole unit: its slots' addresses, posted a piece at a time
            if (s.padded && tile_bytes == 0) {
                noc.async_write_zeros(ring, TILE * row_bytes);
                noc.write_zeros_l1_barrier();
            }
            uint32_t posted = 0;
            auto post_to = [&](uint32_t end) {  // pieces posted .. end - 1, in order
                for (; posted < end; ++posted) {
                    noc.async_read_barrier<NocOptions::TXN_ID>({.trid = posted & PIECE_TRID_MASK});
                    ring.push_back(quantum);
                }
            };
            const Slots slots =
                Slots::of(add_shard::noc_l1(ring.get_write_ptr()), tile_bytes, C * tile_bytes, quantum, pieces);
            for_each_part(br, s, page_bytes, row_bytes, [&](uint32_t at, uint32_t page, uint32_t off, uint32_t n) {
                slots.split(at, n, [&](uint32_t dst, uint32_t m, uint32_t k) {
                    const uint32_t p = k >> piece_shift;
                    if (p >= posted + PIECE_TRIDS) {
                        post_to(p + 1 - PIECE_TRIDS);  // its transaction id is free again
                    }
                    noc.async_read<NocOptions::TXN_ID>(
                        acc,
                        CoreLocalMem<uint32_t>(dst),
                        m,
                        {.page_id = page, .offset_bytes = off},
                        {},
                        {.trid = p & PIECE_TRID_MASK});
                    off += m;
                });
            });
            post_to(pieces);
        }
    }
}

// The consumer end of a row-major result's ring (explicit sync, every transfer tagged with the user
// transaction id 0): for each of this hart's units, in the order the NEOs produce them, the block's valid rows and
// columns written to the result's pages (a row, or a shard's piece of one) at their byte offsets; padding is never
// written. Tilize mode: one cb_out_rows entry per unit, the sum untilized by the NEO. Direct mode (tile_bytes > 0): cw
// pseudo-tile entries of cb_out_tiles. One barrier per piece (the whole unit, or `push` entries: piece_quantum), then
// its entries are retired. A padded round's repeated
// unit is written again (the same values).
template <class Ring, class Acc>
inline void write_rows(
    const Noc& noc,
    Ring& ring,
    const Acc& acc,
    const Units& units,
    const RowGeometry& geo,
    uint32_t start_round,
    uint32_t num_rounds,
    uint32_t C,
    uint32_t first,
    uint32_t step,
    uint32_t tile_bytes = 0,
    uint32_t push = 0,
    BankRuns br = {0, 0}) {
    const uint32_t row_bytes = units.cw * TILE * geo.elem_bytes;
    const uint32_t page_bytes = geo.page_elems * geo.elem_bytes;
    const uint32_t entries = tile_bytes ? units.cw : 1u;
    const uint32_t quantum = piece_quantum(push, entries, C, step);  // entries per pop (piece)
    const uint32_t pieces = entries / quantum;
    const uint32_t piece_shift = pieces == 1 ? 31u : __builtin_ctz(quantum);
    for (uint32_t q = start_round; q < start_round + num_rounds; ++q) {
        for (uint32_t t = first; t < C; t += step) {
            const uint32_t u = units.of(q, C, t);
            const RowSpan s = br.banks ? bank_span(units, br, u, page_bytes)
                                       : row_span<false>(units, geo, u, u / units.chunks / units.Ht);
            uint32_t ready = 0, retired = 0;  // pieces waited for, pieces popped
            auto wait_to = [&](uint32_t end) {  // pieces .. end - 1 packed by the NEO
                if (ready < end) {
                    ring.wait_front((end - retired) * quantum);
                    ready = end;
                }
            };
            auto retire_to = [&](uint32_t end) {  // pieces retired .. end - 1 written: their slots back to the NEO
                for (; retired < end; ++retired) {
                    noc.async_write_barrier<NocOptions::TXN_ID>({.trid = retired & PIECE_TRID_MASK});
                    ring.pop_front(quantum);
                }
            };
            wait_to(1);
            const Slots slots =
                Slots::of(add_shard::noc_l1(ring.get_read_ptr()), tile_bytes, C * tile_bytes, quantum, pieces);
            for_each_part(br, s, page_bytes, row_bytes, [&](uint32_t at, uint32_t page, uint32_t off, uint32_t n) {
                slots.split(at, n, [&](uint32_t src, uint32_t m, uint32_t k) {
                    const uint32_t p = k >> piece_shift;
                    if (p >= retired + PIECE_TRIDS) {
                        retire_to(p + 1 - PIECE_TRIDS);  // its transaction id is free again
                    }
                    wait_to(p + 1);
                    noc.async_write<NocOptions::TXN_ID>(
                        CoreLocalMem<uint32_t>(src),
                        acc,
                        m,
                        {},
                        {.page_id = page, .offset_bytes = off},
                        {.trid = p & PIECE_TRID_MASK});
                    off += m;
                });
            });
            wait_to(pieces);  // pieces with no valid rows (the last tile-row of an image) are retired too
            retire_to(pieces);
        }
    }
}

}  // namespace add_tilize
