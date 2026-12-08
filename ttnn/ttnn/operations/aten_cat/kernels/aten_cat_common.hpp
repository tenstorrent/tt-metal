// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cat kernel pieces shared by the reader and the writer (one source for both):
//   - the common-runtime-arg layout of the output geometry and of the per-input tables;
//   - the output-padding mask: MaskWalker, zero_tile_noc (whole face rows, NoC), fill_tile_partial_cols (RISC);
//   - assemble's walker over output pages and its per-tile contribution visitor (AssembleWalker), and the direct
//     sub-tile read (rows_congruent, read_tile_rows) — op_design.md perf lamps "Direct sub-tile reads",
//     "Masked-tile reads" and "Assembly placement" (the writer zeroes padding and reads part of the contributions).
//
// A tile is four 16x16 faces (face 0: rows 0-15 cols 0-15, face 1: rows 0-15 cols 16-31, face 2: rows 16-31
// cols 0-15, face 3: rows 16-31 cols 16-31), each a run of 16 face rows of 16 elements; tile row r is face row r % 16
// of faces 2·(r / 16) and 2·(r / 16) + 1. An output tile's padding is rows >= valid_rows, and cols >= valid_cols of
// rows < valid_rows (disjoint byte ranges).
//
// Raw dataflow API for the reads (noc_async_read at a byte offset into a source page): there is no kernel-library
// helper for a sub-tile DRAM -> L1 read at an offset; Noc::async_write_zeros and dataflow_kernel_lib::fill_l1_range are
// the kernel-library primitives for the mask.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: PERMANENT stage zones (Perf 1)

namespace aten_cat {

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;

// Perf ablation hooks (/perf-measure "Ablation profiling", Perf 1): ATEN_CAT_ABLATE, a define the host sets only when
// the environment variable of the same name is set (perf runs), stubs a stage's payload — its NoC transfers or RISC
// stores — while every loop, walker, accessor, CB handshake and barrier still runs. The default 0 keeps every payload.
// Output is wrong by design under any bit; peel bits cumulatively (stages overlap).
#ifndef ATEN_CAT_ABLATE
#define ATEN_CAT_ABLATE 0
#endif
constexpr uint32_t ABLATE_MASK = 1;        // padding zeros: NoC write_zeros and RISC partial-column fills
constexpr uint32_t ABLATE_SHIFT_RISC = 2;  // assemble_w RISC element copies
constexpr uint32_t ABLATE_SHIFT_NOC = 4;   // assemble L1 -> L1 NoC self-read copies
constexpr uint32_t ABLATE_READS = 8;       // DRAM -> L1 reads (reader and the writer's split reads)
constexpr uint32_t ABLATE_WRITES = 16;     // L1 -> DRAM output writes
constexpr bool keep(uint32_t stage) { return (ATEN_CAT_ABLATE & stage) == 0; }

// Common runtime args of the reader (base 0); the writer's are [out_addr] + the reader's (base 1). There are no
// per-core runtime args: every core derives its record (output-page range, mask coordinate, walker state) from its
// logical index and these (core_assignment, MaskWalker / AssembleWalker / RunWalker ::from_start) — a dispatch
// writes only the multicast common args, never one record per core (perf: trace time per call).
constexpr uint32_t COMMON_ARG_N_INPUTS = 0;
constexpr uint32_t COMMON_ARG_HT = 1;
constexpr uint32_t COMMON_ARG_WT = 2;
constexpr uint32_t COMMON_ARG_VALID_ROWS_LAST = 3;
constexpr uint32_t COMMON_ARG_VALID_COLS_LAST = 4;
constexpr uint32_t COMMON_ARG_GRID_X = 5;       // the core split: core idx = y·grid_x + x (row-wise) ...
constexpr uint32_t COMMON_ARG_BASE_TILES = 6;   // ... holds base_tiles + (idx < extra_tiles) output pages,
constexpr uint32_t COMMON_ARG_EXTRA_TILES = 7;  // starting at idx·base_tiles + min(idx, extra_tiles)
constexpr uint32_t COMMON_ARG_RUN_OUT = 8;      // tile_runs: sum of run_k, then the DRAM bank classes, then the table
// tile_runs, op_design.md perf lamp "Core placement" (DRAM-interleaved output on a device with two DRAM columns).
// Page p sits in bank p mod `banks`. Class h = the banks of one DRAM column (`mask`, `count` of them) and the logical
// worker columns [x0, x0 + cols) just east of it, whose NoC1 writes reach those banks a few hops west. With the
// bank-affine split (CT bank_split, chosen on host when every input page sits in its output page's bank) class h's
// pages go to its own cores: class core idx = y·cols + (x - x0) holds base + (idx < extra) of them, from class page
// idx·base + min(idx, extra), so each core reads and writes only its own column's banks. Otherwise the contiguous
// row-wise split (COMMON_ARG_GRID_X / BASE_TILES / EXTRA_TILES) applies; with CT bank_nocs (parked, measured slower)
// the writer then writes each page on the NoC with the short route to its bank (NoC1 west into its own column, NoC0
// east into the other; dynamic NoC mode).
constexpr uint32_t COMMON_ARG_BANKS = 9;
constexpr uint32_t COMMON_ARG_CLASS = 10;  // (x0, cols, base, extra, mask, count) × MAX_BANK_CLASSES; unused: cols = 0
constexpr uint32_t CLASS_STRIDE = 6;
constexpr uint32_t MAX_BANK_CLASSES = 2;  // DRAM columns (Wormhole and Blackhole: 2); host MAX_BANK_CLASSES
constexpr uint32_t COMMON_ARG_TABLE = COMMON_ARG_CLASS + CLASS_STRIDE * MAX_BANK_CLASSES;
constexpr uint32_t TABLE_STRIDE = 2;                  // (addr_k, run_k) × n_inputs
constexpr uint32_t ASSEMBLE_ARG_OUT_ALONG_TILES = 8;  // assemble: geometry, then (addr_k, along_k, off_k) × n_inputs
constexpr uint32_t ASSEMBLE_ARG_INNER = 9;
constexpr uint32_t ASSEMBLE_ARG_TOTAL_ALONG = 10;
constexpr uint32_t ASSEMBLE_ARG_TABLE = 11;
constexpr uint32_t ASSEMBLE_TABLE_STRIDE = 3;

// This core's contiguous range of output pages [start, start + tiles) (the host's row-wise, balanced ±1 split).
struct CoreAssignment {
    uint32_t start;
    uint32_t tiles;
};

// One hardware divide per (quotient, remainder) pair: the remainder from the quotient (the derivations below sit on
// each kernel's critical-path prologue).
struct DivMod {
    uint32_t q;
    uint32_t r;
};
FORCE_INLINE DivMod divmod(uint32_t x, uint32_t d) {
    const uint32_t q = x / d;
    return DivMod{q, x - q * d};
}

template <uint32_t base>
FORCE_INLINE CoreAssignment core_assignment() {
    const uint32_t idx =
        get_relative_logical_y() * get_common_arg_val<uint32_t>(base + COMMON_ARG_GRID_X) + get_relative_logical_x();
    const uint32_t per = get_common_arg_val<uint32_t>(base + COMMON_ARG_BASE_TILES);
    const uint32_t extra = get_common_arg_val<uint32_t>(base + COMMON_ARG_EXTRA_TILES);
    return CoreAssignment{idx * per + (idx < extra ? idx : extra), per + (idx < extra ? 1u : 0u)};
}

// This core's output pages in order (tile_runs): the contiguous range [page, page + tiles) of the row-wise split, or
// with `split` (the bank-affine split) the core's class pages: runs of consecutive pages in the class's banks, the
// other classes' pages skipped. With `track`, `residue` = page mod banks follows the current page and `near` holds the
// banks of the core's class (needed by the split, and by the writer's NoC choice). The reader's run / mask walkers and
// the writer follow it page by page. Without either it is the plain contiguous range.
template <bool split, bool track>
struct OutPages {
    static_assert(track || !split, "aten_cat: the bank-affine split walks the banks");
    uint32_t page;   // the current output page
    uint32_t tiles;  // pages this core holds
    uint32_t banks;  // track: page p is in bank p mod banks
    uint32_t near;   // track: the banks of the core's class
    uint32_t residue;

    // Move to the core's next page; returns the pages skipped on the way (other classes' banks).
    FORCE_INLINE uint32_t next() {
        if constexpr (!track) {
            ++page;
            return 0;
        } else {
            uint32_t skipped = 0;
            do {
                ++page;
                ++skipped;
                residue = residue + 1 == banks ? 0 : residue + 1;
            } while (split && ((near >> residue) & 1) == 0);
            return skipped - 1;
        }
    }
    FORCE_INLINE bool near_bank() const { return (near >> residue) & 1; }
};

// The core's first output page and page count, from the common args at `base` and its logical index (no per-core
// runtime args).
template <uint32_t base, bool split, bool track>
FORCE_INLINE OutPages<split, track> out_pages() {
    if constexpr (!track) {
        const CoreAssignment a = core_assignment<base>();
        return OutPages<split, track>{a.start, a.tiles, 1, 0, 0};
    } else {
        const uint32_t x = get_relative_logical_x();
        uint32_t c = base + COMMON_ARG_CLASS;
        for (uint32_t h = 0; h + 1 < MAX_BANK_CLASSES; ++h, c += CLASS_STRIDE) {
            const uint32_t x0 = get_common_arg_val<uint32_t>(c);
            if (x >= x0 && x < x0 + get_common_arg_val<uint32_t>(c + 1)) {
                break;
            }
        }  // else the last class (the host's classes cover every grid column)
        const uint32_t banks = get_common_arg_val<uint32_t>(base + COMMON_ARG_BANKS);
        const uint32_t near = get_common_arg_val<uint32_t>(c + 4);
        if constexpr (!split) {
            const CoreAssignment a = core_assignment<base>();
            return OutPages<split, track>{a.start, a.tiles, banks, near, divmod(a.start, banks).r};
        } else {
            const uint32_t x0 = get_common_arg_val<uint32_t>(c);
            const uint32_t cols = get_common_arg_val<uint32_t>(c + 1);
            const uint32_t per = get_common_arg_val<uint32_t>(c + 2);
            const uint32_t extra = get_common_arg_val<uint32_t>(c + 3);
            const uint32_t count = get_common_arg_val<uint32_t>(c + 5);
            const uint32_t idx = get_relative_logical_y() * cols + (x - x0);
            const DivMod first = divmod(idx * per + (idx < extra ? idx : extra), count);  // (bank cycle, class rank)
            uint32_t residue = 0;
            for (uint32_t rank = first.r;; ++residue) {  // the class's rank-th bank
                if ((near >> residue) & 1) {
                    if (rank == 0) {
                        break;
                    }
                    --rank;
                }
            }
            return OutPages<split, track>{
                first.q * banks + residue, per + (idx < extra ? 1u : 0u), banks, near, residue};
        }
    }
}

// Output tile coordinate (ht, wt) of the next page, and the output's valid extent in its last tile row / column.
struct MaskWalker {
    uint32_t ht_count;
    uint32_t wt_count;
    uint32_t valid_rows_last;
    uint32_t valid_cols_last;
    uint32_t ht;
    uint32_t wt;

    // From the common args at `base`, positioned at output page `start` (page p is tile (p / Wt mod Ht, p mod Wt)).
    template <uint32_t base>
    static MaskWalker from_start(uint32_t start) {
        const uint32_t ht_count = get_common_arg_val<uint32_t>(base + COMMON_ARG_HT);
        const uint32_t wt_count = get_common_arg_val<uint32_t>(base + COMMON_ARG_WT);
        const DivMod row = divmod(start, wt_count);  // (page / Wt, page mod Wt)
        return MaskWalker{
            ht_count,
            wt_count,
            get_common_arg_val<uint32_t>(base + COMMON_ARG_VALID_ROWS_LAST),
            get_common_arg_val<uint32_t>(base + COMMON_ARG_VALID_COLS_LAST),
            divmod(row.q, ht_count).r,
            row.r};
    }

    uint32_t valid_rows() const { return ht == ht_count - 1 ? valid_rows_last : TILE_DIM; }
    uint32_t valid_cols() const { return wt == wt_count - 1 ? valid_cols_last : TILE_DIM; }
    void advance() {
        if (++wt == wt_count) {
            wt = 0;
            if (++ht == ht_count) {
                ht = 0;
            }
        }
    }
};

// The whole-face-row part of one tile's padding: rows >= valid_rows of every face, and when valid_cols <= 16 the
// valid rows of faces 1 and 3 (all padding columns). `dst` is any local-L1 endpoint of Noc::async_write_zeros
// (the reader's CircularBuffer, the writer's CoreLocalMem over the slots); tile_offset is relative to its base.
// Returns whether a zero was issued (retired by write_zeros_l1_barrier).
template <uint32_t elem_bytes, typename Dst>
FORCE_INLINE bool zero_tile_noc(
    const Noc& noc, const Dst& dst, uint32_t tile_offset, uint32_t valid_rows, uint32_t valid_cols) {
    constexpr uint32_t face_row_bytes = FACE_DIM * elem_bytes;
    constexpr uint32_t face_bytes = FACE_DIM * face_row_bytes;
    auto zeros = [&](uint32_t offset, uint32_t size) {
        if constexpr (keep(ABLATE_MASK)) {
            noc.async_write_zeros(dst, size, {.offset_bytes = tile_offset + offset});
        }
    };
    if (valid_rows < TILE_DIM) {
        if (valid_rows < FACE_DIM) {
            zeros(valid_rows * face_row_bytes, face_bytes - valid_rows * face_row_bytes);  // face 0 rows vr..15
            // face 1 rows vr..15, then faces 2 and 3 whole: one contiguous range
            zeros(face_bytes + valid_rows * face_row_bytes, 3 * face_bytes - valid_rows * face_row_bytes);
        } else if (valid_rows == FACE_DIM) {
            zeros(2 * face_bytes, 2 * face_bytes);  // faces 2 and 3 whole: one contiguous range, one call
        } else {
            const uint32_t r = valid_rows - FACE_DIM;
            zeros(2 * face_bytes + r * face_row_bytes, face_bytes - r * face_row_bytes);  // face 2 rows r..15
            zeros(3 * face_bytes + r * face_row_bytes, face_bytes - r * face_row_bytes);  // face 3 rows r..15
        }
    }
    if (valid_cols <= FACE_DIM) {
        // faces 1 and 3 hold only padding columns: their valid rows are whole face rows
        const uint32_t top_rows = valid_rows < FACE_DIM ? valid_rows : FACE_DIM;
        const uint32_t bottom_rows = valid_rows > FACE_DIM ? valid_rows - FACE_DIM : 0;
        zeros(face_bytes, top_rows * face_row_bytes);
        if (bottom_rows > 0) {
            zeros(3 * face_bytes, bottom_rows * face_row_bytes);
        }
    }
    return valid_rows < TILE_DIM || valid_cols <= FACE_DIM;
}

// Tile row r starts at byte (r / 16)·2·face_bytes + (r % 16)·face_row_bytes of a tile (face 2·(r / 16), row r % 16).
template <uint32_t elem_bytes>
FORCE_INLINE uint32_t tile_row_offset(uint32_t row) {
    constexpr uint32_t face_row_bytes = FACE_DIM * elem_bytes;
    constexpr uint32_t face_bytes = FACE_DIM * face_row_bytes;
    return (row / FACE_DIM) * 2 * face_bytes + (row % FACE_DIM) * face_row_bytes;
}

// A set of tile rows as a 32-bit mask (bit r = tile row r): rows [0, n), and rows [first, first + n).
FORCE_INLINE uint32_t rows_below(uint32_t n) { return n >= TILE_DIM ? ~0u : (1u << n) - 1; }
FORCE_INLINE uint32_t rows_at(uint32_t first, uint32_t n) { return rows_below(n) << first; }

// The partial-face-row part, for the tile rows in `rows` (each a valid row): cols valid_cols..(face end) of the face
// that holds column valid_cols (faces 0 / 2 when valid_cols < 16, faces 1 / 3 when 16 < valid_cols < 32), by RISC
// stores into the tile at tile_l1. A data write that covers a whole face row (a sub-tile read or a face-row copy, which
// carries the source's own padding columns) must have landed first, so the RISC that wrote a row's data zeroes that
// row (Refinement 5: assemble_h splits a tile's rows between the reader and the writer).
template <uint32_t elem_bytes>
FORCE_INLINE void fill_rows_partial_cols(uint32_t tile_l1, uint32_t rows, uint32_t valid_cols) {
    constexpr uint32_t face_row_bytes = FACE_DIM * elem_bytes;
    constexpr uint32_t face_bytes = FACE_DIM * face_row_bytes;
    if (valid_cols % FACE_DIM == 0 || !keep(ABLATE_MASK)) {  // 16: faces 1 / 3 whole (zero_tile_noc); 32: none
        return;
    }
    const uint32_t face = valid_cols < FACE_DIM ? 0 : face_bytes;  // face 0 / 2 or face 1 / 3
    const uint32_t col_off = (valid_cols % FACE_DIM) * elem_bytes;
    const uint32_t n_bytes = face_row_bytes - col_off;
    for (uint32_t r = 0; rows != 0; ++r, rows >>= 1) {
        if (rows & 1) {
            dataflow_kernel_lib::fill_l1_range<elem_bytes>(
                tile_l1 + tile_row_offset<elem_bytes>(r) + face + col_off, n_bytes, 0);
        }
    }
}

// Every valid row of the tile (rows 0..valid_rows-1): the tile's whole partial-face-row padding.
template <uint32_t elem_bytes>
FORCE_INLINE void fill_tile_partial_cols(uint32_t tile_l1, uint32_t valid_rows, uint32_t valid_cols) {
    fill_rows_partial_cols<elem_bytes>(tile_l1, rows_below(valid_rows), valid_cols);
}

// Walker over assemble's output pages (g·out_along_tiles + t)·inner + j, plus k: the first input that overlaps output
// tile t along dim (inputs are contiguous along dim, so k only moves forward within a group). Along w, inner = 1.
// `base` is the common-arg index of the geometry (reader 0, writer 1).
template <uint32_t base>
struct AssembleWalker {
    uint32_t n_inputs;
    uint32_t out_along_tiles;
    uint32_t inner;
    uint32_t total_along;
    uint32_t g;
    uint32_t k;
    uint32_t t;
    uint32_t j;

    // From the common args, positioned at output page `start` = (g·out_along_tiles + t)·inner + j, with k the first
    // input overlapping output tile t along dim.
    static AssembleWalker from_start(uint32_t start) {
        AssembleWalker w{
            get_common_arg_val<uint32_t>(base + COMMON_ARG_N_INPUTS),
            get_common_arg_val<uint32_t>(base + ASSEMBLE_ARG_OUT_ALONG_TILES),
            get_common_arg_val<uint32_t>(base + ASSEMBLE_ARG_INNER),
            get_common_arg_val<uint32_t>(base + ASSEMBLE_ARG_TOTAL_ALONG),
            0,
            0,
            0,
            0};
        const DivMod group = divmod(start, w.out_along_tiles * w.inner);
        w.g = group.q;
        if (w.inner == 1) {  // along w: no division
            w.t = group.r;
        } else {
            const DivMod tile = divmod(group.r, w.inner);
            w.t = tile.q;
            w.j = tile.r;
        }
        const uint32_t row0 = w.t * TILE_DIM;
        while (off(w.k) + along(w.k) <= row0) {
            ++w.k;
        }
        return w;
    }

    static uint32_t addr(uint32_t kk) {
        return get_common_arg_val<uint32_t>(base + ASSEMBLE_ARG_TABLE + ASSEMBLE_TABLE_STRIDE * kk);
    }
    static uint32_t along(uint32_t kk) {
        return get_common_arg_val<uint32_t>(base + ASSEMBLE_ARG_TABLE + ASSEMBLE_TABLE_STRIDE * kk + 1);
    }
    static uint32_t off(uint32_t kk) {
        return get_common_arg_val<uint32_t>(base + ASSEMBLE_ARG_TABLE + ASSEMBLE_TABLE_STRIDE * kk + 2);
    }

    // Visit the source segments of the current output tile: for each contributing input k (c: its index among the
    // tile's contributions) and each source tile st it touches (<= 2), positions [src_pos, src_pos + n) of source page
    // `page` land at positions [dst_pos, dst_pos + n) of the output tile (rows along h, columns along w):
    // fn(c, k, page, src_pos, dst_pos, n). Every kernel enumerates the same segments in the same order.
    template <typename Fn>
    FORCE_INLINE void for_each_segment(Fn&& fn) const {
        const uint32_t pos0 = t * TILE_DIM;  // positions along dim [pos0, pos_end) of output tile t
        const uint32_t pos_end = pos0 + TILE_DIM < total_along ? pos0 + TILE_DIM : total_along;
        uint32_t c = 0;
        for (uint32_t kk = k; kk < n_inputs; ++kk, ++c) {
            const uint32_t o = off(kk);
            if (o >= pos_end) {
                break;
            }
            const uint32_t a = along(kk);
            const uint32_t lo = pos0 > o ? pos0 : o;
            const uint32_t hi = pos_end < o + a ? pos_end : o + a;
            const uint32_t group_page = g * ((a + TILE_DIM - 1) / TILE_DIM);  // source page (g·in_tiles + st)·inner + j
            uint32_t src = lo - o;
            const uint32_t src_end = hi - o;
            uint32_t dst = lo - pos0;
            while (src < src_end) {
                const uint32_t st = src / TILE_DIM;
                const uint32_t st_end = (st + 1) * TILE_DIM;
                const uint32_t seg_end = src_end < st_end ? src_end : st_end;
                fn(c, kk, (group_page + st) * inner + j, src - st * TILE_DIM, dst, seg_end - src);
                dst += seg_end - src;
                src = seg_end;
            }
        }
    }

    void advance() {
        if (++j == inner) {
            j = 0;
            if (++t == out_along_tiles) {
                t = 0;
                k = 0;
                ++g;
            } else {
                const uint32_t row0 = t * TILE_DIM;
                while (off(k) + along(k) <= row0) {
                    ++k;
                }
            }
        }
    }
};

// assemble_h split of a tile's direct reads between the two data-movement RISCs ("Assembly placement",
// ASSEMBLE_SPLIT_READS): contribution c of an output tile is read by the writer when c is odd, by the reader otherwise.
FORCE_INLINE bool writer_reads_contribution(uint32_t c) { return (c & 1) != 0; }

// Perf 2 (perf_experiments/decode_critical_issue): an odd-numbered contribution that is NOT DRAM-congruent and spans at
// most WRITER_STAGED_ROWS rows — the odd decode step's new row — is staged and copied by the writer too (its NoC1 read
// into its own staging slots, its read barrier, a RISC row copy into the slot) instead of the reader's staged read,
// NoC self-copy and second barrier, which sat on the odd step's critical path while the writer waited. Larger
// non-congruent contributions stay with the reader: a carve-out earned by a measured regression — the same code with
// every such contribution on the writer (WRITER_STAGED_ROWS = 32) took a 15-row chunk appended at an odd position,
// (1,8,47,128) + (1,8,15,128), from 2013 to 2571 ns and (1,32,15,128) x 2 from 2687 to 3748 (zone-free, 2 runs each;
// the RISC copy grows ~42 cycles per bf16 face row while the NoC copy stays one command per face-row run).
constexpr uint32_t WRITER_STAGED_ROWS = 2;
FORCE_INLINE bool writer_stages_contribution(uint32_t c, uint32_t rows) {
    return writer_reads_contribution(c) && rows <= WRITER_STAGED_ROWS;
}

// May tile rows starting at src_row of the source page at src_noc land at dst_row of the L1 tile at dst_l1 by one
// NoC read? DRAM reads need source and destination congruent mod NOC_DRAM_READ_ALIGNMENT_BYTES (64 B on Blackhole; the
// stricter of the DRAM / L1 rules, so it also covers L1 inputs). face_bytes is a multiple of 64, so every segment of
// the row range keeps the congruence of its first row: one check per source tile. Only the low address bits enter, so
// the reader (NoC0) and the writer (NoC1) decide alike.
template <uint32_t elem_bytes>
FORCE_INLINE bool rows_congruent(uint64_t src_noc, uint32_t dst_l1, uint32_t src_row, uint32_t dst_row) {
    const uint32_t src = static_cast<uint32_t>(src_noc) + tile_row_offset<elem_bytes>(src_row);
    const uint32_t dst = dst_l1 + tile_row_offset<elem_bytes>(dst_row);
    return ((src ^ dst) % NOC_DRAM_READ_ALIGNMENT_BYTES) == 0;
}

// Direct sub-tile read: tile rows [src_row, src_row + rows) of the source page at src_noc straight into tile rows
// [dst_row, ...) of the L1 tile at dst_l1, only the bytes that hold valid data — the left face of each row always, the
// right face (columns 16..31) only when right_faces. Segments keep both sides inside one 16-row half (<= 3 per range).
// A whole half on both sides with right_faces is one read (faces 2h and 2h + 1 are contiguous); the whole tile is one
// read. Caller guarantees rows_congruent(); no other in-flight transfer touches these bytes. Issued on the calling
// kernel's NoC (src_noc carries that NoC's coordinates).
template <uint32_t elem_bytes>
FORCE_INLINE void read_tile_rows(
    uint64_t src_noc, uint32_t dst_l1, uint32_t src_row, uint32_t dst_row, uint32_t rows, bool right_faces) {
    constexpr uint32_t face_row_bytes = FACE_DIM * elem_bytes;
    constexpr uint32_t face_bytes = FACE_DIM * face_row_bytes;
    if constexpr (!keep(ABLATE_READS)) {
        return;
    }
    if (right_faces && src_row == 0 && dst_row == 0 && rows == TILE_DIM) {
        noc_async_read(src_noc, dst_l1, 4 * face_bytes);
        return;
    }
    while (rows > 0) {
        const uint32_t src_left = FACE_DIM - (src_row % FACE_DIM);
        const uint32_t dst_left = FACE_DIM - (dst_row % FACE_DIM);
        uint32_t n = src_left < dst_left ? src_left : dst_left;
        n = n < rows ? n : rows;
        const uint32_t src = tile_row_offset<elem_bytes>(src_row);
        const uint32_t dst = tile_row_offset<elem_bytes>(dst_row);
        if (right_faces && n == FACE_DIM) {
            noc_async_read(src_noc + src, dst_l1 + dst, 2 * face_bytes);
        } else {
            noc_async_read(src_noc + src, dst_l1 + dst, n * face_row_bytes);
            if (right_faces) {
                noc_async_read(src_noc + src + face_bytes, dst_l1 + dst + face_bytes, n * face_row_bytes);
            }
        }
        src_row += n;
        dst_row += n;
        rows -= n;
    }
}

// Refinement 5 — who zeroes a row's partial face row. A direct sub-tile read or a face-row copy writes whole face rows,
// so it carries the source's own padding columns (columns valid_cols.. of the tile's last face half) into the slot;
// the RISC zero fill of those columns must follow it, in the same RISC's program order (the other RISC's transfers are
// not ordered with it). With writer_shares (assemble_h, one block per core) a tile's rows are split by contribution
// between the RISCs, so each zeroes the partial columns of its own rows after its own barrier. The reader zeroing every
// valid row raced the writer's reads / copies and leaked the inputs' padding fill into the output (the lead's sweep:
// rows_5_seams_113, stack_1d_3). Ownership is re-derived here, out of line, only for an output with partial face rows,
// so the visitors' hot loops stay as they were (a cold one-tile-per-core kernel pays for every instruction it fetches;
// measured: the bookkeeping inlined into both visitors cost the even decode step ~4 %).

// The rows of the walker's current output tile (in its slot at `slot`) that the writer writes: its odd-numbered
// contributions that are DRAM-congruent (direct reads) or of <= WRITER_STAGED_ROWS rows (staged + copied) — the same
// predicates the reader's gather_sources_block and the writer's split_reads_block apply.
template <uint32_t tile_bytes, uint32_t elem_bytes, uint32_t base, typename InArgs>
FORCE_INLINE uint32_t writer_rows_of_tile(const InArgs& in_args, const AssembleWalker<base>& w, uint32_t slot) {
    uint32_t rows = 0;
    w.for_each_segment([&](uint32_t c, uint32_t k, uint32_t page, uint32_t src_pos, uint32_t dst_pos, uint32_t n) {
        if (!writer_reads_contribution(c)) {
            return;
        }
        const auto in_acc = TensorAccessor(in_args, AssembleWalker<base>::addr(k), tile_bytes);
        if (rows_congruent<elem_bytes>(in_acc.get_noc_addr(page), slot, src_pos, dst_pos) ||
            writer_stages_contribution(c, n)) {
            rows |= rows_at(dst_pos, n);
        }
    });
    return rows;
}

// The partial-face-row zeros of the rows this RISC wrote (writer_side: the writer's rows, else the reader's — every
// other valid row) in the block's `extent` slots at l1_block, whose first output page is start_page; mask: the mask
// walker at that page. Called after this RISC's reads and copies into the block have retired.
template <uint32_t tile_bytes, uint32_t elem_bytes, uint32_t base, bool writer_side, typename InArgs>
__attribute__((noinline)) void fill_owned_partial_cols_block(
    const InArgs& in_args, uint32_t start_page, MaskWalker mask, uint32_t l1_block, uint32_t extent) {
    AssembleWalker<base> w = AssembleWalker<base>::from_start(start_page);
    for (uint32_t t = 0; t < extent; ++t) {
        if (mask.valid_cols() % FACE_DIM != 0) {
            const uint32_t slot = l1_block + t * tile_bytes;
            const uint32_t writer_rows = writer_rows_of_tile<tile_bytes, elem_bytes>(in_args, w, slot);
            const uint32_t rows = writer_side ? writer_rows : rows_below(mask.valid_rows()) & ~writer_rows;
            fill_rows_partial_cols<elem_bytes>(slot, rows, mask.valid_cols());
        }
        mask.advance();
        w.advance();
    }
}

}  // namespace aten_cat
