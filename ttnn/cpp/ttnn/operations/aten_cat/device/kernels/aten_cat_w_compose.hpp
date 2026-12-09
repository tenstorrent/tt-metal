// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cat regime assemble along w (reader CT regime 2), Perf 1 (idea assemble_w_risc_compose, measured in
// perf_experiments/assemble_w_risc_compose/): no RISC store ever writes padding.
//
// Before Perf 1 the base contribution (shift 0) was read whole into the slot and the others whole into staging; after
// the read barrier the staged column segments were copied (whole-face / 16 B-congruent ones by NoC, the rest by RISC
// element copies), then mask_padding_block zeroed the padding — the partial face rows (columns valid_cols..face end of
// every valid row) by RISC stores: for GPT-J's 2-column stack 7 word stores per row, 224 per tile, plus a halfword copy
// per row. Measured (p150b, device kernel ns): gptj_rotary_stack 9849 -> 5115, its float32 / int32 cells 13849 -> 7383
// / 13673 -> 7329, phi2_rotate_half 3299 -> 2927, a 2-blocks-per-core cell 57556 -> 25271; no assemble_w cell slower.
//
// Perf 1, second graduation (idea assemble_w_direct_face_reads, perf_experiments/assemble_w_direct_face_reads/): a
// whole-face-row column
// segment (source and destination columns both start on a face boundary, 16 columns) is not staged: its source and
// destination in-tile offsets differ by whole faces (512 B / 1 KiB, multiples of NOC_DRAM_READ_ALIGNMENT_BYTES), so it
// is read straight from DRAM into its face rows of the slot, wherever the base read is legal — no staging read, no NoC
// self-copy, no shift barrier; a tile left without staged segments is pushed / written right after the read barrier,
// and the tiles before a batch's first staged record before its copy pass. Measured (p150b, device kernel ns, median
// of 5 interleaved dispatches): phi2_rotate_half 2848 -> 2662, its float32 cell 4210 -> 4007, (1,32,1024,16) x 2 (2
// blocks per core) 15680 -> 14142 / float32 25772 -> 21544, 16 + 48 cols 4316 -> 3947, 16 + 40 cols 4856 -> 4413; every
// other assemble_w cell flat (gptj_rotary_stack bf16 / f32 / i32, multi_block_w, mixed / three-partial / stack cells).
// Measured and parked: a partial segment with the same in-face column on both sides (DRAM-legal too) read directly, one
// DRAM read per row, is 33-53 % SLOWER than staging it (w16_10_6: 4693 -> 7167); a 16 B-congruent one (bf16 shift 8,
// int32 shift 4) is not DRAM-legal (BH DRAM reads need source and destination equal mod 64 B).
//
// Perf 2 (idea assemble_w_tile_pipeline, perf_experiments/assemble_w_tile_pipeline/): no block-wide read barrier. Each
// tile's zeros, direct and staged reads carry their own read transaction id (TILE_TRID0 + t), and consume_tile copies
// tile t (its NoC segments under the same id, then the RISC pass) and calls done(t) as soon as that id retires, while
// the later tiles' reads are still in flight — the copy pass overlaps the read latency, and the first pushes / writes
// leave earlier, spread over the block instead of bunched after one barrier. Measured (p150b, device kernel ns, median
// of 3 interleaved dispatches, stage zones compiled out in both arms): gptj_rotary_stack 5067 -> 4713 (with the zones:
// 5219 -> 4829), its float32 / int32 cells 7479 -> 7167 / 7255 -> 7035, (8,8,64,300) + (8,8,64,77) (2 blocks per core)
// 24494 -> 21970, mixed_noc_risc_128 7876 -> 7653, w16_10_6 4659 -> 4533, stack3_64 3057 -> 2975; phi2_rotate_half
// (no RISC pass: nothing to overlap) and every other cell flat. Measured and parked (same bench): issuing tile t then
// consuming tile t - 1 / t - 2 flat; issuing and consuming each tile in turn +17 % (the read latency exposed per tile);
// consuming whatever tile has already retired after each issue (non-blocking poll) +3 %; splitting the tiles (not
// their rows) between the RISCs, so each tile's issue bookkeeping runs once, flat on top of this (a lone whole-tile
// issue exposes its read latency). In the op (coordinator A/B, zones compiled out in both arms, 3 alternated runs
// each): gptj_rotary_stack 4945 -> 4741, (8,8,64,300) + (8,8,64,77) 24430 -> 22255, phi2_rotate_half 2607 -> 2679
// (+2.8 %, inside the noise band: the one path, no carve-out).
//
// Perf 2, second graduation (idea assemble_w_column_engine, perf_experiments/assemble_w_column_engine/): the RISC
// column engine was control-bound, not L1-bound (micro/col_micro.cpp, RISC cycles of one tile's pass: GPT-J's
// 2 x 16 halfword copies 484 warm / 619 cold, of which a straight-line copy of the same 32 elements needs ~190-250;
// an L1 load or store takes ~4-6 cycles of the port, a load's value ~10 cycles). The engine now copies a 16-row face
// run straight-line per column, a 1-column record without the segment walk, a segment as one run with its columns
// inside the row runs, and a halfword-misaligned interior as pair columns (risc_segment): GPT-J's tile 484 -> ~300
// cycles warm, (8,8,64,300) + (8,8,64,77)'s shifted tile 4539 -> 3777, a misaligned 21-column segment 6323 -> 4775.
// Measured (p150b, device kernel ns, median of 3 interleaved dispatches, stage zones compiled in in both arms):
// gptj_rotary_stack 5096 -> 4709 (three runs: -7.9 / -6.6 / -7.6 %; zones compiled out 4814 -> 4496),
// (8,8,64,300) + (8,8,64,77) 22634 -> 19717 (zones out 22196 -> 19536), mixed_noc_risc_128 7897 -> 6700,
// stack3_64 3184 -> 2910, three_partial_f32_128 6458 -> 6121; gptj f32 / i32, w16_10_6, phi2_rotate_half (no RISC
// pass) and its float32 / long cells flat. In the op (coordinator A/B vs the first graduation, zones compiled out in
// both arms, 3 alternated runs each): gptj_rotary_stack 4757 -> 4359, (8,8,64,300) + (8,8,64,77) 22259 -> 19614.
// Measured and parked (same bench): an issue-time op list (the RISC columns recorded while each segment is
// classified, pairing decided by one compare) halves the copy pass but moves the cost into w_read_issue (+280-320 ns
// on GPT-J's critical RISCs; net -4 %, multi-block -9 %); pairing adjacent 1-column records' halfwords into one word
// column flat; a row-major funnel (1 word load per 2 misaligned elements) +30-75 % (per-row dispatch); the BH L1 data
// cache on for the pass flat (stores dominate, write-through).
//
// Per output tile (valid rows R, valid columns C), for the tile rows [r0, r1) this RISC owns (the whole tile; or, when
// every core holds one block — reader CT writer_shares — rows 0..15 on the reader and 16..31 on the writer: rows across
// dim are independent along w, so the two RISCs assemble disjoint face rows of the same tiles, the writer before it
// waits for the push):
//   1. zeros, issued FIRST (before any staging flush can copy into the tile) and retired with the tile's id: every
//      owned padding row, plus every owned valid row of each face half that is not fully valid (C < 16h + 16) — the
//      end face half is pre-zeroed whole, so no RISC store writes a zero. Each range is one loopback read from a
//      scratch tile zeroed once at kernel start (transaction id 1, waited for at its first use) instead of one
//      MEM_ZEROS read per 512 B;
//   2. the base contribution (shift 0) is read straight from DRAM only into the face halves that are fully valid (the
//      whole tile when the tile has no padding and the base holds column 16); its columns in the end face half are
//      staged like any other contribution. Every whole-face-row segment of another contribution is read straight from
//      DRAM into its face rows too (direct_segment: its face half is fully valid, and no other transfer of this phase
//      touches it). No DRAM read lands on a zeroed byte or on another read's bytes: zeros and reads run concurrently;
//   3. the rest of each contribution is staged (only the faces holding its remaining columns, only the owned valid
//      rows) and each remaining column segment is classified once (NoC or RISC) into its record; a contribution with
//      nothing left gets no record;
//   4. as soon as the tile's id retired (consume_tile, Perf 2): its 16 B-congruent segments of >=
//      NOC_MIN_SEGMENT_BYTES per row move by NoC self-reads (under the same id, waited for again only when the tile
//      has any); every other segment moves by the RISC column engine, which
//      writes ONLY valid positions: a 4 B element, or a bf16 pair whose source and destination share 4 B alignment,
//      is a word column, a bf16 pair whose source and destination differ in 4 B phase a pair column (2 halfword loads,
//      1 word store per row), any other bf16 element a halfword column; a 16-row face run moves straight-line per
//      column, a 1-column record without any segment walk (Perf 2 column engine, at the engine's definition). (A
//      per-tile word plan packing adjacent contributions' halves into one word store measured slower: building the
//      plan costs more than the stores save; so did pairing adjacent 1-column records' halfwords, Perf 2.)
//   5. writer_shares: the reader pushes each tile as soon as its copies are done (a tile with no staged record: as
//      soon as its id retired), and the writer writes it as soon as its own rows are done and the push arrived, so
//      the block's writes start after its first tile (all cores finishing their assembly together otherwise collide
//      in one DRAM write burst).
// Every position of the tile is written exactly once by NoC (zero / read / copy) before the RISC pass, or by the RISC
// pass after every NoC transfer into the tile has retired.
//
// Raw dataflow API (kernel-library helpers bypassed, and why — measured win above; do not "fix" back to the helpers):
//   - noc_async_read at a byte offset into a source page (face / row ranges, and the direct whole-face-row segments at
//     a different face of the destination): no kernel-library sub-tile read helper (the op's recorded read_page_range
//     gap) — a capability gap;
//   - noc_async_read(get_noc_addr(l1)) loopback self-reads for the column segments and the scratch zeros: the same
//     transfer dataflow_kernel_lib::local_addr + Noc::async_read builds; written raw so the writer (which has no
//     CircularBuffer write pointer of its own over these slots) and the reader share one function — ergonomics, not
//     capability (a CoreLocalMem destination would express it; same command sequence, not measured separately);
//   - volatile L1 halfword / word loads and stores for the RISC pass, each step's loads pinned by an empty asm
//     (ATEN_CAT_PIN*) so they issue back to back: kernel_lib l1_helpers offers fills only, no L1 -> L1 strided
//     element / word gather — a capability gap.
// Noc::async_write_zeros (the scratch's own zeros) and dataflow_kernel_lib::set_read_trid /
// async_read_barrier_with_trid are the kernel-library primitives used.

#pragma once

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/operations/aten_cat/device/kernels/aten_cat_common.hpp"

namespace aten_cat::wcompose {

// A 16 B-congruent column segment narrower than this per row moves by RISC: 32 tiny NoC reads per tile cost more.
constexpr uint32_t NOC_MIN_SEGMENT_BYTES = 16;
// The transaction id of the scratch tile's own zeros (tile t of a block carries TILE_TRID0 + t, Perf 2).
constexpr uint32_t SCRATCH_TRID = 1;

// One staged source segment: columns [src_pos, src_pos + count) of staged tile s land at [dst_pos, ...) of output tile
// dst_tile, over owned tile rows [r0, rows_end).
struct WRecord {
    uint8_t dst_tile;
    uint8_t src_pos;
    uint8_t dst_pos;
    uint8_t count;
    uint8_t rows_end;
    uint8_t noc_segs;   // bit j: column segment j moves by NoC (classified once, at staging time)
    uint8_t risc_segs;  // bit j: column segment j moves by RISC
};

// The staging region of one RISC: staged tile s at base + s·tile_bytes, records rec[0, count); the pre-zeroed scratch
// tile right after the staging tiles (cb_staging_tiles holds staging_tiles + 1 pages).
template <uint32_t staging_tiles>
struct WBatch {
    uint32_t base;
    uint32_t head;  // records [0, head) are copied (consume_tile)
    uint32_t count;
    uint32_t any_noc;    // some record of the batch has a NoC segment
    uint32_t zero_src;   // the pre-zeroed scratch tile
    uint32_t zero_wait;  // its zeros not yet waited for
    WRecord rec[staging_tiles];
};

// Byte offset of tile row r's first face row (face 2·(r / 16), row r % 16).
template <uint32_t eb>
FORCE_INLINE uint32_t row_off(uint32_t r) {
    constexpr uint32_t frb = FACE_DIM * eb;
    constexpr uint32_t fb = FACE_DIM * frb;
    return (r >= FACE_DIM ? 2 * fb - FACE_DIM * frb : 0) + r * frb;
}

// Tile rows [a, b) of face half 0 (left) and / or 1 (right), source page at src_noc -> the L1 tile at dst_l1, same
// in-tile offsets on both sides (so the DRAM congruence of a whole-page read carries over). Issued on noc_index.
template <uint32_t eb>
FORCE_INLINE void read_faces(uint64_t src_noc, uint32_t dst_l1, uint32_t a, uint32_t b, bool left, bool right) {
    if constexpr (!keep(ABLATE_READS)) {
        return;
    }
    constexpr uint32_t frb = FACE_DIM * eb;
    constexpr uint32_t fb = FACE_DIM * frb;
    if (left && right && a == 0 && b == TILE_DIM) {
        noc_async_read(src_noc, dst_l1, 4 * fb);
        return;
    }
    for (uint32_t v = 0; v < 2; ++v) {
        const uint32_t v0 = v * FACE_DIM;
        const uint32_t lo = a > v0 ? a : v0;
        const uint32_t hi = b < v0 + FACE_DIM ? b : v0 + FACE_DIM;
        if (lo >= hi) {
            continue;
        }
        const uint32_t off = 2 * v * fb + (lo - v0) * frb;
        const uint32_t sz = (hi - lo) * frb;
        if (left && right && sz == fb) {  // faces 2v and 2v + 1 whole: contiguous
            noc_async_read(src_noc + off, dst_l1 + off, 2 * fb);
            continue;
        }
        if (left) {
            noc_async_read(src_noc + off, dst_l1 + off, sz);
        }
        if (right) {
            noc_async_read(src_noc + off + fb, dst_l1 + off + fb, sz);
        }
    }
}

// Zero the owned rows [r0, r1) of one tile that no transfer writes: padding rows (>= R) of every face, and every owned
// row of a face half that is not fully valid (C < 16h + 16). Contiguous ranges merge (faces in address order); each
// range is one loopback read from the batch's scratch tile.
template <uint32_t eb, typename Batch>
FORCE_INLINE void zero_owned(
    const Noc& noc, uint32_t tile_l1, Batch& batch, uint32_t R, uint32_t C, uint32_t r0, uint32_t r1) {
    constexpr uint32_t frb = FACE_DIM * eb;
    constexpr uint32_t fb = FACE_DIM * frb;
    auto zero_range = [&](uint32_t a, uint32_t b) __attribute__((always_inline)) {
        if constexpr (keep(ABLATE_MASK)) {
            if (batch.zero_wait) {  // the scratch's own zeros landed before its first use
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, SCRATCH_TRID);
                batch.zero_wait = 0;
            }
            noc_async_read(get_noc_addr(batch.zero_src + a), tile_l1 + a, b - a);
        }
    };
    uint32_t s0 = 0;
    uint32_t e0 = 0;
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t v0 = (f / 2) * FACE_DIM;
        const bool full = (f % 2) * FACE_DIM + FACE_DIM <= C;
        uint32_t lo = r0 > v0 ? r0 : v0;
        const uint32_t hi = r1 < v0 + FACE_DIM ? r1 : v0 + FACE_DIM;
        if (full && lo < R) {
            lo = R;
        }
        if (lo >= hi) {
            continue;
        }
        const uint32_t s = f * fb + (lo - v0) * frb;
        const uint32_t e = f * fb + (hi - v0) * frb;
        if (e0 > s0 && s == e0) {
            e0 = e;
        } else {
            if (e0 > s0) {
                zero_range(s0, e0);
            }
            s0 = s;
            e0 = e;
        }
    }
    if (e0 > s0) {
        zero_range(s0, e0);
    }
}

// The column segments of one record, split at the 16-column face boundary on both sides: fn(src_col, dst_col, n).
template <typename Fn>
FORCE_INLINE void for_each_col_segment(uint32_t src_col, uint32_t dst_col, uint32_t cols, Fn&& fn) {
    while (cols > 0) {
        const uint32_t src_left = FACE_DIM - (src_col % FACE_DIM);
        const uint32_t dst_left = FACE_DIM - (dst_col % FACE_DIM);
        uint32_t n = src_left < dst_left ? src_left : dst_left;
        n = n < cols ? n : cols;
        fn(src_col, dst_col, n);
        src_col += n;
        dst_col += n;
        cols -= n;
    }
}

// Byte offset of column col in face row 0 of its face half.
template <uint32_t eb>
FORCE_INLINE uint32_t col_off(uint32_t col) {
    return (col / FACE_DIM) * (FACE_DIM * FACE_DIM * eb) + (col % FACE_DIM) * eb;
}

// Does this staged segment move by NoC? When 16 B-congruent and wide enough (a whole-face-row segment is never staged:
// it is read straight into the slot, direct_segment).
template <uint32_t eb>
FORCE_INLINE bool noc_segment(uint32_t src_l1, uint32_t dst_l1, uint32_t n) {
    return ((src_l1 ^ dst_l1) % NOC_L1_READ_ALIGNMENT_BYTES) == 0 && n * eb >= NOC_MIN_SEGMENT_BYTES;
}

FORCE_INLINE void self_read(uint32_t src_l1, uint32_t dst_l1, uint32_t bytes) {
    if constexpr (keep(ABLATE_SHIFT_NOC)) {
        noc_async_read(get_noc_addr(src_l1), dst_l1, bytes);
    }
}

// Owned rows [r0, rows_end) as at most two runs of consecutive face rows (top faces, bottom faces): fn(offset, rows).
template <uint32_t eb, typename Fn>
FORCE_INLINE void for_row_runs(uint32_t r0, uint32_t rows_end, Fn&& fn) {
    if (r0 < FACE_DIM) {
        const uint32_t hi = rows_end < FACE_DIM ? rows_end : FACE_DIM;
        if (hi > r0) {
            fn(row_off<eb>(r0), hi - r0);
        }
    }
    const uint32_t lo = r0 > FACE_DIM ? r0 : FACE_DIM;
    if (rows_end > lo) {
        fn(row_off<eb>(lo), rows_end - lo);
    }
}

// May column segment [sc, sc + n) of a source page be read straight into [dc, dc + n) of the slot (Perf 1, direct face
// reads)? A whole face row (both columns on a face boundary, 16 columns): the in-tile offsets col_off(sc) + row_off(r)
// and col_off(dc) + row_off(r) differ by whole faces (multiples of NOC_DRAM_READ_ALIGNMENT_BYTES), so the read is legal
// wherever the base's is. Its 16 destination columns are valid, so its face half is fully valid: zero_owned zeroes only
// its padding rows, and the base read never covers it (a base starts at column 0, and reads face half 1 only when it
// holds column 16 itself — the whole-tile base read included). A partial segment with the same in-face column on both
// sides would be DRAM-legal too, but one DRAM read per row measured 33-53 % slower than staging it.
FORCE_INLINE bool direct_segment(uint32_t n) { return n == FACE_DIM; }

// A direct whole-face-row segment over the owned valid rows [r0, rows_end): one read per face half (consecutive face
// rows are contiguous on both sides). Issued on noc_index.
template <uint32_t eb>
FORCE_INLINE void read_direct(
    uint64_t src_noc, uint32_t slot, uint32_t sc, uint32_t dc, uint32_t r0, uint32_t rows_end) {
    if constexpr (!keep(ABLATE_READS)) {
        return;
    }
    constexpr uint32_t frb = FACE_DIM * eb;
    const uint64_t s = src_noc + col_off<eb>(sc);
    const uint32_t d = slot + col_off<eb>(dc);
    for_row_runs<eb>(r0, rows_end, [&](uint32_t off, uint32_t rows) __attribute__((always_inline)) {
        noc_async_read(s + off, d + off, rows * frb);
    });
}

// ---- The column engine (Perf 2, idea assemble_w_column_engine). A data-movement RISC is in-order: an L1 load's
// value arrives ~10 cycles after issue and independent loads / stores each take ~4-6 cycles of the L1 port, so
// at baseline the RISC pass was CONTROL-bound — on GPT-J's 2-column tile, 32 halfword copies, the record / segment /
// alignment / row-run / 4-row-step dispatch around them cost ~300 of the pass's ~480 cycles. The engine below keeps
// the work (one load + one store per word or halfword column per row) and cuts the dispatch:
//   - a 16-row face run (every owned row of a face half: a row-split RISC's rows, or one of a whole tile's two runs)
//     moves straight-line per column (word16 / half16 / pair16: 8 rows of loads, then their stores, no loop counter,
//     no tail); any other row count 4 rows per step, 2 adjacent word columns at a time;
//   - a record of ONE column (a stack's / GPT-J's contribution) is copied directly: no segment split, no
//     classification;
//   - any other RISC segment is (a leading halfword) + ONE run + (a trailing halfword), and a run walks the owned rows'
//     face runs once with its columns inside (the row-run dispatch is per segment, not per column);
//   - a halfword-misaligned segment's interior (source and destination 2 B out of 4 B phase) moves as pair columns:
//     2 halfword loads + 1 word store per row for two elements (instead of 2 halfword copies).
// Each step's loaded values are pinned (ATEN_CAT_PIN*, an empty asm that "uses" them) so gcc issues all of the step's
// loads before the first store / shift that consumes one (it otherwise schedules a pair's `slli` / `or` right after
// the `lhu` it reads, stalling the in-order pipeline on every load). Stage ablation ABLATE_SHIFT_RISC stubs the leaf
// kernels' loads / stores only (the walk, the dispatch and the runs still run).
#define ATEN_CAT_PIN2(a, b) asm volatile("" : "+r"(a), "+r"(b)::"memory")
#define ATEN_CAT_PIN8(a, b, c, d, e, f, g, h) \
    asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d), "+r"(e), "+r"(f), "+r"(g), "+r"(h)::"memory")

// 16 rows of one word column (stride frb on both sides), straight-line: 8 loads, then 8 stores, twice.
template <uint32_t frb>
FORCE_INLINE void word16(uint32_t src, uint32_t dst) {
    if constexpr (!keep(ABLATE_SHIFT_RISC)) {
        return;
    }
    constexpr uint32_t k = frb / 4;
    auto* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    auto* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
#pragma GCC unroll 2
    for (uint32_t h = 0; h < 2; ++h) {
        uint32_t a0 = sp[0], a1 = sp[k], a2 = sp[2 * k], a3 = sp[3 * k];
        uint32_t a4 = sp[4 * k], a5 = sp[5 * k], a6 = sp[6 * k], a7 = sp[7 * k];
        ATEN_CAT_PIN8(a0, a1, a2, a3, a4, a5, a6, a7);
        dp[0] = a0;
        dp[k] = a1;
        dp[2 * k] = a2;
        dp[3 * k] = a3;
        dp[4 * k] = a4;
        dp[5 * k] = a5;
        dp[6 * k] = a6;
        dp[7 * k] = a7;
        sp += 8 * k;
        dp += 8 * k;
    }
}

// The halfword twin of word16.
template <uint32_t frb>
FORCE_INLINE void half16(uint32_t src, uint32_t dst) {
    if constexpr (!keep(ABLATE_SHIFT_RISC)) {
        return;
    }
    constexpr uint32_t k = frb / 2;
    auto* sp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
    auto* dp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
#pragma GCC unroll 2
    for (uint32_t h = 0; h < 2; ++h) {
        uint32_t a0 = sp[0], a1 = sp[k], a2 = sp[2 * k], a3 = sp[3 * k];
        uint32_t a4 = sp[4 * k], a5 = sp[5 * k], a6 = sp[6 * k], a7 = sp[7 * k];
        ATEN_CAT_PIN8(a0, a1, a2, a3, a4, a5, a6, a7);
        dp[0] = a0;
        dp[k] = a1;
        dp[2 * k] = a2;
        dp[3 * k] = a3;
        dp[4 * k] = a4;
        dp[5 * k] = a5;
        dp[6 * k] = a6;
        dp[7 * k] = a7;
        sp += 8 * k;
        dp += 8 * k;
    }
}

// 16 rows of a pair column: halfwords lo -> low half, hi -> high half of one word column. 4 rows (8 loads) per step.
template <uint32_t frb>
FORCE_INLINE void pair16(uint32_t lo, uint32_t hi, uint32_t dst) {
    if constexpr (!keep(ABLATE_SHIFT_RISC)) {
        return;
    }
    constexpr uint32_t kh = frb / 2;
    constexpr uint32_t kw = frb / 4;
    auto* lp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(lo);
    auto* hp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(hi);
    auto* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
#pragma GCC unroll 4
    for (uint32_t h = 0; h < 4; ++h) {
        uint32_t a0 = lp[0], b0 = hp[0], a1 = lp[kh], b1 = hp[kh];
        uint32_t a2 = lp[2 * kh], b2 = hp[2 * kh], a3 = lp[3 * kh], b3 = hp[3 * kh];
        ATEN_CAT_PIN8(a0, b0, a1, b1, a2, b2, a3, b3);
        dp[0] = a0 | (b0 << 16);
        dp[kw] = a1 | (b1 << 16);
        dp[2 * kw] = a2 | (b2 << 16);
        dp[3 * kw] = a3 | (b3 << 16);
        lp += 4 * kh;
        hp += 4 * kh;
        dp += 4 * kw;
    }
}

// n (< 16 or > 16) rows of one word column: 4 rows per step, the step's loads before its stores.
template <uint32_t frb>
FORCE_INLINE void word_rows(uint32_t src, uint32_t dst, uint32_t n) {
    if constexpr (!keep(ABLATE_SHIFT_RISC)) {
        return;
    }
    constexpr uint32_t k = frb / 4;
    auto* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    auto* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (; n >= 4; n -= 4) {
        const uint32_t a0 = sp[0];
        const uint32_t a1 = sp[k];
        const uint32_t a2 = sp[2 * k];
        const uint32_t a3 = sp[3 * k];
        dp[0] = a0;
        dp[k] = a1;
        dp[2 * k] = a2;
        dp[3 * k] = a3;
        sp += 4 * k;
        dp += 4 * k;
    }
    for (; n > 0; --n) {
        dp[0] = sp[0];
        sp += k;
        dp += k;
    }
}

// n rows of two adjacent word columns: 4 rows (8 loads) per step.
template <uint32_t frb>
FORCE_INLINE void word2_rows(uint32_t src, uint32_t dst, uint32_t n) {
    if constexpr (!keep(ABLATE_SHIFT_RISC)) {
        return;
    }
    constexpr uint32_t k = frb / 4;
    auto* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    auto* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (; n >= 4; n -= 4) {
        uint32_t a0 = sp[0], b0 = sp[1], a1 = sp[k], b1 = sp[k + 1];
        uint32_t a2 = sp[2 * k], b2 = sp[2 * k + 1], a3 = sp[3 * k], b3 = sp[3 * k + 1];
        ATEN_CAT_PIN8(a0, b0, a1, b1, a2, b2, a3, b3);
        dp[0] = a0;
        dp[1] = b0;
        dp[k] = a1;
        dp[k + 1] = b1;
        dp[2 * k] = a2;
        dp[2 * k + 1] = b2;
        dp[3 * k] = a3;
        dp[3 * k + 1] = b3;
        sp += 4 * k;
        dp += 4 * k;
    }
    for (; n > 0; --n) {
        uint32_t a = sp[0], b = sp[1];
        ATEN_CAT_PIN2(a, b);
        dp[0] = a;
        dp[1] = b;
        sp += k;
        dp += k;
    }
}

// The halfword twin of word_rows.
template <uint32_t frb>
FORCE_INLINE void half_rows(uint32_t src, uint32_t dst, uint32_t n) {
    if constexpr (!keep(ABLATE_SHIFT_RISC)) {
        return;
    }
    constexpr uint32_t k = frb / 2;
    auto* sp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
    auto* dp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
    for (; n >= 4; n -= 4) {
        const uint16_t a0 = sp[0];
        const uint16_t a1 = sp[k];
        const uint16_t a2 = sp[2 * k];
        const uint16_t a3 = sp[3 * k];
        dp[0] = a0;
        dp[k] = a1;
        dp[2 * k] = a2;
        dp[3 * k] = a3;
        sp += 4 * k;
        dp += 4 * k;
    }
    for (; n > 0; --n) {
        dp[0] = sp[0];
        sp += k;
        dp += k;
    }
}

// n rows of a pair column (pair16's general twin).
template <uint32_t frb>
FORCE_INLINE void pair_rows(uint32_t lo, uint32_t hi, uint32_t dst, uint32_t n) {
    if constexpr (!keep(ABLATE_SHIFT_RISC)) {
        return;
    }
    constexpr uint32_t kh = frb / 2;
    constexpr uint32_t kw = frb / 4;
    auto* lp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(lo);
    auto* hp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(hi);
    auto* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (; n >= 4; n -= 4) {
        uint32_t a0 = lp[0], b0 = hp[0], a1 = lp[kh], b1 = hp[kh];
        uint32_t a2 = lp[2 * kh], b2 = hp[2 * kh], a3 = lp[3 * kh], b3 = hp[3 * kh];
        ATEN_CAT_PIN8(a0, b0, a1, b1, a2, b2, a3, b3);
        dp[0] = a0 | (b0 << 16);
        dp[kw] = a1 | (b1 << 16);
        dp[2 * kw] = a2 | (b2 << 16);
        dp[3 * kw] = a3 | (b3 << 16);
        lp += 4 * kh;
        hp += 4 * kh;
        dp += 4 * kw;
    }
    for (; n > 0; --n) {
        uint32_t a = lp[0], b = hp[0];
        ATEN_CAT_PIN2(a, b);
        dp[0] = a | (b << 16);
        lp += kh;
        hp += kh;
        dp += kw;
    }
}

// A run of m adjacent word columns (source s, destination d) over the owned rows [r0, rows_end): the face runs
// outside, the columns inside.
template <uint32_t eb, uint32_t r0>
FORCE_INLINE void run_words(uint32_t s, uint32_t d, uint32_t m, uint32_t rows_end) {
    constexpr uint32_t frb = FACE_DIM * eb;
    for_row_runs<eb>(r0, rows_end, [&](uint32_t off, uint32_t rows) __attribute__((always_inline)) {
        uint32_t a = s + off;
        uint32_t b = d + off;
        if (rows == FACE_DIM) {
            for (uint32_t c = 0; c < m; ++c, a += 4, b += 4) {
                word16<frb>(a, b);
            }
            return;
        }
        uint32_t c = m;
        for (; c >= 2; c -= 2, a += 8, b += 8) {
            word2_rows<frb>(a, b, rows);
        }
        if (c != 0) {
            word_rows<frb>(a, b, rows);
        }
    });
}

// A run of m halfword columns (stride 2), or of m pair columns (pairs: (s + 4c, s + 4c + 2) -> word d + 4c).
template <uint32_t eb, uint32_t r0, bool pairs>
FORCE_INLINE void run_halves(uint32_t s, uint32_t d, uint32_t m, uint32_t rows_end) {
    constexpr uint32_t frb = FACE_DIM * eb;
    constexpr uint32_t step = pairs ? 4 : 2;
    for_row_runs<eb>(r0, rows_end, [&](uint32_t off, uint32_t rows) __attribute__((always_inline)) {
        uint32_t a = s + off;
        uint32_t b = d + off;
        for (uint32_t c = 0; c < m; ++c, a += step, b += step) {
            if constexpr (pairs) {
                if (rows == FACE_DIM) {
                    pair16<frb>(a, a + 2, b);
                } else {
                    pair_rows<frb>(a, a + 2, b, rows);
                }
            } else {
                if (rows == FACE_DIM) {
                    half16<frb>(a, b);
                } else {
                    half_rows<frb>(a, b, rows);
                }
            }
        }
    });
}

// One RISC segment (source s, destination d, n elements per row) over the owned rows: a 4-byte element is a word
// column; bf16: a leading halfword when the destination starts in a word's high half, then a run (word columns when
// source and destination share 4 B phase, pair columns when they do not), then a trailing halfword.
template <uint32_t eb, uint32_t r0>
FORCE_INLINE void risc_segment(uint32_t s, uint32_t d, uint32_t n, uint32_t rows_end) {
    if constexpr (eb == 4) {
        run_words<eb, r0>(s, d, n, rows_end);
        return;
    }
    const bool misaligned = ((s ^ d) & 2u) != 0;
    if ((d & 2u) != 0) {
        run_halves<eb, r0, false>(s, d, 1, rows_end);
        s += 2;
        d += 2;
        --n;
    }
    if (n >= 2) {
        if (misaligned) {
            run_halves<eb, r0, true>(s, d, n / 2, rows_end);
        } else {
            run_words<eb, r0>(s, d, n / 2, rows_end);
        }
    }
    if (n & 1u) {
        run_halves<eb, r0, false>(s + 2 * (n - 1), d + 2 * (n - 1), 1, rows_end);
    }
}

// done(t) when the caller has nothing to do per tile.
struct NoTileDone {
    FORCE_INLINE void operator()(uint32_t) const {}
};

// The NoC segment copies of records [i0, i1): 16 B-congruent L1 -> L1 self-reads, issued under the caller's read
// transaction id (the caller retires them).
template <uint32_t tile_bytes, uint32_t eb, uint32_t staging_tiles, uint32_t r0>
FORCE_INLINE void copy_noc(const WBatch<staging_tiles>& batch, uint32_t l1_block, uint32_t i0, uint32_t i1) {
    for (uint32_t i = i0; i < i1; ++i) {
        const WRecord& rec = batch.rec[i];
        if (rec.noc_segs == 0) {
            continue;
        }
        const uint32_t stile = batch.base + i * tile_bytes;
        const uint32_t slot = l1_block + rec.dst_tile * tile_bytes;
        const uint32_t rows_end = rec.rows_end;
        uint32_t j = 0;
        for_each_col_segment(
            rec.src_pos,
            rec.dst_pos,
            rec.count,
            [&](uint32_t sc, uint32_t dc, uint32_t n) __attribute__((always_inline)) {
                if (((rec.noc_segs >> j++) & 1u) == 0) {
                    return;
                }
                const uint32_t s = stile + col_off<eb>(sc);
                const uint32_t d = slot + col_off<eb>(dc);
                for (uint32_t r = r0; r < rows_end; ++r) {
                    const uint32_t off = row_off<eb>(r);
                    self_read(s + off, d + off, n * eb);
                }
            });
    }
}

// The RISC pass of records [i0, i1): the column engine, valid positions only. A record of one column (its only
// segment is a RISC one: 1 element is never a NoC or a direct segment) is copied directly.
template <uint32_t tile_bytes, uint32_t eb, uint32_t staging_tiles, uint32_t r0>
FORCE_INLINE void copy_risc(const WBatch<staging_tiles>& batch, uint32_t l1_block, uint32_t i0, uint32_t i1) {
    for (uint32_t i = i0; i < i1; ++i) {
        const WRecord& rec = batch.rec[i];
        if (rec.risc_segs == 0) {
            continue;
        }
        const uint32_t stile = batch.base + i * tile_bytes;
        const uint32_t slot = l1_block + rec.dst_tile * tile_bytes;
        const uint32_t rows_end = rec.rows_end;
        if (rec.count == 1) {
            const uint32_t s = stile + col_off<eb>(rec.src_pos);
            const uint32_t d = slot + col_off<eb>(rec.dst_pos);
            if constexpr (eb == 4) {
                run_words<eb, r0>(s, d, 1, rows_end);
            } else {
                run_halves<eb, r0, false>(s, d, 1, rows_end);
            }
            continue;
        }
        uint32_t j = 0;
        for_each_col_segment(
            rec.src_pos,
            rec.dst_pos,
            rec.count,
            [&](uint32_t sc, uint32_t dc, uint32_t n) __attribute__((always_inline)) {
                if (((rec.risc_segs >> j++) & 1u) != 0) {
                    risc_segment<eb, r0>(stile + col_off<eb>(sc), slot + col_off<eb>(dc), n, rows_end);
                }
            });
    }
}

// flush_w: the staging region is full mid-issue. The caller has retired every read (one global barrier); the pending
// records [head, count) are copied — NoC segments (one barrier), then the RISC pass — and the region is free again.
// Their tiles' done(t) still comes from consume_tile (which then finds no record of theirs left). Not inlined: rare.
template <uint32_t tile_bytes, uint32_t eb, uint32_t staging_tiles, uint32_t r0>
__attribute__((noinline)) void flush_w(WBatch<staging_tiles>& batch, uint32_t l1_block) {
    if (batch.any_noc) {
        MaybeDeviceZoneScope("w_shift_noc");  // 16 B-congruent NoC self-reads and their barrier
        copy_noc<tile_bytes, eb, staging_tiles, r0>(batch, l1_block, batch.head, batch.count);
        noc_async_read_barrier();
    }
    {
        MaybeDeviceZoneScope("w_shift_risc");  // the column engine: valid positions only
        copy_risc<tile_bytes, eb, staging_tiles, r0>(batch, l1_block, batch.head, batch.count);
    }
    batch.head = 0;
    batch.count = 0;
    batch.any_noc = 0;
}

// Tile t's transfers (zeros, direct and staged reads; then its NoC segment copies) carry read transaction id
// TILE_TRID0 + t (SCRATCH_TRID below it; ids 0..15, so a block holds at most 16 - TILE_TRID0 tiles).
constexpr uint32_t TILE_TRID0 = 2;
constexpr uint32_t MAX_BLOCK_TILES = 16 - TILE_TRID0;

// consume_tile: tile t's id retired (its zeros and reads landed; later tiles' reads may still be in flight) -> its NoC
// segment copies under the same id, retired -> its RISC pass (after every NoC transfer into the tile, as in Perf 1)
// -> done(t). Its records are [head, i1) (appended in tile order; a flush copies and drops the pending ones).
// Stage zones (Perf 2): the copy pass is per tile now, so there is no block-wide span left to zone for it. Zoning every
// tile measured +210 ns on gptj_rotary_stack under the profiler (2-3 tiles x 2 zones on each RISC's critical path, most
// of the measured win; free in production, but it skews every profiled comparison) and burns 4-6 markers per tile
// against the 250-marker budget. So only the block's first tile is zoned (`zoned`, device-zone-scope-attribution.md §7
// "gate it to one iteration"): w_tile_wait (its id retiring — the read latency the issue phase left exposed, wait
// only) and w_shift_noc / w_shift_risc (one tile's copy payload, when it has that work). The block's whole consume
// pass is the w_consume envelope (assemble_w_block).
template <bool zoned, uint32_t tile_bytes, uint32_t eb, uint32_t staging_tiles, uint32_t r0, typename TileDone>
FORCE_INLINE void consume_tile(
    const Noc& noc, WBatch<staging_tiles>& batch, uint32_t l1_block, uint32_t t, TileDone& done) {
    const uint32_t trid = TILE_TRID0 + t;
    if constexpr (zoned) {
        MaybeDeviceZoneScope("w_tile_wait");  // the first tile's zeros / direct / staged reads landing
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
    } else {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
    }
    const uint32_t i0 = batch.head;
    uint32_t i1 = i0;
    uint32_t any_noc = 0;
    [[maybe_unused]] uint32_t any_risc = 0;
    for (; i1 < batch.count && batch.rec[i1].dst_tile == t; ++i1) {
        any_noc |= batch.rec[i1].noc_segs;
        if constexpr (zoned) {
            any_risc |= batch.rec[i1].risc_segs;
        }
    }
    auto noc_pass = [&]() __attribute__((always_inline)) {
        dataflow_kernel_lib::set_read_trid(noc, trid);
        copy_noc<tile_bytes, eb, staging_tiles, r0>(batch, l1_block, i0, i1);
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
    };
    if (any_noc) {
        if constexpr (zoned) {
            MaybeDeviceZoneScope("w_shift_noc");  // 16 B-congruent NoC self-reads and their (per-id) barrier
            noc_pass();
        } else {
            noc_pass();
        }
    }
    if constexpr (zoned) {
        if (any_risc) {
            MaybeDeviceZoneScope("w_shift_risc");  // the column engine: valid positions only
            copy_risc<tile_bytes, eb, staging_tiles, r0>(batch, l1_block, i0, i1);
        }
    } else {
        copy_risc<tile_bytes, eb, staging_tiles, r0>(batch, l1_block, i0, i1);
    }
    batch.head = i1;
    done(t);
}

// The staging region at staging_base, and the pre-zeroed scratch right after it: this RISC's owned rows [r0, r1) of it
// zeroed once with SCRATCH_TRID (waited for before its first use, so the block's first reads are not held behind it).
template <uint32_t tile_bytes, uint32_t eb, uint32_t staging_tiles, uint32_t r0, uint32_t r1>
FORCE_INLINE void init_batch(const Noc& noc, WBatch<staging_tiles>& batch, uint32_t staging_base) {
    batch.base = staging_base;
    batch.head = 0;
    batch.count = 0;
    batch.any_noc = 0;
    batch.zero_src = staging_base + staging_tiles * tile_bytes;
    batch.zero_wait = 1;
    const uint32_t a = row_off<eb>(r0);
    const uint32_t b = r1 == TILE_DIM ? tile_bytes : row_off<eb>(r1);
    dataflow_kernel_lib::set_read_trid(noc, SCRATCH_TRID);
    noc.async_write_zeros(CoreLocalMem<uint32_t>(batch.zero_src), b - a, {.offset_bytes = a});
    dataflow_kernel_lib::set_read_trid(noc, 0);
}

// assemble_w_block: this RISC's share (tile rows [r0, r1)) of the block's `extent` output tiles at l1_block: every
// tile's zeros, direct base reads and staged reads under its own read transaction id (flushing through flush_w when
// staging is full), then consume_tile tile by tile as each id retires. `mask` is a copy of the mask walker at the
// block's first tile; `w` the assemble walker (advanced over the block). done(t) is called for t = 0 .. extent - 1 in
// order, each as soon as tile t is assembled.
template <
    uint32_t tile_bytes,
    uint32_t eb,
    uint32_t staging_tiles,
    uint32_t r0,
    uint32_t r1,
    typename Walker,
    typename InArgs,
    typename TileDone = NoTileDone>
FORCE_INLINE void assemble_w_block(
    const InArgs& in_args,
    Walker& w,
    MaskWalker mask,
    const Noc& noc,
    WBatch<staging_tiles>& batch,
    uint32_t l1_block,
    uint32_t extent,
    TileDone&& done = {}) {
    {
        MaybeDeviceZoneScope("w_read_issue");  // zeros, direct base / whole-face reads, staged reads (+ flushes)
        for (uint32_t tile = 0; tile < extent; ++tile) {
            dataflow_kernel_lib::set_read_trid(noc, TILE_TRID0 + tile);  // this tile's transfers
            const uint32_t R = mask.valid_rows();
            const uint32_t C = mask.valid_cols();
            mask.advance();
            const uint32_t slot = l1_block + tile * tile_bytes;
            zero_owned<eb>(noc, slot, batch, R, C, r0, r1);
            const uint32_t rows_end = R < r1 ? R : r1;
            if (rows_end > r0) {
                const uint32_t full = C / FACE_DIM;  // fully valid face halves (0..2)
                const bool no_padding = R == TILE_DIM && C == TILE_DIM && r0 == 0 && r1 == TILE_DIM;
                w.for_each_segment(
                    [&](uint32_t, uint32_t k, uint32_t page, uint32_t src_pos, uint32_t dst_pos, uint32_t n)
                        __attribute__((always_inline)) {
                            const auto acc = TensorAccessor(in_args, Walker::addr(k), tile_bytes);
                            const uint64_t src_noc = acc.get_noc_addr(page);
                            if (src_pos == dst_pos) {  // base: shift 0, columns [0, n)
                                // the whole tile only when the base holds column 16: otherwise face half 1 belongs to
                                // a later contribution, possibly read directly into it concurrently
                                if (no_padding && n > FACE_DIM) {
                                    if constexpr (keep(ABLATE_READS)) {
                                        noc_async_read(src_noc, slot, tile_bytes);
                                    }
                                    return;
                                }
                                if (full >= 1) {
                                    read_faces<eb>(src_noc, slot, r0, rows_end, true, full == 2 && n > FACE_DIM);
                                }
                                const uint32_t direct = full * FACE_DIM;
                                if (n <= direct) {
                                    return;
                                }
                                src_pos = direct;  // its end-face-half columns are staged
                                dst_pos = direct;
                                n -= direct;
                            }
                            // whole-face-row segments (direct_segment) are read straight into the slot now; only the
                            // rest is staged. One test (same in-face column on both sides, >= 16 columns) keeps every
                            // other contribution on the staging path at its old cost. bit j: segment j read directly
                            uint32_t direct_segs = 0;
                            bool stage_left = src_pos < FACE_DIM;
                            bool stage_right = src_pos + n > FACE_DIM;
                            if (((src_pos ^ dst_pos) % FACE_DIM) == 0 && n >= FACE_DIM) {
                                stage_left = false;
                                stage_right = false;
                                uint32_t j = 0;
                                for_each_col_segment(
                                    src_pos,
                                    dst_pos,
                                    n,
                                    [&](uint32_t sc, uint32_t dc, uint32_t m) __attribute__((always_inline)) {
                                        if (direct_segment(m)) {
                                            direct_segs |= 1u << j;
                                            read_direct<eb>(src_noc, slot, sc, dc, r0, rows_end);
                                        } else if (sc < FACE_DIM) {
                                            stage_left = true;
                                        } else {
                                            stage_right = true;
                                        }
                                        ++j;
                                    });
                                if (!stage_left && !stage_right) {
                                    return;  // nothing staged: no record, no copy
                                }
                            }
                            if (batch.count == staging_tiles) {  // flush
                                noc.async_read_barrier();
                                flush_w<tile_bytes, eb, staging_tiles, r0>(batch, l1_block);
                            }
                            const uint32_t staged = batch.base + batch.count * tile_bytes;
                            read_faces<eb>(src_noc, staged, r0, rows_end, stage_left, stage_right);
                            uint32_t noc_segs = 0;
                            uint32_t risc_segs = 0;
                            uint32_t j = 0;
                            for_each_col_segment(
                                src_pos,
                                dst_pos,
                                n,
                                [&](uint32_t sc, uint32_t dc, uint32_t m) __attribute__((always_inline)) {
                                    if ((direct_segs >> j) & 1u) {  // already read into the slot
                                    } else if (noc_segment<eb>(staged + col_off<eb>(sc), slot + col_off<eb>(dc), m)) {
                                        noc_segs |= 1u << j;
                                    } else {
                                        risc_segs |= 1u << j;
                                    }
                                    ++j;
                                });
                            batch.any_noc |= noc_segs;
                            batch.rec[batch.count++] = WRecord{
                                static_cast<uint8_t>(tile),
                                static_cast<uint8_t>(src_pos),
                                static_cast<uint8_t>(dst_pos),
                                static_cast<uint8_t>(n),
                                static_cast<uint8_t>(rows_end),
                                static_cast<uint8_t>(noc_segs),
                                static_cast<uint8_t>(risc_segs)};
                        });
            }
            w.advance();
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads
    }
    {
        MaybeDeviceZoneScope("w_consume");  // per tile: its id retired, its copies, done(t) (push / write)
        consume_tile<true, tile_bytes, eb, staging_tiles, r0>(noc, batch, l1_block, 0, done);  // extent >= 1
        for (uint32_t tile = 1; tile < extent; ++tile) {
            consume_tile<false, tile_bytes, eb, staging_tiles, r0>(noc, batch, l1_block, tile, done);
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);  // consume_tile's NoC copies were tagged
    }
    batch.head = 0;
    batch.count = 0;
    batch.any_noc = 0;
}

}  // namespace aten_cat::wcompose
