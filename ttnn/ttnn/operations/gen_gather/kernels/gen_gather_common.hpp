// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared compile-time geometry and element addressing for the gen_gather reader and writer.
// No helper in kernel_lib selects elements by an index tensor (op_design.md "Gap"); these are the
// custom block operations' address math (math.md F3), all in uint32 — never float.
#pragma once

#include <cstdint>
#include <type_traits>

namespace g6 {

constexpr uint32_t REGIME_WINDOW_LOOKUP = 0;
constexpr uint32_t REGIME_ROW_GROUP_STREAM = 1;

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t TILE_ELEMS = 1024;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = 256;

// Common CT args (same order in reader and writer).
constexpr uint32_t regime = get_compile_time_arg_val(0);
constexpr uint32_t cb_index = get_compile_time_arg_val(1);  // A: cb_index_seg, B: cb_index_rows
constexpr uint32_t cb_x = get_compile_time_arg_val(2);      // A: cb_x_windows, B: cb_x_rows
constexpr uint32_t elem_bytes = get_compile_time_arg_val(3);
constexpr uint32_t window_bytes = get_compile_time_arg_val(4);
constexpr uint32_t segment_elems = get_compile_time_arg_val(5);       // A: S
constexpr uint32_t segments_per_block = get_compile_time_arg_val(6);  // A
constexpr uint32_t rows_per_group = get_compile_time_arg_val(7);      // B: R
constexpr uint32_t tensor_w_tiles = get_compile_time_arg_val(8);
constexpr uint32_t tensor_k_tiles = get_compile_time_arg_val(9);
constexpr uint32_t width = get_compile_time_arg_val(10);  // W (extent of x along dim)
constexpr uint32_t row_quantum = get_compile_time_arg_val(11);  // B: q, rows per work unit (q | R)
constexpr uint32_t first_group_rows = get_compile_time_arg_val(12);  // B: Q <= F <= R
constexpr uint32_t reader_select_slots = get_compile_time_arg_val(13);  // B: slots the reader selects
constexpr uint32_t x_rows_depth = get_compile_time_arg_val(14);         // B: CB pages (groups in flight)
constexpr uint32_t trisc_select_slots = get_compile_time_arg_val(15);   // B: slots per select TRISC
constexpr uint32_t cb_select_go = get_compile_time_arg_val(16);         // B: reader -> TRISCs, group landed
constexpr uint32_t cb_select_done = get_compile_time_arg_val(17);       // B: TRISC t -> writer at +t
constexpr uint32_t idx_bytes = get_compile_time_arg_val(18);            // index element size (uint16 2 / uint32 4)
constexpr uint32_t num_common_ct_args = 19;

static_assert(elem_bytes == 2 || elem_bytes == 4, "gen_gather: element size must be 2 or 4 bytes");
using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
static_assert(idx_bytes == 2 || idx_bytes == 4, "gen_gather: index element size must be 2 or 4 bytes");
using idx_t = std::conditional_t<idx_bytes == 2, uint16_t, uint32_t>;
constexpr uint32_t INDEX_BYTES = idx_bytes;

// ---- Regime A geometry ----
constexpr uint32_t seg_div = segment_elems == 0 ? 1 : segment_elems;
constexpr uint32_t segs_per_tile = TILE_ELEMS / seg_div;
constexpr uint32_t idx_seg_bytes = segment_elems * INDEX_BYTES;
constexpr uint32_t out_seg_bytes = segment_elems * elem_bytes;

// Byte offset within x's tile page (and the page's tile column) of element i of the row that
// output storage position p (in its out tile) lies in. f = face of p, r = row in face of p.
FORCE_INLINE uint32_t clamp_index(uint32_t i) { return i < width ? i : width - 1; }

FORCE_INLINE uint32_t x_elem_byte_off(uint32_t p, uint32_t i) {
    const uint32_t f = p / FACE_ELEMS;
    const uint32_t r = (p % FACE_ELEMS) / FACE_DIM;
    const uint32_t ic = i % TILE_DIM;
    return (((f / 2) * 2 + ic / FACE_DIM) * FACE_ELEMS + r * FACE_DIM + ic % FACE_DIM) * elem_bytes;
}

// ---- Regime B geometry ----
// Work split and block are separate knobs: a core owns a contiguous range of q-row units (q sets
// the balance), and walks it in row groups of up to R rows that never cross an R-aligned row
// boundary (R sets the CB page and the NoC transfer: one piece of `rows * 16 * e` bytes per tile
// face column). The CB page keeps the R-row stride, so only the group's row count is runtime.
constexpr uint32_t R = rows_per_group == 0 ? 1 : rows_per_group;
constexpr uint32_t Q = row_quantum == 0 ? 1 : row_quantum;
constexpr uint32_t rows_per_half = R < FACE_DIM ? R : FACE_DIM;  // Rh
constexpr uint32_t num_halves = R == TILE_DIM ? 2 : 1;
constexpr uint32_t x_slot_bytes = rows_per_half * FACE_DIM * elem_bytes;  // one (tile, face column) slot
constexpr uint32_t idx_slot_bytes = rows_per_half * FACE_DIM * INDEX_BYTES;
constexpr uint32_t out_slot_bytes = rows_per_half * FACE_DIM * elem_bytes;
static_assert(TILE_DIM % R == 0, "gen_gather: rows_per_group must divide 32");
static_assert(R % Q == 0, "gen_gather: row_quantum must divide rows_per_group");
static_assert(R < TILE_DIM || Q == TILE_DIM, "gen_gather: whole-tile row groups take whole-tile units");
static_assert(
    regime != REGIME_ROW_GROUP_STREAM || elem_bytes <= idx_bytes,
    "gen_gather: out over idx in place needs e <= idx_bytes");

// Rows of the group starting at global row `row`: stops at the range end, at the R-aligned
// boundary, and — for the core's first group only — after `first_group_rows` rows, so the select
// starts after a short first read instead of waiting out a whole R-row group on a busy DRAM.
FORCE_INLINE uint32_t group_rows(uint32_t row, uint32_t row_end, uint32_t first_row) {
    const uint32_t block_end = (row & ~(R - 1)) + R;
    uint32_t end = row_end < block_end ? row_end : block_end;
    if (row == first_row && row + first_group_rows < end) {
        end = row + first_group_rows;
    }
    return end - row;
}

// Tile element offset of the first row of a row-group piece (face half fh, face column fc).
FORCE_INLINE uint32_t piece_elem_off(uint32_t fh, uint32_t fc, uint32_t rr0) {
    return (fh * 2 + fc) * FACE_ELEMS + rr0 * FACE_DIM;
}

// ---- Regime B select (shared by writer and reader: the group's slots are split between them) ----
// A "slot" is the unit of the select split and of the store: one (tile, face column) R-row piece
// for R <= 16, one whole tile for R = 32. Every slot is self-contained in place: out slot s is
// written from the byte start of idx slot s (stride idx_slot_stride_bytes, also for bf16), so the
// two RISC-Vs never touch each other's idx words and can select their slot ranges concurrently.
constexpr uint32_t num_select_slots = R == TILE_DIM ? tensor_k_tiles : 2 * tensor_k_tiles;
constexpr uint32_t idx_slot_stride_bytes = R == TILE_DIM ? TILE_ELEMS * INDEX_BYTES : R * FACE_DIM * INDEX_BYTES;
// Select slot ranges per RISC-V: reader [0, a), select TRISC t [a + t*b, a + (t+1)*b), writer the rest.
// The select TRISCs are UNPACK (t = 0) and PACK (t = 1): the two TRISCs whose firmware sets up CB
// interfaces (which is how they find the cb_x / cb_index pages).
constexpr uint32_t NUM_SELECT_TRISCS = 2;
constexpr uint32_t writer_select_first = reader_select_slots + NUM_SELECT_TRISCS * trisc_select_slots;
static_assert(writer_select_first <= num_select_slots, "gen_gather: reader + TRISC select slots exceed the group's");
constexpr uint32_t x_page_bytes = R * tensor_w_tiles * TILE_DIM * elem_bytes;
constexpr uint32_t idx_page_bytes = R * tensor_k_tiles * TILE_DIM * INDEX_BYTES;

// Compiler-only memory fence: no load/store is moved across it.
FORCE_INLINE void compiler_fence() { asm volatile("" ::: "memory"); }

// Element offset, inside one row of the resident row group, of x column i (already clamped).
// The group holds [wt][fc][Rh rows][16]; for R <= 16 that collapses to (i & ~15) * R + (i & 15).
FORCE_INLINE uint32_t group_col_off(uint32_t i) {
    if constexpr (R <= FACE_DIM) {
        return (i & ~(FACE_DIM - 1)) * R + (i & (FACE_DIM - 1));
    } else {
        return (i / TILE_DIM) * (R * TILE_DIM) + ((i / FACE_DIM) & 1) * (rows_per_half * FACE_DIM) +
               (i & (FACE_DIM - 1));
    }
}

// Selects one 16-wide face row: out[c] = x_row[col(clamp(idx[c]))].
// Aliasing (in place, j*e <= j*4 from the slot start): all 16 idx (and x) loads precede the 16
// stores; out[j..j+15] covers bytes [j*e, (j+16)*e), i.e. idx words < j+16, all read by then (rows
// run in ascending j). The compiler fence pins that order, also for bf16, whose uint16-over-uint32
// stores strict aliasing would otherwise let the compiler move.
FORCE_INLINE void select_face_row(const elem_t* x_row, const idx_t* idx, elem_t* out) {
    elem_t v[FACE_DIM];
#pragma GCC unroll 16
    for (uint32_t c = 0; c < FACE_DIM; ++c) {
        v[c] = x_row[group_col_off(clamp_index(idx[c]))];
    }
    compiler_fence();
#pragma GCC unroll 16
    for (uint32_t c = 0; c < FACE_DIM; ++c) {
        out[c] = v[c];
    }
}

// select_row_group over slots [s0, s1): out over the idx page in place, `rows` face rows per slot.
// x and idx share the slot layout [tile][fc][R-row slot][16], so row rr of a slot reads x row rr
// (at x_rows + rr*16 [+ half]) and the column offset is position-independent.
FORCE_INLINE void select_slots(uint32_t x_l1, uint32_t idx_l1, uint32_t rows, uint32_t s0, uint32_t s1) {
    const elem_t* x_rows = reinterpret_cast<const elem_t*>(x_l1);
    for (uint32_t s = s0; s < s1; ++s) {
        const idx_t* idx = reinterpret_cast<const idx_t*>(idx_l1 + s * idx_slot_stride_bytes);
        elem_t* out = reinterpret_cast<elem_t*>(idx_l1 + s * idx_slot_stride_bytes);
        if constexpr (R == TILE_DIM) {
            constexpr uint32_t x_half_elems = 2 * FACE_ELEMS;  // second face-row half of a whole tile
            for (uint32_t half = 0; half < num_halves; ++half) {
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    const elem_t* x_row = x_rows + half * x_half_elems;
                    for (uint32_t rr = 0; rr < FACE_DIM; ++rr) {
                        select_face_row(x_row, idx, out);
                        idx += FACE_DIM;
                        out += FACE_DIM;
                        x_row += FACE_DIM;
                    }
                }
            }
        } else {
            const elem_t* x_row = x_rows;
            for (uint32_t rr = 0; rr < rows; ++rr) {
                select_face_row(x_row, idx, out);
                idx += FACE_DIM;
                out += FACE_DIM;
                x_row += FACE_DIM;
            }
        }
    }
}

#if !defined(COMPILE_FOR_TRISC)
// store_row_group over slots [s0, s1): one write per slot of the group's rows (from idx slot starts).
template <typename Accessor>
FORCE_INLINE void store_slots(
    const Accessor& out_acc, uint32_t idx_l1, uint32_t row, uint32_t rows, uint32_t s0, uint32_t s1) {
    const uint32_t row_tile = row / TILE_DIM;
    for (uint32_t s = s0; s < s1; ++s) {
        const uint32_t l1 = idx_l1 + s * idx_slot_stride_bytes;
        if constexpr (R == TILE_DIM) {
            noc_async_write(l1, out_acc.get_noc_addr(row_tile * tensor_k_tiles + s), TILE_ELEMS * elem_bytes);
        } else {
            const uint32_t fh = (row % TILE_DIM) / FACE_DIM;
            const uint32_t rr0 = row % FACE_DIM;
            noc_async_write(
                l1,
                out_acc.get_noc_addr(row_tile * tensor_k_tiles + s / 2, piece_elem_off(fh, s % 2, rr0) * elem_bytes),
                rows * FACE_DIM * elem_bytes);
        }
    }
}
#endif

}  // namespace g6
