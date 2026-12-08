// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant index_copy_cols (regime cols_dest_rmw): the argument layout and the unit / block partition both
// kernels share.
//
// Single source of truth on the device side. The host list that fills it is
// aten_scatter_program_descriptor.py::COLS_ARGS (same order); keep the two in step. Every shape scalar is a common
// runtime arg (the generic_op hash covers CT args and CB sizes only).
//
// Work: x[b, h, clamp(index[k])] = src[b, h, k]. An ownership *unit* is `unit_rows` consecutive rows of one matrix
// (unit_rows divides 16: never crossing a face-row half) x one column group of `group_cols` x tile columns, numbered
//   u = group * row_units + (b * units_per_matrix + row_band).
// Each core owns a contiguous range of units, so every x byte is read-modified-written by exactly one core; it walks
// them as steps (decode_step: consecutive units in one face-row half merged).
// The entries (src tile columns) are walked in blocks of `block_src_cols`; per block every step of the core runs once
// (block outer, step inner), so a block's index load and plan serve every step of the core.

#pragma once

#include <cstdint>

namespace index_copy_cols {

namespace common_arg {
constexpr uint32_t index_addr = 0;        // index buffer (int32, TILE)
constexpr uint32_t src_addr = 1;          // src buffer (x.dtype, TILE)
constexpr uint32_t x_addr = 2;            // x buffer, written in place
constexpr uint32_t W = 3;                 // x.size(-1): entries are clamped to [0, W - 1]
constexpr uint32_t H = 4;                 // rows per matrix (1 for a 1-D x)
constexpr uint32_t Ht = 5;                // ceil(H / 32): tile rows per matrix (x and src)
constexpr uint32_t Wt_x = 6;              // x tile columns (ceil(W / 32))
constexpr uint32_t Nt = 7;                // src tile columns = index tiles (ceil(n / 32))
constexpr uint32_t unit_rows = 8;         // rows per unit (divides 16)
constexpr uint32_t units_per_matrix = 9;  // ceil(H / unit_rows)
constexpr uint32_t row_units = 10;        // matrices x units_per_matrix
constexpr uint32_t group_cols = 11;       // x tile columns per column group
constexpr uint32_t block_src_cols = 12;   // block extent knob: src tile columns (32 entries each) per block
constexpr uint32_t x_slots = 13;          // cb_x_pieces slots: distinct x tile columns one (unit, block) can touch
constexpr uint32_t value_bits = 14;       // value_src: the number's bits in x's dtype (low bits); unused for a tensor
constexpr uint32_t n = 15;                // index entries (partial_tiles: the last index tile holds n - 32 (Nt - 1))
}  // namespace common_arg

namespace core_arg {
constexpr uint32_t u_begin = 0;     // first unit of this core
constexpr uint32_t core_units = 1;  // units this core owns (0: the core exits)
}  // namespace core_arg

// A *step* of a core: its consecutive units that lie in one face-row half of one tile row of one matrix and one
// column group, merged — one piece per touched x tile column. With small units the core split balances to a unit while
// a core's rows still move as whole halves where its range allows.
struct Step {
    uint32_t units;  // units this step covers
    uint32_t group;  // column group
    uint32_t b;      // matrix
    uint32_t ht;     // tile row
    uint32_t rh;     // face-row half (0: faces 0 / 1, 1: faces 2 / 3)
    uint32_t r0;     // first row inside the half
    uint32_t v;      // rows (valid rows only: a matrix's rows past H are never covered)
    bool tail_free;  // the rows of the half past r0 + v are x's padding (owned by nobody)
};

// The step starting at unit u of a core whose range ends at u_end (shared by both kernels: identical walks).
inline Step decode_step(
    uint32_t u, uint32_t u_end, uint32_t row_units, uint32_t units_per_matrix, uint32_t unit_rows, uint32_t H) {
    constexpr uint32_t tile_rows = 32;
    constexpr uint32_t face_rows = 16;
    Step step;
    step.group = u / row_units;
    const uint32_t ru = u - step.group * row_units;
    step.b = ru / units_per_matrix;
    const uint32_t start = (ru - step.b * units_per_matrix) * unit_rows;  // first row inside the matrix
    const uint32_t half_end_row = (start / face_rows + 1) * face_rows;
    const uint32_t end_row = half_end_row < H ? half_end_row : H;  // the half's last valid row + 1
    const uint32_t units_left_in_half = (end_row - start + unit_rows - 1) / unit_rows;
    const uint32_t units_left_in_core = u_end - u;
    step.units = units_left_in_half < units_left_in_core ? units_left_in_half : units_left_in_core;
    const uint32_t step_end = start + step.units * unit_rows;
    step.v = (step_end < end_row ? step_end : end_row) - start;
    step.ht = start / tile_rows;
    step.rh = (start % tile_rows) / face_rows;
    step.r0 = start % face_rows;
    step.tail_free = start + step.v == H;
    return step;
}

// cb_cols_plan (written by the writer, read by both kernels):
//   [header 16 B: number of runs][column -> slot map: group_cols u16, padded to 16 B]
//   [touched: x_slots x {x tile column, column halves}][runs: <= 32 * block_src_cols x {src offset, x offset, length}]
struct PlanLayout {
    uint32_t header;
    uint32_t col_slot;
    uint32_t touched;
    uint32_t runs;
};
inline PlanLayout plan_layout(uint32_t plan_l1, uint32_t group_cols, uint32_t x_slots) {
    PlanLayout layout;
    layout.header = plan_l1;
    layout.col_slot = plan_l1 + 16;
    layout.touched = layout.col_slot + (2 * group_cols + 15) / 16 * 16;
    layout.runs = layout.touched + 2 * sizeof(uint32_t) * x_slots;
    return layout;
}

// place_columns is shared by the two data-movement RISCs (the RISC-V loads are the bound: Blackhole's RISC L1 data
// cache is off, every load waits out the L1 latency): the writer places rows [0, writer_rows(v)) of a step, the reader
// rows [writer_rows(v), v). Disjoint rows, so no element is written by both.
inline uint32_t writer_rows(uint32_t v) { return v / 2; }

// The block partition of the entries, shared by the reader (reserve / push) and the writer (wait / pop).
inline uint32_t num_blocks(uint32_t Nt, uint32_t block_src_cols) { return (Nt + block_src_cols - 1) / block_src_cols; }
inline uint32_t block_cols(uint32_t Nt, uint32_t block_src_cols, uint32_t block) {
    const uint32_t rest = Nt - block * block_src_cols;
    return rest < block_src_cols ? rest : block_src_cols;
}
// The entries of a block: its tile columns' 32 each, the last block's capped at n (the index's padding is never an
// entry).
inline uint32_t block_entries(uint32_t n, uint32_t block_src_cols, uint32_t block, uint32_t cols) {
    const uint32_t rest = n - block * block_src_cols * 32;
    return rest < cols * 32 ? rest : cols * 32;
}

}  // namespace index_copy_cols
