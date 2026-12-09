// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, the src-tile split (variants index_copy_rows and index_copy_outer): the argument layouts of its
// kernels — the shared src-tile reader, the rows writer and the outer writer.
//
// Single source of truth on the device side. The host lists that fill them are
// aten_scatter_program_descriptor.py::{COMMON_ARGS, SRC_READER_ARGS, OUTER_WRITER_ARGS} (same order); keep each pair
// in step.
//
// Common runtime args (one list per kernel for every core of the launch rectangle):
//   every shape scalar is a runtime arg, so a new prefill length / decode position
//   reuses the compiled kernels (the generic_op hash covers CT args and CB sizes only).
// Per-core runtime args (every kernel of the split): this core's contiguous range of src tiles.

#pragma once

#include <cstdint>

// Per-phase device zones of the src-tile split's kernels, compiled out unless the host sets the ROWS_ZONES define (env
// ATEN_ROWS_ZONES=1, aten_scatter_program_descriptor.py). Phase-level only (the per-RISC marker budget).
#if defined(ROWS_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define ROWS_ZONE(name) DeviceZoneScopedN(name)
#else
#define ROWS_ZONE(name)
#endif

namespace index_copy_rows {

// The rows writer's common args.
namespace common_arg {
constexpr uint32_t index_addr = 0;         // index buffer (int32, TILE)
constexpr uint32_t src_addr = 1;           // src buffer (x.dtype, TILE)
constexpr uint32_t x_addr = 2;             // x buffer, written in place
constexpr uint32_t n = 3;                  // index entries = src rows per matrix
constexpr uint32_t H = 4;                  // x.size(dim): positions are clamped to [0, H - 1]
constexpr uint32_t Ht_x = 5;               // ceil(H / 32): x tile rows per matrix
constexpr uint32_t Ht_s = 6;               // ceil(n / 32): src tile rows (bands) per matrix
constexpr uint32_t Wt = 7;                 // tile columns (ceil(W / 32))
constexpr uint32_t block_src_tiles = 8;    // block extent knob on the flattened src_tile axis
constexpr uint32_t index_pages = 9;        // cb_index_entries slots (one per band a block touches, <= Ht_s)
constexpr uint32_t value_bits = 10;        // value_src: the number's bits in x's dtype (low bits); unused for a tensor
constexpr uint32_t Wv = 11;                // valid columns of the last tile column (1..32; < 32: partial_tiles)
constexpr uint32_t split_min_writes = 12;  // R6: a block's estimated writes from which both RISCs issue them
}  // namespace common_arg

// The src-tile reader's common args (rows and outer): src's own row geometry. rows (Refinement 6): followed by the
// rows writer's common args (common_arg, at base reader_arg::count), read only when the reader takes half the writes.
// rows: src_rows = n (src.shape[-2] = the index length); outer: src_rows = x.shape[-2] (whole tiles).
namespace reader_arg {
constexpr uint32_t src_addr = 0;         // src buffer (x.dtype, TILE)
constexpr uint32_t src_rows = 1;         // src.shape[-2]: rows per src matrix (only the last tile row can be partial)
constexpr uint32_t src_tile_rows = 2;    // ceil(src_rows / 32)
constexpr uint32_t src_tile_cols = 3;    // ceil(src.shape[-1] / 32)
constexpr uint32_t block_src_tiles = 4;  // block extent knob on the flattened src_tile axis
constexpr uint32_t src_cols_valid = 5;   // valid columns of src's last tile column (1..32; < 32: partial_tiles)
constexpr uint32_t count = 6;            // rows (Refinement 6): the rows writer's common args follow, at this base
}  // namespace reader_arg

// The outer writer's common args (index_copy_outer: src page g = (a * n + k) * slice_tiles + s goes whole to x page
// (a * D + clamp(index[k])) * slice_tiles + s). A matrix ending mid-tile (partial_tiles): its last tile row / column
// carries padding, zeroed in L1 before the whole-tile write (the reader for a src tensor, the value tiles here).
namespace outer_arg {
constexpr uint32_t index_addr = 0;       // index buffer (int32, TILE)
constexpr uint32_t x_addr = 1;           // x buffer, written in place
constexpr uint32_t n = 2;                // index entries
constexpr uint32_t D = 3;                // x.size(dim): entries are clamped to [0, D - 1]
constexpr uint32_t slice_tiles = 4;      // tiles of one slice (the dims after dim, last two in tiles)
constexpr uint32_t block_src_tiles = 5;  // block extent knob (the same value the reader gets)
constexpr uint32_t value_bits = 6;       // value_src: the number's bits in x's dtype (low bits); unused for a tensor
constexpr uint32_t Ht = 7;               // tile rows of one matrix (ceil(x.shape[-2] / 32))
constexpr uint32_t Wt = 8;               // tile columns of one matrix (ceil(x.shape[-1] / 32))
constexpr uint32_t Hv = 9;               // valid rows of a matrix's last tile row (1..32; < 32: partial_tiles)
constexpr uint32_t Wv = 10;              // valid columns of a matrix's last tile column (1..32)
}  // namespace outer_arg

namespace core_arg {
constexpr uint32_t g_begin = 0;         // first src tile (src page order) of this core
constexpr uint32_t core_src_tiles = 1;  // src tiles this core owns (0: the core exits)
}  // namespace core_arg

// Ceil division for the kernels' block bookkeeping.
inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// The block partition of a core's range, shared by the reader (reserve / push) and the writer (wait / pop) so the two
// can never disagree: blocks of the nominal `block_src_tiles` (the CB quantum), the last one ragged.
inline uint32_t num_blocks(uint32_t core_src_tiles, uint32_t block_src_tiles) {
    return div_up(core_src_tiles, block_src_tiles);
}
inline uint32_t block_extent(uint32_t core_src_tiles, uint32_t block_src_tiles, uint32_t block) {
    const uint32_t rest = core_src_tiles - block * block_src_tiles;
    return rest < block_src_tiles ? rest : block_src_tiles;
}

// v_t = e_t: the valid src rows (= index entries) of band t; only the last band of a matrix can be partial.
inline uint32_t band_valid_rows(uint32_t n, uint32_t t, uint32_t tile_rows) {
    const uint32_t rest = n - t * tile_rows;
    return rest < tile_rows ? rest : tile_rows;
}

}  // namespace index_copy_rows
