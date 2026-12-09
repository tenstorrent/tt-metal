// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Perf 2 / I7 (graduated from perf_experiments/col_select_pickers): the TRISC-safe part of the col_select picker
// kernels (no dataflow-API include), so NCRISC, BRISC and the three TRISCs run the same tile walk and the same element
// copy.
//
// Plan: per output tile the reader (NCRISC) publishes in an L1 ring (cb_plan, plan_depth pages of 32 words) the L1
// address of each output column's row-0 element in its staged source tile (face offset + column offset included).
// Every picker copies from those addresses: the plan is the only reader-private state the others need.
//
// Units: the unit's face rows, q = c * rows + r (c = column half 0 / 1 — only 0 when cols <= 16 —, row r0 + r).
// A unit is 16 (or, for the partial last face, cols - 16 c) elements of one output row: whole 16-B words of the page,
// so no two pickers ever store into the same L1 word. The unit's owner also zeroes the tail of a partial face row
// (columns n..15) right after its elements (program order on one RISC). Picker p takes units
// [cum[p] * nu / 256, cum[p + 1] * nu / 256) (host CT split points).

#include <stdint.h>
#include <type_traits>

#include "internal/risc_attribs.h"

#ifndef FORCE_INLINE
#define FORCE_INLINE inline __attribute__((always_inline))
#endif

namespace cs {

constexpr uint32_t TILE_HEIGHT = 32;
constexpr uint32_t TILE_WIDTH = 32;
constexpr uint32_t FACE_HEIGHT = 16;
constexpr uint32_t FACE_WIDTH = 16;
constexpr uint32_t PLAN_BYTES = TILE_WIDTH * sizeof(uint32_t);

// Work unit w = (vrow, C) with vrow = row_tile * rsplit + h: output tile (row_tile, C) whole (rsplit 1) or its row
// half h (rsplit 2: rows 16h..16h+15 = faces 2h, 2h + 1, one contiguous half of the tile page).
struct Tile {
    uint32_t vrow;      // block key: row_tile * rsplit + h
    uint32_t row_tile;  // m * tensor_row_tiles + R: x's and the output's tile row
    uint32_t col_tile;  // C
    uint32_t page;      // output page row_tile * out_col_tiles + C
    uint32_t r0;        // first tile row of the unit (0 or 16)
    uint32_t rows;      // valid rows of the unit (rsplit 1: <= 32; rsplit 2: <= 16, may be 0)
    uint32_t cols;      // valid output columns of tile column C
};

template <uint32_t rsplit>
inline Tile tile_at(
    uint32_t w, uint32_t out_col_tiles, uint32_t tensor_row_tiles, uint32_t tensor_rows, uint32_t num_ids) {
    static_assert(rsplit == 1 || rsplit == 2);
    Tile t;
    t.vrow = w / out_col_tiles;
    t.col_tile = w - t.vrow * out_col_tiles;
    t.row_tile = rsplit == 1 ? t.vrow : t.vrow >> 1;
    const uint32_t h = t.vrow - t.row_tile * rsplit;
    t.page = t.row_tile * out_col_tiles + t.col_tile;
    const uint32_t r = t.row_tile % tensor_row_tiles;
    const uint32_t rows_left = tensor_rows - r * TILE_HEIGHT;
    const uint32_t trows = rows_left < TILE_HEIGHT ? rows_left : TILE_HEIGHT;
    if constexpr (rsplit == 1) {
        t.r0 = 0;
        t.rows = trows;
    } else {
        t.r0 = h * FACE_HEIGHT;
        const uint32_t left = trows > t.r0 ? trows - t.r0 : 0;
        t.rows = left < FACE_HEIGHT ? left : FACE_HEIGHT;
    }
    const uint32_t cols_left = num_ids - t.col_tile * TILE_WIDTH;
    t.cols = cols_left < TILE_WIDTH ? cols_left : TILE_WIDTH;
    return t;
}

// The bytes of a source tile the unit reads: from offset read_off (faces 2h, 2h + 1), read_len long (the valid face
// rows only: face 2h whole + face 2h + 1 rows 0..rows-1 when rows <= 16).
template <uint32_t face_row_bytes, uint32_t face_bytes, uint32_t tile_bytes>
FORCE_INLINE uint32_t read_off(const Tile& t) {
    return t.r0 != 0 ? 2 * face_bytes : 0;
}
template <uint32_t face_row_bytes, uint32_t face_bytes, uint32_t tile_bytes>
FORCE_INLINE uint32_t read_len(const Tile& t) {
    return t.rows > FACE_HEIGHT ? tile_bytes : (t.rows == 0 ? 0 : face_bytes + t.rows * face_row_bytes);
}

FORCE_INLINE uint32_t num_units(const Tile& t) { return (t.cols > FACE_WIDTH ? 2 : 1) * t.rows; }
FORCE_INLINE uint32_t picker_bound(uint32_t cum, uint32_t nu) { return (cum * nu) >> 8; }

// A CB stream counter (16-bit, modular) has reached n (wrap-safe while < 32768 counts are in flight).
FORCE_INLINE bool counter_reached(volatile uint32_t* counter, uint32_t n) {
    return static_cast<int16_t>(static_cast<uint16_t>(*counter) - static_cast<uint16_t>(n)) >= 0;
}

// Zero elements [c0, 16) of one face row at L1 address `row` (2-B store first when mid-word, then 4-B stores).
template <uint32_t elem_bytes, uint32_t face_row_bytes>
inline void zero_row_tail(uint32_t row, uint32_t c0) {
    uint32_t a = row + c0 * elem_bytes;
    if constexpr (elem_bytes == 2) {
        if (a & 2) {
            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a) = 0;
            a += 2;
        }
    }
    for (const uint32_t row_end = row + face_row_bytes; a < row_end; a += sizeof(uint32_t)) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a) = 0;
    }
}

// Copy units [q0, q1) of tile t from the plan's sources into the page. Loads of a batch are issued before its stores
// (the stores may alias the loads as far as the compiler knows: interleaving would pay the load-use latency per
// element).
template <uint32_t elem_bytes, uint32_t face_row_bytes, uint32_t face_bytes>
inline void pick_units(uint32_t plan_addr, uint32_t page, const Tile& t, uint32_t q0, uint32_t q1) {
    using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
    const tt_l1_ptr uint32_t* plan = reinterpret_cast<const tt_l1_ptr uint32_t*>(plan_addr);
    uint32_t q = q0;
    while (q < q1) {
        const uint32_t c = q >= t.rows ? 1 : 0;
        const uint32_t r0 = t.r0 + q - c * t.rows;
        const uint32_t run_end = (c + 1) * t.rows < q1 ? (c + 1) * t.rows : q1;
        const uint32_t r1 = r0 + (run_end - q);
        const uint32_t left = t.cols - c * FACE_WIDTH;
        const uint32_t n = left < FACE_WIDTH ? left : FACE_WIDTH;
        uint32_t a[FACE_WIDTH];
        for (uint32_t k = 0; k < n; ++k) {
            a[k] = plan[c * FACE_WIDTH + k];
        }
        const uint32_t dst_face = page + c * face_bytes;
        if (n == FACE_WIDTH) {
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t roff =
                    (r >= FACE_HEIGHT ? 2 * face_bytes : 0) + (r & (FACE_HEIGHT - 1)) * face_row_bytes;
                tt_l1_ptr elem_t* dst = reinterpret_cast<tt_l1_ptr elem_t*>(dst_face + roff);
                elem_t v[8];
#pragma GCC unroll 8
                for (uint32_t k = 0; k < 8; ++k) {
                    v[k] = *reinterpret_cast<const tt_l1_ptr elem_t*>(a[k] + roff);
                }
#pragma GCC unroll 8
                for (uint32_t k = 0; k < 8; ++k) {
                    dst[k] = v[k];
                }
#pragma GCC unroll 8
                for (uint32_t k = 0; k < 8; ++k) {
                    v[k] = *reinterpret_cast<const tt_l1_ptr elem_t*>(a[8 + k] + roff);
                }
#pragma GCC unroll 8
                for (uint32_t k = 0; k < 8; ++k) {
                    dst[8 + k] = v[k];
                }
            }
        } else {
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t roff =
                    (r >= FACE_HEIGHT ? 2 * face_bytes : 0) + (r & (FACE_HEIGHT - 1)) * face_row_bytes;
                tt_l1_ptr elem_t* dst = reinterpret_cast<tt_l1_ptr elem_t*>(dst_face + roff);
                for (uint32_t k = 0; k < n; ++k) {
                    dst[k] = *reinterpret_cast<const tt_l1_ptr elem_t*>(a[k] + roff);
                }
                asm volatile("" ::: "memory");  // the elements before the tail's zeros
                zero_row_tail<elem_bytes, face_row_bytes>(dst_face + roff, n);
            }
        }
        q = run_end;
    }
    asm volatile("" ::: "memory");  // the stores are issued before the caller's handshake
}

}  // namespace cs
