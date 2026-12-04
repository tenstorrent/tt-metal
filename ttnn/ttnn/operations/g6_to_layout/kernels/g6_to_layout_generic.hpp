// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// generic_relayout: the TILE <-> ROW_MAJOR program of every call the specialised regimes do not take
// (any element size of 1, 2 or 4 bytes, any rank, any interleaved / sharded / ND-sharded placement of
// either side, any pad value, a caller's core set). Both sides are reached through TensorAccessor page
// ids, so the kernels never see a bank or a shard.
//
// Views. The ROW_MAJOR side is rows of W elements (every dim but the last folds into the row index),
// each row cut into pages of row_page_elems elements (the whole row when interleaved or height
// sharded, the shard width when width / block / ND sharded): page id = row * pages_per_row + col /
// row_page_elems. The TILE side is the standard tile grid of the padded tensor: tile-row g = b *
// image_rows_tiles + ht of image b, tile id = g * tensor_cols_tiles + t.
//
// Work unit: tile-row g, tile columns [t0, t0 + block_tiles) (the last unit of a tile-row is shorter);
// a core takes a contiguous run of units. Every CB handshake moves the nominal block_tiles pages.
//
// Row pieces: a row's columns in a unit, cut at page edges. Each piece is one NoC transfer between its
// page and the core's bounce area, placed at an L1 address with the page address's low 6 bits (the
// NoC needs src and dst to agree modulo the DRAM read alignment); the RISC moves the piece between the
// bounce area and the tile faces. The tile padding (rows past H, columns past W) carries pad_word.

#pragma once

#include <cstdint>

namespace g6_generic {

constexpr uint32_t TILE_HW = 32;
constexpr uint32_t FACE_HW = 16;
constexpr uint32_t PIECE_ALIGN = 64;

// Shared compile-time args (identical prefix for reader, writer and compute).
constexpr uint32_t elem_bytes = get_compile_time_arg_val(0);  // ROW_MAJOR side element size
constexpr uint32_t image_rows_tiles = get_compile_time_arg_val(1);
constexpr uint32_t tensor_cols_tiles = get_compile_time_arg_val(2);
constexpr uint32_t height = get_compile_time_arg_val(3);  // logical H of one image
constexpr uint32_t width = get_compile_time_arg_val(4);   // logical W
constexpr uint32_t row_page_elems = get_compile_time_arg_val(5);
constexpr uint32_t pages_per_row = get_compile_time_arg_val(6);
constexpr uint32_t block_tiles = get_compile_time_arg_val(7);
constexpr uint32_t units_per_tile_row = get_compile_time_arg_val(8);
constexpr uint32_t next_ct_arg = 9;

constexpr uint32_t face_row_bytes = FACE_HW * elem_bytes;
constexpr uint32_t face_bytes = FACE_HW * face_row_bytes;
constexpr uint32_t rm_tile_bytes = 4 * face_bytes;  // a tile of the ROW_MAJOR side's dtype

struct Unit {
    uint32_t tile_row;  // g
    uint32_t t0;        // first tile column
    uint32_t tiles;     // tiles of the unit (<= block_tiles)
    uint32_t live;      // live rows of the tile-row
    uint32_t row0;      // ROW_MAJOR row of the tile-row's first row
    uint32_t c_begin;   // first column
    uint32_t c_end;     // one past the last live column
};

FORCE_INLINE Unit unit_of(uint32_t u) {
    Unit x;
    x.tile_row = u / units_per_tile_row;
    const uint32_t k = u - x.tile_row * units_per_tile_row;
    x.t0 = k * block_tiles;
    x.tiles = (tensor_cols_tiles - x.t0 < block_tiles) ? tensor_cols_tiles - x.t0 : block_tiles;
    const uint32_t image = x.tile_row / image_rows_tiles;
    const uint32_t ht = x.tile_row - image * image_rows_tiles;
    const uint32_t h0 = ht * TILE_HW;
    x.live = (height - h0 < TILE_HW) ? height - h0 : TILE_HW;
    x.row0 = image * height + h0;
    x.c_begin = x.t0 * TILE_HW;
    const uint32_t c_end = (x.t0 + x.tiles) * TILE_HW;
    x.c_end = c_end < width ? c_end : width;
    return x;
}

// Byte offset of element (r, cc) of a 32 x 32 tile (faces 0 1 / 2 3, rows of 16 within a face).
FORCE_INLINE uint32_t tile_offset(uint32_t r, uint32_t cc) {
    const uint32_t face = ((r >> 4) << 1) | (cc >> 4);
    return face * face_bytes + (r & 15) * face_row_bytes + (cc & 15) * elem_bytes;
}

// Next L1 address at or after `cursor` whose low 6 bits equal those of the NoC address.
FORCE_INLINE uint32_t piece_slot(uint32_t cursor, uint64_t noc_addr) {
    return cursor + ((static_cast<uint32_t>(noc_addr) - cursor) & (PIECE_ALIGN - 1));
}

// The RISC moves the reorder's bytes; its L1 loads have a latency of several cycles, so the word path issues
// four independent loads before their stores (the bytes were landed by the NoC behind a barrier and an
// invalidate_l1_cache, and are read by the NoC only after a later flush, so no volatile access is needed).
FORCE_INLINE void copy_bytes(uint32_t dst, uint32_t src, uint32_t n) {
    if (((dst | src | n) & 3) == 0) {
        tt_l1_ptr uint32_t* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
        const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
        uint32_t words = n / 4;
        while (words >= 4) {
            const uint32_t a = s[0], b = s[1], c = s[2], e = s[3];
            d[0] = a;
            d[1] = b;
            d[2] = c;
            d[3] = e;
            s += 4;
            d += 4;
            words -= 4;
        }
        while (words-- > 0) {
            *d++ = *s++;
        }
    } else if (((dst | src | n) & 1) == 0) {
        volatile tt_l1_ptr uint16_t* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        volatile tt_l1_ptr uint16_t* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        for (uint32_t i = 0; i < n / 2; ++i) {
            d[i] = s[i];
        }
    } else {
        volatile tt_l1_ptr uint8_t* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
        volatile tt_l1_ptr uint8_t* s = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
        for (uint32_t i = 0; i < n; ++i) {
            d[i] = s[i];
        }
    }
}

// Walks the row pieces of one unit in a fixed order: f(r, c, stop, page_id, page_offset_bytes).
template <typename F>
FORCE_INLINE void for_each_piece(const Unit& x, F&& f) {
    for (uint32_t r = 0; r < x.live; ++r) {
        const uint32_t row = x.row0 + r;
        uint32_t c = x.c_begin;
        while (c < x.c_end) {
            const uint32_t p = c / row_page_elems;
            const uint32_t pc0 = p * row_page_elems;
            const uint32_t page_end = pc0 + row_page_elems;
            const uint32_t stop = page_end < x.c_end ? page_end : x.c_end;
            f(r, c, stop, row * pages_per_row + p, (c - pc0) * elem_bytes);
            c = stop;
        }
    }
}

// The face-row runs of piece [c, stop) of row r: g(byte offset within the unit's tiles, byte offset
// within the piece, bytes).
template <typename G>
FORCE_INLINE void for_each_run(const Unit& x, uint32_t r, uint32_t c, uint32_t stop, G&& g) {
    uint32_t cc = c;
    while (cc < stop) {
        const uint32_t face_row_end = (cc | (FACE_HW - 1)) + 1;
        const uint32_t run_end = face_row_end < stop ? face_row_end : stop;
        const uint32_t j = cc / TILE_HW - x.t0;
        g(j * rm_tile_bytes + tile_offset(r, cc & (TILE_HW - 1)), (cc - c) * elem_bytes, (run_end - cc) * elem_bytes);
        cc = run_end;
    }
}

}  // namespace g6_generic
