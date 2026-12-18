// GDP decode stage, data-movement side: helpers the reader / writer (or a fused block program's movers) call.
//
// Item tile (cb_x, bf16): row r holds the head's conv channels 32r..32r+31 (q 0-3, k_j 4+4j..7+4j, v_j 16+2j..17+2j),
// rows 22-31 zero. z goes to row 3 of cb_z (2 tiles). The gate logits are expanded into cb_gt:
//   tile 0 = decay logit everywhere; tile 1 [r, c] = beta_c (c < 3), +60 (c == 3), -60 (c > 3);
//   tile 2 [r, c] = beta_r (r < 3), +60 (r == 3), -60 (r > 3)    (sigmoid(+-60) = 1 / 0 in fp32)
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "gdp_cbs.h"

namespace gdp {

constexpr uint32_t BF16_TILE = 2048, FP32_TILE = 4096, FACE_BYTES = 512, HALF_ROW = 32;
constexpr uint16_t BF16_P60 = 0x4270, BF16_M60 = 0xC270;
constexpr uint32_t ITEM_ROWS = 22;  // conv-channel rows of the item tile
constexpr uint32_t HEAD_PROJ_TILES = 24, GATE_TILE = 144, PROJ_TILES = 145;

// byte offset of (row, col 0 or 16) inside a 32x32 bf16 tile
FORCE_INLINE uint32_t row_off(uint32_t row, uint32_t half) {
    return (((row >> 4) * 2 + half) * 256 + (row & 15) * 16) * 2;
}

FORCE_INLINE void copy32(uint32_t dst, uint32_t src) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        d[i] = s[i];
    }
}

// copies row `src_row` of the bf16 tile at `src` into row `dst_row` of the bf16 tile at `dst`
FORCE_INLINE void copy_row(uint32_t dst, uint32_t dst_row, uint32_t src, uint32_t src_row) {
    copy32(dst + row_off(dst_row, 0), src + row_off(src_row, 0));
    copy32(dst + row_off(dst_row, 1), src + row_off(src_row, 1));
}

FORCE_INLINE void fill_words(uint32_t addr, uint32_t words, uint32_t value) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < words; ++i) {
        d[i] = value;
    }
}

FORCE_INLINE uint16_t bf16_at(uint32_t tile, uint32_t row, uint32_t col) {
    volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile + row_off(row, col >> 4));
    return p[col & 15];
}

// one face row (16 bf16) filled with: per column value v(c) for c in [c0, c0+16)
FORCE_INLINE void set_face_row(uint32_t addr, const uint16_t* vals) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < 8; ++i) {
        d[i] = uint32_t(vals[2 * i]) | (uint32_t(vals[2 * i + 1]) << 16);
    }
}

// Expands the 4 gate logits (decay, beta0..2; raw bf16 bits) into the 3 cb_gt tiles at `gt`.
FORCE_INLINE void expand_gates(uint32_t gt, uint16_t dlog, uint16_t b0, uint16_t b1, uint16_t b2) {
    fill_words(gt, BF16_TILE / 4, uint32_t(dlog) | (uint32_t(dlog) << 16));
    // tile 1: by column
    uint16_t lo[16], hi[16];
    for (uint32_t c = 0; c < 16; ++c) {
        lo[c] = BF16_M60;
        hi[c] = BF16_M60;
    }
    lo[0] = b0;
    lo[1] = b1;
    lo[2] = b2;
    lo[3] = BF16_P60;
    const uint32_t t1 = gt + BF16_TILE;
    for (uint32_t r = 0; r < 32; ++r) {
        set_face_row(t1 + row_off(r, 0), lo);
        set_face_row(t1 + row_off(r, 1), hi);
    }
    // tile 2: by row
    const uint32_t t2 = gt + 2 * BF16_TILE;
    const uint16_t rv[4] = {b0, b1, b2, BF16_P60};
    for (uint32_t r = 0; r < 32; ++r) {
        const uint16_t v = r < 4 ? rv[r] : BF16_M60;
        const uint32_t w = uint32_t(v) | (uint32_t(v) << 16);
        fill_words(t2 + row_off(r, 0), 8, w);
        fill_words(t2 + row_off(r, 1), 8, w);
    }
}

// Projection tile of item-tile row r (0..21) of local head h in the chip's projection (j-major layout, 145 tiles):
//   q: tiles 4h+kt | k_j: 24 + (6j+h)*4 + kt | v_j: 96 + (6j+h)*2 + vt | z: 132 + 2h + t | gates: tile 144
//   (gate tile: col h = decay logit, col 8 + 6j + h = beta logit j).
FORCE_INLINE uint32_t proj_tile_of_row(uint32_t h, uint32_t r) {
    if (r < 4) {
        return 4 * h + r;
    }
    if (r < 16) {
        const uint32_t j = (r - 4) >> 2, kt = (r - 4) & 3;
        return 24 + (6 * j + h) * 4 + kt;
    }
    const uint32_t j = (r - 16) >> 1, vt = (r - 16) & 1;
    return 96 + (6 * j + h) * 2 + vt;
}
constexpr uint32_t Z_TILE0 = 132;

// Builds cb_x / cb_z / cb_gt for user row `u`, local head `h` from the head's 24 projection tiles (in item-tile
// row order: rows 0..21, then z tiles 22, 23) and the gate tile (24), bf16 tiles in L1 at `prj` (tile i at
// prj + i*2048). The caller has reserved cb_x (1), cb_z (2), cb_gt (3); rows of cb_x / cb_z outside the copied ones
// must be zero.
FORCE_INLINE void build_item_from_projection(uint32_t prj, uint32_t u, uint32_t h) {
    const uint32_t x = get_write_ptr(cb_x);
    for (uint32_t r = 0; r < ITEM_ROWS; ++r) {
        copy_row(x, r, prj + r * BF16_TILE, u);
    }
    const uint32_t z = get_write_ptr(cb_z);
    copy_row(z, 3, prj + 22 * BF16_TILE, u);
    copy_row(z + BF16_TILE, 3, prj + 23 * BF16_TILE, u);
    const uint32_t gtile = prj + 24 * BF16_TILE;
    expand_gates(
        get_write_ptr(cb_gt),
        bf16_at(gtile, u, h),
        bf16_at(gtile, u, 8 + h),
        bf16_at(gtile, u, 14 + h),
        bf16_at(gtile, u, 20 + h));
}

// Zeroes cb_x and cb_z (one page each, constant address): call once before the first item.
FORCE_INLINE void zero_item_buffers() {
    fill_words(get_write_ptr(cb_x), BF16_TILE / 4, 0);
    fill_words(get_write_ptr(cb_z), 2 * BF16_TILE / 4, 0);
}

}  // namespace gdp
