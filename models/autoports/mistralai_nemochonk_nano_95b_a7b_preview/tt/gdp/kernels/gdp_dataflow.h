// GDP decode stage, data-movement side: helpers the reader / writer (or a fused block program's movers) call.
//
// Item tile (cb_x, bf16): row r holds the head's conv channels 32r..32r+31 (q 0-3, k_j 4+4j..7+4j, v_j 16+2j..17+2j),
// rows 22-31 zero. z goes to row 3 of cb_z (2 tiles). The gate logits are expanded into cb_gt:
//   tile 0 = decay logit everywhere; tile 1 [r, c] = beta_c (c < 3), +60 (c == 3), -60 (c > 3);
//   tile 2 [r, c] = beta_r (r < 3), +60 (r == 3), -60 (r > 3)    (sigmoid(+-60) = 1 / 0 in fp32)
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "gdp_cbs.h"

namespace gdp {

constexpr uint32_t BF16_TILE = 2048, FP32_TILE = 4096, FACE_BYTES = 512, HALF_ROW = 32;
constexpr uint16_t BF16_P60 = 0x4270, BF16_M60 = 0xC270;
constexpr uint32_t ITEM_ROWS = 22;  // conv-channel rows of the item tile
constexpr uint32_t CH_BYTES = 704 * 2;  // one head's conv channels, bf16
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

// Expands the 4 gate logits (decay, beta0..2; raw bf16 bits) into face 0 of the 3 cb_gt tiles at `gt` (faces 1..3
// stay zero: zero_item_buffers). Tile 0: decay logit over face 0; tile 1 row r: (b0, b1, b2, +60, -60 x 12);
// tile 2 row r: b_r (r < 3), +60 (r == 3), -60 (r > 3).  sigmoid(+-60) = 1 / 0 in fp32.
FORCE_INLINE void expand_gates(uint32_t gt, uint16_t dlog, uint16_t b0, uint16_t b1, uint16_t b2) {
    fill_words(gt, FACE_BYTES / 4, uint32_t(dlog) | (uint32_t(dlog) << 16));
    uint16_t lo[16];
    for (uint32_t c = 0; c < 16; ++c) {
        lo[c] = BF16_M60;
    }
    lo[0] = b0;
    lo[1] = b1;
    lo[2] = b2;
    lo[3] = BF16_P60;
    const uint32_t t1 = gt + BF16_TILE;
    for (uint32_t r = 0; r < 16; ++r) {
        set_face_row(t1 + row_off(r, 0), lo);
    }
    const uint32_t t2 = gt + 2 * BF16_TILE;
    const uint16_t rv[4] = {b0, b1, b2, BF16_P60};
    for (uint32_t r = 0; r < 16; ++r) {
        const uint16_t v = r < 4 ? rv[r] : BF16_M60;
        fill_words(t2 + row_off(r, 0), 8, uint32_t(v) | (uint32_t(v) << 16));
    }
}

// L1 -> L1 copy on this core through the NoC (the RISC's word copies cost ~8 cycles per word); caller barriers.
FORCE_INLINE void l1_copy(uint32_t dst, uint32_t src, uint32_t bytes) {
    noc_async_read(get_noc_addr(src), dst, bytes);
}

// Gate expansion into rows 0..3 of face 0 of the 3 cb_gt tiles (the compute's gate / WY SFPU passes read rows
// 0..3 only: ITERATIONS = 2). The rest of the tiles stay zero (zeroed once).
FORCE_INLINE void expand_gates4(uint32_t gt, uint16_t dlog, uint16_t b0, uint16_t b1, uint16_t b2) {
    const uint32_t dd = uint32_t(dlog) | (uint32_t(dlog) << 16);
    const uint32_t m60 = uint32_t(BF16_M60) | (uint32_t(BF16_M60) << 16);
    const uint32_t lo0 = uint32_t(b0) | (uint32_t(b1) << 16), lo1 = uint32_t(b2) | (uint32_t(BF16_P60) << 16);
    const uint16_t rv[4] = {b0, b1, b2, BF16_P60};
    volatile tt_l1_ptr uint32_t* t0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gt);
    volatile tt_l1_ptr uint32_t* t1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gt + BF16_TILE);
    volatile tt_l1_ptr uint32_t* t2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gt + 2 * BF16_TILE);
    for (uint32_t r = 0; r < 4; ++r) {
        const uint32_t v = uint32_t(rv[r]) | (uint32_t(rv[r]) << 16);
        for (uint32_t i = 0; i < 8; ++i) {
            t0[r * 8 + i] = dd;
            t2[r * 8 + i] = v;
        }
        t1[r * 8 + 0] = lo0;
        t1[r * 8 + 1] = lo1;
        for (uint32_t i = 2; i < 8; ++i) {
            t1[r * 8 + i] = m60;
        }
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
// must be zero. Issues NoC copies: the caller barriers before pushing.
FORCE_INLINE void build_item_from_projection(uint32_t prj, uint32_t u, uint32_t h) {
    const uint32_t x = get_write_ptr(cb_x);
    for (uint32_t r = 0; r < ITEM_ROWS; ++r) {
        l1_copy(x + row_off(r, 0), prj + r * BF16_TILE + row_off(u, 0), HALF_ROW);
        l1_copy(x + row_off(r, 1), prj + r * BF16_TILE + row_off(u, 1), HALF_ROW);
    }
    const uint32_t z = get_write_ptr(cb_z);
    for (uint32_t t = 0; t < 2; ++t) {
        l1_copy(z + t * BF16_TILE + row_off(3, 0), prj + (22 + t) * BF16_TILE + row_off(u, 0), HALF_ROW);
        l1_copy(z + t * BF16_TILE + row_off(3, 1), prj + (22 + t) * BF16_TILE + row_off(u, 1), HALF_ROW);
    }
    const uint32_t gtile = prj + 24 * BF16_TILE;
    expand_gates4(
        get_write_ptr(cb_gt),
        bf16_at(gtile, u, h),
        bf16_at(gtile, u, 8 + h),
        bf16_at(gtile, u, 14 + h),
        bf16_at(gtile, u, 20 + h));
}

// Zero-fills [addr, addr + bytes) from the core's hardware zero region (NOC reads; caller barriers).
FORCE_INLINE void zero_fill(uint32_t addr, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + off, MEM_ZEROS_SIZE);
    }
}

// Zeroes cb_x, cb_z, cb_h and cb_gt (constant addresses: one item per CB cycle) before the first item; the caller
// issues noc_async_read_barrier().
FORCE_INLINE void zero_item_buffers() {
    zero_fill(get_write_ptr(cb_gt), 3 * BF16_TILE);
    zero_fill(get_write_ptr(cb_x), BF16_TILE);
    zero_fill(get_write_ptr(cb_z), 2 * BF16_TILE);
    zero_fill(get_write_ptr(cb_h), 3 * BF16_TILE);
}

// ---- conv state: ROW_MAJOR [slots, 3, 4224] bf16 (page = one 8448 B row, page id slot*3 + i), the projection's
// column order (= the history layout of ttnn.experimental.kda.qkv_causal_conv1d_silu). A head's 704 channels are
// 7 runs per row: q 256 B at 256h; k_j 256 B at 1536 + 256(6j+h); v_j 128 B at 6144 + 128(6j+h).
// Staging (row-major, item order, 1408 B per row): q at 0, k_j at 256 + 256j, v_j at 1024 + 128j.
constexpr uint32_t STAGE_ROW = CH_BYTES;
FORCE_INLINE void conv_runs(uint32_t h, uint32_t run, uint32_t& dram_off, uint32_t& stage_off, uint32_t& bytes) {
    if (run == 0) {
        dram_off = 256 * h, stage_off = 0, bytes = 256;
    } else if (run < 4) {
        const uint32_t j = run - 1;
        dram_off = 1536 + 256 * (6 * j + h), stage_off = 256 + 256 * j, bytes = 256;
    } else {
        const uint32_t j = run - 4;
        dram_off = 6144 + 128 * (6 * j + h), stage_off = 1024 + 128 * j, bytes = 128;
    }
}

// Issues the reads of the 3 history rows of (slot, head h) into staging rows 0..2.
template <typename Acc>
FORCE_INLINE void read_conv_history(const Acc& conv, uint32_t slot, uint32_t h, uint32_t stage) {
    for (uint32_t i = 0; i < 3; ++i) {
        for (uint32_t run = 0; run < 7; ++run) {
            uint32_t d, st, n;
            conv_runs(h, run, d, st, n);
            noc_async_read(conv.get_noc_addr(slot * 3 + i, d), stage + i * STAGE_ROW + st, n);
        }
    }
}

// staging row (704 bf16, item order) <-> item tile rows 0..21 (64 B each = two 32 B face-row halves)
FORCE_INLINE void stage_to_tile(uint32_t tile, uint32_t srow) {
    for (uint32_t r = 0; r < ITEM_ROWS; ++r) {
        copy32(tile + row_off(r, 0), srow + r * 64);
        copy32(tile + row_off(r, 1), srow + r * 64 + 32);
    }
}
FORCE_INLINE void tile_to_stage(uint32_t srow, uint32_t tile) {
    for (uint32_t r = 0; r < ITEM_ROWS; ++r) {
        copy32(srow + r * 64, tile + row_off(r, 0));
        copy32(srow + r * 64 + 32, tile + row_off(r, 1));
    }
}

// Writes staging rows 1..3 (x_{t-2}, x_{t-1}, x_t) as the new history rows 0..2 of (slot, head h).
template <typename Acc>
FORCE_INLINE void write_conv_history(const Acc& conv, uint32_t slot, uint32_t h, uint32_t stage) {
    for (uint32_t i = 0; i < 3; ++i) {
        for (uint32_t run = 0; run < 7; ++run) {
            uint32_t d, st, n;
            conv_runs(h, run, d, st, n);
            noc_async_write(stage + (i + 1) * STAGE_ROW + st, conv.get_noc_addr(slot * 3 + i, d), n);
        }
    }
}

}  // namespace gdp
