// GDP decode stage inside a fused block program: the item core's projection landing and the L1 copies around it.
//
// Landing (L1 tensor, same address on every GDP core): LAND_SLOTS [R, 32] bf16 tiles, slot s at land + s * R * 64.
// Slot s < 22 = projection tile proj_tile_of_row(h, s) of the core's head h; 22, 23 = z tiles (Z_TILE0 + 2h + t);
// 24 = the gate tile (GATE_TILE). Every slot holds the R users of one activation row tile; a core takes the rows
// of its users. An [R, 32] tile is face 0 (cols 0..15, R x 16 bf16) then face 1 (cols 16..31).
#pragma once
#include "gdp_dataflow.h"

namespace gdp {

constexpr uint32_t LAND_SLOTS = 25, LAND_Z = 22, LAND_GATE = 24;

FORCE_INLINE uint32_t rrow_off(uint32_t R, uint32_t row, uint32_t half) { return (half * R + row) * 32; }
FORCE_INLINE uint32_t land_slot(uint32_t land, uint32_t R, uint32_t s) { return land + s * R * 64; }

FORCE_INLINE uint16_t land_bf16(uint32_t gate_tile, uint32_t R, uint32_t row, uint32_t col) {
    volatile tt_l1_ptr uint16_t* p =
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gate_tile + rrow_off(R, row, col >> 4));
    return p[col & 15];
}

// cb_x / cb_z / cb_gt item tiles (L1 addresses x, z, gt; zero outside the written rows) for batch row `row` of the
// landing tiles, local head h. Issues NoC copies (caller barriers) and writes the gate rows directly.
// Two parts: z and the gates first (the compute's gate stage and silu(z) run while the item tile is built), then x.
// item-tile rows of the two landing waves: q, k rows 0..15 (wave 1, with the gates), v rows 16..21 (wave 2, with z)
constexpr uint32_t ROWS_W1 = 16;
FORCE_INLINE void build_item_x(uint32_t land, uint32_t R, uint32_t row, uint32_t x, uint32_t r0 = 0,
                               uint32_t r1 = ITEM_ROWS) {
    for (uint32_t r = r0; r < r1; ++r) {
        const uint32_t s = land_slot(land, R, r);
        l1_copy(x + row_off(r, 0), s + rrow_off(R, row, 0), HALF_ROW);
        l1_copy(x + row_off(r, 1), s + rrow_off(R, row, 1), HALF_ROW);
    }
}
FORCE_INLINE void build_item_z(uint32_t land, uint32_t R, uint32_t row, uint32_t z) {
    for (uint32_t t = 0; t < 2; ++t) {
        const uint32_t s = land_slot(land, R, LAND_Z + t);
        l1_copy(z + t * BF16_TILE + row_off(3, 0), s + rrow_off(R, row, 0), HALF_ROW);
        l1_copy(z + t * BF16_TILE + row_off(3, 1), s + rrow_off(R, row, 1), HALF_ROW);
    }
}
FORCE_INLINE void build_item_g(uint32_t land, uint32_t R, uint32_t row, uint32_t h, uint32_t gt) {
    const uint32_t g = land_slot(land, R, LAND_GATE);
    expand_gates4(
        gt,
        land_bf16(g, R, row, h),
        land_bf16(g, R, row, 8 + h),
        land_bf16(g, R, row, 14 + h),
        land_bf16(g, R, row, 20 + h));
}
FORCE_INLINE void build_item_zg(uint32_t land, uint32_t R, uint32_t row, uint32_t h, uint32_t z, uint32_t gt) {
    build_item_z(land, R, row, z);
    build_item_g(land, R, row, h, gt);
}
FORCE_INLINE void build_item_from_landing(
    uint32_t land, uint32_t R, uint32_t row, uint32_t h, uint32_t x, uint32_t z, uint32_t gt) {
    build_item_x(land, R, row, x);
    build_item_zg(land, R, row, h, z, gt);
}

// staging row (704 bf16, item order) <-> item tile rows 0..21, as NoC copies (caller barriers)
FORCE_INLINE void stage_to_tile_noc(uint32_t tile, uint32_t srow) {
    for (uint32_t r = 0; r < ITEM_ROWS; ++r) {
        l1_copy(tile + row_off(r, 0), srow + r * 64, HALF_ROW);
        l1_copy(tile + row_off(r, 1), srow + r * 64 + 32, HALF_ROW);
    }
}
FORCE_INLINE void tile_to_stage_noc(uint32_t srow, uint32_t tile, uint32_t r0 = 0, uint32_t r1 = ITEM_ROWS) {
    for (uint32_t r = r0; r < r1; ++r) {
        l1_copy(srow + r * 64, tile + row_off(r, 0), HALF_ROW);
        l1_copy(srow + r * 64 + 32, tile + row_off(r, 1), HALF_ROW);
    }
}

// zero `bytes` at addr (multiple of MEM_ZEROS_SIZE handled by zero_fill's loop); caller barriers
FORCE_INLINE void zero_cb(uint32_t cb, uint32_t bytes) { zero_fill(get_write_ptr(cb), bytes); }

}  // namespace gdp
