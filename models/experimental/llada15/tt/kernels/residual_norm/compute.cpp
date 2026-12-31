// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// residual += update; output = residual * weight / sqrt(mean of the squares of its row + epsilon), all in FP32. The mean
// is over the whole row, which 4 cores on each of 4 chips share.
//
// Compile-time args: 0 1 / row width and 1 epsilon (FP32 bits), 2 round the output to BFLOAT16.
// Runtime args: 0 tile row in the forwarder's group.

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "residual_norm_sfpu.hpp"

using namespace residual_norm;

namespace {

constexpr uint32_t FACTOR_BITS = get_compile_time_arg_val(0), EPSILON_BITS = get_compile_time_arg_val(1);
constexpr bool ROUND = get_compile_time_arg_val(2) != 0;

void copy_tiles(uint32_t cb, uint32_t first, uint32_t dst, uint32_t tiles, uint32_t step = 1) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t t = 0; t < tiles; ++t) {
        copy_tile(cb, first + t * step, dst + t);
    }
}

void sfpu_begin() { MATH((SFPU_UNARY_INIT(unused))); }

void pack_one(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

template <uint32_t FIRST_TILE>
void add() {
    constexpr uint32_t N = TILES - FIRST_TILE < ADD_BATCH ? TILES - FIRST_TILE : ADD_BATCH;
    constexpr bool FIRST = FIRST_TILE == 0, LAST = FIRST_TILE + N == TILES;
    tile_regs_acquire();
    copy_tiles(CB_RESIDUAL, FIRST_TILE, 0, N);
    reconfig_data_format_srca(CB_UPDATE);
    copy_init(CB_UPDATE);
    for (uint32_t t = 0; t < N; ++t) {
        const uint32_t cb = half_of(FIRST_TILE + t) ? CB_UPDATE_2 : CB_UPDATE, place = place_in_half(FIRST_TILE + t);
        cb_wait_front(cb, HALF);
        copy_tile(cb, place, DST_UPDATE + t);
    }
    if constexpr (!FIRST) {
        cb_wait_front(CB_SQUARES, 1);
        copy_tiles(CB_SQUARES, 0, DST_SQUARES, 1);
        cb_pop_front(CB_SQUARES, 1);
    }
    sfpu_begin();
    NORM_SFPU_T(residual_norm_add, (N, FIRST));
    if constexpr (LAST) {
        NORM_SFPU(residual_norm_stick);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < N; ++t) {
        pack_tile(t, CB_SUM);  // over the residual, which DST has already
    }
    cb_push_back(CB_SUM, N);
    cb_push_back(CB_SUM_OUT, N);
    pack_one(DST_SQUARES, LAST ? CB_STICK : CB_SQUARES);
    tile_regs_release();
    if constexpr (!LAST) {
        add<FIRST_TILE + N>();
    }
}

void invert(uint32_t row) {
    cb_wait_front(CB_GATHERED, CHIPS * CHIP_TILES);
    tile_regs_acquire();
    copy_tiles(CB_GATHERED, row / 8, 0, CHIPS, CHIP_TILES);
    sfpu_begin();
    const uint32_t pairs = row / 2 % 4 * 4 + row % 2 * 2;  // a face is 8 vectors, 4 lines are 2
    NORM_SFPU(residual_norm_sqrt_constants);
    NORM_SFPU_T(residual_norm_invert, (FACTOR_BITS, EPSILON_BITS), pairs);
    NORM_SFPU(residual_norm_spread);
    tile_regs_commit();
    tile_regs_wait();
    pack_one(DST_INVERSE, CB_INVERSE);
    tile_regs_release();
}

template <uint32_t BATCH>
void scale() {
    tile_regs_acquire();
    copy_tiles(CB_SUM, BATCH * SCALE_BATCH, 0, SCALE_BATCH);
    copy_tiles(CB_INVERSE, 0, DST_SCALE_INVERSE, 1);
    copy_tiles(CB_WEIGHT, 0, DST_WEIGHT, 1);
    sfpu_begin();
    NORM_SFPU_T(residual_norm_weights, (BATCH));
    NORM_SFPU_T(residual_norm_scale, (0, ROUND));
    NORM_SFPU_T(residual_norm_scale, (1, ROUND));
    NORM_SFPU_T(residual_norm_scale, (2, ROUND));
    NORM_SFPU_T(residual_norm_scale, (3, ROUND));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_OUT, SCALE_BATCH);
    for (uint32_t t = 0; t < SCALE_BATCH; ++t) {
        pack_tile(t, CB_OUT);
    }
    cb_push_back(CB_OUT, SCALE_BATCH);
    tile_regs_release();
}

}  // namespace

void kernel_main() {
    static_assert(CHIPS == 4 && ROW_CORES == 4 && TILES == 2 * SCALE_BATCH, "the layout of DST is written out");
    compute_kernel_hw_startup(CB_RESIDUAL, CB_SUM);
    cb_wait_front(CB_RESIDUAL, TILES);
    add<0>();
    invert(get_arg_val<uint32_t>(0));
    cb_wait_front(CB_SUM, TILES);
    cb_wait_front(CB_INVERSE, 1);
    cb_wait_front(CB_WEIGHT, 1);
    pack_reconfig_data_format(CB_OUT);
    scale<0>();
    scale<1>();
}
