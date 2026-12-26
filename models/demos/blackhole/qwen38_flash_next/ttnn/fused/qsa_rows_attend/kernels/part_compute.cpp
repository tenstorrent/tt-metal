// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend part compute (32-bit dest, HiFi4), up to four chunks of 32 cache rows:
//   S = Q K^T, + MASKED where a query's row did not select the entry, and the part's largest score per query;
//   P = exp((S - peak) / 16) with every part's peak;  O_j = P V_j;  L = the row sums of P.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "attend.h"
#include "attend_sfpu.h"

using namespace attend;

constexpr uint32_t PER_PASS = 3;  // chunks whose weights share dest with the peak tile
constexpr uint32_t DEST = 4;

ALWI void pack_out(uint32_t cb, uint32_t n) {
    cb_reserve_back(cb, n);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i, cb);
    }
    cb_push_back(cb, n);
}

ALWI void copy_exact(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

#define ATTEND_SFPU(FN, ...) \
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, (__VA_ARGS__), 0, VectorMode::None)))

void kernel_main() {
    compute_kernel_hw_startup(CB_KVROWS, CB_KV);
    cb_wait_front(CB_COUNT, 1);
    const uint32_t live = read_tile_value(CB_COUNT, 0, 0);
    cb_pop_front(CB_COUNT, 1);
    if (live == 0) {
        return;
    }
    tilize_init(CB_KVROWS, KV_TILES, CB_KV);
    for (uint32_t c = 0; c < live; ++c) {
        cb_wait_front(CB_KVROWS, KV_TILES);
        cb_reserve_back(CB_KV, KV_TILES);
        tilize_block(CB_KVROWS, KV_TILES, CB_KV);
        cb_push_back(CB_KV, KV_TILES);
        cb_pop_front(CB_KVROWS, KV_TILES);
    }
    tilize_uninit(CB_KVROWS, CB_KV);

    cb_wait_front(CB_KV, live * KV_TILES);
    cb_wait_front(CB_MASK, live);
    cb_wait_front(CB_UNIT, 1);
    cb_wait_front(CB_ONES, 1);
    cb_wait_front(CB_Q, DIM_TILES);
    reconfig_data_format(CB_KV, CB_Q);
    matmul_init(CB_Q, CB_KV, 1);
    tile_regs_acquire();
    for (uint32_t c = 0; c < live; ++c) {
        for (uint32_t j = 0; j < DIM_TILES; ++j) {
            matmul_tiles(CB_Q, CB_KV, j, c * KV_TILES + DIM_TILES + j, c);
        }
        matmul_tiles(CB_UNIT, CB_MASK, 0, c, c);
    }
    MATH((SFPU_UNARY_INIT(unused)));
    if (live == 1) {
        ATTEND_SFPU(part_peaks, 1);
    } else if (live == 2) {
        ATTEND_SFPU(part_peaks, 2);
    } else if (live == 3) {
        ATTEND_SFPU(part_peaks, 3);
    } else {
        ATTEND_SFPU(part_peaks, 4);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_S, live);
    tile_regs_release();
    cb_reserve_back(CB_S_TOKEN, 1);
    cb_push_back(CB_S_TOKEN, 1);
    cb_pop_front(CB_Q, DIM_TILES);
    cb_pop_front(CB_UNIT, 1);
    cb_pop_front(CB_MASK, live);

    cb_wait_front(CB_S, live);
    cb_wait_front(CB_PEAK, 1);
    for (uint32_t first = 0; first < live; first += PER_PASS) {
        const uint32_t n = live - first < PER_PASS ? live - first : PER_PASS;
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S);
        copy_init(CB_S);
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(CB_S, first + i, i);
        }
        copy_tile(CB_PEAK, 0, PER_PASS);
        MATH((SFPU_UNARY_INIT(unused)));
        if (n == 1) {
            ATTEND_SFPU(part_weights, 1);
        } else if (n == 2) {
            ATTEND_SFPU(part_weights, 2);
        } else {
            ATTEND_SFPU(part_weights, 3);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_out(CB_P, n);
        tile_regs_release();
    }
    cb_pop_front(CB_PEAK, 1);

    cb_wait_front(CB_P, live);
    reconfig_data_format(CB_KV, CB_P);
    for (uint32_t j = 0; j < DIM_TILES; j += DEST) {
        matmul_block_init(CB_P, CB_KV, 0, DEST, 1, 1);
        tile_regs_acquire();
        for (uint32_t c = 0; c < live; ++c) {
            matmul_block(CB_P, CB_KV, c, c * KV_TILES + j, 0, 0, DEST, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_out(CB_O, DEST);
        tile_regs_release();
    }
    matmul_init(CB_P, CB_ONES);
    tile_regs_acquire();
    for (uint32_t c = 0; c < live; ++c) {
        matmul_tiles(CB_P, CB_ONES, c, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_L, 1);
    tile_regs_release();
    cb_pop_front(CB_P, live);
    cb_pop_front(CB_S, live);
    cb_pop_front(CB_ONES, 1);
    cb_pop_front(CB_KV, live * KV_TILES);
}
