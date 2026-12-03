// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E2b D: the down core's per-token partial sums of squares, E2's way vs tt-blaze's RowRms way, on a
// [32 tokens x 256 columns] block of y (8 real 32x32 bf16 tiles), R blocks streamed through cb_y, expert r % E.
//   DMODE 0  baseline: y -> DEST -> cb_out (bf16)
//   DMODE 1  E2 D1: y x g -> cb_out, + diag(Y Y^T) (8 tile matmuls, in1 transposed) -> cb_part (fp32)
//   DMODE 3  E2 D3: copy + diag(Y Y^T)
//   DMODE 4  blaze RowRms: copy, + squares y*y (FPU ELWMUL) packed bf16 to cb_sq, + matmul(squares, ones[256 x 32])
//            -> cb_part: row t = token t's partial in every column
//   DMODE 5  4 with y x g in place of the copy
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"

constexpr uint32_t DH = 4;

void kernel_main() {
    constexpr uint32_t cb_y = get_compile_time_arg_val(0);
    constexpr uint32_t cb_g = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_part = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr uint32_t R = get_compile_time_arg_val(5);
    constexpr uint32_t E = get_compile_time_arg_val(6);
    constexpr uint32_t DMODE = get_compile_time_arg_val(7);
    constexpr uint32_t cb_sq = get_compile_time_arg_val(8);
    constexpr uint32_t cb_ones = get_compile_time_arg_val(9);
    constexpr bool do_g = DMODE == 1 || DMODE == 5;
    constexpr bool do_diag = DMODE == 1 || DMODE == 3;
    constexpr bool do_ones = DMODE == 4 || DMODE == 5;

    compute_kernel_hw_startup(cb_y, cb_g, cb_out);
    if constexpr (do_g) {
        cb_wait_front(cb_g, E * NT);
    }
    if constexpr (do_ones) {
        cb_reserve_back(cb_ones, NT);  // (L1-backed ones)
        cb_push_back(cb_ones, NT);
        cb_wait_front(cb_ones, NT);
    }
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t gbase = (r % E) * NT;
        cb_wait_front(cb_y, NT);
        cb_reserve_back(cb_out, NT);
        reconfig_data_format(cb_y, cb_g);
        pack_reconfig_data_format(cb_out);
        if constexpr (do_g) {
            mul_bcast_rows_init(cb_y, cb_g);
        } else {
            copy_init(cb_y);
        }
        for (uint32_t j0 = 0; j0 < NT; j0 += DH) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < DH; ++j) {
                if constexpr (do_g) {
                    mul_tiles_bcast_rows(cb_y, cb_g, j0 + j, gbase + j0 + j, j);
                } else {
                    copy_tile(cb_y, j0 + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < DH; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
        }
        cb_push_back(cb_out, NT);
        if constexpr (do_diag) {
            cb_reserve_back(cb_part, 1);
            reconfig_data_format(cb_y, cb_y);
            pack_reconfig_data_format(cb_part);
            matmul_init(cb_y, cb_y, 1);
            tile_regs_acquire();
            for (uint32_t j = 0; j < NT; ++j) {
                matmul_tiles(cb_y, cb_y, j, j, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_part);
            tile_regs_release();
            cb_push_back(cb_part, 1);
        }
        if constexpr (do_ones) {
            // squares (EltwiseMul in0 = in1 = y), packed bf16
            cb_reserve_back(cb_sq, NT);
            reconfig_data_format(cb_y, cb_y);
            pack_reconfig_data_format(cb_sq);
            mul_init(cb_y, cb_y);
            for (uint32_t j0 = 0; j0 < NT; j0 += DH) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < DH; ++j) {
                    mul_tiles(cb_y, cb_y, j0 + j, j0 + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < DH; ++j) {
                    pack_tile(j, cb_sq);
                }
                tile_regs_release();
            }
            cb_push_back(cb_sq, NT);
            cb_wait_front(cb_sq, NT);
            // row sums: squares [32 x 256] @ ones [256 x 32]
            cb_reserve_back(cb_part, 1);
            reconfig_data_format(cb_sq, cb_ones);
            pack_reconfig_data_format(cb_part);
            matmul_init(cb_sq, cb_ones, 0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < NT; ++j) {
                matmul_tiles(cb_sq, cb_ones, j, j, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_part);
            tile_regs_release();
            cb_push_back(cb_part, 1);
            cb_pop_front(cb_sq, NT);
        }
        cb_pop_front(cb_y, NT);
    }
}
