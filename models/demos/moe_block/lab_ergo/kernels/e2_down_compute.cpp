// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E2 D: the down core's side of the per-route norm, on a [32 tokens x 256 columns] block of y (8 real 32x32 bf16
// tiles, the down core's columns for 32 tokens), R blocks streamed through cb_y, expert r % E.
//   DMODE 0  baseline: y -> DEST -> packed to cb_out (bf16): the pack the down core does anyway
//   DMODE 1  y x g (g row-broadcast, FPU) -> cb_out, and the 32 partial sums of squares: diag(Y Y^T) as 8 tile
//            matmuls (in1 transposed) accumulated in one DEST tile -> packed (fp32) to cb_part
//   DMODE 2  y x g only;  DMODE 3  copy + partial sums only
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/bcast.h"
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
    constexpr bool do_g = DMODE == 1 || DMODE == 2;
    constexpr bool do_ss = DMODE == 1 || DMODE == 3;

    compute_kernel_hw_startup(cb_y, cb_g, cb_out);
    if constexpr (do_g) {
        cb_wait_front(cb_g, E * NT);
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
        if constexpr (do_ss) {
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
        cb_pop_front(cb_y, NT);
    }
}
