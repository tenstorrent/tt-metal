// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE=2 with DSV41_EGX_SPREAD=1, products program, compute: egxa_compute.cpp on the core's own R row
// tiles and ND columns, operands resident (egy_reader.cpp). Per compact tile (r, d): K_c = sum_i Sel_i,r @ K_i(d), then
// x * x, k * k, (x * w) * k with binary_ng's SFPU mul_binary_tile in its operand order -> CB_P.
//
// Compile-time args: 0 T, 1 DPC, 2-6 (unused here), 7 R
// Runtime args:      0 ND

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"

namespace {
constexpr uint32_t CB_X = 0, CB_K = 1, CB_W = 2, CB_SEL = 4, CB_KC = 6, CB_P = 8;

uint32_t g_srca = CB_X;
ALWI void ld(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format_srca(g_srca, cb);
    g_srca = cb;
    copy_init(cb);
    copy_tile(cb, idx, dst);
}
ALWI void mm_setup(uint32_t in0, uint32_t in1, uint32_t transpose) {
    reconfig_data_format(in1, in0);
    g_srca = in1;
    matmul_init(in0, in1, transpose);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t DPC = get_compile_time_arg_val(1);
    constexpr uint32_t R = get_compile_time_arg_val(7);
    const uint32_t nd = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(CB_X, CB_P);
    cb_wait_front(CB_SEL, 5 * R);
    cb_wait_front(CB_K, 4 * DPC);
    cb_wait_front(CB_W, DPC);
    cb_wait_front(CB_X, R * DPC);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t dd = 0; dd < nd; ++dd) {
            cb_reserve_back(CB_KC, 1);
            mm_setup(CB_SEL, CB_K, 0);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                matmul_tiles(CB_SEL, CB_K, r * 5 + i, dd * 4 + i, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_KC);
            pack_tile(0, CB_KC);
            tile_regs_release();
            cb_push_back(CB_KC, 1);

            cb_wait_front(CB_KC, 1);
            cb_reserve_back(CB_P, 3);
            tile_regs_acquire();
            ld(CB_X, r * nd + dd, 0);
            ld(CB_W, dd, 1);
            ld(CB_KC, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 1);  // multiply(xr, w)
            mul_binary_tile(1, 2, 1);  // multiply(xr * w, key)
            mul_binary_tile(0, 0, 0);  // multiply(xr, xr)
            mul_binary_tile(2, 2, 2);  // multiply(key, key)
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_P);
            pack_tile(0, CB_P);
            pack_tile(2, CB_P);
            pack_tile(1, CB_P);
            tile_regs_release();
            cb_push_back(CB_P, 3);
            cb_pop_front(CB_KC, 1);
        }
    }
    cb_pop_front(CB_X, R * DPC);
    cb_pop_front(CB_K, 4 * DPC);
    cb_pop_front(CB_W, DPC);
    cb_pop_front(CB_SEL, 5 * R);
}
