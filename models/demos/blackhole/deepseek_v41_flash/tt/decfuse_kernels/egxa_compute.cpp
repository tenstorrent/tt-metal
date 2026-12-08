// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE=2, products program, compute (fp32 DST, UnpackToDestFp32 on CB_X / CB_W). Per compact tile
// (rt, d): K_c = sum_i Sel_i,rt @ K_i(d) (0/1 selection of bf16 values: exact, = the stock typecast key), then the
// three products of the stock chain with the op it uses (binary_ng's SFPU mul_binary_tile, operands in its order): x *
// x, k * k, (x * w) * k -> CB_P (the writer stores them as rows of the stacked [3 NRT tiles, D] matmul input).
//
// Compile-time args: 0 T, 1 DPC (2-6 unused here)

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
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t DPC = get_compile_time_arg_val(1);
    constexpr uint32_t NRT = (T + 7) / 8;

    compute_kernel_hw_startup(CB_X, CB_P);
    cb_wait_front(CB_SEL, 5 * NRT);
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        for (uint32_t dd = 0; dd < DPC; ++dd) {
            cb_wait_front(CB_K, 4 * (dd + 1));
            cb_reserve_back(CB_KC, 1);
            mm_setup(CB_SEL, CB_K, 0);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                matmul_tiles(CB_SEL, CB_K, rt * 5 + i, dd * 4 + i, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_KC);
            pack_tile(0, CB_KC);
            tile_regs_release();
            cb_push_back(CB_KC, 1);

            cb_wait_front(CB_X, 1);
            cb_wait_front(CB_W, dd + 1);
            cb_wait_front(CB_KC, 1);
            cb_reserve_back(CB_P, 3);
            tile_regs_acquire();
            ld(CB_X, 0, 0);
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
            cb_pop_front(CB_X, 1);
        }
    }
    cb_pop_front(CB_K, 4 * DPC);
    cb_pop_front(CB_W, DPC);
    cb_pop_front(CB_SEL, 5 * NRT);
}
