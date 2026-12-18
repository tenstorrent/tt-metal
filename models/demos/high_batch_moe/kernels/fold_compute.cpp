// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Fold, end core compute (TRISC). Host side: fold.build_fold(). Per token, y = sum over its S = K + 1 rows of
// row k * scalar k (CB rows and CB w from fold_reader.cpp: the K routed rows with their gate weights, then the shared
// row with 1.0), each row as TPR = 4 tiles of contiguous elements. The op is elementwise, so the tile layout the 1024
// contiguous elements land in does not matter, and packing puts them back in the same order. Each row is a
// SCALAR-broadcast ELWMUL into the token's 4 fp32 DEST tiles: ELWMUL adds its product to DEST (the standard binary
// path never clears it, and DEST starts each token cleared by the previous pack), so the S products accumulate there.
// The 4 tiles go to CB out for fold_writer.cpp.
// Arguments: kernel_args.FOLD_COMPUTE_CT / FOLD_COMPUTE_RT. CT: CT_S S.
// RT: RT_TOKENS this core's tokens, RT_STAMPS stamps (0: compute start, 63: end, 1: cycles waiting for a token's
//     inputs, 2: for output space).
// Defines: WE_ROWS_CB, WE_W_CB, WE_OUT_CB: the CB indices of rows, w and out (beside the shared expert's CBs).
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t S = get_compile_time_arg_val(CT_S);
    constexpr uint32_t rows_cb = WE_ROWS_CB, w_cb = WE_W_CB, out_cb = WE_OUT_CB;
    constexpr uint32_t TPR = 4;  // tiles a row
    const uint32_t n_tokens = get_arg_val<uint32_t>(RT_TOKENS);
    volatile tt_l1_ptr uint32_t* stamps =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(RT_STAMPS));
    UNPACK(stamps[0] = wall());
    compute_kernel_hw_startup(rows_cb, w_cb, out_cb);
    mul_bcast_scalar_init(rows_cb, w_cb);
    uint32_t t_in = 0, t_out = 0;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        uint32_t a = wall();
        cb_wait_front(rows_cb, S * TPR);
        cb_wait_front(w_cb, S);
        t_in += wall() - a;
        tile_regs_acquire();
        for (uint32_t k = 0; k < S; ++k) {
            for (uint32_t i = 0; i < TPR; ++i) {
                mul_tiles_bcast_scalar(rows_cb, w_cb, k * TPR + i, k, i);
            }
        }
        tile_regs_commit();
        cb_pop_front(rows_cb, S * TPR);
        cb_pop_front(w_cb, S);
        a = wall();
        cb_reserve_back(out_cb, TPR);
        t_out += wall() - a;
        tile_regs_wait();
        for (uint32_t i = 0; i < TPR; ++i) {
            pack_tile(i, out_cb, i);
        }
        tile_regs_release();
        cb_push_back(out_cb, TPR);
    }
    UNPACK(stamps[1] = t_in);
    PACK(stamps[2] = t_out);
    PACK(stamps[63] = wall());
}
