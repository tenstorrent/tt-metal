// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gates, compute per 32-token row tile:
//   beta = sigmoid(x @ Wb);  g = -exp(A) * softplus(x @ Wa + dt_bias);  xm = x * mask (when HAS_MASK)
// [Wa | Wb]: [hidden, 32] (a in columns 0..15, b in 16..31, zero-padded); dt / -exp(A): one fp32 tile with every row equal.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(1);
    constexpr uint32_t SP_BETA = get_compile_time_arg_val(2);
    constexpr uint32_t SP_BETA_RECIP = get_compile_time_arg_val(3);
    constexpr uint32_t SP_THRESHOLD = get_compile_time_arg_val(4);
    constexpr uint32_t MT = get_compile_time_arg_val(5);    // row tiles per sequence
    constexpr uint32_t FOLD = get_compile_time_arg_val(6);  // rows folded per recurrence sequence (1 = no reset)
    const uint32_t r_count = get_arg_val<uint32_t>(0);
    const uint32_t r_start = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_rs = 7;  // row 0 = G_RESET in the head columns: added to g at a sequence's first token
    constexpr uint32_t cb_x = 0, cb_m = 1, cb_w = 2, cb_dt = 4, cb_na = 5, cb_a = 6;
    constexpr uint32_t cb_be = 16, cb_g = 17, cb_xm = 18;

    compute_kernel_hw_startup(cb_x, cb_w, cb_be);
    cb_wait_front(cb_w, Kt);
    cb_wait_front(cb_dt, 1);
    cb_wait_front(cb_na, 1);
    cb_wait_front(cb_rs, 1);

    for (uint32_t i = 0; i < r_count; i++) {
        cb_wait_front(cb_x, Kt);

        // beta = sigmoid(x @ W) (b in columns 16..31)
        cb_reserve_back(cb_be, 1);
        reconfig_data_format(cb_w, cb_x);  // matmul(in0=x, in1=W): in1->srcA, in0->srcB
        pack_reconfig_data_format(cb_be);
        matmul_init(cb_x, cb_w);
        tile_regs_acquire();
        for (uint32_t k = 0; k < Kt; k++) {
            matmul_tiles(cb_x, cb_w, k, k, 0);
        }
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_be, 0);
        tile_regs_release();
        cb_push_back(cb_be, 1);

        // a = x @ W (a in columns 0..15)
        cb_reserve_back(cb_a, 1);
        reconfig_data_format(cb_w, cb_x);
        pack_reconfig_data_format(cb_a);
        matmul_init(cb_x, cb_w);
        tile_regs_acquire();
        for (uint32_t k = 0; k < Kt; k++) {
            matmul_tiles(cb_x, cb_w, k, k, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_a, 0);
        tile_regs_release();
        cb_push_back(cb_a, 1);

        // g = -exp(A) * softplus(a + dt)
        cb_wait_front(cb_a, 1);
        cb_reserve_back(cb_g, 1);
        reconfig_data_format(cb_a, cb_dt);
        pack_reconfig_data_format(cb_g);
        add_init(cb_a, cb_dt);
        tile_regs_acquire();
        add_tiles(cb_a, cb_dt, 0, 0, 0);
        softplus_tile_init();
        softplus_tile(0, SP_BETA, SP_BETA_RECIP, SP_THRESHOLD);
        reconfig_data_format_srca(cb_na);
        copy_init(cb_na);
        copy_tile(cb_na, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        if (FOLD > 1 && (r_start + i) % MT == 0 && ((r_start + i) / MT) % FOLD != 0) {
            // decay ~0 into the first token of a sequence folded behind another one: the recurrence state is reset
            // there, so FOLD rows run as one chunk_gated_delta_rule sequence
            reconfig_data_format_srca(cb_rs);
            copy_init(cb_rs);
            copy_tile(cb_rs, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_g, 0);
        tile_regs_release();
        cb_push_back(cb_g, 1);
        cb_pop_front(cb_a, 1);

        if constexpr (HAS_MASK) {
            // xm = x * mask (column broadcast of the per-token mask)
            cb_wait_front(cb_m, 1);
            cb_reserve_back(cb_xm, Kt);
            reconfig_data_format(cb_x, cb_m);
            pack_reconfig_data_format(cb_xm);
            mul_bcast_cols_init(cb_x, cb_m);
            for (uint32_t k = 0; k < Kt; k++) {
                tile_regs_acquire();
                mul_tiles_bcast_cols(cb_x, cb_m, k, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_xm, k);
                tile_regs_release();
            }
            cb_push_back(cb_xm, Kt);
            cb_pop_front(cb_m, 1);
        }
        cb_pop_front(cb_x, Kt);
    }
}
