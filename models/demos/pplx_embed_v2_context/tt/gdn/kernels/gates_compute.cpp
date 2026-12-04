// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gates, compute per 32-token row tile:
//   beta = sigmoid(x @ Wb);  g = -exp(A) * softplus(x @ Wa + dt_bias);  xm = x * mask (when HAS_MASK)
// Wb / Wa: [hidden, 32] (heads in columns 0..HV-1, zero-padded); dt / -exp(A): one fp32 tile with every row equal.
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
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/exp.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(1);
    constexpr uint32_t SP_BETA = get_compile_time_arg_val(2);
    constexpr uint32_t SP_BETA_RECIP = get_compile_time_arg_val(3);
    constexpr uint32_t SP_THRESHOLD = get_compile_time_arg_val(4);
    constexpr uint32_t MT = get_compile_time_arg_val(5);    // row tiles per sequence
    constexpr uint32_t FOLD = get_compile_time_arg_val(6);  // rows folded per recurrence sequence (1 = no reset)
    constexpr uint32_t AB = get_compile_time_arg_val(7);  // one [W_a | W_b] weight (cb 2) for both products
    const uint32_t r_count = get_arg_val<uint32_t>(0);
    const uint32_t r_start = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_rs = 7;  // row 0 = G_RESET in the head columns: added to g at a sequence's first token
    constexpr uint32_t cb_x = 0, cb_m = 1, cb_wb = 2, cb_wa = AB ? 2 : 3, cb_dt = 4, cb_na = 5, cb_a = 6;
    constexpr uint32_t cb_be = 16, cb_g = 17, cb_xm = 18;

    compute_kernel_hw_startup(cb_x, cb_wb, cb_be);
    cb_wait_front(cb_wb, Kt);
    if constexpr (!AB) {
        cb_wait_front(cb_wa, Kt);
    }
    cb_wait_front(cb_dt, 1);
    cb_wait_front(cb_na, 1);
    cb_wait_front(cb_rs, 1);
#if defined(GATES_DECAY)
    // (PPLX_GDN_DECAY_PRE): per row tile also [decay, exp(decay), exp(gsum - decay), dl] for every head column
    // -> cb_dec, the recurrence producers' decay_all (chunk_gdn_math.hpp) moved here: the same matmuls (tril / ones in
    // srcB, g in srcA) and the same SFPU ops in the same order, so the values are bit-identical, but one tile pass
    // serves all 16 heads instead of one pass per (head, chunk) item.
    constexpr uint32_t cb_tro = 8, cb_gc = 20, cb_dec = 21;
    cb_wait_front(cb_tro, 2);
#endif

    for (uint32_t i = 0; i < r_count; i++) {
        cb_wait_front(cb_x, Kt);

#if defined(GATES_ONE)
        // (AB only): ONE pass x @ [W_a | W_b] -> DST0 (a logits in columns 0..15, b logits in 16..31); DST1 =
        // a copy; beta = sigmoid(DST0) (the writer keeps the b faces); g = -exp(A) * softplus(DST1 + dt) [+ G_RESET]
        // with the add on the SFPU in fp32 (the two-pass form packed a to fp32 and re-read it through the FPU's
        // 19-bit source registers for the add).
        static_assert(AB, "GATES_ONE needs the AB weight layout");
        cb_reserve_back(cb_be, 1);
        cb_reserve_back(cb_g, 1);
        reconfig_data_format(cb_wb, cb_x);  // matmul(in0=x, in1=W_ab): in1->srcA, in0->srcB
        pack_reconfig_data_format(cb_be);   // cb_be and cb_g are both fp32
        matmul_init(cb_x, cb_wb);
        tile_regs_acquire();
        for (uint32_t k = 0; k < Kt; k++) {
            matmul_tiles(cb_x, cb_wb, k, k, 0);
        }
        copy_dest_values_init();
        copy_dest_values(0, 1);
        sigmoid_tile_init();
        sigmoid_tile(0);
        reconfig_data_format_srca(cb_dt);
        copy_init(cb_dt);
        copy_tile(cb_dt, 0, 2);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        softplus_tile_init();
        softplus_tile(1, SP_BETA, SP_BETA_RECIP, SP_THRESHOLD);
        copy_init(cb_na);
        copy_tile(cb_na, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        if (FOLD > 1 && (r_start + i) % MT == 0 && ((r_start + i) / MT) % FOLD != 0) {
            copy_init(cb_rs);
            copy_tile(cb_rs, 0, 2);
            add_binary_tile_init();
            add_binary_tile(1, 2, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_be, 0);
        pack_tile(1, cb_g, 0);
        tile_regs_release();
        cb_push_back(cb_be, 1);
        cb_push_back(cb_g, 1);
#else
        // beta = sigmoid(x @ Wb)
        cb_reserve_back(cb_be, 1);
        reconfig_data_format(cb_wb, cb_x);  // matmul(in0=x, in1=Wb): in1->srcA, in0->srcB
        pack_reconfig_data_format(cb_be);
        matmul_init(cb_x, cb_wb);
        tile_regs_acquire();
        for (uint32_t k = 0; k < Kt; k++) {
            matmul_tiles(cb_x, cb_wb, k, k, 0);
        }
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_be, 0);
        tile_regs_release();
        cb_push_back(cb_be, 1);

        // a = x @ Wa
        cb_reserve_back(cb_a, 1);
        reconfig_data_format(cb_wa, cb_x);
        pack_reconfig_data_format(cb_a);
        matmul_init(cb_x, cb_wa);
        tile_regs_acquire();
        for (uint32_t k = 0; k < Kt; k++) {
            matmul_tiles(cb_x, cb_wa, k, k, 0);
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
#if defined(GATES_DECAY)
        cb_reserve_back(cb_gc, 1);
        pack_tile(0, cb_gc, 0);  // a private copy of g for the decay block (cb_g belongs to the writer)
#endif
        tile_regs_release();
        cb_push_back(cb_g, 1);
#if defined(GATES_DECAY)
        cb_push_back(cb_gc, 1);
#endif
        cb_pop_front(cb_a, 1);
#if defined(GATES_DECAY)
        cb_wait_front(cb_gc, 1);
        cb_reserve_back(cb_dec, 4);
        reconfig_data_format(cb_gc, cb_tro);  // matmul(in0 = tril | ones -> srcB, in1 = g -> srcA)
        pack_reconfig_data_format(cb_dec);
        matmul_init(cb_tro, cb_gc, 0);
        tile_regs_acquire();
        matmul_tiles(cb_tro, cb_gc, 0, 0, 0);  // DST0 = decay
        matmul_tiles(cb_tro, cb_gc, 0, 0, 3);  // DST3 = decay (exp'd below)
        matmul_tiles(cb_tro, cb_gc, 1, 0, 1);  // DST1 = g_sum
        sub_binary_tile_init();
        sub_binary_tile(1, 0, 1);  // g_sum - decay
        exp_tile_init();
        exp_tile(1, VectorMode::C);  // decayfac (columns 0..15 = the heads)
        exp_tile(3, VectorMode::C);  // decay_exp
        mul_binary_tile_init();
        mul_binary_tile(1, 3, 2);  // dl = decayfac * decay_exp
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_dec, 0);  // pack_tile fills the CB in call order: decay, decay_exp, decayfac, dl
        pack_tile(3, cb_dec, 1);
        pack_tile(1, cb_dec, 2);
        pack_tile(2, cb_dec, 3);
        tile_regs_release();
        cb_push_back(cb_dec, 4);
        cb_pop_front(cb_gc, 1);
#endif
#endif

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
