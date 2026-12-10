// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// MEM temporal merge: compute. Per (head, tile row) unit and frame t, with o = SDPA output over the frame's keys plus
// one marker key of score mu (value e[marker column]), m = o[marker] = e^mu / (Z + e^mu):
//   w_j = valid_j * exp(scale * q_t . k_j - mu + ln m)      for the earlier frames j < t
//   out = (o + sum_j w_j v_j) / (1 - m + sum_j w_j)
// which is the joint softmax over the frame's keys and the same patch's earlier frames (MEM-ATTN), exactly.
// Compile-time args: K, Dt, scale bits, -mu bits, T0 (first frame written). Runtime args: n_units.
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t cb_q = 0, cb_o = 1, cb_k = 2, cb_v = 3, cb_valid = 4, cb_ones = 5, cb_sel = 6, cb_rden = 7,
                   cb_sum = 8, cb_out = 16, cb_tmp = 24, cb_m = 25, cb_lm = 26, cb_den = 27, cb_prod = 28, cb_w = 29,
                   cb_wb = 30, cb_acc = 31;

FORCE_INLINE void cp(uint32_t cb, uint32_t i, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, i, dst);
}

FORCE_INLINE void pk(uint32_t dst, uint32_t cb) {
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
}

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t Dt = get_compile_time_arg_val(1);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(2);
    constexpr uint32_t negmu_bits = get_compile_time_arg_val(3);
    constexpr uint32_t T0 = get_compile_time_arg_val(4);
    constexpr uint32_t ONE = 0x3f800000u, MINUS_ONE = 0xbf800000u;
    compute_kernel_hw_startup(cb_q, cb_k, cb_out);
    const uint32_t n_units = get_arg_val<uint32_t>(0);
    cb_wait_front(cb_valid, K);
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_sel, 1);

    for (uint32_t u = 0; u < n_units; ++u) {
        cb_wait_front(cb_k, K * Dt);
        cb_wait_front(cb_v, K * Dt);
        for (uint32_t t = T0; t < K; ++t) {
            cb_wait_front(cb_q, Dt);
            cb_wait_front(cb_o, Dt);

            // m: the marker column of o's last tile, as a column (row sum of o * selector)
            tile_regs_acquire();
            reconfig_data_format(cb_o, cb_sel);
            mul_tiles_init(cb_o, cb_sel);
            mul_tiles(cb_o, cb_sel, Dt - 1, 0, 0);
            tile_regs_commit();
            cb_reserve_back(cb_tmp, 1);
            tile_regs_wait();
            pk(0, cb_tmp);
            tile_regs_release();
            cb_push_back(cb_tmp, 1);
            cb_wait_front(cb_tmp, 1);
            tile_regs_acquire();
            reconfig_data_format(cb_tmp, cb_ones);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_ones, cb_m);
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_ones, 0, 0, 0);
            reduce_uninit();
            tile_regs_commit();
            cb_reserve_back(cb_m, 1);
            tile_regs_wait();
            pk(0, cb_m);
            tile_regs_release();
            cb_push_back(cb_m, 1);
            cb_pop_front(cb_tmp, 1);
            cb_wait_front(cb_m, 1);

            // lm = ln m - mu ; den = 1 - m
            tile_regs_acquire();
            cp(cb_m, 0, 0);
            log_tile_init();
            log_tile(0);
            binop_with_scalar_tile_init();
            add_unary_tile(0, negmu_bits);
            cp(cb_m, 0, 1);
            binop_with_scalar_tile_init();
            mul_unary_tile(1, MINUS_ONE);
            add_unary_tile(1, ONE);
            tile_regs_commit();
            cb_reserve_back(cb_lm, 1);
            cb_reserve_back(cb_den, 1);
            tile_regs_wait();
            pk(0, cb_lm);
            pk(1, cb_den);
            tile_regs_release();
            cb_push_back(cb_lm, 1);
            cb_push_back(cb_den, 1);
            cb_pop_front(cb_m, 1);
            cb_wait_front(cb_lm, 1);

            for (uint32_t j = 0; j < t; ++j) {
                // q_t * k_j
                tile_regs_acquire();
                reconfig_data_format(cb_q, cb_k);
                mul_tiles_init(cb_q, cb_k);
                for (uint32_t i = 0; i < Dt; ++i) {
                    mul_tiles(cb_q, cb_k, i, j * Dt + i, i);
                }
                tile_regs_commit();
                cb_reserve_back(cb_prod, Dt);
                tile_regs_wait();
                pack_reconfig_data_format(cb_prod);  // bf16: the row-sum reduce misbehaves on fp32 sources
                for (uint32_t i = 0; i < Dt; ++i) {
                    pack_tile(i, cb_prod);
                }
                tile_regs_release();
                cb_push_back(cb_prod, Dt);
                cb_wait_front(cb_prod, Dt);

                // w = valid_j * exp(scale * rowsum + lm)
                tile_regs_acquire();
                reconfig_data_format(cb_prod, cb_ones);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_prod, cb_ones, cb_w);
                for (uint32_t i = 0; i < Dt; ++i) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_prod, cb_ones, i, 0, 0);
                }
                reduce_uninit();
                binop_with_scalar_tile_init();
                mul_unary_tile(0, scale_bits);
                cp(cb_lm, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                exp_tile_init();
                exp_tile(0);
                cp(cb_valid, j, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                tile_regs_commit();
                cb_reserve_back(cb_w, 1);
                cb_reserve_back(cb_wb, 1);
                tile_regs_wait();
                pk(0, cb_w);
                pk(0, cb_wb);
                tile_regs_release();
                cb_push_back(cb_w, 1);
                cb_push_back(cb_wb, 1);
                cb_pop_front(cb_prod, Dt);

                // den += w
                cb_wait_front(cb_w, 1);
                cb_wait_front(cb_den, 1);
                tile_regs_acquire();
                cp(cb_den, 0, 0);
                cp(cb_w, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                tile_regs_commit();
                cb_pop_front(cb_den, 1);
                cb_pop_front(cb_w, 1);
                cb_reserve_back(cb_den, 1);
                tile_regs_wait();
                pk(0, cb_den);
                tile_regs_release();
                cb_push_back(cb_den, 1);

                // acc += w v_j (w broadcast along the row)
                cb_wait_front(cb_wb, 1);
                if (j > 0) {
                    cb_wait_front(cb_acc, Dt);
                }
                cb_reserve_back(cb_acc, Dt);
                for (uint32_t i = 0; i < Dt; ++i) {
                    tile_regs_acquire();
                    reconfig_data_format(cb_v, cb_wb);
                    mul_bcast_cols_init_short(cb_v, cb_wb);
                    mul_tiles_bcast_cols(cb_v, cb_wb, j * Dt + i, 0, 0);
                    if (j > 0) {
                        cp(cb_acc, i, 1);
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pk(0, cb_acc);
                    tile_regs_release();
                }
                if (j > 0) {
                    cb_pop_front(cb_acc, Dt);
                }
                cb_push_back(cb_acc, Dt);
                cb_pop_front(cb_wb, 1);
            }
            cb_pop_front(cb_lm, 1);

            // rden = 1 / den
            cb_wait_front(cb_den, 1);
            tile_regs_acquire();
            cp(cb_den, 0, 0);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            cb_reserve_back(cb_rden, 1);
            tile_regs_wait();
            pk(0, cb_rden);
            tile_regs_release();
            cb_push_back(cb_rden, 1);
            cb_pop_front(cb_den, 1);

            // sum = o + acc
            if (t > 0) {
                cb_wait_front(cb_acc, Dt);
            }
            cb_reserve_back(cb_sum, Dt);
            for (uint32_t i = 0; i < Dt; ++i) {
                tile_regs_acquire();
                cp(cb_o, i, 0);
                if (t > 0) {
                    cp(cb_acc, i, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pk(0, cb_sum);
                tile_regs_release();
            }
            cb_push_back(cb_sum, Dt);
            if (t > 0) {
                cb_pop_front(cb_acc, Dt);
            }

            // out = sum * rden (rden broadcast along the row)
            cb_wait_front(cb_sum, Dt);
            cb_wait_front(cb_rden, 1);
            cb_reserve_back(cb_out, Dt);
            for (uint32_t i = 0; i < Dt; ++i) {
                tile_regs_acquire();
                reconfig_data_format(cb_sum, cb_rden);
                mul_bcast_cols_init_short(cb_sum, cb_rden);
                mul_tiles_bcast_cols(cb_sum, cb_rden, i, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pk(0, cb_out);
                tile_regs_release();
            }
            cb_push_back(cb_out, Dt);
            cb_pop_front(cb_sum, Dt);
            cb_pop_front(cb_rden, 1);
            cb_pop_front(cb_q, Dt);
            cb_pop_front(cb_o, Dt);
        }
        cb_pop_front(cb_k, K * Dt);
        cb_pop_front(cb_v, K * Dt);
    }
}
