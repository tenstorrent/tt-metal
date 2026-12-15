// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Cross-KV Split + K-RMSNorm + BFP8 Paged Cache Fill Compute:
// Computes FP32 RMSNorm(K) * k_norm_w -> cb_k_out (BFP8), and converts V -> cb_v_out (BFP8) if in_df != BFP8.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t hd_t = get_compile_time_arg_val(0);       // 4
    constexpr uint32_t inv_hd_u32 = get_compile_time_arg_val(1);
    constexpr uint32_t eps_u32 = get_compile_time_arg_val(2);
    constexpr uint32_t BYPASS_V = get_compile_time_arg_val(3);   // 1 if in_df == BFP8 else 0

    const uint32_t num_units = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_k = tt::CBIndex::c_0;
    constexpr uint32_t cb_v = tt::CBIndex::c_1;
    constexpr uint32_t cb_kn = tt::CBIndex::c_2;
    constexpr uint32_t cb_ones = tt::CBIndex::c_3;
    constexpr uint32_t cb_k_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_v_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_sq = tt::CBIndex::c_24;
    constexpr uint32_t cb_inv = tt::CBIndex::c_25;

    compute_kernel_hw_startup(cb_k, cb_k, cb_sq);

    cb_wait_front(cb_kn, hd_t);
    cb_wait_front(cb_ones, 1);

    for (uint32_t u = 0; u < num_units; ++u) {
        if constexpr (BYPASS_V == 0) {
            cb_wait_front(cb_v, hd_t);
            cb_reserve_back(cb_v_out, hd_t);
            reconfig_data_format_srca(cb_v);
            pack_reconfig_data_format(cb_v_out);
            copy_init(cb_v);
            for (uint32_t c0 = 0; c0 < hd_t; c0 += 4) {
                const uint32_t cnt = (c0 + 4 <= hd_t) ? 4 : (hd_t - c0);
                tile_regs_acquire();
                for (uint32_t j = 0; j < cnt; ++j) {
                    copy_tile(cb_v, c0 + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < cnt; ++j) {
                    pack_tile(j, cb_v_out);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_v, hd_t);
            cb_push_back(cb_v_out, hd_t);
        }

        cb_wait_front(cb_k, hd_t);

        // 1. Sum of squares across hd_t tiles -> cb_sq (BF16)
        cb_reserve_back(cb_sq, 1);
        reconfig_data_format(cb_k, cb_k);
        pack_reconfig_data_format(cb_sq);
        tile_regs_acquire();
        mul_init(cb_k, cb_k, true);
        for (uint32_t c = 0; c < hd_t; ++c) {
            mul_tiles(cb_k, cb_k, c, c, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);

        // 2. Row-sum via cb_sq @ cb_ones -> * inv_hd -> + eps -> rsqrt -> cb_inv (BF16)
        cb_wait_front(cb_sq, 1);
        cb_reserve_back(cb_inv, 1);
        reconfig_data_format(cb_sq, cb_ones);
        tile_regs_acquire();
        matmul_init(cb_sq, cb_ones);
        matmul_tiles(cb_sq, cb_ones, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_hd_u32);
        add_unary_tile(0, eps_u32);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv);
        tile_regs_release();
        cb_pop_front(cb_sq, 1);
        cb_push_back(cb_inv, 1);

        // 3. k_out[c] = (k[c] * inv_rms) * kn[c] -> cb_k_out (BFP8!)
        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_k_out, hd_t);
        pack_reconfig_data_format(cb_k_out);
        for (uint32_t c0 = 0; c0 < hd_t; c0 += 2) {
            const uint32_t cnt = (c0 + 2 <= hd_t) ? 2 : (hd_t - c0);
            tile_regs_acquire();
            reconfig_data_format(cb_k, cb_inv);
            mul_init(cb_k, cb_inv, true);
            for (uint32_t j = 0; j < cnt; ++j) {
                mul_tiles(cb_k, cb_inv, c0 + j, 0, j);
            }
            reconfig_data_format_srca(cb_kn);
            copy_init(cb_kn);
            for (uint32_t j = 0; j < cnt; ++j) {
                copy_tile(cb_kn, c0 + j, cnt + j);
            }
            mul_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) {
                mul_binary_tile(j, cnt + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) {
                pack_tile(j, cb_k_out);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_k, hd_t);
        cb_push_back(cb_k_out, hd_t);
    }

    cb_pop_front(cb_kn, hd_t);
    cb_pop_front(cb_ones, 1);
}
