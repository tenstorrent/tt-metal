// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV Split + QK RMSNorm + Interleaved Llama RoPE Compute (v4 - 8-DST-reg 1-acquire Steps 3/4/5!):
// With fp32_dest_acc_en=false (8 DST regs), ALL hd_t=5 tiles fit in ONE SINGLE tile_regs_acquire
// for norm, rot, and cos+sin (cutting acquires per unit from 16 -> 10!).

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
    constexpr uint32_t units_per_ti = get_compile_time_arg_val(0);  // B * H
    constexpr uint32_t hd_t = get_compile_time_arg_val(1);          // 5 (<= 8 DST regs!)
    constexpr uint32_t inv_hd_u32 = get_compile_time_arg_val(2);
    constexpr uint32_t eps_u32 = get_compile_time_arg_val(3);
    constexpr uint32_t BYPASS_V = get_compile_time_arg_val(4);      // 1 if in_df == out_df else 0
    constexpr uint32_t SPLIT_QK_MODE = get_compile_time_arg_val(5); // 1: cb_x=Q, cb_v=K (skip V!)

    const uint32_t start_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_v = tt::CBIndex::c_1;
    constexpr uint32_t cb_qn = tt::CBIndex::c_2;
    constexpr uint32_t cb_kn = tt::CBIndex::c_3;
    constexpr uint32_t cb_cos = tt::CBIndex::c_4;
    constexpr uint32_t cb_sin = tt::CBIndex::c_5;
    constexpr uint32_t cb_trans = tt::CBIndex::c_6;
    constexpr uint32_t cb_ones = tt::CBIndex::c_7;
    constexpr uint32_t cb_qr = tt::CBIndex::c_16;
    constexpr uint32_t cb_kr = tt::CBIndex::c_17;
    constexpr uint32_t cb_v_out = tt::CBIndex::c_18;
    constexpr uint32_t cb_sq = tt::CBIndex::c_24;
    constexpr uint32_t cb_inv = tt::CBIndex::c_25;
    constexpr uint32_t cb_norm = tt::CBIndex::c_26;
    constexpr uint32_t cb_rot = tt::CBIndex::c_27;

    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);

    cb_wait_front(cb_qn, hd_t);
    cb_wait_front(cb_kn, hd_t);
    cb_wait_front(cb_trans, 1);
    cb_wait_front(cb_ones, 1);

    auto process_norm_rope = [&](uint32_t cb_in, uint32_t cb_nw, uint32_t cb_out) {
        cb_wait_front(cb_in, hd_t);

        // 1. Sum of squares across all hd_t tiles -> cb_sq[0] (BF16)
        cb_reserve_back(cb_sq, 1);
        reconfig_data_format(cb_in, cb_in);
        pack_reconfig_data_format(cb_sq);
        tile_regs_acquire();
        mul_init(cb_in, cb_in, true);
        for (uint32_t c = 0; c < hd_t; ++c) {
            mul_tiles(cb_in, cb_in, c, c, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);

        // 2. Row-sum via cb_sq[0] @ cb_ones[0] -> * (1/hd) -> + eps -> rsqrt -> cb_inv[0] (BF16)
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

        // 3. Pure-FPU 4-tile norm[c] = (x[c] * inv_rms) * nw[c] -> cb_norm
        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_norm, hd_t);
        reconfig_data_format(cb_in, cb_inv);
        for (uint32_t c0 = 0; c0 < hd_t; c0 += 4) {
            const uint32_t cnt = (c0 + 4 <= hd_t) ? 4 : (hd_t - c0);
            tile_regs_acquire();
            mul_init(cb_in, cb_inv, true);
            for (uint32_t j = 0; j < cnt; ++j) {
                mul_tiles(cb_in, cb_inv, c0 + j, 0, j);
            }
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_nw);
            for (uint32_t j = 0; j < cnt; ++j) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_nw, c0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) {
                pack_tile<true>(j, cb_norm, c0 + j);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_in, hd_t);
        cb_push_back(cb_norm, hd_t);

        // 4. rot[c] = norm[c] @ trans_mat -> cb_rot (BF16)
        cb_wait_front(cb_norm, hd_t);
        cb_reserve_back(cb_rot, hd_t);
        reconfig_data_format(cb_norm, cb_trans);
        matmul_init(cb_norm, cb_trans);
        for (uint32_t c0 = 0; c0 < hd_t; c0 += 4) {
            const uint32_t cnt = (c0 + 4 <= hd_t) ? 4 : (hd_t - c0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < cnt; ++j) {
                matmul_tiles(cb_norm, cb_trans, c0 + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) {
                pack_tile<true>(j, cb_rot, c0 + j);
            }
            tile_regs_release();
        }
        cb_push_back(cb_rot, hd_t);

        // 5. out[c] = norm[c] * cos[c] + rot[c] * sin[c] -> cb_out (BF16 or BFP8!)
        cb_wait_front(cb_rot, hd_t);
        cb_reserve_back(cb_out, hd_t);
        reconfig_data_format(cb_norm, cb_cos);
        pack_reconfig_data_format(cb_out);
        for (uint32_t c0 = 0; c0 < hd_t; c0 += 4) {
            const uint32_t cnt = (c0 + 4 <= hd_t) ? 4 : (hd_t - c0);
            tile_regs_acquire();
            mul_init(cb_norm, cb_cos, true);
            for (uint32_t j = 0; j < cnt; ++j) {
                mul_tiles(cb_norm, cb_cos, c0 + j, c0 + j, j);
            }
            mul_init(cb_rot, cb_sin, true);
            for (uint32_t j = 0; j < cnt; ++j) {
                mul_tiles(cb_rot, cb_sin, c0 + j, c0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_rot, hd_t);
        cb_pop_front(cb_norm, hd_t);
        cb_push_back(cb_out, hd_t);
    };

    uint32_t prev_ti = 0xFFFFFFFFu;

    for (uint32_t u = 0; u < num_units; ++u) {
        const uint32_t ti = (start_unit + u) / units_per_ti;
        if (ti != prev_ti) {
            if (prev_ti != 0xFFFFFFFFu) {
                cb_pop_front(cb_cos, hd_t);
                cb_pop_front(cb_sin, hd_t);
            }
            cb_wait_front(cb_cos, hd_t);
            cb_wait_front(cb_sin, hd_t);
            prev_ti = ti;
        }

        if constexpr (SPLIT_QK_MODE == 0 && BYPASS_V == 0) {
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

        if constexpr (SPLIT_QK_MODE == 1) {
            process_norm_rope(cb_x, cb_qn, cb_qr);
            process_norm_rope(cb_v, cb_kn, cb_kr);
        } else {
            process_norm_rope(cb_x, cb_qn, cb_qr);
            process_norm_rope(cb_x, cb_kn, cb_kr);
        }
    }

    if (prev_ti != 0xFFFFFFFFu) {
        cb_pop_front(cb_cos, hd_t);
        cb_pop_front(cb_sin, hd_t);
    }
    cb_pop_front(cb_qn, hd_t);
    cb_pop_front(cb_kn, hd_t);
    cb_pop_front(cb_trans, 1);
    cb_pop_front(cb_ones, 1);
}
