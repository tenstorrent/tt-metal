// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RMSNorm Compute (v3 - zero cb_tmp! Direct FPU mul_tiles + mul_reuse_dest_tiles streamed in CHUNK bursts):
//   1. sum_sq via mul_tiles(cb_x, cb_x) -> cb_sq
//   2. inv_rms via cb_sq @ cb_ones * inv_d + eps -> rsqrt -> cb_inv
//   3. For each CHUNK burst of tiles:
//        DST[0..cnt-1] = x[c] * inv_rms          (FPU mul_tiles)
//        DST[0..cnt-1] = DST[0..cnt-1] * w[c]    (FPU mul_reuse_dest_tiles<DEST_TO_SRCA>)
//        pack -> cb_out immediately so writer overlaps DRAM writes with compute!

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(1);
    constexpr uint32_t inv_d_u32 = get_compile_time_arg_val(2);
    constexpr uint32_t eps_u32 = get_compile_time_arg_val(3);

    const uint32_t num_rows = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_w = tt::CBIndex::c_1;
    constexpr uint32_t cb_ones = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_sq = tt::CBIndex::c_24;
    constexpr uint32_t cb_inv = tt::CBIndex::c_25;

    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);

    cb_wait_front(cb_w, Wt);
    cb_wait_front(cb_ones, 1);

    for (uint32_t r = 0; r < num_rows; ++r) {
        cb_wait_front(cb_x, Wt);

        // 1. Sum of squares across all Wt tiles in FP32 DST[0] -> cb_sq (BF16)
        cb_reserve_back(cb_sq, 1);
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_sq);
        tile_regs_acquire();
        mul_init(cb_x, cb_x, true);
        for (uint32_t c = 0; c < Wt; ++c) {
            mul_tiles(cb_x, cb_x, c, c, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);

        // 2. Row-sum via cb_sq @ cb_ones -> * inv_d -> + eps -> rsqrt -> cb_inv (BF16)
        cb_wait_front(cb_sq, 1);
        cb_reserve_back(cb_inv, 1);
        reconfig_data_format(cb_sq, cb_ones);
        tile_regs_acquire();
        matmul_init(cb_sq, cb_ones);
        matmul_tiles(cb_sq, cb_ones, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_d_u32);
        add_unary_tile(0, eps_u32);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv);
        tile_regs_release();
        cb_pop_front(cb_sq, 1);
        cb_push_back(cb_inv, 1);

        // 3. Direct FPU (x * inv_rms) * w -> cb_out in CHUNK bursts (zero cb_tmp!)
        cb_wait_front(cb_inv, 1);
        reconfig_data_format(cb_x, cb_inv);
        pack_reconfig_data_format(cb_out);
        for (uint32_t c0 = 0; c0 < Wt; c0 += CHUNK) {
            cb_reserve_back(cb_out, CHUNK);
            for (uint32_t j0 = 0; j0 < CHUNK; j0 += 4) {
                const uint32_t cnt = (j0 + 4 <= CHUNK) ? 4 : (CHUNK - j0);
                tile_regs_acquire();
                mul_init(cb_x, cb_inv);
                for (uint32_t k = 0; k < cnt; ++k) {
                    mul_tiles(cb_x, cb_inv, c0 + j0 + k, 0, k);
                }
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_w);
                for (uint32_t k = 0; k < cnt; ++k) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_w, c0 + j0 + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < cnt; ++k) {
                    pack_tile(k, cb_out);
                }
                tile_regs_release();
            }
            cb_push_back(cb_out, CHUNK);
        }
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_x, Wt);
    }

    cb_pop_front(cb_w, Wt);
    cb_pop_front(cb_ones, 1);
}
