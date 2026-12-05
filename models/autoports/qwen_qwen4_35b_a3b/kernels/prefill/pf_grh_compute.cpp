// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR head (pf_grh.hpp): compute. fp32 DST (full sync), fp32 SFPU math (the RMSNorm of qsa_pf_pro).
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_grh.hpp"

using namespace pfgh;

constexpr uint32_t F_EPS = 0x358637BDu;      // 1e-6f
constexpr uint32_t F_INV2048 = 0x3A000000u;  // 1 / 2048

ALWI void load(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    const uint32_t nu = get_arg_val<uint32_t>(ARG_NU);
    compute_kernel_hw_startup(CB_R, CB_N);
    for (uint32_t u = 0; u < nu; u++) {
        cb_wait_front(CB_R, NT);
        // 1 / rms per row -> CB_F (column 0..31 all equal per row after the row reduce)
        cb_reserve_back(CB_F, 1);
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(1, 0.0f);
        for (uint32_t d = 0; d < NT; ++d) {
            load(CB_R, d, 0);
            mul_binary_tile_init();
            mul_binary_tile(0, 0, 0, VectorMode::RC);
            add_binary_tile_init();
            add_binary_tile(1, 0, 1, VectorMode::RC);
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, F_INV2048, VectorMode::RC);
        add_unary_tile(1, F_EPS, VectorMode::RC);
        rsqrt_tile_init();
        rsqrt_tile(1, VectorMode::RC);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_F);
        pack_tile(1, CB_F);
        tile_regs_release();
        cb_push_back(CB_F, 1);
        cb_wait_front(CB_F, 1);
        // n = r * (1 / rms) (column broadcast) * scale (row broadcast) -> fp32 CB_N and bf16 CB_N16
        for (uint32_t d = 0; d < NT; ++d) {
            tile_regs_acquire();
            load(CB_R, d, 0);
            load(CB_F, 0, 1);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1, VectorMode::RC);
            cb_wait_front(CB_W, 1);
            load(CB_W, 0, 2);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(0, 2);
            tile_regs_commit();
            cb_pop_front(CB_W, 1);
            cb_reserve_back(CB_N, 1);
            cb_reserve_back(CB_N16, 1);
            tile_regs_wait();
            pack_reconfig_data_format(CB_N);
            pack_tile(0, CB_N);
            pack_reconfig_data_format(CB_N16);
            pack_tile(0, CB_N16);
            tile_regs_release();
            cb_push_back(CB_N, 1);
            cb_push_back(CB_N16, 1);
        }
        cb_pop_front(CB_F, 1);
        cb_pop_front(CB_R, NT);
    }
}
