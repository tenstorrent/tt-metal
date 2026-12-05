// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert down projection (TRISC), B2-EXPERTS P2b: out[:, cols] = sum over active experts j of
// act_j (32 x I, already scaled by the routing weights) . Wd_j[:, cols], accumulated in fp32 DEST across ALL experts
// (one tile_regs_acquire for the whole call); `cols` (<= 4) output tiles per core.
//
// defines: STREAM_ONLY (weights popped, no math).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t kt = get_compile_time_arg_val(4);
    constexpr uint32_t cols = get_compile_time_arg_val(5);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_w, cb_out);
    matmul_block_init(cb_act, cb_w, /*transpose=*/false, /*ct_dim=*/1, /*rt_dim=*/1, /*kt_dim=*/kt);

    cb_wait_front(cb_meta, 1);
    const uint32_t num_sel = read_tile_value(cb_meta, 0, 0);

    tile_regs_acquire();
    for (uint32_t j = 0; j < num_sel; ++j) {
        cb_wait_front(cb_act, kt);
        for (uint32_t c = 0; c < cols; ++c) {
            cb_wait_front(cb_w, kt);
#ifndef STREAM_ONLY
            matmul_block_k(cb_act, cb_w, 0, 0, /*idst=*/c, false, 1, 1, kt, kt, 1);
#endif
            cb_pop_front(cb_w, kt);
        }
        cb_pop_front(cb_act, kt);
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, cols);
    tile_regs_wait();
    for (uint32_t c = 0; c < cols; ++c) {
        pack_tile(c, cb_out, c);
    }
    tile_regs_release();
    cb_push_back(cb_out, cols);
}
