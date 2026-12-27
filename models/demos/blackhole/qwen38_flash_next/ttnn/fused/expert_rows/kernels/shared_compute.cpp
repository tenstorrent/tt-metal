// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows shared core, compute (HiFi2, fp32 dest): gate, up and scalar columns, h = silu(gate) * up *
// sigmoid(scalar), and h times one K tile of every down column.  Compile-time args: 0 rows.
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "expert_rows.h"
#include "expert_ops.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_WS, CB_GU);
    matmul_block_init(CB_X, CB_WS, 0, 1, 1, 1);
    cb_wait_front(CB_X, K_TILES);
    tile_regs_acquire();
    for (uint32_t d = 0; d < 3; ++d) {
        cb_wait_front(CB_WS, K_TILES);
        matmul_block_k(CB_X, CB_WS, 0, 0, d, 0, 1, 1, 1, K_TILES, 1, 1);
        cb_pop_front(CB_WS, K_TILES);
    }
    sigmoid_tile_init();
    sigmoid_tile(2);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_GU, 2);
    pack_tile(0, CB_GU);
    pack_tile(1, CB_GU);
    cb_push_back(CB_GU, 2);
    cb_reserve_back(CB_SIG, 1);
    pack_tile(2, CB_SIG);
    cb_push_back(CB_SIG, 1);
    tile_regs_release();

    expert_ops::intermediate<rows, 1>(CB_GU, 1, CB_SCORE, CB_H);

    cb_wait_front(CB_H, 1);
    cb_wait_front(CB_WDS, 4);
    expert_ops::operands(CB_WDS, CB_H);
    matmul_block_init(CB_H, CB_WDS, 0, 1, 1, 1);
    pack_reconfig_data_format(CB_PART);
    for (uint32_t t = 0; t < OUT_TILES; t += 4) {
        cb_wait_front(CB_WDS, 4);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) {
            matmul_block(CB_H, CB_WDS, 0, d, d, 0, 1, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_PART, 4);
        for (uint32_t d = 0; d < 4; ++d) {
            pack_tile(d, CB_PART);
        }
        tile_regs_release();
        cb_pop_front(CB_WDS, 4);
        cb_push_back(CB_PART, 4);
    }
    cb_reserve_back(CB_DONE, 1);
    cb_push_back(CB_DONE, 1);
}
