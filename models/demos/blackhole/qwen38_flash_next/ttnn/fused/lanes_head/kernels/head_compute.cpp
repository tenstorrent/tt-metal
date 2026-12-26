// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lanes_head, compute: the rows (short tiles) times this core's column groups, summed in fp32 and rounded once to bf16.
// Runtime args: 0 groups.

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "lanes_head.h"

using namespace lanes_head;

void kernel_main() {
    const uint32_t groups = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_LOGITS);
    matmul_block_init(CB_X, CB_W, 0, NC, 1, 1);
    cb_wait_front(CB_X, K_TILES);
    for (uint32_t g = 0; g < groups; ++g) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < K_TILES; k += KB) {
            cb_wait_front(CB_W, BLOCK);
            for (uint32_t i = 0; i < KB; ++i) {
                matmul_block(CB_X, CB_W, k + i, i * NC, 0, 0, NC, 1, 1);
            }
            cb_pop_front(CB_W, BLOCK);
        }
        tile_regs_commit();
        cb_reserve_back(CB_LOGITS, NC);
        tile_regs_wait();
        for (uint32_t j = 0; j < NC; ++j) {
            pack_tile(j, CB_LOGITS);
        }
        tile_regs_release();
        cb_push_back(CB_LOGITS, NC);
    }
}
