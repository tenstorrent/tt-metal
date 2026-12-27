// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lanes_head, compute: the rows (short tiles) times this core's column groups, summed in fp32 and rounded once to bf16.
// Runtime args: 0 groups, 1-2 the first blocks in either CB_HELD.

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "lanes_head.h"

using namespace lanes_head;

void kernel_main() {
    const uint32_t groups = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1);
    const uint32_t held = first + get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_LOGITS);
    matmul_block_init(CB_X, CB_W, 0, NC, 1, 1);
    cb_wait_front(CB_X, K_TILES);
    for (uint32_t g = 0; g < groups; ++g) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < K_TILES; k += KB) {
            // tiles of one kind: the unpackers keep their configuration
            const uint32_t block = g * BLOCKS + k / KB;
            const uint32_t weight = block < first ? CB_HELD[0] : block < held ? CB_HELD[1] : CB_W;
            cb_wait_front(weight, BLOCK);
            for (uint32_t i = 0; i < KB; ++i) {
                matmul_block(CB_X, weight, k + i, i * NC, 0, 0, NC, 1, 1);
            }
            cb_pop_front(weight, BLOCK);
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
