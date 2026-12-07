// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill MoE combine (pf_comb.hpp): compute, SFPU in fp32 DST.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_comb.hpp"

using namespace pfcomb;

void kernel_main() {
    const uint32_t nu = get_arg_val<uint32_t>(6);
    compute_kernel_hw_startup(CB_Y, CB_O);
    copy_init(CB_Y);
    for (uint32_t u = 0; u < nu; u++) {
        cb_wait_front(CB_W, K);
        for (uint32_t n = 0; n < CG; n++) {
            cb_wait_front(CB_Y, K + 1);
            tile_regs_acquire();
            copy_tile(CB_Y, 0, 0);
            for (uint32_t k = 0; k < K; k++) {
                copy_tile(CB_Y, k + 1, 1);
                copy_tile(CB_W, k, 2);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                copy_init(CB_Y);
            }
            tile_regs_commit();
            cb_reserve_back(CB_O, 1);
            tile_regs_wait();
            pack_tile(0, CB_O);
            tile_regs_release();
            cb_push_back(CB_O, 1);
            cb_pop_front(CB_Y, K + 1);
        }
        cb_pop_front(CB_W, K);
    }
}
