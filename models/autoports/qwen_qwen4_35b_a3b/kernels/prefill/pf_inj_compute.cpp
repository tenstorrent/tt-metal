// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill inject (pf_inj.hpp): compute. fp32 DST, full sync: per output tile and branch y * c_b + r_b.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_inj.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

using namespace pfin;

void kernel_main() {
    const uint32_t nu = pfca::n(6);
    compute_kernel_hw_startup(CB_Y, CB_O);
    for (uint32_t u = 0; u < nu; u++) {
        cb_wait_front(CB_C, 4);
        for (uint32_t n = 0; n < CG; n++) {
            cb_wait_front(CB_Y, 1);
            cb_wait_front(CB_R, 4);
            for (uint32_t b = 0; b < 4; b++) {
                tile_regs_acquire();
                copy_init(CB_Y);
                copy_tile(CB_Y, 0, 0);
                copy_init(CB_C);
                copy_tile(CB_C, b, 1);
                copy_init(CB_R);
                copy_tile(CB_R, b, 2);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                tile_regs_commit();
                cb_reserve_back(CB_O, 1);
                tile_regs_wait();
                pack_tile(0, CB_O);
                tile_regs_release();
                cb_push_back(CB_O, 1);
            }
            cb_pop_front(CB_Y, 1);
            cb_pop_front(CB_R, 4);
        }
        cb_pop_front(CB_C, 4);
    }
}
