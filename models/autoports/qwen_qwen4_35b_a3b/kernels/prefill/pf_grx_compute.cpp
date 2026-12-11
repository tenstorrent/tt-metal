// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR tail (pf_grx.hpp): compute. fp32 DST, full sync (8 tiles): sigmoid(u_b) in 0..3, n_b in 4..7.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_grx.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

using namespace pfgx;

void kernel_main() {
    const uint32_t nu = pfca::n(6);
    compute_kernel_hw_startup(CB_U, CB_O);
    for (uint32_t w = 0; w < nu; w++) {
        cb_wait_front(CB_U, 4);
        cb_wait_front(CB_N, 4);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_U);
        copy_init(CB_U);
        for (uint32_t b = 0; b < 4; b++) {
            copy_tile(CB_U, b, b);
        }
        sigmoid_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            sigmoid_tile(b);
        }
        reconfig_data_format_srca(CB_N);
        copy_init(CB_N);
        for (uint32_t b = 0; b < 4; b++) {
            copy_tile(CB_N, b, 4 + b);
        }
        mul_binary_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            mul_binary_tile(b, 4 + b, b);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3E800000u);  // 0.25f
        tile_regs_commit();
        cb_pop_front(CB_U, 4);
        cb_pop_front(CB_N, 4);
        cb_reserve_back(CB_O, 1);
        tile_regs_wait();
        pack_tile(0, CB_O);
        tile_regs_release();
        cb_push_back(CB_O, 1);
    }
}
