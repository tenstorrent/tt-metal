// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR middle (pf_grm.hpp): compute. fp32 DST (full sync), fp32 SFPU.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_grm.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

using namespace pfgm;

constexpr uint32_t F_QUARTER = 0x3E800000u;  // 0.25f
constexpr uint32_t F_TWO = 0x40000000u;      // 2.0f

void kernel_main() {
    const uint32_t nu = pfca::n(3);
    compute_kernel_hw_startup(CB_D, CB_H);
    for (uint32_t u = 0; u < nu; u++) {
        cb_wait_front(CB_D, ND);
        // h: 8 tiles in one DST block
        cb_reserve_back(CB_H, NH);
        tile_regs_acquire();
        copy_init(CB_D);
        for (uint32_t n = 0; n < NH; n++) {
            copy_tile(CB_D, n, n);
        }
        binop_with_scalar_tile_init();
        for (uint32_t n = 0; n < NH; n++) {
            mul_unary_tile(n, F_QUARTER);
        }
        silu_tile_init();
        for (uint32_t n = 0; n < NH; n++) {
            silu_tile(n);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_H);
        for (uint32_t n = 0; n < NH; n++) {
            pack_tile(n, CB_H);
        }
        tile_regs_release();
        cb_push_back(CB_H, NH);
        // c
        cb_reserve_back(CB_C, 1);
        tile_regs_acquire();
        copy_init(CB_D);
        copy_tile(CB_D, NH, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, F_QUARTER);
        sigmoid_tile_init();
        sigmoid_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, F_TWO);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_C);
        pack_tile(0, CB_C);
        tile_regs_release();
        cb_push_back(CB_C, 1);
        cb_pop_front(CB_D, ND);
    }
}
