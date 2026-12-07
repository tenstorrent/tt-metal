// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill indexer scores: compute (TRISC). See qsa_pf_score.hpp.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/compat/pin_compute.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/qsa_pf_score.hpp"

using namespace qpf;

constexpr uint32_t F_INVSQRT128 = 0x3DB504F3u;  // 1 / sqrt(128)

void kernel_main() {
    ScoreArgs a;
    QPF_READ_SCORE_ARGS(a)
    compute_kernel_hw_startup(CB_Q, CB_KC, CB_SC);
    QPF_FOR_ROWS(a, k) {
        const uint32_t nj = row_tiles(a, k);
        if (nj == 0) {
            continue;
        }
        cb_wait_front(CB_Q, 16);
        for (uint32_t j = 0; j < nj; j++) {
            cb_wait_front(CB_KC, 4);
            cb_reserve_back(CB_SC, 1);
            tile_regs_acquire();
            reconfig_data_format(CB_KC, CB_Q);
            matmul_init(CB_Q, CB_KC, 1);
            for (uint32_t h = 0; h < 4; h++) {
                for (uint32_t d = 0; d < 4; d++) {
                    matmul_tiles(CB_Q, CB_KC, 4 * h + d, d, h);
                }
            }
            relu_tile_init();
            for (uint32_t h = 0; h < 4; h++) {
                relu_tile(h);
            }
            add_binary_tile_init();
            add_binary_tile(0, 1, 0, VectorMode::RC);  // ((h0 + h1) + h2) + h3, as the oracle's sum
            add_binary_tile(0, 2, 0, VectorMode::RC);
            add_binary_tile(0, 3, 0, VectorMode::RC);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, F_INVSQRT128, VectorMode::RC);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_SC);
            pack_tile(0, CB_SC);
            tile_regs_release();
            cb_push_back(CB_SC, 1);
            cb_pop_front(CB_KC, 4);
        }
        cb_pop_front(CB_Q, 16);
    }
}
