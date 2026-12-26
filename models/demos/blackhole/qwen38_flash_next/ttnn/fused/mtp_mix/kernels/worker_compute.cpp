// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mix worker j, compute (32-bit dest; the weight matmuls at the kernel's fidelity, the other multiplies at HiFi4):
//   y_g = x_g x gamma_g, the row sums of x^2 over the hidden's groups and of the embedding's;
//   a_g = gathered y_g . W[:, j];  out_b = a_b x scale_hidden + a_embedding x scale_embedding (per row).
// Compile-time args: 0 rows.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"
#include "../../gr_span/kernels/hifi4.h"
#include "mtp_mix.h"

using namespace mtp_mix;

constexpr uint32_t GROUPS = groups_of(get_compile_time_arg_val(0));
constexpr uint32_t HIDDEN = GROUPS - 1;  // the hidden's groups; the embedding's is the last

ALWI void pack_out(uint32_t cb, uint32_t n) {
    tile_regs_commit();
    cb_reserve_back(cb, n);
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i, cb);
    }
    tile_regs_release();
    cb_push_back(cb, n);
}

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_GAMMA, CB_Y);
    cb_wait_front(CB_X, GROUPS);
    cb_wait_front(CB_GAMMA, GROUPS);
    hifi4::mul_init(CB_X, CB_GAMMA);
    tile_regs_acquire();
    for (uint32_t g = 0; g < HIDDEN; ++g) {
        hifi4::mul(CB_X, CB_GAMMA, g, g, g);
    }
    pack_out(CB_Y, HIDDEN);
    tile_regs_acquire();
    hifi4::mul(CB_X, CB_GAMMA, HIDDEN, HIDDEN, 0);
    pack_out(CB_Y, 1);

    reconfig_data_format(CB_X, CB_X);
    hifi4::mul_init(CB_X, CB_X);
    tile_regs_acquire();
    for (uint32_t g = 0; g < GROUPS; ++g) {
        hifi4::mul(CB_X, CB_X, g, g, g < HIDDEN ? 0 : 1);
    }
    pack_out(CB_SQ, 2);
    cb_pop_front(CB_X, GROUPS);
    cb_pop_front(CB_GAMMA, GROUPS);

    cb_wait_front(CB_SQ, 2);
    cb_wait_front(CB_ONE, 1);
    reconfig_full_operand(CB_ONE, CB_SQ);  // in1 unpacks through srcA; 32 x 32 there, short tiles in srcB
    hifi4::mm_init(CB_SQ, CB_ONE, 1);      // the row of ones as a column
    tile_regs_acquire();
    hifi4::mm(CB_SQ, CB_ONE, 0, 0, 0);
    hifi4::mm(CB_SQ, CB_ONE, 1, 0, 1);
    pack_out(CB_SUMS, 2);
    cb_pop_front(CB_SQ, 2);

    cb_wait_front(CB_W, WEIGHT_TILES);
    reconfig_full_operand(CB_W, CB_LAND);
    matmul_block_init(CB_LAND, CB_W, 0, 1, 1, 1);
    for (uint32_t g = 0; g < GROUPS; ++g) {
        cb_wait_front(CB_LAND, (g + 1) * K_TILES);
        tile_regs_acquire();
        for (uint32_t k = 0; k < K_TILES; ++k) {
            matmul_block(CB_LAND, CB_W, g * K_TILES + k, (g < HIDDEN ? 0 : K_TILES) + k, 0, 0, 1, 1, 1);
        }
        pack_out(CB_A, 1);
    }
    cb_pop_front(CB_LAND, GROUPS * K_TILES);
    cb_pop_front(CB_W, WEIGHT_TILES);

    cb_wait_front(CB_A, GROUPS);
    cb_wait_front(CB_SCALE, 2);
    reconfig_full_operand(CB_A, CB_SCALE);
    hifi4::mul_col_init(CB_A, CB_SCALE);
    tile_regs_acquire();
    for (uint32_t b = 0; b < HIDDEN; ++b) {
        hifi4::mul_col(CB_A, CB_SCALE, b, 0, b);
        hifi4::mul_col(CB_A, CB_SCALE, HIDDEN, 1, b);
    }
    pack_out(CB_OUT, HIDDEN);
    cb_pop_front(CB_A, GROUPS);
    cb_pop_front(CB_SCALE, 2);
}
