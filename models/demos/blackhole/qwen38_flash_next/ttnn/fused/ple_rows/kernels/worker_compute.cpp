// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_rows worker j, compute (HiFi4, fp32 dest) on ROWS x 32 tiles of token rows, one per residual branch b:
//   k_b = e W_key[:, b], v = e W_value; the row sums of k_b^2, q_b^2, k_b q_b g_b and v^2 (q: the residual rows, g the
//   product of the two gammas);
//   gated_b = v x coefficient_b, n_b = gated_b x reciprocal rms_b x gamma_conv_b;
//   x_b + gated_b + silu(sum_t taps_tb x window rows_t), the last tap on n_b itself.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "../../gr_span/kernels/hifi4.h"
#include "ple_rows.h"

using namespace ple_rows;

constexpr int ITERS = 2;  // SFPU iterations a face: one column parity of four rows each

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

// a[i] * b[i] for the BRANCHES tiles of both, to `out`
ALWI void products(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    hifi4::mul_init(a, b);
    tile_regs_acquire();
    for (uint32_t i = 0; i < BRANCHES; ++i) {
        hifi4::mul(a, b, i, i, i);
    }
    pack_out(out, BRANCHES);
}

// the row sums (column 0) of the `n` tiles in CB_SQ, consumed, to CB_SUMS
ALWI void row_sums(uint32_t n) {
    cb_wait_front(CB_SQ, n);
    reconfig_full_operand(CB_ONE, CB_SQ);  // in1 unpacks through srcA; 32 x 32 there, short tiles in srcB
    hifi4::mm_init(CB_SQ, CB_ONE, 1);      // the row of ones as a column
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        hifi4::mm(CB_SQ, CB_ONE, i, 0, i);
    }
    pack_out(CB_SUMS, n);
    cb_pop_front(CB_SQ, n);
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_E, CB_W, CB_KEY);
    cb_wait_front(CB_X, BRANCHES);
    cb_wait_front(CB_ONE, 1);
    reconfig_full_operand(CB_X, CB_X);
    products(CB_X, CB_X, CB_SQ);
    row_sums(BRANCHES);  // q^2

    cb_wait_front(CB_E, K_TILES);
    reconfig_full_operand(CB_W, CB_E);
    matmul_block_init(CB_E, CB_W, 0, BRANCHES, 1, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < KEY_BLOCKS; ++i) {
        cb_wait_front(CB_W, BLOCK);
        for (uint32_t k = 0; k < BLOCK / BRANCHES; ++k) {
            matmul_block(CB_E, CB_W, i * (BLOCK / BRANCHES) + k, k * BRANCHES, 0, 0, BRANCHES, 1, 1);
        }
        cb_pop_front(CB_W, BLOCK);
    }
    pack_out(CB_KEY, BRANCHES);
    matmul_block_init(CB_E, CB_W, 0, 1, 1, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < VALUE_BLOCKS; ++i) {
        cb_wait_front(CB_W, BLOCK);
        for (uint32_t k = 0; k < BLOCK; ++k) {
            matmul_block(CB_E, CB_W, i * BLOCK + k, k, 0, 0, 1, 1, 1);
        }
        cb_pop_front(CB_W, BLOCK);
    }
    pack_out(CB_V, 1);

    cb_wait_front(CB_KEY, BRANCHES);
    cb_wait_front(CB_V, 1);
    reconfig_full_operand(CB_KEY, CB_KEY);
    products(CB_KEY, CB_KEY, CB_SQ);
    row_sums(BRANCHES);  // k^2
    reconfig_full_operand(CB_KEY, CB_X);
    products(CB_KEY, CB_X, CB_MID);
    cb_wait_front(CB_MID, BRANCHES);
    cb_wait_front(CB_G, BRANCHES);
    products(CB_MID, CB_G, CB_SQ);
    cb_pop_front(CB_MID, BRANCHES);
    cb_pop_front(CB_G, BRANCHES);
    cb_pop_front(CB_KEY, BRANCHES);
    row_sums(BRANCHES);  // k q gamma gamma
    reconfig_full_operand(CB_V, CB_V);
    hifi4::mul_init(CB_V, CB_V);
    tile_regs_acquire();
    hifi4::mul(CB_V, CB_V, 0, 0, 0);
    pack_out(CB_SQ, 1);
    row_sums(1);  // v^2

    cb_wait_front(CB_COEF, BRANCHES);
    cb_wait_front(CB_RC, BRANCHES);
    reconfig_full_operand(CB_V, CB_COEF);
    hifi4::mul_col_init(CB_V, CB_COEF);
    tile_regs_acquire();
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        hifi4::mul_col(CB_V, CB_COEF, 0, b, b);
    }
    pack_out(CB_GATED, BRANCHES);
    cb_pop_front(CB_COEF, BRANCHES);
    cb_wait_front(CB_GATED, BRANCHES);
    reconfig_data_format(CB_GATED, CB_RC);
    hifi4::mul_col_init(CB_GATED, CB_RC);
    tile_regs_acquire();
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        hifi4::mul_col(CB_GATED, CB_RC, b, b, b);
    }
    pack_out(CB_MID, BRANCHES);
    cb_pop_front(CB_RC, BRANCHES);
    cb_wait_front(CB_MID, BRANCHES);
    cb_wait_front(CB_C, BRANCHES);
    products(CB_MID, CB_C, CB_NORM);
    cb_wait_front(CB_NORM, BRANCHES);  // packed: the writer copies the rows out of the buffer, which stays
    cb_reserve_back(CB_XTOK, 1);
    cb_push_back(CB_XTOK, 1);
    cb_pop_front(CB_MID, BRANCHES);
    cb_pop_front(CB_C, BRANCHES);

    // x + gated + silu(convolution); the slots of the first three taps are whole once the writer has this pass's row
    cb_wait_front(CB_SLOT, (TAPS - 1) * BRANCHES);
    cb_wait_front(CB_T, TAPS * BRANCHES);
    cb_wait_front(CB_NORM, BRANCHES);
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        tile_regs_acquire();
        reconfig_data_format(CB_SLOT, CB_T);
        hifi4::mul_init(CB_SLOT, CB_T);
        for (uint32_t t = 0; t + 1 < TAPS; ++t) {
            hifi4::mul(CB_SLOT, CB_T, t * BRANCHES + b, t * BRANCHES + b, 0);
        }
        hifi4::mul_init(CB_NORM, CB_T);
        hifi4::mul(CB_NORM, CB_T, b, (TAPS - 1) * BRANCHES + b, 0);
        silu_tile_init();
        MATH((
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, ITERS), 0, VectorMode::R)));
        copy_init(CB_GATED);
        copy_tile(CB_GATED, b, 1);
        copy_init(CB_X);
        copy_tile(CB_X, b, 2);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
        pack_out(CB_XNEW, 1);
    }
    cb_pop_front(CB_SLOT, (TAPS - 1) * BRANCHES);
    cb_pop_front(CB_T, TAPS * BRANCHES);
    cb_pop_front(CB_GATED, BRANCHES);
    cb_pop_front(CB_X, BRANCHES);
}
