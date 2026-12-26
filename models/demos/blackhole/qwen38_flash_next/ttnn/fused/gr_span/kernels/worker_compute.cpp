// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_span worker j, compute (32-bit dest; the weight matmuls at HiFi2 as the unfused read's, every other multiply at
// HiFi4), on ROWS x 32 tiles but for the 32 x 32 weights.  Per branch b on local column tile j:
//   block = sum of the four ranks' slices; x_b += block x inj_b; the row sums of x_b^2;
//   u_b = x_b x gamma_b; n_b = u_b x recip_b; P_c += n_b . W_down[b][c].
// As reducer c: the device's partial from the 20 workers' pieces, then over the four ranks,
// silu (the rank tiles) or 2 sigmoid (the injection tile).
// Then gate_b = sigmoid(lr . W_up[b]) and hidden = sum_b gate_b x n_b.
// Runtime args: 0 j.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "gr_span.h"
#include "hifi4.h"

using namespace gr_span;

constexpr int ITERS = 2 * ((ROWS + 3) / 4);  // SFPU iterations per face: one covers one column parity of four rows

// Between the short tiles and the 32 x 32 ones (srcA: CB_ONE, CB_W) the unpackers' tile shape changes with the format:
// reconfig_full_operand there, reconfig_data_format elsewhere.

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
    const uint32_t j = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_P, CB_P, CB_BLOCK);

    cb_wait_front(CB_P, DEVICES);
    add_init(CB_P, CB_P, true);
    tile_regs_acquire();
    add_tiles(CB_P, CB_P, 0, 1, 0);
    add_tiles(CB_P, CB_P, 2, 3, 0);
    pack_out(CB_BLOCK, 1);
    cb_pop_front(CB_P, DEVICES);

    cb_wait_front(CB_X, BRANCHES);
    cb_wait_front(CB_INJ, BRANCHES);
    cb_wait_front(CB_BLOCK, 1);
    reconfig_data_format_srca(CB_X);
    copy_init(CB_X);
    tile_regs_acquire();
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        copy_tile(CB_X, b, b);
    }
    reconfig_data_format(CB_BLOCK, CB_INJ);
    hifi4::mul_col_init(CB_BLOCK, CB_INJ);
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        hifi4::mul_col(CB_BLOCK, CB_INJ, 0, b, b);
    }
    pack_out(CB_XNEW, BRANCHES);
    cb_reserve_back(CB_XTOK, 1);
    cb_push_back(CB_XTOK, 1);  // the writer copies the rows out of CB_XNEW, which stays until this kernel ends
    cb_pop_front(CB_X, BRANCHES);
    cb_pop_front(CB_INJ, BRANCHES);
    cb_pop_front(CB_BLOCK, 1);

    cb_wait_front(CB_XNEW, BRANCHES);
    reconfig_data_format(CB_XNEW, CB_XNEW);
    hifi4::mul_init(CB_XNEW, CB_XNEW);
    tile_regs_acquire();
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        hifi4::mul(CB_XNEW, CB_XNEW, b, b, b);
    }
    pack_out(CB_SQ, BRANCHES);
    cb_wait_front(CB_SQ, BRANCHES);
    cb_wait_front(CB_ONE, 1);
    reconfig_full_operand(CB_ONE, CB_SQ);  // in1 unpacks through srcA
    hifi4::mm_init(CB_SQ, CB_ONE, 1);      // the row of ones as a column
    tile_regs_acquire();
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        hifi4::mm(CB_SQ, CB_ONE, b, 0, b);
    }
    pack_out(CB_SUMS, BRANCHES);
    cb_pop_front(CB_SQ, BRANCHES);

    cb_wait_front(CB_GAMMA, BRANCHES);
    reconfig_full_operand(CB_XNEW, CB_GAMMA);
    hifi4::mul_init(CB_XNEW, CB_GAMMA);
    tile_regs_acquire();
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        hifi4::mul(CB_XNEW, CB_GAMMA, b, b, b);
    }
    pack_out(CB_U, BRANCHES);
    cb_pop_front(CB_GAMMA, BRANCHES);
    cb_pop_front(CB_XNEW, BRANCHES);

    cb_wait_front(CB_U, BRANCHES);
    cb_wait_front(CB_RECIP, BRANCHES);
    reconfig_data_format(CB_U, CB_RECIP);
    hifi4::mul_col_init(CB_U, CB_RECIP);
    tile_regs_acquire();
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        hifi4::mul_col(CB_U, CB_RECIP, b, b, b);
    }
    pack_out(CB_N, BRANCHES);
    cb_pop_front(CB_U, BRANCHES);
    cb_pop_front(CB_RECIP, BRANCHES);

    cb_wait_front(CB_N, BRANCHES);
    cb_wait_front(CB_W, WEIGHT_TILES);
    reconfig_full_operand(CB_W, CB_N);  // in1 unpacks through srcA
    matmul_block_init(CB_N, CB_W, 0, BRANCHES, 1, 1);
    for (uint32_t g = 0; g < GROUPS; ++g) {
        tile_regs_acquire();
        for (uint32_t b = 0; b < BRANCHES; ++b) {
            matmul_block(CB_N, CB_W, b, g * 16 + b * 4, 0, 0, 4, 1, 1);
        }
        pack_out(CB_PART, g + 1 < GROUPS ? 4 : REDUCERS - 4 * (GROUPS - 1));
    }

    if (j < REDUCERS) {
        cb_wait_front(CB_LAND_PIECES, WORKERS);
        reconfig_full_operand(CB_LAND_PIECES, CB_LAND_PIECES);
        add_init(CB_LAND_PIECES, CB_LAND_PIECES, true);
        tile_regs_acquire();
        for (uint32_t w = 0; w < WORKERS; w += 2) {
            add_tiles(CB_LAND_PIECES, CB_LAND_PIECES, w, w + 1, 0);
        }
        pack_out(CB_RED, 1);
        cb_pop_front(CB_LAND_PIECES, WORKERS);

        cb_wait_front(CB_Q, DEVICES);
        reconfig_data_format(CB_Q, CB_Q);
        add_init(CB_Q, CB_Q, true);
        tile_regs_acquire();
        add_tiles(CB_Q, CB_Q, 0, 1, 0);
        add_tiles(CB_Q, CB_Q, 2, 3, 0);
        if (j < RANK_TILES) {
            silu_tile_init();
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, ITERS), 0, VectorMode::R)));
        } else {
            sigmoid_tile_init();
            sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE, ITERS>(0);
            binop_with_scalar_tile_init();
            mul_unary_tile<DST_ACCUM_MODE, ITERS>(0, 0x40000000u, VectorMode::R);
        }
        pack_out(CB_LR_OUT, 1);
        cb_pop_front(CB_Q, DEVICES);
    }

    cb_wait_front(CB_LAND_LR, RANK_TILES);
    reconfig_full_operand(CB_W, CB_LAND_LR);
    matmul_block_init(CB_LAND_LR, CB_W, 0, BRANCHES, 1, 1);
    tile_regs_acquire();
    for (uint32_t k = 0; k < RANK_TILES; ++k) {
        matmul_block(CB_LAND_LR, CB_W, k, DOWN_TILES + k * BRANCHES, 0, 0, BRANCHES, 1, 1);
    }
    sigmoid_tile_init();
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE, ITERS>(b);
    }
    pack_out(CB_GATE, BRANCHES);
    cb_pop_front(CB_LAND_LR, RANK_TILES);
    cb_pop_front(CB_W, WEIGHT_TILES);

    cb_wait_front(CB_GATE, BRANCHES);
    reconfig_full_operand(CB_GATE, CB_N);
    hifi4::mul_init(CB_GATE, CB_N);
    tile_regs_acquire();
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        hifi4::mul(CB_GATE, CB_N, b, b, 0);
    }
    pack_out(CB_H, 1);
    cb_pop_front(CB_GATE, BRANCHES);
    cb_pop_front(CB_N, BRANCHES);
}
