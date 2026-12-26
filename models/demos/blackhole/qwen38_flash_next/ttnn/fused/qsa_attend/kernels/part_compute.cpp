// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend part compute (fp32 dest): tilize the query and KV rows; per chunk S = Q x [V | K]^T over all 512 columns
// (the query's V half is zero, so this is Q . K) plus the mask, times the scale, packed fp32; then P = exp(S - m*) on
// the SFPU in fp32, packed bf16; then O_j = sum over chunks P x V_j (j < 8) and the row sums P x ones, packed fp32.
// Compile-time args: 0 chunks, 1 score scale (fp32 bits), 2 row SFPU.  CBs: qsa_attend.h.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "qsa_attend.h"

using namespace qsa_attend;

constexpr uint32_t chunks = get_compile_time_arg_val(0);
constexpr uint32_t scale_bits = get_compile_time_arg_val(1);  // fp32 bits of head_dim^-0.5
// P's SFPU ops on tile rows 0-7 only (faces 0-1, 4 iterations of 4 rows x 8 columns): rows 0-5 are the heads
constexpr bool row_sfpu = get_compile_time_arg_val(2) == 1;
constexpr int sfpu_iter = row_sfpu ? 4 : 8;
constexpr VectorMode sfpu_vm = row_sfpu ? VectorMode::R : VectorMode::RC;

void kernel_main() {
    compute_kernel_hw_startup(CB_QROWS, CB_QROWS, CB_Q);
    cb_wait_front(CB_FLAG, 1);
    if (read_tile_value(CB_FLAG, 0, 0) == 0) {
        return;  // an empty part: no entry of the selection is valid
    }

    // tilize: the query block, then each chunk's KV block
    cb_wait_front(CB_QROWS, ROW_TILES);
    cb_reserve_back(CB_Q, ROW_TILES);
    tilize_init(CB_QROWS, ROW_TILES, CB_Q);
    tilize_block(CB_QROWS, ROW_TILES, CB_Q);
    cb_push_back(CB_Q, ROW_TILES);
    cb_pop_front(CB_QROWS, ROW_TILES);
    cb_wait_front(CB_KVROWS, chunks * ROW_TILES);
    cb_reserve_back(CB_KVT, chunks * ROW_TILES);
    for (uint32_t c = 0; c < chunks; ++c) {
        tilize_block(CB_KVROWS, ROW_TILES, CB_KVT, c * ROW_TILES, c * ROW_TILES);
    }
    tilize_uninit(CB_KVROWS, CB_KVT);
    cb_push_back(CB_KVT, chunks * ROW_TILES);
    cb_pop_front(CB_KVROWS, chunks * ROW_TILES);

    // scores + mask
    cb_wait_front(CB_Q, ROW_TILES);
    cb_wait_front(CB_KVT, chunks * ROW_TILES);
    cb_wait_front(CB_MASK, chunks);
    cb_reserve_back(CB_S, chunks);
    cb_reserve_back(CB_SM, chunks);
    pack_reconfig_data_format(CB_S);
    for (uint32_t c = 0; c < chunks; ++c) {
        tile_regs_acquire();
        reconfig_data_format(CB_KVT, CB_Q);
        matmul_init(CB_Q, CB_KVT, 1);
        for (uint32_t j = 0; j < ROW_TILES; ++j) {
            matmul_tiles(CB_Q, CB_KVT, j, c * ROW_TILES + j, 0);
        }
        reconfig_data_format_srca(CB_MASK);
        copy_init(CB_MASK);
        copy_tile(CB_MASK, c, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale_bits);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_S);
        pack_tile(0, CB_SM);
        tile_regs_release();
    }
    cb_push_back(CB_S, chunks);
    cb_push_back(CB_SM, chunks);
    cb_pop_front(CB_MASK, chunks);
    cb_pop_front(CB_Q, ROW_TILES);

    // P = exp(S - m*) (the writer takes the row maxima from its own copy, CB_SM)
    cb_wait_front(CB_S, chunks);
    cb_wait_front(CB_MSTAR, 1);
    cb_reserve_back(CB_P, chunks);
    pack_reconfig_data_format(CB_P);
    for (uint32_t c = 0; c < chunks; ++c) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S);
        copy_init(CB_S);
        copy_tile(CB_S, c, 0);
        reconfig_data_format_srca(CB_MSTAR);
        copy_init(CB_MSTAR);
        copy_tile(CB_MSTAR, 0, 1);
        sub_binary_tile_init();
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::SUB, sfpu_iter, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
            0,
            1,
            0,
            sfpu_vm)));
        exp_tile_init();
        exp_tile<false, false, ckernel::InputClamping::ClampToNegative, sfpu_iter>(0, sfpu_vm);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_P);
        tile_regs_release();
    }
    cb_push_back(CB_P, chunks);
    cb_pop_front(CB_S, chunks);
    cb_pop_front(CB_MSTAR, 1);

    // O_j = P x V_j, then the row sums P x ones
    cb_wait_front(CB_P, chunks);
    cb_wait_front(CB_ONES, 1);
    cb_reserve_back(CB_O, O_TILES);
    pack_reconfig_data_format(CB_O);
    for (uint32_t j = 0; j < O_TILES; ++j) {
        const uint32_t src = j < V_TILES ? CB_KVT : CB_ONES;
        tile_regs_acquire();
        reconfig_data_format(src, CB_P);
        matmul_init(CB_P, src, 0);
        for (uint32_t c = 0; c < chunks; ++c) {
            matmul_tiles(CB_P, src, c, j < V_TILES ? c * ROW_TILES + j : 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_O);
        tile_regs_release();
    }
    cb_push_back(CB_O, O_TILES);
    cb_pop_front(CB_P, chunks);
    cb_pop_front(CB_ONES, 1);
    cb_pop_front(CB_KVT, chunks * ROW_TILES);
}
