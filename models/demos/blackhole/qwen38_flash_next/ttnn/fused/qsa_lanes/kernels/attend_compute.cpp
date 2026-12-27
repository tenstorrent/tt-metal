// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes attention, compute (fp32 dest): the part and merge roles of attend.h.
// Compile-time args: 0 score scale (fp32 bits).  Runtime args: 0 p.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"
#include "attend.h"
#if defined(ATTEND_STAGE)
#include "../../gdn_rows_solve/kernels/out_column.h"
#endif

constexpr uint32_t scale_bits = get_compile_time_arg_val(0);

ALWI void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

// The 32 KV rows at the front of CB_KVROWS as tiles: a row's V half to CB_V, which keeps every chunk's, its K half to
// CB_K.
ALWI void tilize_chunk() {
    cb_reserve_back(CB_V, V_TILES);
    cb_reserve_back(CB_K, V_TILES);
    reconfig_data_format_srca(CB_KVROWS);
    pack_reconfig_data_format(CB_V);
    tilize_init(CB_KVROWS, ROW_TILES, CB_V);
    UNPACK((llk_unpack_tilize_block(CB_KVROWS, ROW_TILES, 0)));
    for (uint32_t t = 0; t < ROW_TILES; ++t) {  // tilize_block, to two buffers of one format
        MATH((llk_math_wait_for_dest_available()));
        PACK((llk_packer_wait_for_math_done()));
        MATH((tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>()));
        MATH((tile_regs_return<DstClient::MATH, DstClient::UNPACK>()));
        MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
            0, CB_KVROWS)));
        PACK((llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(0, t < V_TILES ? CB_V : CB_K, t % V_TILES)));
        MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
        PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
    }
    tilize_uninit(CB_KVROWS, CB_V);
    cb_push_back(CB_V, V_TILES);
    cb_push_back(CB_K, V_TILES);
}

void part(uint32_t chunks) {
    cb_wait_front(CB_QROWS, V_TILES);
    cb_reserve_back(CB_Q, V_TILES);
    tilize_init(CB_QROWS, V_TILES, CB_Q);
    tilize_block(CB_QROWS, V_TILES, CB_Q);
    tilize_uninit(CB_QROWS, CB_Q);
    cb_push_back(CB_Q, V_TILES);
    cb_pop_front(CB_QROWS, V_TILES);
    cb_wait_front(CB_Q, V_TILES);

    for (uint32_t c = 0; c < chunks; ++c) {
        cb_wait_front(CB_KVROWS, ROW_TILES);
        tilize_chunk();
        cb_pop_front(CB_KVROWS, ROW_TILES);
        cb_wait_front(CB_K, V_TILES);
        cb_wait_front(CB_MASK, c + 1);

        // S = (Q K^T + mask) / 16, fp32 for P and bf16 for the maxima
        tile_regs_acquire();
        reconfig_data_format(CB_K, CB_Q);
        matmul_init(CB_Q, CB_K, 1);
        for (uint32_t k = 0; k < V_TILES; ++k) {
            matmul_tiles(CB_Q, CB_K, k, k, 0);
        }
        load(CB_MASK, c, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale_bits);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_S, 1);
        cb_reserve_back(CB_SM, 1);
        pack_reconfig_data_format(CB_S);
        pack_tile(0, CB_S);
        pack_reconfig_data_format(CB_SM);
        pack_tile(0, CB_SM);
        tile_regs_release();
        cb_push_back(CB_S, 1);
        cb_push_back(CB_SM, 1);
        cb_pop_front(CB_K, V_TILES);
    }

    cb_wait_front(CB_SM, chunks);
    cb_wait_front(CB_SCALER, 1);
    reconfig_data_format(CB_SM, CB_SCALER);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SM, CB_SCALER, CB_MAX);
    pack_reconfig_data_format(CB_MAX);
    tile_regs_acquire();
    for (uint32_t c = 0; c < chunks; ++c) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SM, CB_SCALER, c, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_MAX, 1);
    pack_tile(0, CB_MAX);
    cb_push_back(CB_MAX, 1);
    tile_regs_release();
    reduce_uninit();
    cb_pop_front(CB_SM, chunks);

    cb_wait_front(CB_MSTAR, 1);
    cb_reserve_back(CB_P, chunks);
    pack_reconfig_data_format(CB_P);
    for (uint32_t c = 0; c < chunks; ++c) {
        tile_regs_acquire();
        load(CB_S, c, 0);
        load(CB_MSTAR, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        exp_tile_init();
        exp_tile<false, false, ckernel::InputClamping::ClampToNegative, 8>(0, VectorMode::RC);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_P);
        tile_regs_release();
    }
    cb_push_back(CB_P, chunks);

    cb_wait_front(CB_P, chunks);
    cb_wait_front(CB_V, chunks * V_TILES);
    cb_wait_front(CB_ONES, 1);
    cb_reserve_back(CB_O, O_TILES);
    pack_reconfig_data_format(CB_O);
    reconfig_data_format(CB_V, CB_P);
    matmul_init(CB_P, CB_V, 0);
    for (uint32_t t = 0; t < O_TILES; ++t) {
        if (t == V_TILES) {
            matmul_init(CB_ONES, CB_P, 1);  // the row sums as a row
        }
        tile_regs_acquire();
        for (uint32_t c = 0; c < chunks; ++c) {
            if (t < V_TILES) {
                matmul_tiles(CB_P, CB_V, c, c * V_TILES + t, 0);
            } else {
                matmul_tiles(CB_ONES, CB_P, 0, c, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_O);
        tile_regs_release();
    }
    cb_push_back(CB_O, O_TILES);
}

// DST[dst] = sum of the landed tiles of the live parts
ALWI void sum_landed(uint32_t live, uint32_t dst) {
    uint32_t p = 0;
    if (live & 1) {
        copy_init(CB_LAND);
        copy_tile(CB_LAND, 0, dst);
        p = 1;
    }
    add_init(CB_LAND, CB_LAND, true);
    for (; p < live; p += 2) {
        add_tiles(CB_LAND, CB_LAND, p, p + 1, dst);
    }
}

void merge(uint32_t live, uint32_t parts) {
    cb_wait_front(CB_LAND, 1);
    cb_wait_front(CB_ONES, 1);
    cb_wait_front(CB_GATE, 1);
    reconfig_data_format(CB_LAND, CB_LAND);
    tile_regs_acquire();
    sum_landed(live, 0);
    reconfig_data_format(CB_LAND, CB_ONES);
    matmul_init(CB_ONES, CB_LAND);
    for (uint32_t t = 0; t < (live + 31) / 32; ++t) {  // a part's row sums are a row
        matmul_tiles(CB_ONES, CB_LAND, 0, parts + t, 1);
    }
    transpose_dest_init<true>();
    transpose_dest<true>(1);
    div_binary_tile_init();
    div_binary_tile(0, 1, 0);
    copy_init(CB_GATE);
    copy_tile(CB_GATE, 0, 1);
    sigmoid_tile_init();
    sigmoid_tile(1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_OUT, 1);
    pack_reconfig_data_format(CB_OUT);
    pack_tile(0, CB_OUT);
    cb_push_back(CB_OUT, 1);
    tile_regs_release();
}

void kernel_main() {
    const uint32_t p = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_QROWS, CB_QROWS, CB_Q);
    cb_wait_front(CB_FLAGC, 1);
    const uint32_t chunks = read_tile_value(CB_FLAGC, 0, 0), live = read_tile_value(CB_FLAGC, 0, 1);
    if (chunks != 0) {
        part(chunks);
    }
    if (p < MERGES) {
        merge(live, read_tile_value(CB_FLAGC, 0, 3));
    }
#if defined(ATTEND_STAGE)
    if (get_arg_val<uint32_t>(1) != 0) {
        out_column::multiply();
    }
#endif
}
