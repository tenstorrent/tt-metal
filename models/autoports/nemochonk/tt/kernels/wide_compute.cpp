// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#ifdef NEMO_FUSED_MIX
#include "b1_mix.hpp"
#else
#include "../terminal/readout.hpp"
#endif
#ifdef NEMO_FFN_TP
#include "ffn_tp.hpp"
#endif
#ifdef NEMO_ROUTED_TP
#include "routed_tp.hpp"
#endif
#ifdef NEMO_ROUTED_RMS
#include "routed_rms.hpp"
#endif
#if defined(NEMO_RETAIN) && NEMO_RETAIN == 7
#ifdef MOE
#error "MoE uses a separate expansion in the residual update"
#endif
#include "sum_gains.hpp"
#define NEMO_RESIDUAL_DST
#elif defined(NEMO_RETAIN) && NEMO_RETAIN == 2
#include "api/compute/copy_dest_values.h"
#define NEMO_RESIDUAL_DST
#endif

#if defined(MOE) && defined(NEMO_RETAIN) && (NEMO_RETAIN == 3 || NEMO_RETAIN == 5)
#define NEMO_EARLY_REDUCTION
#ifdef NEMO_FFN_TP
template <uint32_t tile>
ALWI void shared_sum() {
    copy_tile(4, tile, tile);
    for (uint32_t rank = 1; rank < 4; ++rank) {
        copy_tile(4, rank * 4 + tile, 2 + rank);
    }
    ffn_tp::reduce<tile, 3>();
}
#endif
#endif

#if defined(NEMO_RETAIN) && NEMO_RETAIN == 6
#include "four_sum.hpp"
#endif

#if defined(NEMO_RETAIN) && NEMO_RETAIN >= 4
#define NEMO_RESIDUAL_GAINS
#include "residual_gains.hpp"
#endif

void kernel_main() {
    constexpr uint32_t cb_res = 3, cb_recv = 4, cb_gamma = 5, cb_scaler = 6;
    constexpr uint32_t tiles = 3, slots = 4;
    [[maybe_unused]] constexpr uint32_t eps = 0x3727c5ac;
#ifdef NEMO_FUSED_MIX
    mix_b1_input<true>();
#else
    normalize_residual<1, true>();
#endif
#if defined(NEMO_EXPERT_GAINS)
#if !defined(MOE) || NEMO_RETAIN != 5 || defined(NEMO_FFN_TP) || !defined(NEMO_FP32_IN) || !defined(NEMO_FP32_OUT)
#error "Parallel expert residuals require FP32 streams, BF16 shared rank outputs and mode 5"
#endif
#elif defined(NEMO_RETAIN)
    // These products depend only on the incoming residual. Prepare all
    // three retained streams while the projection workers are active.
    constexpr uint32_t retained = 18;
    compute_kernel_hw_startup(cb_res, cb_res, retained);
    cb_reserve_back(retained, 9);
    for (uint32_t j = 0; j < 3; ++j) {
        tile_regs_acquire();
        copy_init(cb_res);
        for (uint32_t t = 0; t < tiles; ++t) {
            copy_tile(cb_res, j * tiles + t, t);
        }
        binop_with_scalar_tile_init();
        for (uint32_t t = 0; t < tiles; ++t) {
            mul_unary_tile(t, get_arg_val<uint32_t>(3 + j));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < tiles; ++t) {
            pack_tile(t, retained);
        }
        tile_regs_release();
    }
    cb_push_back(retained, 9);
    cb_wait_front(retained, 9);
#else
    constexpr uint32_t retained = cb_res;
#endif
#ifdef MOE
    constexpr uint32_t stride = 4;
    cb_wait_front(cb_recv, slots * stride);
    // Each rank contributes a zero-padded 768-vector in its final page.
    compute_kernel_hw_startup(cb_recv, cb_recv, 17);
    tile_regs_acquire();
    copy_init(cb_recv);
    for (uint32_t r = 0; r < 4; ++r) {
        copy_tile(cb_recv, 4 * r + 3, r);
    }
#ifdef NEMO_ROUTED_TP
    routed_tp::reduce();
#else
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
#endif
#ifdef NEMO_ROUTED_RMS
    cb_wait_front(16, 1);
    normalize_routed_sum();
    tile_regs_commit();
    cb_reserve_back(15, 1);
    tile_regs_wait();
    pack_reconfig_data_format(15);
    pack_tile(0, 15);
    tile_regs_release();
    cb_push_back(15, 1);
    cb_pop_front(16, 1);
#else
    tile_regs_commit();
    cb_reserve_back(17, 1);
    tile_regs_wait();
    pack_reconfig_data_format(17);
    pack_tile(0, 17);
    tile_regs_release();
    cb_push_back(17, 1);
    cb_wait_front(17, 1);
#ifdef NEMO_ROUTED_TP
    reconfig_data_format(17, 17);
#endif
    tile_regs_acquire();
    mul_init(17, 17);
    mul_tiles(17, 17, 0, 0, 0);
    tile_regs_commit();
    cb_reserve_back(8, 1);
    tile_regs_wait();
    pack_reconfig_data_format(8);
    pack_tile(0, 8);
    tile_regs_release();
    cb_push_back(8, 1);
    cb_wait_front(8, 1);
    compute_kernel_hw_startup(8, 6, 9);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(8, 6, 9);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(8, 6, 0, 0, 0);
    reduce_uninit(8);
    binop_with_scalar_tile_init();
    scalar_op<MUL_UNARY>(0, 0x3aaaaaab);
    scalar_op<ADD_UNARY>(0, eps);
    rsqrt_tile_init();
    rsqrt_scalar(0);
    tile_regs_commit();
    cb_reserve_back(9, 1);
    tile_regs_wait();
    pack_tile(0, 9);
    tile_regs_release();
    cb_push_back(9, 1);
    cb_pop_front(8, 1);
    cb_wait_front(9, 1);
    cb_wait_front(16, 1);
    compute_kernel_hw_startup(17, 9, 15);
    tile_regs_acquire();
    mul_bcast_scalar_init(17, 9);
    mul_tiles_bcast_scalar(17, 9, 0, 0, 0);
#ifdef NEMO_ROUTED_TP
    reconfig_data_format_srca(16);
#endif
    copy_init(16);
    copy_tile(16, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    cb_reserve_back(15, 1);
    tile_regs_wait();
    pack_reconfig_data_format(15);
    pack_tile(0, 15);
    tile_regs_release();
    cb_push_back(15, 1);
    cb_pop_front(9, 1);
    cb_pop_front(16, 1);
    cb_pop_front(17, 1);
#endif
#ifdef NEMO_EXPERT_GAINS
    cb_pop_front(cb_scaler, 1);
    cb_pop_front(cb_res, 9);
    cb_pop_front(cb_recv, 16);
#elif !defined(NEMO_EARLY_REDUCTION)
    cb_wait_front(14, 3);
#endif
#else
    constexpr uint32_t stride = tiles;
    cb_wait_front(cb_recv, slots * stride);
#endif
#ifndef NEMO_EXPERT_GAINS
    cb_pop_front(cb_scaler, 1);
    compute_kernel_hw_startup(cb_recv, cb_res, 13);
    cb_reserve_back(12, 9);
    cb_reserve_back(13, tiles);
#ifndef NEMO_RESIDUAL_DST
#ifdef NEMO_ACCUM_UPDATE
    // CB11 held y during normalization. Retain the full TP sum there
    // for the three writes. CB13 remains the BF16 diagnostic view.
    constexpr uint32_t update = 11;
    cb_reserve_back(update, tiles);
#else
    constexpr uint32_t update = 13;
#endif
#endif
#ifdef NEMO_EARLY_REDUCTION
    // The four shared results are available while the routed expansion
    // is still running. Keep the original addition tree for each tile.
    tile_regs_acquire();
    copy_init(cb_recv);
#ifdef NEMO_FFN_TP
    shared_sum<0>();
    shared_sum<1>();
    shared_sum<2>();
#else
#pragma GCC unroll 3
    for (uint32_t t = 0; t < tiles; ++t) {
        copy_tile(cb_recv, t, t);
        for (uint32_t r = 1; r < slots; ++r) {
            copy_tile(cb_recv, r * stride + t, 2 + r);
        }
        add_binary_tile_init();
        add_binary_tile(t, 3, t);
        add_binary_tile(4, 5, 4);
        add_binary_tile(t, 4, t);
    }
#endif
    cb_wait_front(14, 3);
    copy_init(14);
    for (uint32_t t = 0; t < tiles; ++t) {
        copy_tile(14, t, 3 + t);
    }
    add_binary_tile_init();
    for (uint32_t t = 0; t < tiles; ++t) {
        add_binary_tile(t, 3 + t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < tiles; ++t) {
        pack_tile(t, 13);
    }
#ifdef NEMO_ACCUM_UPDATE
    pack_reconfig_data_format(update);
    for (uint32_t t = 0; t < tiles; ++t) {
        pack_tile(t, update);
    }
    pack_reconfig_data_format(13);
#endif
    tile_regs_release();
#else
    for (uint32_t t = 0; t < tiles; ++t) {
        tile_regs_acquire();
#ifdef NEMO_RESIDUAL_DST
        reconfig_data_format_srca(cb_recv);
#endif
        copy_init(cb_recv);
        for (uint32_t r = 0; r < slots; ++r) {
            copy_tile(cb_recv, r * stride + t, r);
        }
#if defined(NEMO_RETAIN) && NEMO_RETAIN == 7
        reconfig_data_format_srca(retained);
        copy_init(retained);
        for (uint32_t j = 0; j < 3; ++j) {
            copy_tile(retained, j * tiles + t, 4 + j);
        }
        sum_gains();
#elif defined(NEMO_FFN_TP)
        ffn_tp::reduce();
#elif defined(NEMO_RETAIN) && NEMO_RETAIN == 6
        four_sum();
#else
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
#endif
#ifdef MOE
        copy_init(14);
        copy_tile(14, t, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
#endif
#if defined(NEMO_RETAIN) && NEMO_RETAIN == 2
        // DST0 keeps the unscaled diagnostic sum. Three independent copies
        // get the original gain multiplies and retain-first additions.
        copy_dest_values_init();
        for (uint32_t j = 0; j < 3; ++j) {
            copy_dest_values<DataFormat::Float32>(0, 1 + j);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < 3; ++j) {
            mul_unary_tile(1 + j, get_arg_val<uint32_t>(6 + j));
        }
        reconfig_data_format_srca(retained);
        copy_init(retained);
        for (uint32_t j = 0; j < 3; ++j) {
            copy_tile(retained, j * tiles + t, 4 + j);
        }
        add_binary_tile_init();
        for (uint32_t j = 0; j < 3; ++j) {
            add_binary_tile(4 + j, 1 + j, 4 + j);
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 13);
#ifdef NEMO_RESIDUAL_DST
        pack_reconfig_data_format(12);
        for (uint32_t j = 0; j < 3; ++j) {
            pack_tile<true>(4 + j, 12, j * tiles + t);
        }
        pack_reconfig_data_format(13);
#elif defined(NEMO_ACCUM_UPDATE)
        pack_reconfig_data_format(update);
        pack_tile(0, update);
        pack_reconfig_data_format(13);
#endif
        tile_regs_release();
    }
#endif
    cb_push_back(13, tiles);
    cb_wait_front(13, tiles);
#ifndef NEMO_RESIDUAL_DST
#ifdef NEMO_ACCUM_UPDATE
    cb_push_back(update, tiles);
    cb_wait_front(update, tiles);
#endif
#ifdef NEMO_FP32_OUT
    pack_reconfig_data_format(12);
#endif
#ifdef NEMO_RESIDUAL_GAINS
    for (uint32_t t = 0; t < tiles; ++t) {
        tile_regs_acquire();
        reconfig_data_format_srca(retained);
        copy_init(retained);
        for (uint32_t j = 0; j < 3; ++j) {
            copy_tile(retained, j * tiles + t, j);
        }
        reconfig_data_format_srca(update);
        copy_init(update);
        copy_tile(update, t, 3);
        add_residual_gains();
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 3; ++j) {
            pack_tile<true>(j, 12, j * tiles + t);
        }
        tile_regs_release();
    }
#else
    for (uint32_t j = 0; j < 3; ++j) {
        tile_regs_acquire();
#if defined(NEMO_FP32_IN) || defined(NEMO_ACCUM_UPDATE)
        reconfig_data_format_srca(retained);
#endif
        copy_init(retained);
        for (uint32_t t = 0; t < tiles; ++t) {
            copy_tile(retained, j * tiles + t, t);
        }
#ifndef NEMO_RETAIN
        binop_with_scalar_tile_init();
        for (uint32_t t = 0; t < tiles; ++t) {
            mul_unary_tile(t, get_arg_val<uint32_t>(3 + j));
        }
#endif
        for (uint32_t t = 0; t < tiles; ++t) {
#if defined(NEMO_FP32_IN) || defined(NEMO_ACCUM_UPDATE)
            if (t == 0) {
                reconfig_data_format_srca(update);
            }
#endif
            copy_init(update);
            copy_tile(update, t, 3);
            binop_with_scalar_tile_init();
            mul_unary_tile(3, get_arg_val<uint32_t>(6 + j));
            add_binary_tile_init();
            add_binary_tile(t, 3, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < tiles; ++t) {
            pack_tile(t, 12);
        }
        tile_regs_release();
    }
#endif
#endif
    cb_push_back(12, 9);
    cb_pop_front(13, tiles);
#if defined(NEMO_ACCUM_UPDATE) && !defined(NEMO_RESIDUAL_DST)
    cb_pop_front(update, tiles);
#endif
#ifdef NEMO_RETAIN
    cb_pop_front(retained, 9);
#endif
    cb_pop_front(cb_res, 9);
    cb_pop_front(cb_recv, slots * stride);
#ifdef MOE
    cb_pop_front(14, 3);
#endif
#endif
}
