// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV4.1 router matmul, compute.  part = sum_j x_j @ w_j over the core's K slice (bf16 operands, HiFi4, fp32 dest: the
// same accumulation as the ttnn matmul); the reducer core (R == 1) then sums the S partials (fp32 SFPU adds, fixed
// order), score = sqrt(softplus(logits)) and rank = score + bias, all fp32 in DST and packed as fp32 (same ops as the
// ttnn.add(activations) / ttnn.add chain of the fp32 router).

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

// the same SFPU functions as softplus_tile / sqrt_tile / add_binary_tile, but over faces 0 and 1 only (rows 0..15: T <=
// 16)
template <bool HALF>
ALWI void softplus_tile_h(uint32_t idst, uint32_t beta, uint32_t beta_rcp, uint32_t thr) {
    if constexpr (HALF) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_softplus,
            (APPROX, DST_ACCUM_MODE),
            idst,
            VectorMode::R,
            beta,
            beta_rcp,
            thr));
    } else {
        softplus_tile(idst, beta, beta_rcp, thr);
    }
}
template <bool HALF>
ALWI void sqrt_tile_h(uint32_t idst) {
    if constexpr (HALF) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sqrt,
            (APPROX, 8 /*ITERATIONS*/, DST_ACCUM_MODE, false),
            idst,
            VectorMode::R));
    } else {
        sqrt_tile(idst);
    }
}
template <bool HALF>
ALWI void add_binary_tile_h(uint32_t i0, uint32_t i1, uint32_t o) {
    if constexpr (HALF) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::ADD, 8 /* ITERATIONS */, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
            i0,
            i1,
            o,
            VectorMode::R)));
    } else {
        add_binary_tile(i0, i1, o);
    }
}

#ifdef CHAIN
constexpr bool CHAINED = true;
#else
constexpr bool CHAINED = false;
#endif

void kernel_main() {
    DeviceZoneScopedN("RC_ALL");
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_part = get_compile_time_arg_val(2);
    constexpr uint32_t cb_red = get_compile_time_arg_val(3);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(4);
    constexpr uint32_t cb_rank = get_compile_time_arg_val(5);
    constexpr uint32_t cb_score = get_compile_time_arg_val(6);
    constexpr uint32_t KS = get_compile_time_arg_val(7);
    constexpr uint32_t B = get_compile_time_arg_val(8);
    constexpr uint32_t S = get_compile_time_arg_val(9);
    constexpr uint32_t BETA = get_compile_time_arg_val(10);
    constexpr uint32_t BETA_RCP = get_compile_time_arg_val(11);
    constexpr uint32_t THRESH = get_compile_time_arg_val(12);
    constexpr bool HALF = get_compile_time_arg_val(13) != 0;  // T <= 16: SFPU over rows 0..15 only
    const uint32_t reducer = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_x, cb_w, cb_part);
    CircularBuffer x(cb_x), w(cb_w), part(cb_part), red(cb_red), bias(cb_bias), rank(cb_rank), score(cb_score);

    tile_regs_acquire();
#ifdef CHAIN
    // chained split-K: every core but the one of slice 0 (s = S - 1) starts from the running fp32 sum of the slices
    // before its own (cb_red unpacks to dest in fp32: exact) and keeps accumulating, so the fp32 adds run in the order
    // of one core over all of K (S = 1: bit-exact to the 4-op chain)
    if (get_arg_val<uint32_t>(1) != S - 1) {
        red.wait_front(1);
        reconfig_data_format_srca(cb_x, cb_red);
        copy_init(cb_red);
        copy_tile(cb_red, 0, 0);
        red.pop_front(1);
    }
#endif
#ifdef RWBFP8
    // the matmul unpacks in1 (the weights) to srcA and in0 (x) to srcB: with bfp8 weights the two formats differ
    reconfig_data_format(cb_w, cb_x);
#else
    reconfig_data_format(cb_x, cb_w);
#endif
    matmul_init(cb_x, cb_w);
    for (uint32_t b = 0; b < KS / B; ++b) {
        x.wait_front((b + 1) * B);
        w.wait_front((b + 1) * B);
        for (uint32_t j = b * B; j < (b + 1) * B; ++j) {
            matmul_tiles(cb_x, cb_w, j, j, 0);
        }
    }
    tile_regs_commit();
    {
        DeviceZoneScopedN("RC_mmdone");
    }
    tile_regs_wait();
    part.reserve_back(1);
    pack_tile(0, cb_part);
    part.push_back(1);
    tile_regs_release();
    x.pop_front(KS);
    w.pop_front(KS);

    if (reducer) {
        part.wait_front(1);
        bias.wait_front(1);
        constexpr bool SUM_PARTS = S > 1 && !CHAINED;
        if constexpr (SUM_PARTS) {
            red.wait_front(S - 1);
        }
        reconfig_data_format_srca(cb_w, cb_part);
        copy_init(cb_part);
        tile_regs_acquire();
        copy_tile(cb_part, 0, 0);
        if constexpr (SUM_PARTS) {
            copy_init(cb_red);
            for (uint32_t q = 0; q < S - 1; ++q) {
                copy_tile(cb_red, q, 1);
                add_binary_tile_init();
                add_binary_tile_h<HALF>(0, 1, 0);
            }
        }
        softplus_tile_init();
        softplus_tile_h<HALF>(0, BETA, BETA_RCP, THRESH);
        sqrt_tile_init();
        sqrt_tile_h<HALF>(0);
        copy_init(cb_bias);
        copy_tile(cb_bias, 0, 1);
        add_binary_tile_init();
        add_binary_tile_h<HALF>(0, 1, 2);
        tile_regs_commit();
        tile_regs_wait();
        score.reserve_back(1);
        rank.reserve_back(1);
        pack_tile(0, cb_score);
        pack_tile(2, cb_rank);
        score.push_back(1);
        rank.push_back(1);
        tile_regs_release();
        part.pop_front(1);
        bias.pop_front(1);
        if constexpr (SUM_PARTS) {
            red.pop_front(S - 1);
        }
    }
}
