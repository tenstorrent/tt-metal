// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/debug/kernel_profiler.hpp"

// route_decode, a column's reducer: the sum of the column's num_parts 1x32 partials (cb_parts, in part order) is its
// 32 experts' gate logits; score = sqrt(softplus(sum)) and ranking = score + bias, packed as bf16 [score, ranking]
// into cb_out -- the persistent MoE router's math (compute/router_reduce.cpp), in fp32 DEST.
//
// Compile-time args: 0: cb_parts   1: num_parts   2: cb_bias (the bias row as num_cols 1x32 tiles)   3: cb_out
//   4: num_cols
// Runtime args: 0: col (the bias tile of this column)

namespace {
constexpr uint32_t kOneBits = 0x3f800000u;        // softplus beta and 1/beta: 1.0f
constexpr uint32_t kThresholdBits = 0x41a00000u;  // 20.0f, ttnn.softplus's default threshold
constexpr int kTinyTileIterations = 2;            // a 1x32 tile's rows of a face
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_parts = get_compile_time_arg_val(0);
    constexpr uint32_t num_parts = get_compile_time_arg_val(1);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t num_cols = get_compile_time_arg_val(4);
    const uint32_t col = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_parts, cb_bias, cb_out);
    cb_reserve_back(cb_out, 2);
    cb_wait_front(cb_bias, num_cols);
    cb_wait_front(cb_parts, num_parts);
    DeviceZoneScopedN("ROUTE_REDUCE");
    tile_regs_acquire();
    copy_init(cb_parts);
    copy_tile(cb_parts, 0, 0);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_parts);
    for (uint32_t p = 1; p < num_parts; ++p) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_parts, p, 0);
    }
    copy_init(cb_bias);
    copy_tile(cb_bias, col, 1);
    softplus_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_softplus,
        (APPROX, DST_ACCUM_MODE, kTinyTileIterations),
        0,
        VectorMode::R,
        kOneBits,
        kOneBits,
        kThresholdBits));
    sqrt_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sqrt,
        (APPROX, kTinyTileIterations, DST_ACCUM_MODE, false),
        0,
        VectorMode::R));
    add_binary_tile_init();
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (APPROX, ckernel::BinaryOp::ADD, kTinyTileIterations, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
        0,
        1,
        1,
        VectorMode::R)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    pack_tile(1, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 2);
    cb_pop_front(cb_bias, num_cols);
    cb_pop_front(cb_parts, num_parts);
}
