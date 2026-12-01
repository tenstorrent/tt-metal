// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Wormhole single-row sharded RMSNorm. The Blackhole kernel works on 1x32 row tiles through BH-only helpers
// (mul_reduce_scalar, add_rsqrt, rmsnorm bcast, pack_block); here the reader places this core's slice of the row
// in row 0 of zeroed 32x32 tiles (cb_xt) and every step uses the standard tile APIs:
//   1. local sum(x^2) = (x @ x^T)[0][0], accumulated over the core's tiles (matmul, fp32 DEST);
//   2. the hub's writer adds the cores' partials and takes rsqrt(sum / D + eps) in scalar fp32;
//   3. out = (x * scale) * gamma per tile: bcast-scalar multiply, then a dest-reuse multiply by gamma.
// With a residual, x + residual is formed first (step 0), stored back into x by the writer, and normed.
// The output tiles (row 0 meaningful, the rest zero) go to cb_out; the writer emits them in the output layout.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_xt_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gamma_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_local_stat_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gather_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scale_src_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_scale_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_out_id = get_compile_time_arg_val(6);
    constexpr uint32_t w_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t num_cores = get_compile_time_arg_val(8);
    constexpr uint32_t inv_d_bits = get_compile_time_arg_val(9);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(10);
    constexpr bool has_residual = get_compile_time_arg_val(11) != 0;
    constexpr uint32_t cb_rt_id = get_compile_time_arg_val(12);  // the residual in 32x32 tiles
    constexpr uint32_t cb_h_id = get_compile_time_arg_val(13);   // x + residual: what is normed
    constexpr uint32_t cb_hw_id = get_compile_time_arg_val(14);  // x + residual: stored back into x by the writer
    constexpr uint32_t src = has_residual ? cb_h_id : cb_xt_id;
    constexpr uint32_t kDstTiles = 4;  // fp32 DEST, half sync

    const bool is_hub = get_arg_val<uint32_t>(0) != 0;

    CircularBuffer cb_xt(cb_xt_id);
    CircularBuffer cb_gamma(cb_gamma_id);
    CircularBuffer cb_local_stat(cb_local_stat_id);
    CircularBuffer cb_gather(cb_gather_id);
    CircularBuffer cb_scale_src(cb_scale_src_id);
    CircularBuffer cb_scale(cb_scale_id);
    CircularBuffer cb_out(cb_out_id);

    compute_kernel_hw_startup(cb_xt_id, cb_xt_id, cb_local_stat_id);

    // 0. The fused residual add: h = x + residual, packed for the norm (cb_h) and for the writer (cb_hw).
    if constexpr (has_residual) {
        CircularBuffer cb_rt(cb_rt_id);
        CircularBuffer cb_h(cb_h_id);
        CircularBuffer cb_hw(cb_hw_id);
        cb_xt.wait_front(w_tiles);
        cb_rt.wait_front(w_tiles);
        cb_h.reserve_back(w_tiles);
        cb_hw.reserve_back(w_tiles);
        reconfig_full_operand(cb_xt_id, cb_rt_id);
        pack_reconfig_data_format<true>(cb_h_id);
        add_init(cb_xt_id, cb_rt_id);
        for (uint32_t t = 0; t < w_tiles; t += kDstTiles) {
            const uint32_t n = (w_tiles - t) < kDstTiles ? (w_tiles - t) : kDstTiles;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                add_tiles(cb_xt_id, cb_rt_id, t + k, t + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) {
                pack_tile<true>(k, cb_h_id, t + k);
            }
            for (uint32_t k = 0; k < n; ++k) {
                pack_tile<true>(k, cb_hw_id, t + k);
            }
            tile_regs_release();
        }
        cb_h.push_back(w_tiles);
        cb_hw.push_back(w_tiles);
        cb_rt.pop_front(w_tiles);
    }

    // 1. sum(x^2) over this core's slice: (x @ x^T)[0][0], x's other rows zero.
    CircularBuffer cb_src(src);
    cb_src.wait_front(w_tiles);
    cb_local_stat.reserve_back(1);
    reconfig_full_operand(src, src);
    pack_reconfig_data_format<true>(cb_local_stat_id);
    matmul_init(src, src, /*transpose=*/1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < w_tiles; ++t) {
        matmul_tiles(src, src, t, t, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_local_stat_id);
    tile_regs_release();
    cb_local_stat.push_back(1);

    // 2. The hub's writer sums the partials and multicasts rsqrt(sum / D + eps) into cb_scale[0][0].

    // 3. out = (x * scale[0][0]) * gamma, <= 4 tiles per DEST window.
    cb_scale.wait_front(1);
    cb_gamma.wait_front(w_tiles);
    cb_out.reserve_back(w_tiles);
    for (uint32_t t = 0; t < w_tiles; t += kDstTiles) {
        const uint32_t n = (w_tiles - t) < kDstTiles ? (w_tiles - t) : kDstTiles;
        reconfig_full_operand(src, cb_scale_id);
        pack_reconfig_data_format<true>(cb_out_id);
        mul_bcast_scalar_init(src, cb_scale_id);
        tile_regs_acquire();
        for (uint32_t k = 0; k < n; ++k) {
            mul_tiles_bcast_scalar(src, cb_scale_id, t + k, 0, k);
        }
        reconfig_full_operand_srcb(cb_scale_id, cb_gamma_id);
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gamma_id);
        for (uint32_t k = 0; k < n; ++k) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gamma_id, t + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < n; ++k) {
            pack_tile<true>(k, cb_out_id, t + k);
        }
        tile_regs_release();
    }
    cb_out.push_back(w_tiles);
    cb_scale.pop_front(1);
    cb_gamma.pop_front(w_tiles);
    cb_src.pop_front(w_tiles);
    if constexpr (has_residual) {
        cb_xt.pop_front(w_tiles);
    }
}
