// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 SFPU row reduce kernel for the llk2::vec_reduce tests (pattern "eltwise", 1 input): each tile of in0
// copied into Dest, sfpu_reduce<POOL, FORMAT, REDUCE_ROW> on it (each row into its column 0), then the whole tile
// packed. Its 2.0 twin is vec_reduce_llk2.cpp. As SDPA's reduce_max_row_fp32 and the softmax reduce helper call it:
// sfpu_reduce_init<POOL, FORMAT>() before, one tile per call (ct_dim = rt_dim = 1).
// Defines: REDUCE_SUM (else MAX); REDUCE_FP16B: format Float16_b (else Float32; 16-bit Dest needs Float16_b, since
// 1.0 picks FP32 loads for Float32 in either Dest mode); REDUCE_INIT_PER_TILE: the init before every tile (SDPA).
// Runtime args: [num_blocks, block]; CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

namespace {

#ifdef REDUCE_SUM
constexpr PoolType pool = PoolType::SUM;
#else
constexpr PoolType pool = PoolType::MAX;
#endif
#ifdef REDUCE_FP16B
constexpr DataFormat fmt = DataFormat::Float16_b;
#else
constexpr DataFormat fmt = DataFormat::Float32;
#endif

}  // namespace

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
        copy_init(cb_in);
        for (uint32_t i = 0; i < block; ++i) {
            copy_tile(cb_in, i, i);
        }
#ifndef REDUCE_INIT_PER_TILE
        sfpu_reduce_init<pool, fmt>();
#endif
        for (uint32_t i = 0; i < block; ++i) {
#ifdef REDUCE_INIT_PER_TILE
            sfpu_reduce_init<pool, fmt>();
#endif
            sfpu_reduce<pool, fmt, ReduceDim::REDUCE_ROW>(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile<true>(i, cb_out, i);
        }
        tile_regs_release();
        out.push_back(block);
        in0.pop_front(block);
    }
}
