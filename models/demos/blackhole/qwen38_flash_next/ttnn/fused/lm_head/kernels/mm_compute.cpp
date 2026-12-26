// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Worker compute of the fused LM head: one row tile (in0, k_tiles BF16 tiles, pushed kb at a time by the writer) times
// this core's weight column groups (in1, streamed group by group), FP32 accumulation in dest, nc output tiles a group.
// Compile-time args: 0 in0 cb, 1 in1 cb, 2 out cb, 3 k_tiles, 4 kb, 5 nc.  Runtime args: 0 groups.

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t c_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t c_in1 = get_compile_time_arg_val(1);
    constexpr uint32_t c_out = get_compile_time_arg_val(2);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t kb = get_compile_time_arg_val(4);
    constexpr uint32_t nc = get_compile_time_arg_val(5);
    static_assert(k_tiles % kb == 0 && nc <= 4, "whole K blocks; at most four fp32 dest tiles");
    const uint32_t groups = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(c_in0, c_in1, c_out);
    matmul_block_init(c_in0, c_in1, 0, 1, 1, 1);
    DataflowBuffer in0(c_in0);
    DataflowBuffer in1(c_in1);
    DataflowBuffer out(c_out);
    for (uint32_t g = 0; g < groups; ++g) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < k_tiles; k += kb) {
            if (g == 0) {
                in0.wait_front(k + kb);
            }
            in1.wait_front(kb * nc);
            for (uint32_t kk = 0; kk < kb; ++kk) {
                for (uint32_t j = 0; j < nc; ++j) {
                    matmul_block(c_in0, c_in1, k + kk, kk * nc + j, j, 0, 1, 1, 1);
                }
            }
            in1.pop_front(kb * nc);
        }
        tile_regs_commit();
        out.reserve_back(nc);
        tile_regs_wait();
        for (uint32_t j = 0; j < nc; ++j) {
            pack_tile(j, c_out);
        }
        tile_regs_release();
        out.push_back(nc);
    }
    if (groups != 0) {
        in0.pop_front(k_tiles);
    }
}
