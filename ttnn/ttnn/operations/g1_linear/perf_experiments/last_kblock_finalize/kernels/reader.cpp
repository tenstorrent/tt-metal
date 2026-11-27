// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// perf_experiments/last_kblock_finalize reader: operands are pre-resident (the CBs are backed by the L1 shards),
// so delivering a K-block is a reserve + push. A's CB holds one K-block (re-delivered every K-block); B's CB holds
// all num_k_blocks K-blocks (distinct data per K-block). No NoC traffic: the bench isolates the compute walk.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_weight = get_compile_time_arg_val(1);
    constexpr uint32_t in0_block_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t in1_block_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(4);
    constexpr uint32_t num_blocks = get_compile_time_arg_val(5);
    // dm_delay (wall-clock cycles) before each K-block delivery: emulates a data-movement-bound walk (the op's
    // focus is DRAM-bound on B), so compute waits for every delivery and the kernel's tail after the last
    // delivery is exactly the last K-block + finalize + output drain -- the op's critical path.
    constexpr uint32_t dm_delay = get_compile_time_arg_val(6);
    for (uint32_t b = 0; b < num_blocks; ++b) {
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
            if constexpr (dm_delay != 0) {
                riscv_wait(dm_delay);
            }
            cb_reserve_back(cb_act, in0_block_tiles);
            cb_push_back(cb_act, in0_block_tiles);
            cb_reserve_back(cb_weight, in1_block_tiles);
            cb_push_back(cb_weight, in1_block_tiles);
        }
    }
}
