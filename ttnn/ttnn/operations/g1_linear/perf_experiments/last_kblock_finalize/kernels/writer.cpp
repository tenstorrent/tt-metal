// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// perf_experiments/last_kblock_finalize writer: the output CB is backed by the L1 output shard; drain it row group
// by row group (no NoC traffic). produce == 0 (the floor variant): nothing to drain.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t rg_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t num_rg = get_compile_time_arg_val(2);
    constexpr uint32_t num_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t produce = get_compile_time_arg_val(4);
    // wr_delay (wall-clock cycles) per row group: emulates the row group's DRAM write before its slot is freed.
    constexpr uint32_t wr_delay = get_compile_time_arg_val(5);
    if constexpr (produce != 0) {
        for (uint32_t b = 0; b < num_blocks; ++b) {
            for (uint32_t r = 0; r < num_rg; ++r) {
                cb_wait_front(cb_out, rg_tiles);
                if constexpr (wr_delay != 0) {
                    riscv_wait(wr_delay);
                }
                cb_pop_front(cb_out, rg_tiles);
            }
        }
    }
}
