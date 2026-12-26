// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_out's reduce-scatter sum on the RS core: out tile t = sum over ranks r = 0..devices-1, in rank order, of the sum
// CB's tile r x out_tiles + t (fp32 dest, accumulated with a zero tile as the second operand), packed BF16.
// Compile-time args: 0 sum cb, 1 zero cb, 2 result cb, 3 out_tiles, 4 devices.

#include <cstdint>
#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t c_sum = get_compile_time_arg_val(0);
    constexpr uint32_t c_zero = get_compile_time_arg_val(1);
    constexpr uint32_t c_out = get_compile_time_arg_val(2);
    constexpr uint32_t out_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t devices = get_compile_time_arg_val(4);
    compute_kernel_hw_startup(c_sum, c_zero, c_out);
    DataflowBuffer sum(c_sum);
    DataflowBuffer zero(c_zero);
    DataflowBuffer out(c_out);
    zero.wait_front(1);
    sum.wait_front(devices * out_tiles);
    add_init(c_sum, c_zero, true);
    for (uint32_t t = 0; t < out_tiles; ++t) {
        tile_regs_acquire();
        for (uint32_t r = 0; r < devices; ++r) {
            add_tiles(c_sum, c_zero, r * out_tiles + t, 0, 0);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, c_out);
        tile_regs_release();
        out.push_back(1);
    }
    sum.pop_front(devices * out_tiles);
    zero.pop_front(1);
}
