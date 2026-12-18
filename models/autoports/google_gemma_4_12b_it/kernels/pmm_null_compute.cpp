// SPDX-License-Identifier: Apache-2.0
// Probe only: the prefill matmul's compute kernel without the math (consumes in0 / in1 blocks, pushes untouched output
// tiles), to time the data movement alone.
#include <cstdint>
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t in0_block_num_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t in1_block_num_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t num_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t out_num_blocks_y = get_compile_time_arg_val(9);
    constexpr uint32_t out_subblock_num_tiles = get_compile_time_arg_val(12);
    constexpr uint32_t out_block_num_tiles = get_compile_time_arg_val(14);
    compute_kernel_hw_startup(0, 1, 4);
    for (uint32_t m = 0; m < out_num_blocks_y; ++m) {
        for (uint32_t k = 0; k < num_blocks; ++k) {
            cb_wait_front(0, in0_block_num_tiles);
            cb_wait_front(1, in1_block_num_tiles);
            cb_pop_front(0, in0_block_num_tiles);
            cb_pop_front(1, in1_block_num_tiles);
        }
        for (uint32_t t = 0; t < out_block_num_tiles; t += out_subblock_num_tiles) {
            cb_reserve_back(4, out_subblock_num_tiles);
            cb_push_back(4, out_subblock_num_tiles);
        }
    }
}
