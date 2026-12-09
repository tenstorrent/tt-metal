// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of moe_routed_combine_reduce_scatter's L1-streamed ring reduce-scatter: the adds of
// reduce_scatter_minimal_async's ring_reduction.cpp (same operands, same order, so the same bits), in the skewed
// chunk order of rs_l1_schedule.hpp.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"
#include "rs_l1_schedule.hpp"

void kernel_main() {
    constexpr uint32_t cb_input_id = get_named_compile_time_arg_val("cb_input_id");
    constexpr uint32_t cb_interm_id = get_named_compile_time_arg_val("cb_interm_id");
    constexpr uint32_t cb_interm2_id = get_named_compile_time_arg_val("cb_interm2_id");
    constexpr uint32_t cb_compute_output_id = get_named_compile_time_arg_val("cb_compute_output_id");
    constexpr uint32_t tile_granularity = get_named_compile_time_arg_val("tile_granularity");
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t skew = get_named_compile_time_arg_val("rs_skew");

    uint32_t arg_idx = 0;
    const uint32_t start_tiles_read = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t start_tiles_to_read = get_arg_val<uint32_t>(arg_idx++);
    const bool direction = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t unit_start = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t unit_end = get_arg_val<uint32_t>(arg_idx++);

    CircularBuffer cb_input(cb_input_id);
    CircularBuffer cb_interm(cb_interm_id);
    CircularBuffer cb_interm2(cb_interm2_id);
    CircularBuffer cb_compute_output(cb_compute_output_id);

    compute_kernel_hw_startup(cb_interm_id, cb_input_id, cb_compute_output_id);

    moe_rs_l1::for_each_chunk<ring_size, tile_granularity, skew>(
        direction, unit_start, unit_end, start_tiles_read, start_tiles_to_read, [&](const moe_rs_l1::Chunk& c) {
            if (!c.reduce) {
                return;
            }
            const uint32_t tiles = c.tiles;
            const bool reduce_output = c.step == ring_size / 2;
            if (reduce_output) {
                cb_interm2.wait_front(tile_granularity);
            }
            cb_input.wait_front(tile_granularity);
            cb_interm.wait_front(tile_granularity);

            tile_regs_acquire();
            if (reduce_output) {
                copy_init(cb_interm2_id);
                for (uint32_t tile_id = 0; tile_id < tiles; ++tile_id) {
                    copy_tile(cb_interm2_id, tile_id, tile_id);
                }
                add_init(cb_interm_id, cb_input_id, true);  // DST = srcA + srcB + DST
            } else {
                add_init(cb_interm_id, cb_input_id, false);  // DST = srcA + srcB
            }
            for (uint32_t tile_id = 0; tile_id < tiles; ++tile_id) {
                add_tiles(cb_interm_id, cb_input_id, tile_id, tile_id, tile_id);
            }
            tile_regs_commit();

            if (reduce_output) {
                cb_interm2.pop_front(tile_granularity);
            }
            cb_input.pop_front(tile_granularity);
            cb_interm.pop_front(tile_granularity);

            cb_compute_output.reserve_back(tile_granularity);
            tile_regs_wait();
            for (uint32_t tile_id = 0; tile_id < tiles; ++tile_id) {
                pack_tile(tile_id, cb_compute_output_id, tile_id);
            }
            tile_regs_release();
            cb_compute_output.push_back(tile_granularity);
        });
}
