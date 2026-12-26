// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Define all compile-time arguments at the beginning
    constexpr uint32_t tile_granularity = get_arg(args::tile_granularity);
    constexpr uint32_t slice_B = get_arg(args::slice_B);

    const uint32_t num_total_reduction_steps = get_arg(args::num_total_reduction_steps);
    const uint32_t start_tiles_read = get_arg(args::start_tiles_read);
    const uint32_t start_tiles_to_read = get_arg(args::start_tiles_to_read);

    DataflowBuffer cb_input(dfb::input);
    DataflowBuffer cb_intermediate(dfb::intermediate);
    DataflowBuffer cb_output(dfb::compute_output);

    compute_kernel_hw_startup(dfb::input, dfb::intermediate, dfb::compute_output);
    add_init(dfb::input, dfb::intermediate, false);

    for (uint32_t i = 0; i < num_total_reduction_steps; i++) {  // Don't reduce on the first slice
        for (uint32_t b = 0; b < slice_B; ++b) {
            uint32_t tiles_read = start_tiles_read;
            uint32_t tiles_to_read = start_tiles_to_read;

            while (tiles_read < tiles_to_read) {
                uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                uint32_t num_pages_to_read = std::min(tiles_remaining_to_read, tile_granularity);

                cb_input.wait_front(tile_granularity);
                cb_intermediate.wait_front(tile_granularity);

                tile_regs_acquire();
                for (uint32_t tile_id = 0; tile_id < num_pages_to_read; tile_id++) {
                    add_tiles(dfb::input, dfb::intermediate, tile_id, tile_id, tile_id);
                }
                tile_regs_commit();

                cb_input.pop_front(tile_granularity);
                cb_intermediate.pop_front(tile_granularity);

                cb_output.reserve_back(tile_granularity);
                tile_regs_wait();
                for (uint32_t tile_id = 0; tile_id < num_pages_to_read; tile_id++) {
                    pack_tile(tile_id, dfb::compute_output);
                }
                tile_regs_release();
                cb_output.push_back(tile_granularity);

                tiles_read += num_pages_to_read;
            }
        }
    }
}
