// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/eltwise_binary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

constexpr uint32_t my_chip_id = get_arg(args::my_chip_id);
constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t tile_granularity = get_arg(args::tile_granularity);

void kernel_main() {
    const uint32_t start_tiles_read = get_arg(args::start_tiles_read);
    const uint32_t start_tiles_to_read = get_arg(args::start_tiles_to_read);
    const bool direction = get_arg(args::direction);

    // NOTE: hardcoded for ring size of 8
    DataflowBufferAnyPattern input_slices[8] = {
        dfb::in_s0, dfb::in_s1, dfb::in_s2, dfb::in_s3, dfb::in_s4, dfb::in_s5, dfb::in_s6, dfb::in_s7};
    DataflowBufferAnyPattern intermediate_slices[8] = {
        dfb::int_s0, dfb::int_s1, dfb::int_s2, dfb::int_s3, dfb::int_s4, dfb::int_s5, dfb::int_s6, dfb::int_s7};
    DataflowBuffer compute_dfb(dfb::compute);

    int slice_idx = direction ? my_chip_id - 1 : my_chip_id + 1;
    for (uint32_t i = 0; i < ring_size; ++i) {
        // don't reduce on the first slice
        if (i == 0) {
            // next slice idx
            if (direction) {
                slice_idx--;
            } else {
                slice_idx++;
            }
            continue;
        }

        uint32_t actual_slice_idx;
        if (direction) {
            actual_slice_idx = slice_idx < 0 ? slice_idx + ring_size : slice_idx;
        } else {
            actual_slice_idx = slice_idx >= (int)ring_size ? (uint32_t)slice_idx - ring_size : (uint32_t)slice_idx;
        }

        DataflowBufferAnyPattern& input_slice = input_slices[actual_slice_idx];
        DataflowBufferAnyPattern& intermediate_slice = intermediate_slices[actual_slice_idx];
        const uint32_t input_slice_cb_id = input_slice.get_id();
        const uint32_t intermediate_slice_cb_id = intermediate_slice.get_id();
        constexpr uint32_t compute_cb_id = dfb::compute;

        // TODO(#52395): compute_kernel_hw_startup is a call-once API; this mid-kernel re-init (preserving the pre-cleanup full-init behaviour) should become a targeted DST re-arm.
        compute_kernel_hw_startup(input_slice_cb_id, intermediate_slice_cb_id, compute_cb_id);
        add_init(input_slice_cb_id, intermediate_slice_cb_id, false);

        uint32_t tiles_read = start_tiles_read;
        uint32_t tiles_to_read = start_tiles_to_read;
        while (tiles_read < tiles_to_read) {
            input_slice.wait_front(tile_granularity);
            intermediate_slice.wait_front(tile_granularity);

            tile_regs_acquire();
            for (uint32_t tile_id = 0; tile_id < tile_granularity; ++tile_id) {
                add_tiles(input_slice_cb_id, intermediate_slice_cb_id, tile_id, tile_id, tile_id);
            }
            tile_regs_commit();

            input_slice.pop_front(tile_granularity);
            intermediate_slice.pop_front(tile_granularity);

            compute_dfb.reserve_back(tile_granularity);

            tile_regs_wait();
            for (uint32_t tile_id = 0; tile_id < tile_granularity; ++tile_id) {
                pack_tile(tile_id, compute_cb_id);
            }
            tile_regs_release();

            compute_dfb.push_back(tile_granularity);
            tiles_read += tile_granularity;
        }

        // next slice idx
        if (direction) {
            slice_idx--;
        } else {
            slice_idx++;
        }
    }
}
