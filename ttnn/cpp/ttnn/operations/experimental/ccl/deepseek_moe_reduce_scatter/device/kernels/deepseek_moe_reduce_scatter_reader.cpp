// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"

constexpr uint32_t my_chip_id = get_arg(args::my_chip_id);
constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t tile_granularity = get_arg(args::tile_granularity);

void kernel_main() {
    size_t op_semaphore = GlobalSemaphore(global_sem::op_semaphore).address();
    const bool direction = get_arg(args::direction);  // 1 is forward, 0 is backward
    const int32_t start_tiles_read = get_arg(args::start_tiles_read);
    const uint32_t start_tiles_to_read = get_arg(args::start_tiles_to_read);

    // NOTE: hardcoded for ring size of 8
    DataflowBufferAnyPattern input_slices[8] = {
        dfb::in_s0, dfb::in_s1, dfb::in_s2, dfb::in_s3, dfb::in_s4, dfb::in_s5, dfb::in_s6, dfb::in_s7};
    DataflowBufferAnyPattern intermediate_slices[8] = {
        dfb::int_s0, dfb::int_s1, dfb::int_s2, dfb::int_s3, dfb::int_s4, dfb::int_s5, dfb::int_s6, dfb::int_s7};

    uint32_t semaphore_target_val = 0;
    int slice_idx = direction ? my_chip_id - 1 : my_chip_id + 1;
    for (uint32_t i = 0; i < ring_size; ++i) {
        uint32_t actual_slice_idx;
        if (direction) {
            actual_slice_idx = slice_idx < 0 ? slice_idx + ring_size : slice_idx;
        } else {
            actual_slice_idx = slice_idx >= (int)ring_size ? (uint32_t)slice_idx - ring_size : (uint32_t)slice_idx;
        }

        // The writer sends the first slice straight from the input tensor, so only reduced slices are pushed.
        bool do_reduce = i != 0;
        DataflowBufferAnyPattern& input_slice = input_slices[actual_slice_idx];
        DataflowBufferAnyPattern& intermediate_slice = intermediate_slices[actual_slice_idx];

        uint32_t tiles_read = start_tiles_read;
        uint32_t tiles_to_read = start_tiles_to_read;
        while (tiles_read < tiles_to_read) {
            if (do_reduce) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(op_semaphore), semaphore_target_val + 1);
                semaphore_target_val++;
            }

            if (do_reduce) {
                intermediate_slice.push_back(tile_granularity);
                input_slice.push_back(tile_granularity);
            }

            tiles_read += tile_granularity;
        }

        // next slice idx
        if (direction) {
            slice_idx--;
        } else {
            slice_idx++;
        }
    }

    // reset the semaphore
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(op_semaphore), 0);
}
