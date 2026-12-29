// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0: named runtime args, DataflowBuffer bindings "in0" / "in1" (producer), semaphore bindings and tensor
// bindings (one tile per page). Reads in0 from DRAM; each in1 block is multicast into its "in1" DFB by the sender
// core of its column.

#include <stdint.h>
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "hostdevcommon/common_values.hpp"

void kernel_main() {
    // in0 tensor args
    uint32_t in0_tensor_start_tile_id = get_arg(args::in0_tensor_start_tile_id);
    uint32_t in0_tensor_stride_w = get_arg(args::in0_tensor_stride_w);
    uint32_t in0_tensor_stride_h = get_arg(args::in0_tensor_stride_h);
    uint32_t in0_tensor_next_block_stride = get_arg(args::in0_tensor_next_block_stride);

    // in0 block args
    uint32_t in0_block_w = get_arg(args::in0_block_w);
    uint32_t in0_block_h = get_arg(args::in0_block_h);
    uint32_t in0_block_num_tiles = get_arg(args::in0_block_num_tiles);

    // in1 block args (in1 arrives by multicast, so this kernel does not read the in1 tensor)
    uint32_t in1_block_num_tiles = get_arg(args::in1_block_num_tiles);

    // in0/in1 common args
    uint32_t num_blocks = get_arg(args::num_blocks);

    // in1 mcast args
    uint32_t in1_mcast_sender_noc_x = get_arg(args::in1_mcast_sender_noc_x);
    uint32_t in1_mcast_sender_noc_y = get_arg(args::in1_mcast_sender_noc_y);

    Noc noc;
    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);

    uint32_t single_tile_size_bytes = dfb_in0.get_entry_size();

    uint32_t in0_tensor_current_block_start_tile_id = in0_tensor_start_tile_id;

    Semaphore in1_mcast_sender_semaphore(sem::in1_mcast_sender);
    Semaphore in1_mcast_receiver_semaphore(sem::in1_mcast_receiver);

    const auto s0 = TensorAccessor(tensor::in0_tensor);

    for (uint32_t b = 0; b < num_blocks; b++) {
        // Operand 0
        dfb_in0.reserve_back(in0_block_num_tiles);

        uint32_t in0_tensor_row_start_tile_id = in0_tensor_current_block_start_tile_id;
        for (uint32_t h = 0; h < in0_block_h; h++) {
            uint32_t in0_tensor_tile_id = in0_tensor_row_start_tile_id;
            for (uint32_t w = 0; w < in0_block_w; w++) {
                noc.async_read(
                    s0,
                    dfb_in0,
                    single_tile_size_bytes,
                    {.page_id = in0_tensor_tile_id},
                    {.offset_bytes = ((h * in0_block_w + w) * single_tile_size_bytes)});
                in0_tensor_tile_id += in0_tensor_stride_w;
            }
            in0_tensor_row_start_tile_id += in0_tensor_stride_h;
        }
        in0_tensor_current_block_start_tile_id += in0_tensor_next_block_stride;

        noc.async_read_barrier();

        // Operand 1
        dfb_in1.reserve_back(in1_block_num_tiles);

        // Set in1 semaphore value to INVALID
        in1_mcast_receiver_semaphore.set(INVALID);

        // Atomic increment source core counter
        in1_mcast_sender_semaphore.up(noc, in1_mcast_sender_noc_x, in1_mcast_sender_noc_y, 1);

        // wait on in1 semaphore value to become VALID (set by mcast sender after it multicasts data)
        in1_mcast_receiver_semaphore.wait(VALID);

        dfb_in0.push_back(in0_block_num_tiles);
        dfb_in1.push_back(in1_block_num_tiles);
    }

    // The semaphore increments above are NOC atomics: wait for their acknowledgements before returning.
    noc.async_atomic_barrier();
}
