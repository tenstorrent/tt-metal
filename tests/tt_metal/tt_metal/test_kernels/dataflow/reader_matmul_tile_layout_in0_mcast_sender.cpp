// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0: named runtime args, DataflowBuffer bindings "in0" / "in1" (producer), semaphore bindings and tensor
// bindings (one tile per page). Reads in0 and in1 from DRAM and multicasts each in0 block into the "in0" DFB of the
// receiver cores.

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

    // in1 tensor args
    uint32_t in1_tensor_start_tile_id = get_arg(args::in1_tensor_start_tile_id);
    uint32_t in1_tensor_stride_w = get_arg(args::in1_tensor_stride_w);
    uint32_t in1_tensor_stride_h = get_arg(args::in1_tensor_stride_h);
    uint32_t in1_tensor_next_block_stride = get_arg(args::in1_tensor_next_block_stride);

    // in1 block args
    uint32_t in1_block_w = get_arg(args::in1_block_w);
    uint32_t in1_block_h = get_arg(args::in1_block_h);
    uint32_t in1_block_num_tiles = get_arg(args::in1_block_num_tiles);

    // in0/in1 common args
    uint32_t num_blocks = get_arg(args::num_blocks);

    // in0 mcast args
    uint32_t in0_mcast_dest_noc_start_x = get_arg(args::in0_mcast_dest_noc_start_x);
    uint32_t in0_mcast_dest_noc_start_y = get_arg(args::in0_mcast_dest_noc_start_y);
    uint32_t in0_mcast_dest_noc_end_x = get_arg(args::in0_mcast_dest_noc_end_x);
    uint32_t in0_mcast_dest_noc_end_y = get_arg(args::in0_mcast_dest_noc_end_y);
    uint32_t in0_mcast_num_dests = get_arg(args::in0_mcast_num_dests);

    Noc noc;
    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);

    uint32_t single_tile_size_bytes = dfb_in0.get_entry_size();

    uint32_t in0_tensor_current_block_start_tile_id = in0_tensor_start_tile_id;
    uint32_t in1_tensor_current_block_start_tile_id = in1_tensor_start_tile_id;

    Semaphore in0_mcast_sender_semaphore(sem::in0_mcast_sender);
    Semaphore in0_mcast_receiver_semaphore(sem::in0_mcast_receiver);

    // Set ur local VALID value, to be mcasted to destinations flag address after the data has been mcasted
    in0_mcast_receiver_semaphore.set(VALID);

    const auto s0 = TensorAccessor(tensor::in0_tensor);
    const auto s1 = TensorAccessor(tensor::in1_tensor);

    for (uint32_t b = 0; b < num_blocks; b++) {
        dfb_in0.reserve_back(in0_block_num_tiles);

        uint32_t in0_block_size_bytes = 0;  // can be optimized later, pass it to kernel

        // Copy in0 block into DFB, as the default kernel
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
                in0_block_size_bytes += single_tile_size_bytes;
            }
            in0_tensor_row_start_tile_id += in0_tensor_stride_h;
        }
        in0_tensor_current_block_start_tile_id += in0_tensor_next_block_stride;

        // Barrier! make sure the reads are done
        noc.async_read_barrier();

        // wait until all in0 mcast destinations have atomically incremented the in0 sender semaphore (i.e. its value
        // should be in0_mcast_num_dests), then reset the semaphore value back to zero for the next block
        in0_mcast_sender_semaphore.wait(in0_mcast_num_dests);
        in0_mcast_sender_semaphore.set(0);

        // Now we have the block in the DFB, we can mcast it to the same DFB on the dests! The block sits at the
        // write pointer on this core and on every destination core.
        // num_dests must not include source, since we are NOT really doing a local copy!
        noc.async_write_multicast(
            CoreLocalMem<uint32_t>(dfb_in0.get_write_ptr()),
            dfb_in0,
            in0_block_size_bytes,
            in0_mcast_num_dests,
            {},
            {.noc_x_start = in0_mcast_dest_noc_start_x,
             .noc_y_start = in0_mcast_dest_noc_start_y,
             .noc_x_end = in0_mcast_dest_noc_end_x,
             .noc_y_end = in0_mcast_dest_noc_end_y});
        noc.async_write_barrier();
        // We should also multicast the flag to destinations
        // num_dests must not include source, since we are NOT really doing a local copy!
        in0_mcast_receiver_semaphore.set_multicast(
            noc,
            in0_mcast_dest_noc_start_x,
            in0_mcast_dest_noc_start_y,
            in0_mcast_dest_noc_end_x,
            in0_mcast_dest_noc_end_y,
            in0_mcast_num_dests);

        // Copy in1 block into DFB, as the default kernel
        dfb_in1.reserve_back(in1_block_num_tiles);

        uint32_t in1_tensor_row_start_tile_id = in1_tensor_current_block_start_tile_id;
        for (uint32_t h = 0; h < in1_block_h; h++) {
            uint32_t in1_tensor_tile_id = in1_tensor_row_start_tile_id;
            for (uint32_t w = 0; w < in1_block_w; w++) {
                noc.async_read(
                    s1,
                    dfb_in1,
                    single_tile_size_bytes,
                    {.page_id = in1_tensor_tile_id},
                    {.offset_bytes = ((h * in1_block_w + w) * single_tile_size_bytes)});
                in1_tensor_tile_id += in1_tensor_stride_w;
            }
            in1_tensor_row_start_tile_id += in1_tensor_stride_h;
        }
        in1_tensor_current_block_start_tile_id += in1_tensor_next_block_stride;

        noc.async_read_barrier();

        dfb_in0.push_back(in0_block_num_tiles);
        dfb_in1.push_back(in1_block_num_tiles);
    }
}
