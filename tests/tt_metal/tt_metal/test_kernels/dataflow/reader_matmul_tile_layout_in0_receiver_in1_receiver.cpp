// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0: named runtime args, DataflowBuffer bindings "in0" / "in1" (producer) and semaphore bindings. Both inputs
// are multicast into its DFBs: in0 by the sender core of its row, in1 by the sender core of its column.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "experimental/kernel_args.h"
#include "hostdevcommon/common_values.hpp"

void kernel_main() {
    // in0 block args (in0 arrives by multicast, so this kernel does not read the in0 tensor)
    uint32_t in0_block_num_tiles = get_arg(args::in0_block_num_tiles);

    // in1 block args (in1 arrives by multicast, so this kernel does not read the in1 tensor)
    uint32_t in1_block_num_tiles = get_arg(args::in1_block_num_tiles);

    // in0/in1 common args
    uint32_t num_blocks = get_arg(args::num_blocks);

    // in0 mcast args
    uint32_t in0_mcast_sender_noc_x = get_arg(args::in0_mcast_sender_noc_x);
    uint32_t in0_mcast_sender_noc_y = get_arg(args::in0_mcast_sender_noc_y);

    // in1 mcast args
    uint32_t in1_mcast_sender_noc_x = get_arg(args::in1_mcast_sender_noc_x);
    uint32_t in1_mcast_sender_noc_y = get_arg(args::in1_mcast_sender_noc_y);

    Noc noc;
    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);

    Semaphore in0_mcast_sender_semaphore(sem::in0_mcast_sender);
    Semaphore in0_mcast_receiver_semaphore(sem::in0_mcast_receiver);
    Semaphore in1_mcast_sender_semaphore(sem::in1_mcast_sender);
    Semaphore in1_mcast_receiver_semaphore(sem::in1_mcast_receiver);

    for (uint32_t b = 0; b < num_blocks; b++) {
        // Operand 0
        dfb_in0.reserve_back(in0_block_num_tiles);

        // Set in0 semaphore value to INVALID
        in0_mcast_receiver_semaphore.set(INVALID);

        // Atomic increment source core counter
        in0_mcast_sender_semaphore.up(noc, in0_mcast_sender_noc_x, in0_mcast_sender_noc_y, 1);

        // wait on in0 semaphore value to become VALID (set by mcast sender after it multicasts data)
        in0_mcast_receiver_semaphore.wait(VALID);

        dfb_in0.push_back(in0_block_num_tiles);

        // Operand 1
        dfb_in1.reserve_back(in1_block_num_tiles);

        // Set in1 semaphore value to INVALID
        in1_mcast_receiver_semaphore.set(INVALID);

        // Atomic increment source core counter
        in1_mcast_sender_semaphore.up(noc, in1_mcast_sender_noc_x, in1_mcast_sender_noc_y, 1);

        // wait on in1 semaphore value to become VALID (set by mcast sender after it multicasts data)
        in1_mcast_receiver_semaphore.wait(VALID);

        dfb_in1.push_back(in1_block_num_tiles);
    }

    // The semaphore increments above are NOC atomics: wait for their acknowledgements before returning.
    noc.async_atomic_barrier();
}
