// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "matmul_2_0.hpp"

// in1 kernel of the 1D matmuls (fixed sender row; named args, bound semaphores).
void kernel_main() {
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr uint32_t dram_bank_id = get_arg(args::dram_bank_id);
    constexpr uint32_t physical_start_x = get_arg(args::physical_start_x);
    constexpr uint32_t physical_start_y = get_arg(args::physical_start_y);
    constexpr uint32_t physical_end_x = get_arg(args::physical_end_x);
    constexpr uint32_t physical_end_y = get_arg(args::physical_end_y);
    constexpr uint32_t num_cores_r_dim = get_arg(args::num_cores_r_dim);

    uint32_t in1_per_core_dram_read_addr = get_arg(args::in1_per_core_dram_read_addr);    // sender: per-column offset
    uint32_t in1_per_core_read_size_bytes = get_arg(args::in1_per_core_read_size_bytes);  // sender: bytes to read
    uint32_t num_subblocks_k_dim = get_arg(args::num_subblocks_k_dim);
    uint32_t k_subblock_size_bytes = get_arg(args::k_subblock_size_bytes);
    uint32_t in1_l1_source_addr = get_arg(args::in1_l1_source_addr);  // sender: L1 buffer for the DRAM read
    uint32_t in1_mcast_output_addr = get_arg(args::in1_mcast_output_addr);
    uint32_t barrier_coord_x = get_arg(args::barrier_coord_x);
    uint32_t barrier_coord_y = get_arg(args::barrier_coord_y);
    uint32_t num_cores = get_arg(args::num_cores);

    Noc noc(noc_index);
    Semaphore sender(sem::sender);
    Semaphore sender_valid(sem::sender_valid);
    Semaphore receiver(sem::receiver);
    Semaphore barrier(sem::barrier);
    Semaphore barrier_done(sem::barrier_done);
    sender_valid.set(1);

    bool is_sender = (my_y[noc_index] == physical_start_y);
    McastRect grid = mcast_rect(physical_start_x, physical_start_y, physical_end_x, physical_end_y);
    McastRect col = mcast_rect(my_x[noc_index], physical_start_y, my_x[noc_index], physical_end_y);

    barrier_sync(noc, barrier, barrier_done, barrier_coord_x, barrier_coord_y, num_cores, grid);

    {
        DeviceZoneScopedN("RISCV1");

        // One big DRAM read pipelines better than K serialized small ones.
        if (is_sender) {
            uint64_t dram_noc_addr = get_noc_addr_from_bank_id<true>(dram_bank_id, in1_per_core_dram_read_addr);
            noc_async_read(dram_noc_addr, in1_l1_source_addr, in1_per_core_read_size_bytes);
            noc_async_read_barrier();
        }

        for (uint32_t k = 0; k < num_subblocks_k_dim; k++) {
            uint32_t output_offset = k * k_subblock_size_bytes;
            mcast_k_subblock<num_cores_r_dim>(
                noc,
                sender,
                sender_valid,
                receiver,
                is_sender,
                my_x[noc_index],
                physical_start_y,
                col,
                in1_l1_source_addr + output_offset,
                in1_mcast_output_addr + output_offset,
                k_subblock_size_bytes);
        }
    }

    // The firmware does not drain NoC transactions at kernel exit.
    noc.async_write_barrier();
    noc.async_atomic_barrier();

    DeviceTimestampedData("Test id", test_id);
    DeviceTimestampedData("Number of transactions", num_subblocks_k_dim);
    DeviceTimestampedData("Transaction size in bytes", k_subblock_size_bytes);
    // TX-only: sender K * k_subblock_size_bytes; receiver K * 16 (one atomic flit each).
    constexpr uint32_t SEM_INC_BYTES = 16;
    uint32_t per_core_bytes =
        is_sender ? (num_subblocks_k_dim * k_subblock_size_bytes) : (num_subblocks_k_dim * SEM_INC_BYTES);
    DeviceTimestampedData("Per-core bytes", per_core_bytes);
}
