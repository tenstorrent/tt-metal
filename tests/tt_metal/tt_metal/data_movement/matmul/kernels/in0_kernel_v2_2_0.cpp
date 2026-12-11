// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "matmul_2_0.hpp"

// Metal 2.0 version of in0_kernel_v2.cpp and in0_kernel_2d.cpp (identical; named args, bound semaphores).
void kernel_main() {
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr uint32_t physical_start_x = get_arg(args::physical_start_x);
    constexpr uint32_t physical_start_y = get_arg(args::physical_start_y);
    constexpr uint32_t physical_end_x = get_arg(args::physical_end_x);
    constexpr uint32_t physical_end_y = get_arg(args::physical_end_y);
    constexpr uint32_t num_cores_c_dim = get_arg(args::num_cores_c_dim);

    uint32_t l1_base_address = get_arg(args::l1_base_address);
    uint32_t k_subblock_size_bytes = get_arg(args::k_subblock_size_bytes);
    uint32_t in0_mcast_output_addr = get_arg(args::in0_mcast_output_addr);
    uint32_t my_col_idx = get_arg(args::my_col_idx);
    uint32_t num_subblocks_k_dim = get_arg(args::num_subblocks_k_dim);
    uint32_t barrier_coord_x = get_arg(args::barrier_coord_x);
    uint32_t barrier_coord_y = get_arg(args::barrier_coord_y);
    uint32_t num_cores = get_arg(args::num_cores);
    auto col_phys_x = get_arg(args::col_phys_x);

    Noc noc(noc_index);
    Semaphore sender(sem::sender);
    Semaphore sender_valid(sem::sender_valid);
    Semaphore receiver(sem::receiver);
    Semaphore barrier(sem::barrier);
    Semaphore barrier_done(sem::barrier_done);
    sender_valid.set(1);

    McastRect grid = mcast_rect(physical_start_x, physical_start_y, physical_end_x, physical_end_y);
    McastRect row = mcast_rect(physical_start_x, my_y[noc_index], physical_end_x, my_y[noc_index]);

    barrier_sync(noc, barrier, barrier_done, barrier_coord_x, barrier_coord_y, num_cores, grid);

    // Outside the timer zone so the stamp doesn't inflate duration_cycles.
    uint32_t local_k_send_idx = 0;
    {
        DeviceZoneScopedN("RISCV0");

        for (uint32_t k = 0; k < num_subblocks_k_dim; k++) {
            uint32_t sender_col = k % num_cores_c_dim;
            bool is_sender = (my_col_idx == sender_col);
            mcast_k_subblock<num_cores_c_dim>(
                noc,
                sender,
                sender_valid,
                receiver,
                is_sender,
                col_phys_x[sender_col],
                my_y[noc_index],
                row,
                l1_base_address + local_k_send_idx * k_subblock_size_bytes,
                in0_mcast_output_addr + k * k_subblock_size_bytes,
                k_subblock_size_bytes);
            if (is_sender) {
                local_k_send_idx++;
            }
        }
    }

    // The firmware does not drain NoC transactions at kernel exit.
    noc.async_write_barrier();
    noc.async_atomic_barrier();

    DeviceTimestampedData("Test id", test_id);
    DeviceTimestampedData("Number of transactions", num_subblocks_k_dim);
    DeviceTimestampedData("Transaction size in bytes", k_subblock_size_bytes);
    // TX-only: sender iter = k_subblock_size_bytes; receiver iter = 16 (one atomic flit).
    constexpr uint32_t SEM_INC_BYTES = 16;
    uint32_t num_recv_iters = num_subblocks_k_dim - local_k_send_idx;
    uint32_t per_core_bytes = local_k_send_idx * k_subblock_size_bytes + num_recv_iters * SEM_INC_BYTES;
    DeviceTimestampedData("Per-core bytes", per_core_bytes);
}
