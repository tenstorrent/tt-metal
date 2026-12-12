// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DRAM write kernel for NOC estimator tests.
// Metal 2.0 version of dram_writer.cpp: named args, the DRAM buffer is the tensor binding dram, and the barrier is on
// bound semaphores.

#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "api/dataflow/endpoints.h"
#include "barrier_sync_2_0.hpp"
#include "experimental/kernel_args.h"
#include "log_helpers.hpp"

void kernel_main() {
    constexpr uint32_t num_of_transactions = get_arg(args::num_of_transactions);
    constexpr uint32_t page_size_bytes = get_arg(args::page_size_bytes);
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr uint32_t memory_type = get_arg(args::memory_type);
    constexpr uint32_t mechanism = get_arg(args::mechanism);
    constexpr uint32_t pattern = get_arg(args::pattern);
    constexpr uint32_t num_pages = get_arg(args::num_pages);

    uint32_t l1_read_addr = get_arg(args::l1_addr);
    uint32_t start_page = get_arg(args::start_page);
    // Barrier args
    uint32_t barrier_coord_x = get_arg(args::barrier_coord_x);
    uint32_t barrier_coord_y = get_arg(args::barrier_coord_y);
    uint32_t num_cores = get_arg(args::num_cores);

    auto s = TensorAccessor(tensor::dram);

    Noc noc(noc_index);
    UnicastEndpoint unicast_ep;

    Semaphore barrier(sem::barrier);
    Semaphore barrier_done(sem::barrier_done);
    barrier_sync(
        noc,
        barrier,
        barrier_done,
        barrier_coord_x,
        barrier_coord_y,
        num_cores,
        get_arg(args::grid_start_x),
        get_arg(args::grid_start_y),
        get_arg(args::grid_end_x),
        get_arg(args::grid_end_y));

    {
        DeviceZoneScopedN("RISCV0");
        for (uint32_t i = 0; i < num_of_transactions; i++) {
            uint32_t page_id;
            if constexpr (memory_type == MEMORY_TYPE_DRAM_SHARDED) {
                page_id = start_page;
            } else {
                page_id = (start_page + i) % num_pages;
            }
            noc.async_write(unicast_ep, s, page_size_bytes, {.addr = l1_read_addr}, {.page_id = page_id});
        }
        noc.async_write_barrier();
    }

    log_estimator_metadata(
        test_id, noc.get_noc_id(), num_of_transactions, page_size_bytes, memory_type, mechanism, pattern, 0, 0, 0, 0);
}
