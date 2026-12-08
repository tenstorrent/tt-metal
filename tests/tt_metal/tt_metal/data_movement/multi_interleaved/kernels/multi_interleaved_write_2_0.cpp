// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "api/dataflow/dataflow_buffer.h"
#include "barrier_sync.hpp"

// Metal 2.0 version of multi_interleaved_write.cpp (named args). The barrier counter is a host-zeroed L1 word on the
// coordinator core rather than a program semaphore, InterleavedAddrGen addresses the buffer's pages in place of
// TensorAccessor, a DFB replaces the CB, and the SYNC define replaces the sync compile-time arg.
// L1 to DRAM write
void kernel_main() {
    uint32_t dst_addr = get_arg(args::dram_addr);
    uint32_t l1_read_addr = get_arg(args::l1_addr);
    uint32_t page_offset = get_arg(args::page_offset);
    // Barrier synchronization args
    uint32_t barrier_addr = get_arg(args::barrier_addr);
    uint32_t barrier_coord_x = get_arg(args::barrier_coord_x);
    uint32_t barrier_coord_y = get_arg(args::barrier_coord_y);
    uint32_t num_cores = get_arg(args::num_cores);
    uint32_t local_barrier_addr = get_arg(args::local_barrier_addr);  // Local scratch space for polling

    constexpr uint32_t num_of_transactions = get_arg(args::num_of_transactions);
    constexpr uint32_t num_pages = get_arg(args::num_pages);
    constexpr uint32_t page_size_bytes = get_arg(args::page_size_bytes);
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr uint32_t grid_size_x = get_arg(args::grid_size_x);
    constexpr uint32_t grid_size_y = get_arg(args::grid_size_y);

    const InterleavedAddrGen<true> s = {.bank_base_address = dst_addr, .page_size = page_size_bytes};
#ifdef SYNC
    DataflowBuffer dfb(dfb::l1);
#endif

    constexpr uint32_t transaction_size_bytes = page_size_bytes;
    DeviceTimestampedData("Number of transactions", num_of_transactions * num_pages);
    DeviceTimestampedData("Transaction size in bytes", transaction_size_bytes);
    DeviceTimestampedData("Test id", test_id);
    DeviceTimestampedData("Grid Size X", grid_size_x);
    DeviceTimestampedData("Grid Size Y", grid_size_y);

    // Wait for all cores to reach this point before starting data movement
    barrier_sync_at_addr(barrier_addr, barrier_coord_x, barrier_coord_y, num_cores, local_barrier_addr);

    {
        DeviceZoneScopedN("RISCV1");
        for (uint32_t i = 0; i < num_of_transactions; i++) {
            for (uint32_t p = 0; p < num_pages; p++) {
#ifdef SYNC
                dfb.wait_front(1);
#endif
                uint64_t noc_addr = s.get_noc_addr(page_offset + p);
                noc_async_write(l1_read_addr + p * page_size_bytes, noc_addr, page_size_bytes);
#ifdef SYNC
                noc_async_write_barrier();
                dfb.pop_front(1);
#endif
            }
        }
#ifndef SYNC
        noc_async_write_barrier();
#endif
    }
}
