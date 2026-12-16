// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "barrier_sync.hpp"

// Metal 2.0 version of dram_neighbour_read.cpp (named args). The barrier counter is a host-zeroed L1 word on the
// coordinator core rather than a program semaphore.
void kernel_main() {
    uint32_t src_addr = get_arg(args::src_addr);
    uint32_t l1_addr = get_arg(args::l1_addr);
    uint32_t bank_id = get_arg(args::bank_id);  // bank index for this core
    // Barrier synchronization args
    uint32_t barrier_addr = get_arg(args::barrier_addr);
    uint32_t barrier_coord_x = get_arg(args::barrier_coord_x);
    uint32_t barrier_coord_y = get_arg(args::barrier_coord_y);
    uint32_t num_cores = get_arg(args::num_cores);
    uint32_t local_barrier_addr = get_arg(args::local_barrier_addr);

    constexpr uint32_t num_of_transactions = get_arg(args::num_of_transactions);
    constexpr uint32_t pages_per_bank = get_arg(args::pages_per_bank);
    constexpr uint32_t page_size_bytes = get_arg(args::page_size_bytes);
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr uint32_t num_banks = get_arg(args::num_banks);

    DeviceTimestampedData("Number of transactions", num_of_transactions);
    DeviceTimestampedData("Transaction size in bytes", pages_per_bank * page_size_bytes);
    DeviceTimestampedData("Bank id", bank_id);
    DeviceTimestampedData("Test id", test_id);
    DeviceTimestampedData("Number of Banks", num_banks);

    uint32_t dst_addr = l1_addr;

    barrier_sync_at_addr(barrier_addr, barrier_coord_x, barrier_coord_y, num_cores, local_barrier_addr);

    {
        DeviceZoneScopedN("RISCV0");
        // Read only from assigned adjacent bank
        uint64_t src_noc_addr = get_noc_addr_from_bank_id<true>(bank_id, src_addr);
        for (uint32_t n = 0; n < num_of_transactions; n++) {
            dst_addr = l1_addr;
            noc_async_read_one_packet_set_state(src_noc_addr, page_size_bytes);
            uint64_t next_page_noc_addr = src_noc_addr;
            for (uint32_t i = 0; i < pages_per_bank; i++) {
                noc_async_read_one_packet_with_state(next_page_noc_addr, dst_addr);
                dst_addr += page_size_bytes;
                next_page_noc_addr += page_size_bytes;
            }
        }
        noc_async_read_barrier();
    }
}
