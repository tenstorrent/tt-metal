// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#define PROFILE_KERNEL 1

#include "api/dataflow/dataflow_api.h"
#include "dev_mem_map.h"  // MEM_L1_UNCACHED_BASE
#include "experimental/kernel_args.h"

// Atomic semaphore receiver kernel that waits for atomic notifications
void kernel_main() {
    // Named compile-time arguments
    constexpr uint32_t l1_local_addr = get_arg(args::l1_local_addr);
    constexpr uint32_t num_of_transactions = get_arg(args::num_of_transactions);
    constexpr uint32_t expected_atomic_inc_value = get_arg(args::expected_atomic_inc_value);
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr uint32_t semaphore_addr_offset = get_arg(args::semaphore_addr_offset);

    // Set up local semaphore for receiving atomic notifications
    // Note that semaphore is initialized by the host, to guarantee that it is ready when
    // sender starts without impacting the performance.
    // On Quasar, poll through the uncached alias: the NoC atomics update L1, not this core's data cache.
    // Gen1 has no such alias; noc_semaphore_wait invalidates the L1 cache itself.
#ifdef ARCH_QUASAR
    constexpr uint32_t l1_uncached_offset = MEM_L1_UNCACHED_BASE;
#else
    constexpr uint32_t l1_uncached_offset = 0;
#endif
    volatile uint32_t* local_semaphore =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_local_addr + semaphore_addr_offset + l1_uncached_offset);

    DeviceTimestampedData("Receiver Initial semaphore value", *local_semaphore);
    uint32_t expected_semaphore_value = num_of_transactions * expected_atomic_inc_value;
    {
        DeviceZoneScopedN("RISCV0");

        noc_semaphore_wait(local_semaphore, expected_semaphore_value);
    }

    //    DeviceTimestampedData("Test id", test_id);
    //    DeviceTimestampedData("NoC Index", noc_index);
    //    DeviceTimestampedData("Number of transactions processed", num_of_transactions);
    //    DeviceTimestampedData("Transaction size in bytes", expected_atomic_inc_value);
    //    DeviceTimestampedData("Receiver Final semaphore value", *local_semaphore);
}
