// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"
#include "experimental/kernel_args.h"

// Metal 2.0 version of receiver_sem.cpp (named args, bound semaphores).
void kernel_main() {
    constexpr uint32_t bytes_per_page = get_arg(args::bytes_per_page);
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr uint32_t sender_x = get_arg(args::sender_x);
    constexpr uint32_t sender_y = get_arg(args::sender_y);

    const uint32_t num_of_transactions = get_arg(args::num_of_transactions);
    const uint32_t pages_per_transaction = get_arg(args::pages_per_transaction);
    const uint32_t bytes_per_transaction = pages_per_transaction * bytes_per_page;

    Noc noc(noc_index);
    Semaphore sender(sem::sender);
    Semaphore receiver(sem::receiver);

    {
        DeviceZoneScopedN("RISCV1");

        for (uint32_t i = 0; i < num_of_transactions; i++) {
            // Set the receiver's semaphore to 0 to indicate that it is ready to receive the data
            receiver.set(0);

            // Increment the sender's semaphore
            sender.up(noc, sender_x, sender_y, 1);

            // Wait for semaphore to be set by the sender
            receiver.wait(1);
        }
    }

    // The firmware does not drain NoC transactions at kernel exit.
    noc.async_write_barrier();
    noc.async_atomic_barrier();

    DeviceTimestampedData("Test id", test_id);

    DeviceTimestampedData("Number of transactions", num_of_transactions);
    DeviceTimestampedData("Transaction size in bytes", bytes_per_transaction);
}
