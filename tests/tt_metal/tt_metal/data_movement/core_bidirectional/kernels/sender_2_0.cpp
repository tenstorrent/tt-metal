// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"

// L1 to L1 send
void kernel_main() {
    // Named compile-time arguments
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr uint32_t l1_local_write_addr = get_arg(args::l1_local_write_addr);
    constexpr uint32_t num_of_transactions = get_arg(args::num_of_transactions);
    constexpr uint32_t bytes_per_transaction = get_arg(args::bytes_per_transaction);
    constexpr uint32_t packed_subordinate_core_coordinates = get_arg(args::packed_subordinate_core_coordinates);
    constexpr uint32_t virtual_channel = get_arg(args::write_vc);

    uint32_t receiver_x_coord = packed_subordinate_core_coordinates >> 16;
    uint32_t receiver_y_coord = packed_subordinate_core_coordinates & 0xFFFF;

    uint64_t dst_noc_addr = get_noc_addr(receiver_x_coord, receiver_y_coord, l1_local_write_addr);

    {
        DeviceZoneScopedN("RISCV0");
        for (uint32_t i = 0; i < num_of_transactions; i++) {
            noc_async_write(l1_local_write_addr, dst_noc_addr, bytes_per_transaction, noc_index, virtual_channel);
        }
        noc_async_write_barrier();
    }

    DeviceTimestampedData("Test id", test_id);

    DeviceTimestampedData("Number of transactions", num_of_transactions);
    DeviceTimestampedData("Transaction size in bytes", bytes_per_transaction);

    DeviceTimestampedData("Virtual Channel", virtual_channel);
}
