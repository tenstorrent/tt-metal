// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

// Metal 2.0 version of interleaved_page_write.cpp (named args). The destination buffer is the tensor binding dst;
// with SYNC defined, the hand-off from the reader goes through DFB sync instead of a circular buffer.
template <uint32_t num_of_transactions, uint32_t num_pages, uint32_t page_size_bytes, typename AddrGen>
FORCE_INLINE void noc_write_helper(const uint32_t l1_read_addr, const AddrGen& s) {
    for (uint32_t i = 0; i < num_of_transactions; i++) {
        for (uint32_t p = 0; p < num_pages; p++) {
            noc_async_write_page(p, s, l1_read_addr + p * page_size_bytes);
        }
    }
    noc_async_write_barrier();
}

// L1 to DRAM write
void kernel_main() {
    uint32_t l1_read_addr = get_arg(args::l1_addr);

    constexpr uint32_t num_of_transactions = get_arg(args::num_of_transactions);
    constexpr uint32_t num_pages = get_arg(args::num_pages);
    constexpr uint32_t page_size_bytes = get_arg(args::page_size_bytes);
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr bool default_noc = get_arg(args::default_noc) == 1;

    const auto s = TensorAccessor(tensor::dst);

    constexpr uint32_t transaction_size_bytes = page_size_bytes;
    DeviceTimestampedData("Number of transactions", num_of_transactions * num_pages);
    DeviceTimestampedData("Transaction size in bytes", transaction_size_bytes);
    DeviceTimestampedData("Test id", test_id);

#ifdef SYNC
    DataflowBuffer dfb(dfb::sync);
    dfb.wait_front(1);
#endif
    if constexpr (default_noc) {
        {
            DeviceZoneScopedN("RISCV0");
            noc_write_helper<num_of_transactions, num_pages, page_size_bytes>(l1_read_addr, s);
        }
    } else {
        {
            DeviceZoneScopedN("RISCV1");
            noc_write_helper<num_of_transactions, num_pages, page_size_bytes>(l1_read_addr, s);
        }
    }
#ifdef SYNC
    dfb.pop_front(1);
#endif
}
