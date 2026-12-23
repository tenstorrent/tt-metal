// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 kernel (named runtime args). Reads num_pages_to_read pages of an interleaved DRAM region (page i is in
// bank i % num_dram_banks, at bank_base_address + (i / num_dram_banks) * page_size) into the same L1 address,
// num_iterations times, without waiting for the reads in between.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t bank_base_address = get_arg(args::bank_base_address);
    uint32_t page_size = get_arg(args::page_size);
    uint32_t dst_l1_addr = get_arg(args::dst_l1_addr);
    uint32_t num_pages_to_read = get_arg(args::num_pages_to_read);
    uint32_t num_iterations = get_arg(args::num_iterations);
    uint32_t num_dram_banks = get_arg(args::num_dram_banks);

    Noc noc;
    AllocatorBank<AllocatorBankType::DRAM> dram;
    CoreLocalMem<std::uint32_t> l1_buffer(dst_l1_addr);

    for (uint32_t iter_idx = 0; iter_idx < num_iterations; iter_idx++) {
        uint32_t bank_id = 0;
        uint32_t bank_addr = bank_base_address;
        for (uint32_t page_id = 0; page_id < num_pages_to_read; page_id++) {
            noc.async_read(dram, l1_buffer, page_size, {.bank_id = bank_id, .addr = bank_addr}, {});
            if (++bank_id == num_dram_banks) {
                bank_id = 0;
                bank_addr += page_size;
            }
        }
    }

    noc.async_read_barrier();
}
