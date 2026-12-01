// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Kernel for testing L1 data cache operations on Quasar DM cores.
// Tests flush operations with two-stage verification.

#include "api/dataflow/dataflow_api.h"
#include "dev_mem_map.h"
#include "experimental/kernel_args.h"
#include "risc_common.h"

void kernel_main() {
    uint32_t base_addr = get_arg(args::base_addr);
    // 0=flush_line, 1=flush_full
    uint32_t test_mode = get_arg(args::test_mode);

    uint32_t value = get_arg(args::value);
    uint32_t num_words = get_arg(args::num_words);

    // Write values to cacheable addresses (goes through L1 D$ -> L2)
    volatile uint32_t* ptr = (volatile uint32_t*)(uintptr_t)base_addr;
    for (uint32_t i = 0; i < num_words; i++) {
        ptr[i] = value + i;
    }

    switch (test_mode) {
        case 0:
            // Flush L1 D$ line(s) to L2, then flush L2 to TL1
            for (uint32_t i = 0; i < num_words; i++) {
                flush_l1_dcache(base_addr + i * sizeof(uint32_t));
            }
            // Now flush L2 to make data visible to host
            flush_l2_cache_range(base_addr, num_words * sizeof(uint32_t));
            break;

        case 1:
            // Flush entire L1 D$ to L2, then flush L2 to TL1
            flush_l1_dcache(0);  // 0 = entire cache
            flush_l2_cache_range(base_addr, num_words * sizeof(uint32_t));
            break;

        default:
            ASSERT(false);
            while (1);
    }
}
