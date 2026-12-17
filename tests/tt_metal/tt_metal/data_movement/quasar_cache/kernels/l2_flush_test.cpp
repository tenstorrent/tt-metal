// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Kernel for testing L2 cache operations on Quasar DM cores.
// Flush modes write values to cacheable memory and flush them; invalidate modes write values to TL1 through the
// uncached alias and invalidate the cached copies, except mode 5, which invalidates lines left dirty by cached writes.

#include "api/dataflow/dataflow_api.h"
#include "api/debug/device_print.h"
#include "dev_mem_map.h"
#include "experimental/kernel_args.h"
#include "risc_common.h"

void kernel_main() {
    uint32_t base_addr = get_arg(args::base_addr);
    // 0=flush_line, 1=flush_range, 2=flush_full, 3=invalidate_line, 4=invalidate_fresh_read,
    // 5=invalidate_dirty_line
    uint32_t test_mode = get_arg(args::test_mode);

    uint32_t value = get_arg(args::value);
    uint32_t num_words = get_arg(args::num_words);

    DEVICE_PRINT("START mode={} words={}\n", test_mode, num_words);

    volatile uint32_t* ptr = (volatile uint32_t*)(uintptr_t)base_addr;
    volatile uint32_t* uncached_ptr = (volatile uint32_t*)(uintptr_t)(base_addr + MEM_L1_UNCACHED_BASE);
    if (test_mode <= 2 || test_mode == 5) {
        // Write values to cacheable addresses
        for (uint32_t i = 0; i < num_words; i++) {
            ptr[i] = value + i;
        }
        DEVICE_PRINT("WRITES DONE\n");
    }

    // Flush/invalidate based on test mode
    switch (test_mode) {
        case 0:
            // Single line flush - flush each cache line individually
            for (uint32_t i = 0; i < num_words; i++) {
                flush_l2_cache_line(base_addr + i * sizeof(uint32_t));
            }
            break;
        case 1:
            // Range flush
            flush_l2_cache_range(base_addr, num_words * sizeof(uint32_t));
            break;
        case 2:
            // Full cache flush
            flush_l2_cache_full();
            break;
        case 3: {
            // Test that a cached read after invalidation sees what was written to TL1 behind the cache:
            // 1. Read from cacheable addresses (caches the host's old values)
            // 2. Write new values via uncached address (directly to TL1)
            // 3. Invalidate the L2 cache lines
            // 4. Read again through the cache and store what it returned via the uncached address, for the host
            for (uint32_t i = 0; i < num_words; i++) {
                volatile uint32_t cached_val = ptr[i];
                (void)cached_val;
            }
            for (uint32_t i = 0; i < num_words; i++) {
                uncached_ptr[i] = value + i;
            }
            for (uint32_t i = 0; i < num_words; i++) {
                invalidate_l2_cache_line(base_addr + i * sizeof(uint32_t));
            }
            for (uint32_t i = 0; i < num_words; i++) {
                uncached_ptr[i] = ptr[i];
            }
            break;
        }

        case 4: {
            // Test that invalidation causes fresh read from TL1:
            // 1. Read from cacheable address (caches in L2)
            // 2. Write new value via uncached address (directly to TL1)
            // 3. Invalidate L2 line
            // 4. Read again - should get new value
            for (uint32_t i = 0; i < num_words; i++) {
                // Read to cache the old value (host pre-populated)
                volatile uint32_t cached_val = ptr[i];
                (void)cached_val;

                // Write new value directly to TL1 via uncached alias
                uncached_ptr[i] = value + i;

                // Invalidate the L2 cache line
                invalidate_l2_cache_line(base_addr + i * sizeof(uint32_t));
            }
            // Now when host reads, it should see the new values
            // (they were written via uncached path, L2 was invalidated so no stale data)
            break;
        }

        case 5:
            // Invalidate lines that are dirty in L1 D$: the dirty data must be written back to TL1, not dropped
            for (uint32_t i = 0; i < num_words; i++) {
                invalidate_l2_cache_line(base_addr + i * sizeof(uint32_t));
            }
            break;

        default:
            ASSERT(false);
            while (1);
    }

    DEVICE_PRINT("DONE\n");
}
