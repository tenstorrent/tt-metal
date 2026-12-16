// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/debug/dprint.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    set_l1_data_cache<true>();
    uint32_t poll_addr = get_arg(args::poll_addr);
    uint32_t expected_value = get_arg(args::value);
    auto sem_addr = reinterpret_cast<volatile uint32_t*>(get_arg(args::flag_addr));
    uint32_t invalidate_cache =
        get_arg(args::invalidate_cache);  // For CI this will be true but for debug this can be modified

    volatile tt_l1_ptr uint32_t* poll_addr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(poll_addr);
    uint32_t base_value = *poll_addr_ptr;  // Read once to cache it

    noc_semaphore_set(sem_addr, 1);

    while (*poll_addr_ptr != expected_value) {
        if (invalidate_cache) {
            invalidate_l1_cache();
        }
    }
    set_l1_data_cache<false>();
}
