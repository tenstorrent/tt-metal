// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/debug/dprint.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    set_l1_data_cache<true>();
    uint32_t poll_addr = get_arg(args::poll_addr);
    uint32_t value_to_write = get_arg(args::value);
    auto sem_addr = reinterpret_cast<volatile uint32_t*>(get_arg(args::flag_addr));

    volatile tt_l1_ptr uint32_t* poll_addr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(poll_addr);

    // don't call noc_semaphore_wait here because this kernel is run with `poll_l1.cpp` and it is meant to test the l1
    // cache invalidation from pov of the polling kernel
    while (*sem_addr != 1) {
        invalidate_l1_cache();
    }

    poll_addr_ptr[0] = value_to_write;
    set_l1_data_cache<false>();
}
