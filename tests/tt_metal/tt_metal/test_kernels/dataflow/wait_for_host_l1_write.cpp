// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/debug/dprint.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    set_l1_data_cache<true>();

    constexpr uint32_t release_addr = get_arg(args::release_addr);
    constexpr uint32_t release_value = get_arg(args::release_value);
    constexpr uint32_t started_addr = get_arg(args::started_addr);
    constexpr uint32_t started_value = get_arg(args::started_value);

    volatile tt_l1_ptr uint32_t* release_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release_addr);
    volatile tt_l1_ptr uint32_t* started_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(started_addr);

    started_ptr[0] = started_value;

    while (release_ptr[0] != release_value) {
        invalidate_l1_cache();
    }

    set_l1_data_cache<false>();
}
