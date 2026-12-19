// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/debug/dprint.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t dst_noc_x = get_arg(args::dst_noc_x);
    uint32_t dst_noc_y = get_arg(args::dst_noc_y);
    uint32_t dst_addr = get_arg(args::dst_addr);
    uint32_t value_to_write = get_arg(args::value_to_write);
    uint32_t num_writes = get_arg(args::num_writes);
    uint32_t dst_addr_increment = get_arg(args::dst_addr_increment);

    Noc noc;
#if !defined(ARCH_QUASAR)
    // Quasar has a single NOC, so there is no other NOC to alternate with (and no DM_DYNAMIC_NOC mode).
    Noc other_noc(1 - noc_index);
#endif

    Noc* noc_to_use = nullptr;
    for (uint32_t i = 0; i < num_writes; i++) {
        noc_to_use = &noc;
#if !defined(ARCH_QUASAR)
        if constexpr (noc_mode == DM_DYNAMIC_NOC) {
            noc_to_use = (i % 2) == 0 ? &noc : &other_noc;
        }
#endif

        noc_to_use->inline_dw_write(
            UnicastEndpoint(), value_to_write, {.noc_x = dst_noc_x, .noc_y = dst_noc_y, .addr = dst_addr});
        dst_addr += dst_addr_increment;
        value_to_write++;
    }

    noc.async_write_barrier();
#if !defined(ARCH_QUASAR)
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        other_noc.async_write_barrier();
    }
#endif
}
