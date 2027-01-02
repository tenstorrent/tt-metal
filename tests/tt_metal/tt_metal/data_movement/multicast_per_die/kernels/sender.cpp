// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"

// Multicasts the buffer at base to base + size, then the flag at flag_addr + 16 to flag_addr, as an op's sender does.
// With linked, the data multicast is linked to the flag multicast that follows it.
void kernel_main() {
    constexpr bool loopback = get_arg(args::loopback);
    constexpr bool linked = get_arg(args::linked);
    constexpr uint32_t num_dests = get_arg(args::num_dests);
    constexpr uint32_t base = get_arg(args::base), size = get_arg(args::size);
    constexpr uint32_t flag_addr = get_arg(args::flag_addr);
    constexpr uint32_t start_x = get_arg(args::start_x), start_y = get_arg(args::start_y);
    constexpr uint32_t end_x = get_arg(args::end_x), end_y = get_arg(args::end_y);

    const uint64_t data_mcast = get_noc_multicast_addr(start_x, start_y, end_x, end_y, base + size);
    const uint64_t flag_mcast = get_noc_multicast_addr(start_x, start_y, end_x, end_y, flag_addr);
    if constexpr (loopback) {
        noc_async_write_multicast_loopback_src(base, data_mcast, size, num_dests, linked);
        noc_semaphore_set_multicast_loopback_src(flag_addr + 16, flag_mcast, num_dests);
    } else {
        noc_async_write_multicast(base, data_mcast, size, num_dests, linked);
        noc_semaphore_set_multicast(flag_addr + 16, flag_mcast, num_dests);
    }
    noc_async_write_barrier();
}
