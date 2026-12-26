// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Hub, reader: the packets' tiles from the partial, a transaction id per packet, pushed in order.
#include "scatter_common.h"
void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), link = get_arg_val<uint32_t>(1), forward = get_arg_val<uint32_t>(2),
                   partial_addr = get_arg_val<uint32_t>(3);
    constexpr auto partial_args = TensorAccessorArgs<0>();
    const auto partial = TensorAccessor(partial_args, partial_addr);
    constexpr uint32_t bytes = get_named_compile_time_arg_val("tile_bytes"),
                       slots = get_named_compile_time_arg_val("slots");
    constexpr uint32_t AHEAD = 15;
    static_assert(AHEAD < slots);
    const uint32_t base = get_write_ptr(cb_packets);
    uint32_t issued = 0, landed = 0, slot = 0;
    const auto land = [&]() {
        noc_async_read_barrier_with_trid(1 + landed % AHEAD);
        cb_push_back(cb_packets, 1);
        ++landed;
    };
    for_packets(rank, link, forward, [&](uint32_t peer, uint32_t, uint32_t unit) {
        if (issued - landed == AHEAD) {
            land();
        }
        while (!cb_pages_reservable_at_back(cb_packets, issued - landed + 1)) {
            if (issued != landed) {
                land();
            }
        }
        noc_async_read_set_trid(1 + issued % AHEAD);
        read_unit(partial, peer, unit, base + slot * UNIT_TILES * bytes, bytes);
        slot = slot + 1 == slots ? 0 : slot + 1;
        ++issued;
    });
    while (landed != issued) {
        land();
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
