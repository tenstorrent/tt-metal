// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "lanes.hpp"
#include "markers.hpp"

void kernel_main() {
    Markers stamps;
    stamps.mark(0);
    const uint32_t rows = get_arg_val<uint32_t>(6);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto states = TensorAccessor(args, get_arg_val<uint32_t>(1), 4096);
    uint32_t head = get_arg_val<uint32_t>(0);
    uint32_t x = get_arg_val<uint32_t>(3), y = get_arg_val<uint32_t>(4);
    auto result = get_noc_addr(x, y, get_arg_val<uint32_t>(2));
    load_lanes<41, 7>();
    for (uint32_t u = 0; u < rows; ++u) {
        uint32_t item = head_item(get_arg_val<uint32_t>(5), head, u);
        const auto lane = lane_for<41>(item / 6, item % 6);
        cb_wait_front(38, 2);
        stamps.mark(1 + u * 2);
        for (uint32_t i = 0; i < 4; ++i) {
            noc_async_write(
                get_read_ptr(38) + 3 * 32 + (i / 2) * 2048 + (i % 2) * 512, result + item * 128 + i * 32, 32);
        }
        noc_async_write_barrier();
        cb_pop_front(38, 2);
        // The last state's update is independent of its readout. Overlap the
        // update with the down projection and flush it before kernel exit.
        if (u + 1 == rows) {
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(4)), 1);
            noc_async_atomic_barrier();
        }
        cb_wait_front(30, 16);
        for (uint32_t i = 0; i < 8; ++i) {
            if (lane.position >= 0) {
                noc_async_write(get_read_ptr(30) + (i + 8) * 4096, states.get_noc_addr(lane.id * 8 + i), 4096);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(30, 16);
        stamps.mark(2 + u * 2);
    }
    stamps.write(args, 80 + get_arg_val<uint32_t>(5) * 3 + head);
}
