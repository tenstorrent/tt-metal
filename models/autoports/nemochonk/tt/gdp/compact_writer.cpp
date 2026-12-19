// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "lanes.hpp"
#include "markers.hpp"

void kernel_main() {
#ifdef NEMO_GDP_WIDE_GATE
    constexpr uint32_t face_row = 64;
#else
    constexpr uint32_t face_row = 32;
#endif
    Markers stamps;
    stamps.mark(0);
    const uint32_t rows = get_arg_val<uint32_t>(6);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto states = TensorAccessor(args, get_arg_val<uint32_t>(1), 4096);
    uint32_t head = get_arg_val<uint32_t>(0);
    uint32_t x = get_arg_val<uint32_t>(3), y = get_arg_val<uint32_t>(4);
#ifdef NEMO_TILED_READOUT
    constexpr uint32_t m = NEMO_TILED_READOUT;
    static_assert(m == 8 || m == 16);
#ifdef DYNAMIC_STATE
    constexpr uint32_t peer_args = 9;
#else
    constexpr uint32_t peer_args = 7;
#endif
    auto collector = [](uint32_t tile, uint32_t addr) {
        const uint32_t xy = get_arg_val<uint32_t>(peer_args + tile);
        return get_noc_addr(xy >> 16, xy & 65535, addr);
    };
#else
    auto result = get_noc_addr(x, y, get_arg_val<uint32_t>(2));
#endif
    load_lanes<41, 7>();
    auto write_state = [&](uint32_t u) {
        const uint32_t item = head_item(get_arg_val<uint32_t>(5), head, u);
        const auto lane = lane_for<41>(item / 6, item % 6);
#ifdef NEMO_BOTH_GATES
        const uint32_t final = u ? 60 : 30;
#else
        constexpr uint32_t final = 30;
#endif
        cb_wait_front(final, 16);
        for (uint32_t i = 0; i < 8; ++i) {
            if (lane.position >= 0) {
                noc_async_write(get_read_ptr(final) + (i + 8) * 4096, states.get_noc_addr(lane.id * 8 + i), 4096);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(final, 16);
        stamps.mark(2 + u * 2);
    };
    for (uint32_t u = 0; u < rows; ++u) {
        uint32_t item = head_item(get_arg_val<uint32_t>(5), head, u);
#ifdef NEMO_PAIRED_SOLVE
        const uint32_t query = 3 + 4 * u;
        if (!u)
#else
        constexpr uint32_t query = 3;
#endif
        {
            cb_wait_front(38, 2);
        }
        stamps.mark(1 + u * 2);
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t src = get_read_ptr(38) + (query + (i / 2) * 64 + (i % 2) * 16) * face_row;
#ifdef NEMO_TILED_READOUT
            // A worker contributes two consecutive users of the same head.
            const uint32_t row = item / 6;
#ifdef NEMO_SCATTER_READOUT
            const uint32_t tile = row / m * 12 + head * 2 + i / 2;
            const uint32_t dest = get_write_ptr(57) + (tile * m * 2 + (i % 2) * m + row % m) * face_row;
            // Rotate the first receiver so simultaneous writers use
            // different NoC destinations.
            for (uint32_t j = 0; j < 32; ++j) {
                noc_async_write_one_packet(src, collector((item / 12 * 6 + head + j) % 32, dest), face_row);
            }
#else
            const uint32_t off = ((row / m) * m * 2 + (i % 2) * m + row % m) * face_row;
            noc_async_write(src, collector(i / 2, get_write_ptr(57) + off), face_row);
#endif
#else
            noc_async_write(src, result + item * (4 * face_row) + i * face_row, face_row);
#endif
        }
        noc_async_write_barrier();
#ifdef NEMO_PAIRED_SOLVE
        if (u)
#endif
        {
            cb_pop_front(38, 2);
        }
        // The last state's update is independent of its readout. Overlap the
        // update with the down projection and flush it before kernel exit.
        if (u + 1 == rows) {
#if defined(NEMO_TILED_READOUT) && !defined(NEMO_SCATTER_READOUT) && !defined(NEMO_PULL_READOUT)
            noc_semaphore_inc(collector(0, get_semaphore(6)), 1);
            noc_semaphore_inc(collector(1, get_semaphore(6)), 1);
#endif
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(4)), 1);
            noc_async_atomic_barrier();
        }
#ifndef NEMO_PAIRED_CONV
        write_state(u);
#endif
    }
#ifdef NEMO_PAIRED_CONV
    // Both users' states arrive after both readouts are delivered.
#ifdef NEMO_DEFER_STATE
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7)), 1);
    stamps.mark(5);
#endif
    write_state(0);
    write_state(1);
#endif
    stamps.write(args, 80 + get_arg_val<uint32_t>(5) * 3 + head);
}
