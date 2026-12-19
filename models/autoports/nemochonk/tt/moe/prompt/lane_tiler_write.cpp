// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "events.hpp"
#include "lane_tiler.hpp"

void kernel_main() {
    constexpr uint32_t window = get_compile_time_arg_val(0);
    static_assert(window <= 24 && 24 * 8192 == 32 * 6144);
    auto local = [](uint32_t i) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(i)); };
    auto receive = [&](uint32_t i) {
        noc_semaphore_wait_min(local(i), 1);
        return *local(i);
    };
    auto peer = [](uint32_t i, uint32_t addr) {
        const auto xy = get_arg_val<uint32_t>(i);
        return get_noc_addr(xy >> 16, xy & 65535, addr);
    };
    const auto lane = get_arg_val<uint32_t>(0);
    const uint32_t tiles = receive(lane_tiler::tiles);
    const uint32_t ready = receive(lane_tiler::counter);
    const uint32_t n = receive(lane_tiler::length) - 1;
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, n);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, n);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, n);

    events::Stalls stalls;
    stalls.start();
    for (uint32_t g = 0; g < n; ++g) {
        if (g >= window && g % lane_tiler::step == 0) {
            // A W2 gather through h requires all 8 W1 producers
            // through h. Protect W1's 24 destinations and the 32
            // latent slots with the same 8 independent counters.
            const uint32_t credits = lane_tiler::acquire<window>(g);
            for (uint32_t bank = 0; bank < 8; ++bank) {
                noc_semaphore_wait_min(local(lane_tiler::credits + bank), credits);
            }
        }
        stalls.charge(0);
        cb_wait_front(16, 24);
        stalls.charge(1);
        const uint32_t src = get_read_ptr(16);
        const uint32_t dst = tiles + (g % 32) * 6144;
        for (uint32_t b = 0; b < 8; ++b) {
            const uint32_t bank = (b + lane * 3) % 8;
            noc_async_write_one_packet(src + bank * 6144, peer(1 + bank, dst), 6144);
        }
        stalls.charge(2);
        noc_async_write_barrier();
        cb_pop_front(16, 24);
        stalls.charge(3);
        // Every stripe is resident before either W1 data mover
        // can see the common ready count for this group.
        for (uint32_t b = 0; b < 8; ++b) {
            noc_semaphore_inc(peer(9 + b, ready), 1);
        }
        stalls.charge(4);
        noc_async_atomic_barrier();
        stalls.charge(5);
    }
    stalls.finish(n);
    events::flush(58 + lane);
}
