// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "assignment.hpp"

// After the shortcut, four workers supply a complete latent panel to
// each lane. Each owns a fixed strip of 192 BF16 elements across all
// rows. The tile order for K and the planner's group order are unchanged.
namespace {
void feed_latents(uint32_t worker) {
    if (worker >= 12) {
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, 0);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, 0);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 0);
        return;
    }
    constexpr uint32_t dest = shared + shared_workers + 16;
    constexpr uint32_t capacity = (rows * 10 + 31 * 512) / 32;
    constexpr uint32_t stride = rows > 2048 ? 34 : 48;
    constexpr uint32_t length = ((capacity + 1) * stride * 2 + 31) / 32 * 32;
    constexpr uint32_t slots = NEMO_FEED;
    constexpr uint32_t bytes = 6 * 2048;
    static_assert(slots >= 2 && slots <= 4);
    const uint32_t lane = worker % 3, part = worker / 3;
    auto counter = [](uint32_t n) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(n)); };
    // The first W1 destination sends both actual L1 base addresses
    // after all projections have finished and every receiver is ready.
    noc_semaphore_wait_min(counter(0), 1);
    noc_semaphore_wait_min(counter(1), 1);
    const uint32_t base = *counter(0);
    const uint32_t list = get_write_ptr(20);
    noc_async_read(peer(dest, *counter(1)), list, length);
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(list);
    const uint32_t n = assignment::size(lane, records[0]);
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, n);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, n);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, n);
    auto latent = TensorAccessor(a, get_arg_val<uint32_t>(dest + 8), 1536);
    for (uint32_t g = 0; g < n; ++g) {
        auto record = records + stride * (assignment::index(lane, g) + 1);
        cb_reserve_back(25, 6);
        const uint32_t input = get_write_ptr(25);
        const uint32_t count = record[1];
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t row = record[i + 2] / 10;
            noc_async_read_one_packet(latent.get_noc_addr(row) + part * 384, input + i * 384, 384);
        }
        noc_async_read_barrier();
        cb_push_back(25, 6);
        cb_wait_front(27, 6);
        const uint32_t slot = g % slots;
        // Independent slot counters prevent a fast destination from
        // releasing a slow peer's buffer with an ack for a later group.
        if (g >= slots) {
            noc_semaphore_wait_min(counter(2 + slot), 8 * (g / slots));
        }
        const uint32_t address = base + (4 * slot + part) * bytes;
        for (uint32_t j = 0; j < 8; ++j) {
            noc_async_write_one_packet(get_read_ptr(27), peer(dest + (j + 2 * part) % 8, address), bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(27, 6);
        notify(dest, 8, 8 + part);
    }
    // Wait for outstanding consumers before returning the local counters.
    for (uint32_t i = 0; i < slots; ++i) {
        noc_semaphore_wait_min(counter(2 + i), 8 * ((n + slots - 1 - i) / slots));
    }
}
}  // namespace
