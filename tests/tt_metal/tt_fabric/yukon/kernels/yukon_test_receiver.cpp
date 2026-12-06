// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Receiver for WritesThenAtomicOrdering (pairs with yukon_test_sender.cpp kModeOrdering). For each iteration it waits
// until the semaphore reaches it + 1, then checks that all num_bufs buffers already hold this iteration's data (the
// atomic must never overtake the writes published before it), clears them, and acknowledges to the sender with a
// direct NoC atomic.
//
// Data: word i of buffer b in iteration it = 0xA5000000 | (it * num_bufs + b) << 16 | i (yukon_test_producer.cpp).
//
// Runtime args: buf_l1, sem_l1, iterations, sender_noc_x, sender_noc_y, ack_l1, result_l1.
// Result (16 B aligned words at result_l1): [0] iterations checked, [1] bad words, [2] first bad iteration,
// [3] first bad buffer, [4] first bad word index, [5] first bad value.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"

constexpr uint32_t num_bytes = get_arg(args::num_bytes);
constexpr uint32_t num_bufs = get_arg(args::num_bufs);
constexpr uint32_t kWords = num_bytes / sizeof(uint32_t);

template <typename T>
volatile T* uncached(uint32_t l1_addr) {
    return reinterpret_cast<volatile T*>(static_cast<uintptr_t>(l1_addr) + MEM_L1_UNCACHED_BASE);
}

void kernel_main() {
    const uint32_t buf_l1 = get_arg_val<uint32_t>(0);
    const uint32_t sem_l1 = get_arg_val<uint32_t>(1);
    const uint32_t iterations = get_arg_val<uint32_t>(2);
    const uint32_t sender_x = get_arg_val<uint32_t>(3);
    const uint32_t sender_y = get_arg_val<uint32_t>(4);
    const uint32_t ack_l1 = get_arg_val<uint32_t>(5);
    const uint32_t result_l1 = get_arg_val<uint32_t>(6);

    volatile uint32_t* sem = uncached<uint32_t>(sem_l1);
    volatile uint32_t* result = uncached<uint32_t>(result_l1);
    uint32_t bad = 0;
    for (uint32_t it = 0; it < iterations; it++) {
        while (*sem < it + 1) {
        }
        for (uint32_t b = 0; b < num_bufs; b++) {
            volatile uint32_t* words = uncached<uint32_t>(buf_l1 + b * num_bytes);
            const uint32_t e = it * num_bufs + b;
            for (uint32_t w = 0; w < kWords; w++) {
                const uint32_t want = 0xA5000000u | (e << 16) | w;
                const uint32_t got = words[w];
                if (got != want) {
                    if (bad == 0) {
                        result[2] = it;
                        result[3] = b;
                        result[4] = w;
                        result[5] = got;
                    }
                    bad++;
                }
                words[w] = 0;  // a write that never lands next iteration then reads as 0, not stale data
            }
        }
        result[0] = it + 1;
        result[1] = bad;
        asm volatile("fence" ::: "memory");  // clears and results before the ack lets the sender continue
        noc_semaphore_inc(get_noc_addr(sender_x, sender_y, ack_l1), 1);
        noc_async_atomic_barrier();
    }
}
