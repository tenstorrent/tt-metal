// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 ring2 combine + reduce-scatter (ring_rs.py), gate (a sender core's other RISC; a48's ring_sum_gate.cpp): for
// each item of steps 1 .. S - 1 in schedule order (ring_rs_sched.hpp), waits for every link's arrival slot (s, p, l)
// (persistent L1 on this core, incremented by the previous device's senders), clears them, and adds one to the READY
// semaphore of every core of the program (two multicast rectangles and itself).
// Compile-time args: 0 READY_SEM, 1 cores in rectangle A, 2 cores in rectangle B.
// Common runtime args: 0 slot base, 1 ring index r, 2-5 rectangle A noc x0, y0, x1, y1, 6-9 rectangle B, 10-11 own
// noc x, y.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ring_rs_sched.hpp"

void kernel_main() {
    constexpr uint32_t READY_SEM = get_compile_time_arg_val(0);
    constexpr uint32_t NA = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t S = RC_S, L = RC_LW;  // L: sender shares per direction (links x workers per link)
    const uint32_t slot_base = get_common_arg_val<uint32_t>(0);
    const uint32_t r = get_common_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_base);
    const uint32_t ready_addr = get_semaphore(READY_SEM);
    auto rect = [&](uint32_t base) {
        const uint32_t x0 = get_common_arg_val<uint32_t>(base), y0 = get_common_arg_val<uint32_t>(base + 1);
        const uint32_t x1 = get_common_arg_val<uint32_t>(base + 2), y1 = get_common_arg_val<uint32_t>(base + 3);
        return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, ready_addr)
                              : get_noc_multicast_addr(x1, y1, x0, y0, ready_addr);
    };
    const uint64_t mc_a = rect(2), mc_b = rect(6);
    const uint64_t self = get_noc_addr(get_common_arg_val<uint32_t>(10), get_common_arg_val<uint32_t>(11), ready_addr);
    for (uint32_t i = 2 * RC_C; i < S * 2 * RC_C; ++i) {
        const ring_rs::Item it = ring_rs::item<S, RC_C, RC_TS, RC_HL>(r, i);
        for (uint32_t l = 0; l < L; ++l) {
            volatile tt_l1_ptr uint32_t* slot = slots + (it.s * 2 * RC_C + it.p) * L + l;
            do {
                invalidate_l1_cache();
            } while (*slot < 1);
            *slot = 0;
        }
        if constexpr (NA > 0) {
            noc_semaphore_inc_multicast(mc_a, 1, NA);
        }
        if constexpr (NB > 0) {
            noc_semaphore_inc_multicast(mc_b, 1, NB);
        }
        noc_semaphore_inc(self, 1);
        noc_async_atomic_barrier();
    }
}
