// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 ring experts (a48's, used by a70's ring_x.py), gate: one core per device (a sender core's other RISC). The arrival slots
// (s, l) live in a persistent L1 buffer on this core: the previous device's senders increment slot (s, l) once link l
// has written its pages of shard s here (twice for the shard at distance S / 2 of an even ring: half from each side).
// In this device's hop order r, r - 1, r + 1, r - 2, ... the gate waits for every link's slot of the hop's shard,
// clears them (all of this call's increments are counted: nothing else arrives before the next call, a layer later)
// and adds one to the READY semaphore of every core of the program (two multicast rectangles and itself): the expert
// readers start hop k once READY >= k, the senders forward a shard once READY reaches its hop.
//
// Compile-time args: 0 S, 1 L, 2 READY_SEM, 3 cores in rectangle A, 4 cores in rectangle B.
// Common runtime args: 0 slot base address, 1 ring index r, 2-5 rectangle A noc x0, y0, x1, y1, 6-9 rectangle B,
// 10 own noc x, 11 own noc y.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t S = get_compile_time_arg_val(0);
    constexpr uint32_t L = get_compile_time_arg_val(1);
    constexpr uint32_t READY_SEM = get_compile_time_arg_val(2);
    constexpr uint32_t NA = get_compile_time_arg_val(3);
    constexpr uint32_t NB = get_compile_time_arg_val(4);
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

    uint32_t hop = (RDIAG & 2) ? S : 1;  // RDIAG 2 (timing diagnostic): no transfers to wait for
    for (uint32_t d = 1; hop < S; ++d) {
        for (uint32_t side = 0; side < 2 && hop < S; ++side) {
            const uint32_t s = side == 0 ? (r + S - d) % S : (r + d) % S;
            if (side == 1 && s == (r + S - d) % S) {
                continue;  // the opposite position of an even ring: once
            }
            const uint32_t expected = (S % 2 == 0 && d == S / 2) ? 2 : 1;
            for (uint32_t l = 0; l < L; ++l) {
                volatile tt_l1_ptr uint32_t* slot = slots + s * L + l;
                do {
                    invalidate_l1_cache();
                } while (*slot < expected);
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
            ++hop;
        }
    }
}
