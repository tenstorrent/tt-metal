// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Streaming-profiler workload for the two RISCs of an idle Ethernet core. Each iteration enters 10
// differently-named DeviceZoneScopedN scopes; ZTAG names the RISC, and N_ITERS repeats the sweep.
#include <cstdint>
#include "api/debug/kernel_profiler.hpp"

#define ETH_ZONE(NAME)                                      \
    {                                                       \
        DeviceZoneScopedN(NAME);                            \
        for (volatile uint32_t _zj = 0; _zj < 64u; _zj++) { \
            asm volatile("nop");                            \
        }                                                   \
    }

void kernel_main() {
    for (uint32_t it = 0; it < (uint32_t)N_ITERS; it++) {
        ETH_ZONE(ZTAG "_Zone0");
        ETH_ZONE(ZTAG "_Zone1");
        ETH_ZONE(ZTAG "_Zone2");
        ETH_ZONE(ZTAG "_Zone3");
        ETH_ZONE(ZTAG "_Zone4");
        ETH_ZONE(ZTAG "_Zone5");
        ETH_ZONE(ZTAG "_Zone6");
        ETH_ZONE(ZTAG "_Zone7");
        ETH_ZONE(ZTAG "_Zone8");
        ETH_ZONE(ZTAG "_Zone9");
    }
}
