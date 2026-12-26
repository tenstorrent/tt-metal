// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Regression: macro-expanded local declarations include the whole macro's
// token sequence.  A mutable local in the same macro as a `const` declaration
// must not be treated as const/bound to its expansion (previously that grew
// canonical text exponentially and exhausted memory in real profiler kernels).
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"

#define WAIT_BUSY()                                                              \
    do {                                                                         \
        volatile uint32_t* clock = reinterpret_cast<volatile uint32_t*>(0x1000); \
        uint32_t start = clock[0];                                               \
        const uint32_t limit = 10u;                                              \
        while ((uint32_t)(clock[0] - start) < limit) {                           \
            asm volatile("nop");                                                 \
        }                                                                        \
    } while (0)

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    for (uint32_t i = 0; i < 4; ++i) {
        WAIT_BUSY();
        WAIT_BUSY();
        WAIT_BUSY();
        WAIT_BUSY();
    }
    add_init(0, 1);
    add_tiles(0, 1, 0, 0, 0);
}
