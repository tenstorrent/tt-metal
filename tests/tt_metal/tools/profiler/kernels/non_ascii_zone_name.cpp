// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"

// A zone name with a byte >= 0x80 (UTF-8 "É"): the host must hash it as the kernel does to find its name
// (test_device_profiler.py::test_non_ascii_zone_name).
void kernel_main() {
    for (int i = 0; i < LOOP_COUNT; i++) {
        DeviceZoneScopedN("TEST-ZONÉ");
        asm volatile("nop");
    }
}
