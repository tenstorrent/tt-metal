// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// Holds back a worker's first DRAM reads. Not riscv_wait: it reads the wall clock's low and high words separately, so
// a low word that wraps between the two loads gives a start 2^32 cycles too late and a wait of seconds. The unsigned
// difference of low words is right across a wrap for any delay below 2^32 cycles.
FORCE_INLINE void wait_start_delay(uint32_t cycles) {
    const uint32_t start = get_timestamp_32b();
    while (get_timestamp_32b() - start < cycles) {
    }
}
