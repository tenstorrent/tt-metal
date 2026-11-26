// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Measurement only (tests/test_subdevice_probe.py): a kernel that holds its core for a given number of wall-clock
// cycles and returns. Data movement only: no NoC transaction, no circular buffer, no semaphore, no fabric, no word
// of another core; the loop ends by this core's own clock.
//
// Runtime args: 0 cycles to hold; 1 address of 4 uint32 words of this core's L1 (0: none): word 0 the wall clock
// at the start, word 1 at the end, word 2 runs.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t hold = get_arg_val<uint32_t>(0);
    const uint32_t words = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_timestamp_32b();
    while (get_timestamp_32b() - t0 < hold) {
    }
    if (words != 0) {
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words);
        w[0] = t0;
        w[1] = get_timestamp_32b();
        w[2] = w[2] + 1;
    }
}
