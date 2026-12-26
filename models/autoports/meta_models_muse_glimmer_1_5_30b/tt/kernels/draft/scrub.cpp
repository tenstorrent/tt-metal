// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Tests: fills bytes [from, to) of the L1 that programs use for their CBs, with noise (seed) or zeros (seed 0). What a program leaves there
// for the next one is chance; a launch must not depend on it. Args: from, to, seed.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t base = get_write_ptr(0), from = get_arg_val<uint32_t>(0), to = get_arg_val<uint32_t>(1);
    uint32_t x = get_arg_val<uint32_t>(2);
    for (uint32_t a = from; a < to; a += 4) {
        x ^= x << 13, x ^= x >> 17, x ^= x << 5;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + a) = x;
    }
    while (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + to - 4) != x) {
        invalidate_l1_cache();
    }
}
