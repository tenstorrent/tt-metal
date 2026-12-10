// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    // A stack word is in the core's local data memory where it has one, and in L1 where it doesn't.
    volatile uint32_t local_word = 0;
    for (uint32_t i = 0; i < 20; i++) {
        uint32_t load = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(400 * 1024);
        uint32_t local_load1 = local_word;
        uint32_t local_load2 = local_word;
        uint32_t local_load3 = local_word;
        uint32_t local_load4 = local_word;
        uint32_t local_load5 = local_word;
    }
}
