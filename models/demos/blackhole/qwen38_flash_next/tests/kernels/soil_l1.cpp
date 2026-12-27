// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Tests: large float values over the L1 of circular buffer 0, for the program that runs there next.  Compile-time args:
// 0 words.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(0));
    for (uint32_t w = 0; w < get_compile_time_arg_val(0); ++w) {
        words[w] = 0x47C35000u + w % 977;  // about 1e5
    }
}
