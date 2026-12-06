// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fills one payload DFB entry with the test pattern (word i = 0xA5000000 | i) for yukon_test_sender.cpp to send.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

constexpr uint32_t num_bytes = get_arg(args::num_bytes);

void kernel_main() {
    DataflowBuffer payload(dfb::payload);
    payload.reserve_back(1);
    auto* words = reinterpret_cast<volatile uint32_t*>(payload.get_write_ptr() + MEM_L1_UNCACHED_BASE);
    for (uint32_t i = 0; i < num_bytes / sizeof(uint32_t); i++) {
        words[i] = 0xA5000000u | i;
    }
    payload.push_back(1);
}
