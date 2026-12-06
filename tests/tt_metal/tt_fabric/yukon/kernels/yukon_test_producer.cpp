// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fills num_writes payload DFB entries with the test pattern (word i of entry e = 0xA5000000 | e << 16 | i) for yukon_test_sender.cpp to send.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

constexpr uint32_t num_bytes = get_arg(args::num_bytes);
constexpr uint32_t num_writes = get_arg(args::num_writes);

void kernel_main() {
    DataflowBuffer payload(dfb::payload);
    for (uint32_t e = 0; e < num_writes; e++) {
        payload.reserve_back(1);
        auto* words = reinterpret_cast<volatile uint32_t*>(payload.get_write_ptr() + MEM_L1_UNCACHED_BASE);
        for (uint32_t i = 0; i < num_bytes / sizeof(uint32_t); i++) {
            words[i] = 0xA5000000u | (e << 16) | i;
        }
        payload.push_back(1);
    }
}
