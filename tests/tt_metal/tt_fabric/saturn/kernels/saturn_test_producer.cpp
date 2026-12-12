// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fills num_writes payload DFB entries (num_bytes each, a multiple of 4) for the Saturn test senders to send.
// Compile arg `pattern`:
//   0: word i of entry e = 0xA5000000 | e << 16 | i
//   1: word i of entry e = 0x80000000 | src << 26 | e << 14 | i, src = runtime vararg 0 (OrderingStress; bit 31 keeps
//   it non-zero)

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

constexpr uint32_t num_bytes = get_arg(args::num_bytes);
constexpr uint32_t num_writes = get_arg(args::num_writes);
constexpr uint32_t pattern = get_arg(args::pattern);
static_assert(num_bytes % sizeof(uint32_t) == 0, "the producer fills whole words");

void kernel_main() {
    const uint32_t src = pattern == 1 ? get_vararg(0) : 0;
    DataflowBuffer payload(dfb::payload);
    for (uint32_t e = 0; e < num_writes; e++) {
        payload.reserve_back(1);
        // On Quasar DM the DFB write pointer is already the uncached L1 alias.
        auto* words = reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(payload.get_write_ptr()));
        for (uint32_t i = 0; i < num_bytes / sizeof(uint32_t); i++) {
            words[i] = pattern == 1 ? (0x80000000u | (src << 26) | (e << 14) | i) : (0xA5000000u | (e << 16) | i);
        }
        payload.push_back(1);
    }
}
