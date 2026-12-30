// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compiled for its disassembly, never run (test_quasar_rocc_separator.cpp): the
// TensorAccessor address generator sequencer, which AIHWE-6506 constrains. A stand-in recipe replaces the accessor so
// the sequencer's own code (hit path, seek, skip, spill and reload, both directions, push and pop) is built without a
// bound tensor. Needs an ATT build (NOC_ATT_ENABLED).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "internal/tt-2xx/quasar/tensor/addrgen_sequencer.h"

volatile uint64_t g_in;
volatile uint64_t g_out;

using tensor_accessor::detail::TransferDir;

struct StandInRecipe {
    static constexpr bool kShortRunFallback = true;
    static constexpr bool kShardRestart = true;
    static uint64_t page_addr(const void*, uint32_t, uint8_t, uint32_t i) { return g_in + i; }
    static tt_addrgen::Seek plan(const void*, uint32_t, uint8_t, uint32_t i) {
        tt_addrgen::Seek seek{};
        seek.prog = tt_addrgen::plan_single_bank(g_in + i, 2048);
        seek.run_end = i + static_cast<uint32_t>(g_in);
        return seek;
    }
};

template <TransferDir Dir, bool Endless>
__attribute__((noinline)) void serve(uint32_t key, bool push) {
    const uint32_t n = static_cast<uint32_t>(g_in);
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t out = 0;
        uint32_t side = 0;
        if (tt_addrgen::serve_request<Dir, Endless, StandInRecipe>(key, 13, i * 3, nullptr, 7, 0, push, out, side)) {
            g_out = out;
        }
    }
}

void kernel_main() {
    serve<TransferDir::Read, false>(0x80000001u, false);
    serve<TransferDir::Read, true>(0x80000005u, true);
    serve<TransferDir::Write, false>(0x80000009u, true);
    serve<TransferDir::Write, true>(0x8000000du, false);
}
