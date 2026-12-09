// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Test-only predecessor program of the W2 ttsim rung R5 (tests/perf/qsa/sim_kvq_rows_rungs.py): writes the bf16 NaN
// pattern 0x7FC0 over the whole scratch circular buffer (index 0, the same size as W2's), so the next program starts
// with junk, not zeros, in the L1 region it carves its source ring / staging / ids / flag buffers from.  Runtime arg 0
// = the circular buffer's page count (64 B pages).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t pages = get_arg_val<uint32_t>(0);
    CircularBuffer(0).reserve_back(pages);
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(CircularBuffer(0).get_write_ptr());
    for (uint32_t i = 0; i < pages * 16; ++i) {
        p[i] = 0x7FC07FC0u;
    }
}
