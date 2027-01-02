// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer for readout_prep_compute.cpp: unit u's gate (cb_g) and q features (cb_qn), 4 bf16 tiles each, to the L1 of
// the core that reads unit u out (the readout's split: `units` over `cores` row-major cores, the first
// `units % cores` taking one more), slot s = u - that core's first unit, at `l1_addr + 8 s tile_bytes` (features,
// then the gate).
//
// Common runtime args: the L1 buffer address, units, cores, then per readout core its NoC coordinates x | y << 8.
// Runtime args: first unit, number of units.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"

namespace {
constexpr uint32_t cb_qn = 5;
constexpr uint32_t cb_g = 7;
constexpr uint32_t HEAD_TILES = 4;
constexpr uint32_t CORE_TABLE = 3;  // first common arg of the core table
}  // namespace

void kernel_main() {
    const uint32_t l1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t units = get_common_arg_val<uint32_t>(1);
    const uint32_t cores = get_common_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    DataflowBuffer qn_buf(cb_qn);
    DataflowBuffer g_buf(cb_g);
    const uint32_t bytes = qn_buf.get_entry_size();
    const uint32_t base = units / cores;
    const uint32_t extra = units % cores;
    const uint32_t big = extra * (base + 1);  // units on the cores taking one more

    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t core = u < big ? u / (base + 1) : extra + (u - big) / base;
        const uint32_t slot = u < big ? u % (base + 1) : (u - big) % base;
        const uint32_t xy = get_common_arg_val<uint32_t>(CORE_TABLE + core);
        const uint64_t dst = get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, l1_addr + slot * 2 * HEAD_TILES * bytes);
        g_buf.wait_front(HEAD_TILES);
        noc_async_write(g_buf.get_read_ptr(), dst + HEAD_TILES * bytes, HEAD_TILES * bytes);
        qn_buf.wait_front(HEAD_TILES);
        noc_async_write(qn_buf.get_read_ptr(), dst, HEAD_TILES * bytes);
        noc_async_writes_flushed();
        g_buf.pop_front(HEAD_TILES);
        qn_buf.pop_front(HEAD_TILES);
    }
    noc_async_write_barrier();
}
