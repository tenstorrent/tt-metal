// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer for readout_prep_compute.cpp: unit u's q features (cb_qn) and gate (cb_g, GATE), 4 bf16 tiles each.
//
// L1 = 0: to pages 4 u .. 4 u + 3 of the unit-major `[1, 1, 32 units, 128]` features and gate tensors.
// L1 = 1: to the L1 of the core that reads unit u out (`readout_fused`'s split: `units` over `cores` row-major
//    cores, the first `units % cores` taking one more), slot s = u - that core's first unit, at
//    `l1_addr + 8 s tile_bytes` (features, then the gate).
//
// Compile-time args: GATE, L1, then the tensor accessor args of the features and the gate.
// Common runtime args: features, gate addresses; with L1 the L1 buffer address, units, cores, then per readout core
// its NoC coordinates x | y << 8. Runtime args: first unit, number of units.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_qn = 5;
constexpr uint32_t cb_g = 7;
constexpr uint32_t HEAD_TILES = 4;
constexpr uint32_t L1_TABLE = 5;  // first common arg of the core table
}  // namespace

void kernel_main() {
    const uint32_t qn_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    constexpr bool GATE = get_compile_time_arg_val(0) != 0;
    constexpr bool L1 = get_compile_time_arg_val(1) != 0;
    constexpr auto qn_args = TensorAccessorArgs<2>();
    constexpr auto g_args = TensorAccessorArgs<qn_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer qn_buf(cb_qn);
    DataflowBuffer g_buf(GATE ? cb_g : cb_qn);
    const uint32_t bytes = qn_buf.get_entry_size();
    const auto qn = TensorAccessor(qn_args, qn_addr);
    const auto gate = TensorAccessor(g_args, g_addr);
    uint32_t l1_addr = 0, base = 0, extra = 0;
    if constexpr (L1) {
        l1_addr = get_common_arg_val<uint32_t>(2);
        const uint32_t units = get_common_arg_val<uint32_t>(3);
        const uint32_t cores = get_common_arg_val<uint32_t>(4);
        base = units / cores;
        extra = units % cores;
    }

    for (uint32_t u = first; u < first + count; ++u) {
        uint64_t dst = 0;
        if constexpr (L1) {
            // The readout core of unit u and the unit's slot there.
            const uint32_t big = extra * (base + 1);
            const uint32_t core = u < big ? u / (base + 1) : extra + (u - big) / base;
            const uint32_t slot = u < big ? u % (base + 1) : (u - big) % base;
            const uint32_t xy = get_common_arg_val<uint32_t>(L1_TABLE + core);
            dst = get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, l1_addr + slot * 2 * HEAD_TILES * bytes);
        }
        if constexpr (GATE) {
            g_buf.wait_front(HEAD_TILES);
            if constexpr (L1) {
                noc_async_write(g_buf.get_read_ptr(), dst + HEAD_TILES * bytes, HEAD_TILES * bytes);
            } else {
                for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                    noc.async_write(g_buf, gate, bytes, {.offset_bytes = c * bytes}, {.page_id = u * HEAD_TILES + c});
                }
            }
        }
        qn_buf.wait_front(HEAD_TILES);
        if constexpr (L1) {
            noc_async_write(qn_buf.get_read_ptr(), dst, HEAD_TILES * bytes);
        } else {
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                noc.async_write(qn_buf, qn, bytes, {.offset_bytes = c * bytes}, {.page_id = u * HEAD_TILES + c});
            }
        }
        noc.async_writes_flushed();
        if constexpr (L1) {
            noc_async_writes_flushed();
        }
        if constexpr (GATE) {
            g_buf.pop_front(HEAD_TILES);
        }
        qn_buf.pop_front(HEAD_TILES);
    }
    noc.async_write_barrier();
    if constexpr (L1) {
        noc_async_write_barrier();
    }
}
