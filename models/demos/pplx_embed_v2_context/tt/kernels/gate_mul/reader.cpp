// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of gate_mul (attn role, -PPLX): tiles [start, start + count) of attn and gate (same page layout),
// in blocks of up to BLK tiles (all reads of a block in flight, one barrier per block).
// Compile-time args: BLK, TensorAccessorArgs(attn), (gate)
// Runtime args: attn_addr, gate_addr, count, start

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t start = get_arg_val<uint32_t>(3);
    constexpr uint32_t BLK = get_compile_time_arg_val(0);
    constexpr auto a_args = TensorAccessorArgs<1>();
    constexpr auto g_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    Noc noc;
    CircularBuffer cb_a(tt::CBIndex::c_0);
    CircularBuffer cb_g(tt::CBIndex::c_1);
    const uint32_t a_bytes = get_tile_size(tt::CBIndex::c_0);
    const uint32_t g_bytes = get_tile_size(tt::CBIndex::c_1);
    const auto a = TensorAccessor(a_args, a_addr);
    const auto g = TensorAccessor(g_args, g_addr);

    for (uint32_t t0 = start; t0 < start + count; t0 += BLK) {
        const uint32_t nb = (start + count - t0) < BLK ? (start + count - t0) : BLK;
        cb_g.reserve_back(nb);
        cb_a.reserve_back(nb);
        for (uint32_t i = 0; i < nb; ++i) {
            noc.async_read(g, cb_g, g_bytes, {.page_id = t0 + i}, {.offset_bytes = i * g_bytes});
            noc.async_read(a, cb_a, a_bytes, {.page_id = t0 + i}, {.offset_bytes = i * a_bytes});
        }
        noc.async_read_barrier();
        cb_g.push_back(nb);
        cb_a.push_back(nb);
    }
}
