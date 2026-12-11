// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer for readout_prep_compute.cpp: unit u's q features (cb_qn) and gate (cb_g, GATE), 4 bf16 tiles each, to
// pages 4 u .. 4 u + 3 of the unit-major `[1, 1, 32 units, 128]` features and gate tensors.
//
// Compile-time args: GATE, then the tensor accessor args of the features and the gate.
// Common runtime args: features, gate addresses. Runtime args: first unit, number of units.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_qn = 5;
constexpr uint32_t cb_g = 7;
constexpr uint32_t HEAD_TILES = 4;
}  // namespace

void kernel_main() {
    const uint32_t qn_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    constexpr bool GATE = get_compile_time_arg_val(0) != 0;
    constexpr auto qn_args = TensorAccessorArgs<1>();
    constexpr auto g_args = TensorAccessorArgs<qn_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer qn_buf(cb_qn);
    DataflowBuffer g_buf(GATE ? cb_g : cb_qn);
    const uint32_t bytes = qn_buf.get_entry_size();
    const auto qn = TensorAccessor(qn_args, qn_addr);
    const auto gate = TensorAccessor(g_args, g_addr);

    for (uint32_t u = first; u < first + count; ++u) {
        if constexpr (GATE) {
            g_buf.wait_front(HEAD_TILES);
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                noc.async_write(g_buf, gate, bytes, {.offset_bytes = c * bytes}, {.page_id = u * HEAD_TILES + c});
            }
        }
        qn_buf.wait_front(HEAD_TILES);
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            noc.async_write(qn_buf, qn, bytes, {.offset_bytes = c * bytes}, {.page_id = u * HEAD_TILES + c});
        }
        noc.async_writes_flushed();
        if constexpr (GATE) {
            g_buf.pop_front(HEAD_TILES);
        }
        qn_buf.pop_front(HEAD_TILES);
    }
    noc.async_write_barrier();
}
