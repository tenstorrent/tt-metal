// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_SWIGLU_GLUE (tt/fused_swiglu_glue.py). Same kernel as the ttsim bench case swiglu_glue (bit-exact vs the
// stock chain on the simulator). Fused SwiGLU glue, reader: the two slices of the unfused chain become addressing. gu
// is [.., T, 2*ic] TILE bf16, interleaved; output tile o = (tile row r, column j) needs gu tile r*2*half_w + j (gate
// half) and that id + half_w (up half). API idiom of the stock interleaved reader
// (ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_interleaved_start_id.cpp).
//
// Compile-time args: 0 cb_gate, 1 cb_up, 2 half_w (ic / 32), 3+ gu's TensorAccessorArgs
// Runtime args:      0 gu address, 1 output tiles of this core, 2 first output tile of this core
// SG_BROKEN_NOPUSH:  deliberately broken variant: the up tile is never pushed, so compute waits forever (S3 check).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_gate = get_compile_time_arg_val(0);
    constexpr uint32_t cb_up = get_compile_time_arg_val(1);
    constexpr uint32_t half_w = get_compile_time_arg_val(2);
    constexpr auto src_args = TensorAccessorArgs<3>();

    const uint32_t page_bytes = get_local_cb_interface(cb_gate).fifo_page_size;
    const auto src = TensorAccessor(src_args, src_addr);

    Noc noc;
    DataflowBuffer gate(cb_gate);
    DataflowBuffer up(cb_up);

    for (uint32_t o = start; o < start + n; ++o) {
        const uint32_t gate_id = (o / half_w) * 2 * half_w + (o % half_w);
        gate.reserve_back(1);
        up.reserve_back(1);
        noc.async_read(src, gate, page_bytes, {.page_id = gate_id}, {.offset_bytes = 0});
        noc.async_read(src, up, page_bytes, {.page_id = gate_id + half_w}, {.offset_bytes = 0});
        noc.async_read_barrier();
        gate.push_back(1);
#ifndef SG_BROKEN_NOPUSH
        up.push_back(1);
#endif
    }
}
