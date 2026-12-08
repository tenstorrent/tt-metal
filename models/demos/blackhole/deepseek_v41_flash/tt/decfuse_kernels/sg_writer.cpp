// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_SWIGLU_GLUE (tt/fused_swiglu_glue.py). Same kernel as the ttsim bench case swiglu_glue (bit-exact vs the
// stock chain on the simulator). Fused SwiGLU glue, writer: act tiles from cb_out to the [.., T, ic] TILE bf16 output,
// interleaved. API idiom of the stock interleaved writer
// (ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp); ends with a
// write barrier so no write is in flight when the next program starts on these cores.
//
// Compile-time args: 0 cb_out, 1+ the output's TensorAccessorArgs
// Runtime args:      0 output address, 1 tiles of this core, 2 first output tile of this core

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto dst_args = TensorAccessorArgs<1>();

    const uint32_t page_bytes = get_local_cb_interface(cb_out).fifo_page_size;
    const auto dst = TensorAccessor(dst_args, dst_addr);

    Noc noc;
    DataflowBuffer out(cb_out);

    for (uint32_t o = start; o < start + n; ++o) {
        out.wait_front(1);
        noc.async_write(out, dst, page_bytes, {}, {.page_id = o});
        noc.async_writes_flushed();
        out.pop_front(1);
    }
    noc.async_write_barrier();
}
