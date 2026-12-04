// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gated norm, writer: Vt output tiles per work item into token-major [B*S, H*Vt] bf16.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t Vt = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t Mt = get_compile_time_arg_val(2);
    constexpr uint32_t FLUSH_ONLY = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t wi_start = get_arg_val<uint32_t>(1);
    const uint32_t wi_count = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;
    const auto out_acc = TensorAccessor(out_args, out_addr);
    Noc noc;
    DataflowBuffer out(cb_out);
    const uint32_t tb = out.get_entry_size();
    for (uint32_t i = 0; i < wi_count; i++) {
        const uint32_t wi = wi_start + i;
        const uint32_t bh = wi / Mt;
        const uint32_t mt = wi % Mt;
        const uint32_t b = bh / H;
        const uint32_t h = bh % H;
        const uint32_t base = (b * Mt + mt) * H * Vt + h * Vt;
        out.wait_front(Vt);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            noc.async_write(out, out_acc, tb, {.offset_bytes = vt * tb}, {.page_id = base + vt});
        }
        if constexpr (FLUSH_ONLY) {
            noc.async_writes_flushed();  // data has left L1: the slots can be reused; completion checked once at the end
        } else {
            noc.async_write_barrier();
        }
        out.pop_front(Vt);
    }
    noc.async_write_barrier();
}
