// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN causal conv, writer: output tile (r, c) -> q / k / v by column range (column tiles [0, Qt), [Qt, Qt+Kt),
// [Qt+Kt, Qt+Kt+Vt)), page r * width_t + local column; batches never straddle the CB end.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t Qt = get_compile_time_arg_val(1);
    constexpr uint32_t Kt = get_compile_time_arg_val(2);
    constexpr uint32_t Vt = get_compile_time_arg_val(3);
    constexpr uint32_t OD = get_compile_time_arg_val(4);  // cb_out depth
    constexpr uint32_t OB = get_compile_time_arg_val(5);  // max write batch
    constexpr auto q_args = TensorAccessorArgs<6>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t l_start = get_arg_val<uint32_t>(3);
    const uint32_t l_count = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_out = 16;
    const auto q_acc = TensorAccessor(q_args, q_addr);
    const auto k_acc = TensorAccessor(k_args, k_addr);
    const auto v_acc = TensorAccessor(v_args, v_addr);
    Noc noc;
    DataflowBuffer out(cb_out);
    const uint32_t tb = out.get_entry_size();
    uint32_t pos = 0;
    for (uint32_t i = 0; i < l_count;) {
        uint32_t n = l_count - i;
        n = n < OB ? n : OB;
        n = n < OD - pos ? n : OD - pos;
        out.wait_front(n);
        for (uint32_t t = 0; t < n; t++) {
            const uint32_t L = l_start + i + t;
            const uint32_t c = L / R, r = L % R;
            if (c < Qt) {
                noc.async_write(out, q_acc, tb, {.offset_bytes = t * tb}, {.page_id = r * Qt + c});
            } else if (c < Qt + Kt) {
                noc.async_write(out, k_acc, tb, {.offset_bytes = t * tb}, {.page_id = r * Kt + (c - Qt)});
            } else {
                noc.async_write(out, v_acc, tb, {.offset_bytes = t * tb}, {.page_id = r * Vt + (c - Qt - Kt)});
            }
        }
        noc.async_writes_flushed();
        out.pop_front(n);
        pos = (pos + n) % OD;
        i += n;
    }
    noc.async_write_barrier();
}
