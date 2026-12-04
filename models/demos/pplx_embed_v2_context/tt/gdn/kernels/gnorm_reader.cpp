// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gated norm, reader: per work item (b*H + h, mt) the Vt tiles of o (head-major [BH, S, V] fp32) and
// of z (token-major [B*S, Wt] bf16, head h at column tiles goff + h*Vt); once: the row-replicated norm weight (Vt
// tiles) and the 1/V tile (mean through a matmul).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t Vt = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t Mt = get_compile_time_arg_val(2);
    constexpr uint32_t Wt = get_compile_time_arg_val(3);
    constexpr uint32_t goff = get_compile_time_arg_val(4);
    constexpr uint32_t FOLD = get_compile_time_arg_val(5);  // o from f-row-folded sequences: [(B/f)*H, f*S, V]
    constexpr auto o_args = TensorAccessorArgs<6>();
    constexpr auto z_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t z_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t c_addr = get_arg_val<uint32_t>(3);
    const uint32_t wi_start = get_arg_val<uint32_t>(4);
    const uint32_t wi_count = get_arg_val<uint32_t>(5);
    const uint32_t rep = get_arg_val<uint32_t>(6);  // GNORM_STAGGER: this core's copy of w / 1/V

    constexpr uint32_t cb_o = 0, cb_z = 1, cb_w = 2, cb_c = 3;
    const auto o_acc = TensorAccessor(o_args, o_addr);
    const auto z_acc = TensorAccessor(z_args, z_addr);
    const auto w_acc = TensorAccessor(w_args, w_addr);
    const auto c_acc = TensorAccessor(c_args, c_addr);
    Noc noc;
    DataflowBuffer o(cb_o);
    DataflowBuffer z(cb_z);
    DataflowBuffer w(cb_w);
    DataflowBuffer c(cb_c);
    const uint32_t ob = o.get_entry_size(), zb = z.get_entry_size(), wb = w.get_entry_size();

    w.reserve_back(Vt);
    for (uint32_t vt = 0; vt < Vt; vt++) {
        noc.async_read(w_acc, w, wb, {.page_id = rep * Vt + vt}, {.offset_bytes = vt * wb});
    }
    c.reserve_back(1);
    noc.async_read(c_acc, c, c.get_entry_size(), {.page_id = rep}, {.offset_bytes = 0});
    noc.async_read_barrier();
    w.push_back(Vt);
    c.push_back(1);

    for (uint32_t i = 0; i < wi_count; i++) {
        const uint32_t wi = wi_start + i;
        const uint32_t bh = wi / Mt;
        const uint32_t mt = wi % Mt;
        const uint32_t b = bh / H;
        const uint32_t h = bh % H;
        const uint32_t o_base = ((b / FOLD * H + h) * (FOLD * Mt) + (b % FOLD) * Mt + mt) * Vt;
        const uint32_t z_base = (b * Mt + mt) * Wt + goff + h * Vt;
        o.reserve_back(Vt);
        z.reserve_back(Vt);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            noc.async_read(o_acc, o, ob, {.page_id = o_base + vt}, {.offset_bytes = vt * ob});
            noc.async_read(z_acc, z, zb, {.page_id = z_base + vt}, {.offset_bytes = vt * zb});
        }
        noc.async_read_barrier();
        o.push_back(Vt);
        z.push_back(Vt);
    }
}
