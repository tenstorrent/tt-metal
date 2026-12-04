// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gated norm, PIPELINED reader (, PPLX_GNORM_PIPE=1): same work items / CB contract as
// gnorm_reader.cpp, but up to LA work items of o and z in flight (one NoC transaction id per CB slot) instead of one
// item per read barrier: the op was latency-bound on its data movement (no-math passthru 0.103 ms at 8x512, o in
// bfp8 gave nothing, /). The o / z CBs hold NB items (NB >= LA + 1).
#include <cstdint>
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
    constexpr uint32_t FOLD = get_compile_time_arg_val(5);
    constexpr auto o_args = TensorAccessorArgs<6>();
    constexpr auto z_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t NB = get_compile_time_arg_val(c_args.next_compile_time_args_offset());
    constexpr uint32_t LA = NB - 1;  // items in flight
    static_assert(NB >= 2 && NB <= 8);
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t z_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t c_addr = get_arg_val<uint32_t>(3);
    const uint32_t wi_start = get_arg_val<uint32_t>(4);
    const uint32_t wi_count = get_arg_val<uint32_t>(5);
    const uint32_t rep = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_o = 0, cb_z = 1, cb_w = 2, cb_c = 3;
    const uint32_t ob = get_tile_size(cb_o), zb = get_tile_size(cb_z), wb = get_tile_size(cb_w);
    const auto o_acc = TensorAccessor(o_args, o_addr, ob);
    const auto z_acc = TensorAccessor(z_args, z_addr, zb);
    const auto w_acc = TensorAccessor(w_args, w_addr, wb);
    const auto c_acc = TensorAccessor(c_args, c_addr, get_tile_size(cb_c));
    const uint8_t noc = noc_index;

    cb_reserve_back(cb_w, Vt);
    cb_reserve_back(cb_c, 1);
    noc_async_read_set_trid(15);
    for (uint32_t vt = 0; vt < Vt; vt++) {
        noc_async_read(w_acc.get_noc_addr(rep * Vt + vt, 0, noc), get_write_ptr(cb_w) + vt * wb, wb, noc);
    }
    noc_async_read(c_acc.get_noc_addr(rep, 0, noc), get_write_ptr(cb_c), get_tile_size(cb_c), noc);
    noc_async_read_barrier_with_trid(15);
    cb_push_back(cb_w, Vt);
    cb_push_back(cb_c, 1);

    // slot k of the o / z rings (CBs are fresh at launch: the write pointer starts at the ring base)
    const uint32_t o0 = get_write_ptr(cb_o), z0 = get_write_ptr(cb_z);
    uint32_t pushed = 0;
    auto issue = [&](uint32_t i) {
        const uint32_t wi = wi_start + i;
        const uint32_t bh = wi / Mt;
        const uint32_t mt = wi % Mt;
        const uint32_t b = bh / H;
        const uint32_t h = bh % H;
        const uint32_t o_base = ((b / FOLD * H + h) * (FOLD * Mt) + (b % FOLD) * Mt + mt) * Vt;
        const uint32_t z_base = (b * Mt + mt) * Wt + goff + h * Vt;
        // pages free from the write pointer for items pushed .. i
        cb_reserve_back(cb_o, (i - pushed + 1) * Vt);
        cb_reserve_back(cb_z, (i - pushed + 1) * Vt);
        const uint32_t slot = i % NB;
        const uint32_t od = o0 + slot * Vt * ob, zd = z0 + slot * Vt * zb;
        noc_async_read_set_trid(slot + 1);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            noc_async_read(o_acc.get_noc_addr(o_base + vt, 0, noc), od + vt * ob, ob, noc);
            noc_async_read(z_acc.get_noc_addr(z_base + vt, 0, noc), zd + vt * zb, zb, noc);
        }
    };
    for (uint32_t i = 0; i < LA && i < wi_count; i++) {
        issue(i);
    }
    for (uint32_t i = 0; i < wi_count; i++) {
        noc_async_read_barrier_with_trid(i % NB + 1);
        cb_push_back(cb_o, Vt);
        cb_push_back(cb_z, Vt);
        pushed = i + 1;
        if (i + LA < wi_count) {
            issue(i + LA);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
