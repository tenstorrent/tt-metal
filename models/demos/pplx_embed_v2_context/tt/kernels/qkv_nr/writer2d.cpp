// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// qkv_nr 2D, writer (NOC_1): the core's head (h < NQ: q, < NQ + NKV: k, else v) for every owned row,
// Dt tiles per row, head-major as tt/kernels/qkv_nr/writer.cpp (no bias-channel pad tiles: the pad route keeps the 1D
// kernel).
// PADT = 1 ( bias channel, PPLX_QKVNR_PAD2D): every head row gets a (Dt+1)-th tile as the 1D writer: q heads cst[0],
// k heads kb[row], v heads cst[1]; cb 27 is a 3-page scratch (0 cst[0], 1 cst[1], 2 the current row's kb tile).
// CTAs: Dt, NQ, NKV, Rt, Rs, TensorAccessorArgs q, k, v, PADT, TensorAccessorArgs cst, kb.
// RTAs: q, k, v addrs, row0, nrows, head, cst addr, kb addr

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

#include "q2_prof.hpp"

void kernel_main() {
    Q2INIT();
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t row0 = get_arg_val<uint32_t>(3);
    const uint32_t nrows = get_arg_val<uint32_t>(4);
    const uint32_t h = get_arg_val<uint32_t>(5);
    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t NQ = get_compile_time_arg_val(1);
    constexpr uint32_t NKV = get_compile_time_arg_val(2);
    constexpr uint32_t Rt = get_compile_time_arg_val(3);  // tile rows of x (one sequence when Rs == 0)
    constexpr uint32_t Rs = get_compile_time_arg_val(4);  // tile rows per sequence (batched layout), 0 = one sequence
    constexpr auto q_args = TensorAccessorArgs<5>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr uint32_t PADT = get_compile_time_arg_val(v_args.next_compile_time_args_offset());
    constexpr auto c_args = TensorAccessorArgs<v_args.next_compile_time_args_offset() + 1>();
    constexpr auto kb_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr uint32_t Do = Dt + PADT;  // output tiles per head row
    // XW (reader2d.cpp): on the x sender this writer reads x / cos / sin rows (NOC1) into the slots the reader
    // grants (local sem 4), reporting rows landed (sem 5); serviced while it polls for output tiles.
    constexpr uint32_t XWO = kb_args.next_compile_time_args_offset();
    constexpr bool XW = get_compile_time_arg_val(XWO) != 0;
    constexpr uint32_t Kt = get_compile_time_arg_val(XWO + 1);
    constexpr uint32_t XD = get_compile_time_arg_val(XWO + 2);
    constexpr auto x_args = TensorAccessorArgs<XWO + 3>();
    constexpr auto cs_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sn_args = TensorAccessorArgs<cs_args.next_compile_time_args_offset()>();
    const bool xw_on = XW && get_arg_val<uint32_t>(11) != 0;
    const auto xa = TensorAccessor(x_args, get_arg_val<uint32_t>(8));
    const auto ca = TensorAccessor(cs_args, get_arg_val<uint32_t>(9));
    const auto sa = TensorAccessor(sn_args, get_arg_val<uint32_t>(10));
    const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
    const uint32_t cbytes = get_tile_size(tt::CBIndex::c_2);
    const uint32_t xbase = CircularBuffer(tt::CBIndex::c_0).get_write_ptr();
    const uint32_t cbase = CircularBuffer(tt::CBIndex::c_2).get_write_ptr();
    const uint32_t sbase = CircularBuffer(tt::CBIndex::c_3).get_write_ptr();
    volatile tt_l1_ptr uint32_t* grant = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    uint32_t issued = 0;
    auto service = [&]() {
        while (issued < nrows && issued < *grant) {
            const uint32_t row = row0 + issued;
            const uint32_t xo = xbase + (issued % XD) * Kt * xb;
            const uint32_t co = cbase + (issued % XD) * Dt * cbytes;
            const uint32_t so = sbase + (issued % XD) * Dt * cbytes;
            for (uint32_t kk = 0; kk < Kt; ++kk) {
                noc_async_read(xa.get_noc_addr(row * Kt + kk), xo + kk * xb, xb);
            }
            for (uint32_t j = 0; j < Dt; ++j) {
                noc_async_read(ca.get_noc_addr(row * Dt + j), co + j * cbytes, cbytes);
                noc_async_read(sa.get_noc_addr(row * Dt + j), so + j * cbytes, cbytes);
            }
            noc_async_read_barrier();
            ++issued;
            *landed = issued;
        }
    };

    Noc noc;
    CircularBuffer cb_o(tt::CBIndex::c_16);
    const uint32_t ob = get_tile_size(tt::CBIndex::c_16);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto k = TensorAccessor(k_args, k_addr);
    const auto v = TensorAccessor(v_args, v_addr);
    uint32_t pad_l1 = 0;
    const auto kbt = TensorAccessor(kb_args, get_arg_val<uint32_t>(7));
    if constexpr (PADT) {
        CircularBuffer cb_p(tt::CBIndex::c_27);
        pad_l1 = cb_p.get_write_ptr();
        const auto cst = TensorAccessor(c_args, get_arg_val<uint32_t>(6));
        noc_async_read_page(0, cst, pad_l1);
        noc_async_read_page(1, cst, pad_l1 + ob);
        noc_async_read_barrier();
    }

    Q2S(q2_tot);
    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t row = row0 + r;
        uint32_t b = 0, rr = row, rows = Rt;
        if constexpr (Rs > 0) {
            constexpr uint32_t rs = Rs > 0 ? Rs : 1;
            b = row / rs;
            rr = row % rs;
            rows = rs;
        }
        if constexpr (PADT) {
            if (h >= NQ && h < NQ + NKV) {  // k head: this row's key-bias tile (slot 2 is free: last row flushed)
                noc_async_read_page(row, kbt, pad_l1 + 2 * ob);
                noc_async_read_barrier();
            }
        }
        if constexpr (XW) {
            if (xw_on) {
                while (!cb_pages_available_at_front(tt::CBIndex::c_16, Dt)) {
                    service();
                }
            }
        }
        Q2S(q2_w);
        cb_o.wait_front(Dt);
        Q2A(0, q2_w);
        Q2S(q2_o);
        for (uint32_t d = 0; d < Dt; ++d) {
            const uint32_t off = d * ob;
            if (h < NQ) {
                noc.async_write(cb_o, q, ob, {.offset_bytes = off}, {.page_id = ((b * NQ + h) * rows + rr) * Do + d});
            } else if (h < NQ + NKV) {
                noc.async_write(cb_o, k, ob, {.offset_bytes = off}, {.page_id = ((b * NKV + h - NQ) * rows + rr) * Do + d});
            } else {
                noc.async_write(
                    cb_o, v, ob, {.offset_bytes = off}, {.page_id = ((b * NKV + h - NQ - NKV) * rows + rr) * Do + d});
            }
        }
        if constexpr (PADT) {
            if (h < NQ) {
                noc_async_write_page(((b * NQ + h) * rows + rr) * Do + Dt, q, pad_l1);
            } else if (h < NQ + NKV) {
                noc_async_write_page(((b * NKV + h - NQ) * rows + rr) * Do + Dt, k, pad_l1 + 2 * ob);
            } else {
                noc_async_write_page(((b * NKV + h - NQ - NKV) * rows + rr) * Do + Dt, v, pad_l1 + ob);
            }
        }
        noc.async_writes_flushed();
        Q2A(1, q2_o);
        cb_o.pop_front(Dt);
    }
    noc.async_write_barrier();
    Q2A(6, q2_tot);
    Q2DUMP();
}
