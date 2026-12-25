// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// qkv projection + qk_norm_rope fused, writer (RISCV_1, NOC_1), in the compute order:
// per head h (q heads, k heads, v heads): q/k heads -> per owned row Dt tiles; v heads -> per half panel (pw tiles)
// per owned row. Output pages as tt/kernels/qk_norm_rope/writer.cpp: Rs > 0 batched [B, H, S, D] (S = Rs tiles),
// Rs = 0 packed [1, H, N, D] (Rt rows).
// CTAs: Dt, pw, NQ, NKV, Rt, Rs, TensorAccessorArgs q, k, v, PADT, TensorAccessorArgs cst, kb.
// RTAs: q, k, v addrs, row0, nrows, h_first, h_last, cst addr, kb addr
// PADT = 1 (bias channel): every head row gets a 9th tile (out row stride Dt + 1 tiles): q heads the constant
// tile cst[0] (col 0 = 1), k heads the key-bias tile kb[row] (col 0 = 0 / -1e9 on padded keys), v heads cst[1] (0).
// The SDPA then runs with D = 288 and no mask: score += 1 * bias.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

#ifndef HEADS
#define HEADS 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
#endif
constexpr uint8_t kHead[] = {HEADS};  // place in the order of work -> head (the q heads, then the k, then the v heads)

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t row0 = get_arg_val<uint32_t>(3);
    const uint32_t nrows = get_arg_val<uint32_t>(4);
    const uint32_t h_first = get_arg_val<uint32_t>(5);  // balanced ownership, as compute.cpp
    const uint32_t h_last = get_arg_val<uint32_t>(6);
    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr uint32_t NQ = get_compile_time_arg_val(2);
    constexpr uint32_t NKV = get_compile_time_arg_val(3);
    constexpr uint32_t Rt = get_compile_time_arg_val(4);
    constexpr uint32_t Rs = get_compile_time_arg_val(5);
    constexpr auto q_args = TensorAccessorArgs<6>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr uint32_t PADT = get_compile_time_arg_val(v_args.next_compile_time_args_offset());
    constexpr auto c_args = TensorAccessorArgs<v_args.next_compile_time_args_offset() + 1>();
    constexpr auto kb_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    // WREAD (reader.cpp): on the weight sender this writer reads the weight panels from DRAM (NOC1) into the
    // weight CB slots (slot p % WD) as the reader grants them (sem 2 = go) and reports them landed (sem 3), polled while
    // it waits for output tiles.
    constexpr uint32_t WOFF = kb_args.next_compile_time_args_offset();
    constexpr bool WREAD = get_compile_time_arg_val(WOFF) != 0;
    constexpr uint32_t Kt = get_compile_time_arg_val(WOFF + 1);
    constexpr uint32_t Nt = get_compile_time_arg_val(WOFF + 2);
    constexpr uint32_t NPAN = get_compile_time_arg_val(WOFF + 3);
    constexpr uint32_t WD = get_compile_time_arg_val(WOFF + 4);
    constexpr auto w_args = TensorAccessorArgs<WOFF + 5>();
    constexpr uint32_t GOFF = w_args.next_compile_time_args_offset();
    constexpr uint32_t P0 = get_compile_time_arg_val(GOFF);  // first weight panel and places [H0, H1) of this group of cores
    constexpr uint32_t H0 = get_compile_time_arg_val(GOFF + 1);
    constexpr uint32_t H1 = get_compile_time_arg_val(GOFF + 2);
    // weight panel p of this group: HP panels per head
    constexpr uint32_t HP = Dt / pw;
    auto panel = [](uint32_t p) { return kHead[(P0 + p) / HP] * HP + (P0 + p) % HP; };
    constexpr uint32_t Do = Dt + PADT;  // output tiles per head row

    Noc noc;
    CircularBuffer cb_o(tt::CBIndex::c_16);
    const uint32_t ob = get_tile_size(tt::CBIndex::c_16);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto k = TensorAccessor(k_args, k_addr);
    const auto v = TensorAccessor(v_args, v_addr);
    // pad tiles: cb 27 pages 0 (q const), 1 (v zero), 2 + r (k bias of owned row r)
    uint32_t pad_l1 = 0;
    if constexpr (PADT) {
        CircularBuffer cb_p(tt::CBIndex::c_27);
        pad_l1 = cb_p.get_write_ptr();
        const auto cst = TensorAccessor(c_args, get_arg_val<uint32_t>(7));
        noc_async_read_page(0, cst, pad_l1);
        noc_async_read_page(1, cst, pad_l1 + ob);
        // the owned rows' k-bias tiles, once (pages 2 .. 2 + nrows)
        const auto kbt = TensorAccessor(kb_args, get_arg_val<uint32_t>(8));
        for (uint32_t r = 0; r < nrows; ++r) {
            noc_async_read_page(row0 + r, kbt, pad_l1 + (2 + r) * ob);
        }
        noc_async_read_barrier();
    }

    const bool wsend = WREAD && get_arg_val<uint32_t>(10) != 0;
    const auto wa = TensorAccessor(w_args, get_arg_val<uint32_t>(9));
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const uint32_t wslot0 = CircularBuffer(tt::CBIndex::c_1).get_write_ptr();
    volatile tt_l1_ptr uint32_t* wgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* wlanded = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    uint32_t wnext = 0;
    auto pump = [&]() {
        if (!wsend) {
            return;
        }
        while (wnext < NPAN) {
            invalidate_l1_cache();
            if (*wgo <= wnext) {
                return;
            }
            const uint32_t pan = panel(wnext);
            const uint32_t dst = wslot0 + (wnext % WD) * (Kt * pw) * wb;
            for (uint32_t k = 0; k < Kt; ++k) {
                for (uint32_t c = 0; c < pw; ++c) {
                    noc_async_read(wa.get_noc_addr(k * Nt + pan * pw + c), dst + (k * pw + c) * wb, wb);
                }
            }
            noc_async_read_barrier();
            ++wnext;
            noc_semaphore_set(wlanded, wnext);
        }
    };
    pump();

    for (uint32_t at = H0; at < H1; ++at) {
        const uint32_t h = kHead[at];
        const uint32_t nhalf = h < NQ + NKV ? 1 : Dt / pw;
        const uint32_t ntiles = h < NQ + NKV ? Dt : pw;
        for (uint32_t half = 0; half < nhalf; ++half) {
            const uint32_t rb = (nrows == 0 || at >= h_first) ? 0 : 1;
            const uint32_t re = (nrows == 0 || at <= h_last) ? nrows : nrows - 1;
            for (uint32_t r = rb; r < re; ++r) {
                const uint32_t row = row0 + r;
                uint32_t b = 0, rr = row, rows = Rt;
                if constexpr (Rs > 0) {
                    constexpr uint32_t rs = Rs > 0 ? Rs : 1;
                    b = row / rs;
                    rr = row % rs;
                    rows = rs;
                }
                if (wsend) {
                    while (!cb_o.pages_available_at_front(ntiles)) {
                        pump();
                    }
                }
                cb_o.wait_front(ntiles);
                for (uint32_t d = 0; d < ntiles; ++d) {
                    const uint32_t off = d * ob;
                    if (h < NQ) {
                        noc.async_write(cb_o, q, ob, {.offset_bytes = off}, {.page_id = ((b * NQ + h) * rows + rr) * Do + d});
                    } else if (h < NQ + NKV) {
                        noc.async_write(
                            cb_o, k, ob, {.offset_bytes = off}, {.page_id = ((b * NKV + h - NQ) * rows + rr) * Do + d});
                    } else {
                        noc.async_write(
                            cb_o,
                            v,
                            ob,
                            {.offset_bytes = off},
                            {.page_id = ((b * NKV + h - NQ - NKV) * rows + rr) * Do + half * pw + d});
                    }
                }
                if constexpr (PADT) {
                    if (h < NQ) {
                        noc_async_write_page(((b * NQ + h) * rows + rr) * Do + Dt, q, pad_l1);
                    } else if (h < NQ + NKV) {
                        noc_async_write_page(((b * NKV + h - NQ) * rows + rr) * Do + Dt, k, pad_l1 + (2 + r) * ob);
                    } else if (half + 1 == nhalf) {
                        noc_async_write_page(((b * NKV + h - NQ - NKV) * rows + rr) * Do + Dt, v, pad_l1 + ob);
                    }
                }
                noc.async_writes_flushed();
                cb_o.pop_front(ntiles);
            }
        }
    }
    while (wsend && wnext < NPAN) {
        pump();
    }
    noc.async_write_barrier();
}
