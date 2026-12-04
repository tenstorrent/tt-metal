// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gated projection writer (attn role, -PPLX; as tt/kernels/mm_row/writer.cpp): per panel and owned row, pw
// output tiles at columns p * pw.
// CTAs: Nt, pw, n_panels, DBG, TensorAccessorArgs(y), NA, AHD, RMAX, TensorAccessorArgs(attn). RTAs: y_addr, row0,
// nrows, attn_addr.
// NA > 0 -> this kernel (NOC 1) reads the owned rows' attn tiles per panel (cb 2, NA panels deep, NA - 1 ahead)
// instead of the reader, whose per-panel attn read (all cores at once, DRAM-contended) sat between the weight
// handshakes. Compute pops panel p's attn
// right after its last output push, so reading attn(p + NA) after draining out(p) cannot deadlock.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t nrows = get_arg_val<uint32_t>(2);
    const uint32_t p_first = get_arg_val<uint32_t>(4);  // UNITS (row, panel) ownership, as compute.cpp
    const uint32_t p_last = get_arg_val<uint32_t>(5);
    auto rb_of = [&](uint32_t p) { return (nrows == 0 || p >= p_first) ? 0u : 1u; };
    auto re_of = [&](uint32_t p) { return (nrows == 0 || p <= p_last) ? nrows : nrows - 1; };
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr uint32_t n_panels = get_compile_time_arg_val(2);
    constexpr uint32_t DBG = get_compile_time_arg_val(3);  // probe only: 8 no DRAM writes
    constexpr auto y_args = TensorAccessorArgs<4>();
    constexpr uint32_t NA = get_compile_time_arg_val(y_args.next_compile_time_args_offset());
    constexpr uint32_t AHD = get_compile_time_arg_val(y_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t RMAX = get_compile_time_arg_val(y_args.next_compile_time_args_offset() + 2);
    constexpr auto a_args = TensorAccessorArgs<y_args.next_compile_time_args_offset() + 3>();
    constexpr uint32_t NtA = AHD ? Nt + Nt / (AHD ? AHD : 1) : Nt;
    // FO = 1 (o projection fused): no gated writes; afterwards per o panel q and owned row, pw2 tiles of y (cb 17,
    // Nt2 tiles per row) at columns q * pw2
    constexpr uint32_t FO = get_compile_time_arg_val(a_args.next_compile_time_args_offset());
    constexpr uint32_t Nt2 = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t pw2 = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 2);
    // GWR (reader.cpp): on a credit sender this writer reads the sender's own weight panels P = me + j S (gate
    // panels from w, then o panels from w_o) into weight slot P % WD on NOC1 when the reader grants them (sem 2S = go,
    // counted in own panels) and reports them landed (sem 2S + 1); pumped from every wait of this kernel
    constexpr uint32_t GOFF = a_args.next_compile_time_args_offset() + 3;
    constexpr bool GWR = get_compile_time_arg_val(GOFF) != 0;
    constexpr uint32_t Kt = get_compile_time_arg_val(GOFF + 1);
    constexpr uint32_t S = get_compile_time_arg_val(GOFF + 2);
    constexpr uint32_t WD = get_compile_time_arg_val(GOFF + 3);
    constexpr auto w_args = TensorAccessorArgs<GOFF + 4>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    Noc noc;
    CircularBuffer cb_y(tt::CBIndex::c_16);
    CircularBuffer cb_a(tt::CBIndex::c_2);
    const uint32_t yb = get_tile_size(tt::CBIndex::c_16);
    const uint32_t ab = get_tile_size(tt::CBIndex::c_2);
    const auto ya = TensorAccessor(y_args, y_addr);
    const auto aa = TensorAccessor(a_args, get_arg_val<uint32_t>(3));
    const uint32_t gme = GWR ? get_arg_val<uint32_t>(8) : 0;
    constexpr uint32_t NP = n_panels + (FO ? Nt2 / (pw2 ? pw2 : 1) : 0);
    const uint32_t n_own = (GWR && gme < S && gme < NP) ? (NP - gme + S - 1) / S : 0;
    const auto wa = TensorAccessor(w_args, GWR ? get_arg_val<uint32_t>(6) : 0);
    const auto oa = TensorAccessor(o_args, GWR ? get_arg_val<uint32_t>(7) : 0);
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const uint32_t wslot0 = CircularBuffer(tt::CBIndex::c_1).get_write_ptr();
    volatile tt_l1_ptr uint32_t* wgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2 * S));
    volatile tt_l1_ptr uint32_t* wlanded = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2 * S + 1));
    uint32_t wnext = 0;
    auto pump = [&]() {
        while (wnext < n_own) {
            invalidate_l1_cache();
            if (*wgo <= wnext) {
                return;
            }
            const uint32_t P = gme + wnext * S;
            const uint32_t dst = wslot0 + (P % WD) * (Kt * pw) * wb;
            if (P < n_panels) {
                for (uint32_t k = 0; k < Kt; ++k) {
                    for (uint32_t c = 0; c < pw; ++c) {
                        noc_async_read(wa.get_noc_addr(k * Nt + P * pw + c), dst + (k * pw + c) * wb, wb);
                    }
                }
            } else {
                const uint32_t q = P - n_panels;
                for (uint32_t k = 0; k < Nt; ++k) {
                    for (uint32_t c = 0; c < pw2; ++c) {
                        noc_async_read(oa.get_noc_addr(k * Nt2 + q * pw2 + c), dst + (k * pw2 + c) * wb, wb);
                    }
                }
            }
            noc_async_read_barrier();
            ++wnext;
            noc_semaphore_set(wlanded, wnext);
        }
    };
    pump();
    auto read_attn = [&](uint32_t p) {
        while (n_own && !cb_a.pages_reservable_at_back(RMAX * pw)) {
            pump();
        }
        cb_a.reserve_back(RMAX * pw);
        for (uint32_t r = rb_of(p); r < ((DBG & 4) ? 0 : re_of(p)); ++r) {
            for (uint32_t c = 0; c < pw; ++c) {
                const uint32_t j = p * pw + c;
                noc.async_read(aa, cb_a, ab, {.page_id = (row0 + r) * NtA + j + (AHD ? j / (AHD ? AHD : 1) : 0)},
                               {.offset_bytes = (r * pw + c) * ab});
            }
        }
        noc.async_read_barrier();
        cb_a.push_back(RMAX * pw);
    };
    if constexpr (NA > 0) {
        if (nrows > 0) {
            for (uint32_t p = 0; p < (NA < n_panels ? NA : n_panels); ++p) {
                read_attn(p);
            }
        }
    }
    for (uint32_t p = 0; p < n_panels; ++p) {
        for (uint32_t r = rb_of(p); r < (FO ? 0 : re_of(p)); ++r) {
            while (n_own && !cb_y.pages_available_at_front(pw)) {
                pump();
            }
            cb_y.wait_front(pw);
            for (uint32_t c = 0; c < ((DBG & 8) ? 0 : pw); ++c) {
                noc.async_write(cb_y, ya, yb, {.offset_bytes = c * yb}, {.page_id = (row0 + r) * Nt + p * pw + c});
            }
            noc.async_writes_flushed();
            cb_y.pop_front(pw);
        }
        if constexpr (NA > 0) {
            if (nrows > 0 && p + NA < n_panels) {
                read_attn(p + NA);
            }
        }
    }
    if constexpr (FO) {
        CircularBuffer cb_o(tt::CBIndex::c_17);
        const uint32_t obt = get_tile_size(tt::CBIndex::c_17);
        for (uint32_t q = 0; q < Nt2 / pw2; ++q) {
            for (uint32_t r = 0; r < nrows; ++r) {
                while (n_own && !cb_o.pages_available_at_front(pw2)) {
                    pump();
                }
                cb_o.wait_front(pw2);
                for (uint32_t c = 0; c < ((DBG & 8) ? 0 : pw2); ++c) {
                    noc.async_write(cb_o, ya, obt, {.offset_bytes = c * obt}, {.page_id = (row0 + r) * Nt2 + q * pw2 + c});
                }
                noc.async_writes_flushed();
                cb_o.pop_front(pw2);
            }
        }
    }
    while (wnext < n_own) {
        pump();
    }
    noc.async_write_barrier();
}
