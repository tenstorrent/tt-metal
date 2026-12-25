// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gate 2D, reader (NOC_0): gated = attn * sigmoid(x @ w_gate) for one St-tile-wide output slice of the core's
// rows. Same multicast structure as tt/kernels/qkv_nr/reader2d.cpp with explicit rectangles: (1) the slice's weight
// (Kt x St tiles) is read once by the slice group's sender and multicast to the group (resident); (2) per owned row
// the row group's sender reads the x row (Kt tiles) and multicasts it to the group. Each core reads its own attn tiles
// (row, slice) per row. Classic one-round ready / valid handshakes; semaphores 0 x ready, 1 x valid, 2 w ready,
// 3 w valid (all end at 0).
// CTAs: Kt, Nt, St, NXR, NWR, TensorAccessorArgs x, w, attn
// RTAs: x, w, attn addrs, row0, nrows, slice, is_xs, xs_x, xs_y, xmc x0 y0 x1 y1, is_ws, ws_x, ws_y, wmc x0 y0 x1 y1

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t at_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrows = get_arg_val<uint32_t>(a++);
    const uint32_t slice = get_arg_val<uint32_t>(a++);
    const uint32_t is_xs = get_arg_val<uint32_t>(a++);
    const uint32_t xs_x = get_arg_val<uint32_t>(a++);
    const uint32_t xs_y = get_arg_val<uint32_t>(a++);
    const uint32_t xmc_x0 = get_arg_val<uint32_t>(a++);
    const uint32_t xmc_y0 = get_arg_val<uint32_t>(a++);
    const uint32_t xmc_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t xmc_y1 = get_arg_val<uint32_t>(a++);
    const uint32_t is_ws = get_arg_val<uint32_t>(a++);
    const uint32_t ws_x = get_arg_val<uint32_t>(a++);
    const uint32_t ws_y = get_arg_val<uint32_t>(a++);
    const uint32_t wmc_x0 = get_arg_val<uint32_t>(a++);
    const uint32_t wmc_y0 = get_arg_val<uint32_t>(a++);
    const uint32_t wmc_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t wmc_y1 = get_arg_val<uint32_t>(a++);

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t St = get_compile_time_arg_val(2);
    constexpr uint32_t NXR = get_compile_time_arg_val(3);
    constexpr uint32_t NWR = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    // WAG: the weight slice all-gathered by its group (G members, each reads k rows [k0, k1) and multicasts them
    // to the members left / right of it; RTAs after the base ones: k0, k1, nl, l x0 y0 x1 y1, nr, r x0 y0 x1 y1).
    // Semaphores 2 (ready) and 3 (landed) count G - 1 increments each; all end at 0.
    constexpr uint32_t WAG = get_compile_time_arg_val(a_args.next_compile_time_args_offset());
    // First output column (tiles) of this kernel group's slices (uneven slices on all grid rows)
    constexpr uint32_t COL0 = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 1);
    // SDPA_STACK: AHM = attn rows per batch in tiles (0 = attn is [M, Nt] row-major). attn is head-major
    // [B, Nt / AHD, AHM * 32, AHD * 32] (the stacked-GQA SDPA output without concat heads): tile (row, col) at page
    // ((b * NH + head) * AHM + s_t) * AHD + d_t with b = row / AHM, s_t = row % AHM, head = col / AHD, d_t = col % AHD.
    constexpr uint32_t AHM = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t AHD_ = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 3);
    constexpr uint32_t AHD = AHD_ ? AHD_ : 1;
    constexpr uint32_t AHM1 = AHM ? AHM : 1;
    constexpr uint32_t WT = Kt * St;

    Noc noc;
    CircularBuffer cb_x(tt::CBIndex::c_0);
    CircularBuffer cb_w(tt::CBIndex::c_1);
    CircularBuffer cb_a(tt::CBIndex::c_2);
    const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const uint32_t ab = get_tile_size(tt::CBIndex::c_2);
    const auto xa = TensorAccessor(x_args, x_addr);
    const auto wa = TensorAccessor(w_args, w_addr);
    const auto aa = TensorAccessor(a_args, at_addr);
    const uint32_t xready_addr = get_semaphore(0);
    const uint32_t xvalid_addr = get_semaphore(1);
    const uint32_t wready_addr = get_semaphore(2);
    const uint32_t wvalid_addr = get_semaphore(3);
    volatile tt_l1_ptr uint32_t* xready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xready_addr);
    volatile tt_l1_ptr uint32_t* xvalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xvalid_addr);
    volatile tt_l1_ptr uint32_t* wready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wready_addr);
    volatile tt_l1_ptr uint32_t* wvalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wvalid_addr);

    // (2) x rows along the row group; own attn tiles
    const uint64_t xs_ready = get_noc_addr(xs_x, xs_y, xready_addr);
    auto deliver_row = [&](uint32_t r) {
        const uint32_t row = row0 + r;
        cb_x.reserve_back(Kt);
        cb_a.reserve_back(St);
        for (uint32_t c = 0; c < St; ++c) {
            uint32_t page = row * Nt + COL0 + slice * St + c;
            if constexpr (AHM > 0) {
                const uint32_t col = COL0 + slice * St + c;
                page = (((row / AHM1) * (Nt / AHD) + col / AHD) * AHM1 + row % AHM1) * AHD + col % AHD;
            }
            noc_async_read(aa.get_noc_addr(page), cb_a.get_write_ptr() + c * ab, ab);
        }
        const uint32_t xp = cb_x.get_write_ptr();
        if (is_xs) {
            for (uint32_t k = 0; k < Kt; ++k) {
                noc_async_read(xa.get_noc_addr(row * Kt + k), xp + k * xb, xb);
            }
            noc_async_read_barrier();
            if constexpr (NXR > 0) {
                noc_semaphore_wait(xready, NXR);
                noc_semaphore_set(xready, 0);
                noc_async_write_multicast(xp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xp), Kt * xb, NXR);
                *xvalid = 1;
                noc_semaphore_set_multicast(
                    xvalid_addr, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xvalid_addr), NXR);
                noc_async_writes_flushed();
            }
        } else {
            noc_semaphore_set(xvalid, 0);
            noc_semaphore_inc(xs_ready, 1);
            noc_semaphore_wait(xvalid, 1);
            noc_async_read_barrier();
        }
        cb_x.push_back(Kt);
        cb_a.push_back(St);
    };

    // (1) the slice's weight, resident
    cb_w.reserve_back(WT);
    const uint32_t wp = cb_w.get_write_ptr();
    if constexpr (WAG > 0) {
        const uint32_t k0 = get_arg_val<uint32_t>(a++);
        const uint32_t k1 = get_arg_val<uint32_t>(a++);
        const uint32_t nl = get_arg_val<uint32_t>(a++);
        const uint32_t lx0 = get_arg_val<uint32_t>(a++);
        const uint32_t ly0 = get_arg_val<uint32_t>(a++);
        const uint32_t lx1 = get_arg_val<uint32_t>(a++);
        const uint32_t ly1 = get_arg_val<uint32_t>(a++);
        const uint32_t nr = get_arg_val<uint32_t>(a++);
        const uint32_t rx0 = get_arg_val<uint32_t>(a++);
        const uint32_t ry0 = get_arg_val<uint32_t>(a++);
        const uint32_t rx1 = get_arg_val<uint32_t>(a++);
        const uint32_t ry1 = get_arg_val<uint32_t>(a++);
        if (nl) {
            noc_semaphore_inc_multicast(get_noc_multicast_addr(lx0, ly0, lx1, ly1, wready_addr), 1, nl);
        }
        if (nr) {
            noc_semaphore_inc_multicast(get_noc_multicast_addr(rx0, ry0, rx1, ry1, wready_addr), 1, nr);
        }
        for (uint32_t k = k0; k < k1; ++k) {
            for (uint32_t c = 0; c < St; ++c) {
#ifndef G2D_DBG_NOW  // TIMING PROBE ONLY when set
                noc_async_read(wa.get_noc_addr(k * Nt + COL0 + slice * St + c), wp + (k * St + c) * wb, wb);
#endif
            }
        }
        noc_async_read_barrier();
        noc_semaphore_wait(wready, WAG - 1);  // every member has started (its W region is ours to write)
        const uint32_t off = wp + k0 * St * wb;
#ifdef G2D_DBG_NOW
        const uint32_t bytes = 0;
#else
        const uint32_t bytes = (k1 - k0) * St * wb;
#endif
        if (nl && bytes) {
            noc_async_write_multicast(off, get_noc_multicast_addr(lx0, ly0, lx1, ly1, off), bytes, nl);
        }
        if (nr && bytes) {
            noc_async_write_multicast(off, get_noc_multicast_addr(rx0, ry0, rx1, ry1, off), bytes, nr);
        }
        noc_async_write_barrier();  // landed (acked) before the atomic increments, which are not ordered after writes
        if (nl) {
            noc_semaphore_inc_multicast(get_noc_multicast_addr(lx0, ly0, lx1, ly1, wvalid_addr), 1, nl);
        }
        if (nr) {
            noc_semaphore_inc_multicast(get_noc_multicast_addr(rx0, ry0, rx1, ry1, wvalid_addr), 1, nr);
        }
        noc_semaphore_wait(wvalid, WAG - 1);
        noc_semaphore_set(wready, 0);
        noc_semaphore_set(wvalid, 0);
    } else if (is_ws) {
#ifdef G2D_WCHUNK
        // the slice travels in chunks of G2D_WCHUNK k rows: two chunks of reads in flight while the one before them is sent
        static_assert(NWR > 0);
        const uint32_t nch = (Kt + G2D_WCHUNK - 1) / G2D_WCHUNK;
        auto read_chunk = [&](uint32_t ch) {
            noc_async_read_set_trid(1 + ch % 3);
            const uint32_t k1 = (ch + 1) * G2D_WCHUNK < Kt ? (ch + 1) * G2D_WCHUNK : Kt;
            for (uint32_t k = ch * G2D_WCHUNK; k < k1; ++k) {
                for (uint32_t c = 0; c < St; ++c) {
                    noc_async_read(wa.get_noc_addr(k * Nt + COL0 + slice * St + c), wp + (k * St + c) * wb, wb);
                }
            }
        };
        for (uint32_t ch = 0; ch < 3 && ch < nch; ++ch) {
            read_chunk(ch);
        }
        noc_semaphore_wait(wready, NWR);
        noc_semaphore_set(wready, 0);
        const uint64_t wmc = get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, 0);
        for (uint32_t ch = 0; ch < nch; ++ch) {
            noc_async_read_barrier_with_trid(1 + ch % 3);
            if (ch + 3 < nch) {
                read_chunk(ch + 3);
            }
            const uint32_t k0 = ch * G2D_WCHUNK;
            const uint32_t k1 = k0 + G2D_WCHUNK < Kt ? k0 + G2D_WCHUNK : Kt;
            const uint32_t src = wp + k0 * St * wb;
            noc_async_write_multicast(src, wmc | src, (k1 - k0) * St * wb, NWR);
        }
        *wvalid = 1;
        noc_semaphore_set_multicast(wvalid_addr, wmc | wvalid_addr, NWR);
        noc_async_writes_flushed();
        noc_async_read_set_trid(0);
#else
        for (uint32_t k = 0; k < Kt; ++k) {
            for (uint32_t c = 0; c < St; ++c) {
#ifndef G2D_DBG_NOW  // TIMING PROBE ONLY when set
                noc_async_read(wa.get_noc_addr(k * Nt + COL0 + slice * St + c), wp + (k * St + c) * wb, wb);
#endif
            }
        }
        noc_async_read_barrier();
        if constexpr (NWR > 0) {
            noc_semaphore_wait(wready, NWR);
            noc_semaphore_set(wready, 0);
#ifndef G2D_DBG_NOW
            noc_async_write_multicast(wp, get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, wp), WT * wb, NWR);
#endif
            *wvalid = 1;
            noc_semaphore_set_multicast(
                wvalid_addr, get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, wvalid_addr), NWR);
            noc_async_writes_flushed();
        }
#endif
    } else {
        noc_semaphore_set(wvalid, 0);
        noc_semaphore_inc(get_noc_addr(ws_x, ws_y, wready_addr), 1);
        noc_semaphore_wait(wvalid, 1);
    }
    cb_w.push_back(WT);

    for (uint32_t r = 0; r < nrows; ++r) {
        deliver_row(r);
    }
    noc_semaphore_set(xvalid, 0);
    noc_semaphore_set(wvalid, 0);
    noc_async_write_barrier();
}
