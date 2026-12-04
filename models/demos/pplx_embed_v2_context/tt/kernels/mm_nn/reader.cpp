// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Narrow-N matmul (, tt/mm_nn.py), reader (RISCV_0, NOC_0). Core (cx, cy) owns output tile columns
// [n0, n0 + nc) (grid column cx) and tile rows [r0, r0 + nr) (grid row cy). One tile-sized-read RISC tops out at
// ~13 GB/s, so both operands are read by several owners that multicast what they read:
//
// Weights: W[:, n0:n0+nc] (Kt x nc tiles) stay RESIDENT in c_1. K-block j (kb x nc tiles) is owned by column core
// (cx, j % SW): it reads the block (prefetching its next owned block while this one is multicast) and multicasts it
// to the same resident offset of the other gy - 1 column cores. Receivers grant every owner once at kernel start
// (semaphore 0 on the owner, all blocks are fresh); data valid = owner s's block count (semaphore 2 + s).
// x: (row r, K-block j) chunks of kb tiles, chunk c = r * nk + j, through the c_0 ring (DEPTH >= S + 1 chunks);
// chunk c is owned by row core (c % S, cy): it reads it (prefetched S chunks ahead into its own ring) and multicasts
// it along the grid row. Credits: each other row core adds 1 to the owner's semaphore 1 once the chunk's slot is free
// (reserved); the owner waits for (nrowc - 1) * (k + 1), k = c / S (exact: a core can only credit the owner's next
// chunk c + S after it received c). Data valid: owner s's chunk count (semaphore 2 + SW + s).
// No row passes and no slot ring for the weights ( mm_col with pw = 1 and > 1 row pass hung).
// CTAs: Kt, Nt, kb, ncol (gy), nrowc (gx), DBG (probe: bit0 skip x DRAM reads, bit1 skip x multicast data), S, SW,
//       TensorAccessorArgs(x), (w)
// RTAs: x_addr, w_addr, r0, nr, n0, nc, wme (weight-owner index or SW), wmc_x0, wmc_y0, wmc_x1, wmc_y1, -, -,
//       xme (x-owner index or S), xmc_x0, xmc_y0, xmc_x1, xmc_y1, then S x (x owner x, y), then SW x (w owner x, y)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t r0 = get_arg_val<uint32_t>(2);
    const uint32_t nr = get_arg_val<uint32_t>(3);
    const uint32_t n0 = get_arg_val<uint32_t>(4);
    const uint32_t nc = get_arg_val<uint32_t>(5);
    const uint32_t wme = get_arg_val<uint32_t>(6);
    const uint32_t wmc_x0 = get_arg_val<uint32_t>(7);
    const uint32_t wmc_y0 = get_arg_val<uint32_t>(8);
    const uint32_t wmc_x1 = get_arg_val<uint32_t>(9);
    const uint32_t wmc_y1 = get_arg_val<uint32_t>(10);
    const uint32_t xme = get_arg_val<uint32_t>(13);
    const uint32_t xmc_x0 = get_arg_val<uint32_t>(14);
    const uint32_t xmc_y0 = get_arg_val<uint32_t>(15);
    const uint32_t xmc_x1 = get_arg_val<uint32_t>(16);
    const uint32_t xmc_y1 = get_arg_val<uint32_t>(17);
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t kb = get_compile_time_arg_val(2);
    constexpr uint32_t ncol = get_compile_time_arg_val(3);
    constexpr uint32_t nrowc = get_compile_time_arg_val(4);
    constexpr uint32_t DBG = get_compile_time_arg_val(5);
    constexpr uint32_t S = get_compile_time_arg_val(6);
    constexpr uint32_t SW = get_compile_time_arg_val(7);
    constexpr uint32_t RT = get_compile_time_arg_val(8);  // 2: chunks ordered by row pair (row 2p, 2p+1 per K-block)
    constexpr auto x_args = TensorAccessorArgs<9>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t nk = Kt / kb;
    constexpr uint32_t XA = 18;           // first x-owner coordinate RTA
    constexpr uint32_t WA = 18 + 2 * S;  // first w-owner coordinate RTA
    if (nr == 0 || nc == 0) {
        return;  // host guarantees nr > 0 and nc > 0 on every core (each core is counted by its owners)
    }
    CircularBuffer cb_x(tt::CBIndex::c_0);
    CircularBuffer cb_w(tt::CBIndex::c_1);
    const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const auto xa = TensorAccessor(x_args, x_addr);
    const auto wa = TensorAccessor(w_args, w_addr);
    const uint32_t wready_addr = get_semaphore(0);
    const uint32_t xfree_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* wready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wready_addr);
    volatile tt_l1_ptr uint32_t* xfree = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xfree_addr);
    const uint32_t wcnt_addr = get_semaphore(2 + (wme < SW ? wme : 0));
    const uint32_t xcnt_addr = get_semaphore(2 + SW + (xme < S ? xme : 0));
    volatile tt_l1_ptr uint32_t* wcnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wcnt_addr);
    volatile tt_l1_ptr uint32_t* xcnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xcnt_addr);
    const uint32_t WB = kb * nc;  // tiles per weight block
    const uint32_t wbase = cb_w.get_write_ptr();  // resident: block j at wbase + j * WB * wb
    const uint32_t total = nr * nk;
    const uint32_t xlim = get_local_cb_interface(tt::CBIndex::c_0).fifo_limit;
    const uint32_t xsize = get_local_cb_interface(tt::CBIndex::c_0).fifo_size;

    auto issue_w = [&](uint32_t j) {
        const uint32_t dst = wbase + j * WB * wb;
        for (uint32_t k = 0; k < kb; ++k) {
            for (uint32_t cc = 0; cc < nc; ++cc) {
                noc_async_read(wa.get_noc_addr((j * kb + k) * Nt + n0 + cc), dst + (k * nc + cc) * wb, wb);
            }
        }
    };
    const uint32_t npair = RT == 2 ? nr / 2 : 0;
    // chunk index -> (row, K-block): RT 2 pairs first (pair p: (2p, 0), (2p+1, 0), (2p, 1), ...), then the odd row
    auto rowof = [&](uint32_t cc, uint32_t& jj) -> uint32_t {
        if (cc < npair * 2 * nk) {
            const uint32_t p = cc / (2 * nk), rem = cc - p * 2 * nk;
            jj = rem >> 1;
            return 2 * p + (rem & 1);
        }
        const uint32_t t = cc - npair * 2 * nk;
        const uint32_t rr = npair * 2 + t / nk;
        jj = t - (rr - npair * 2) * nk;
        return rr;
    };
    auto issue_x = [&](uint32_t cc, uint32_t dst) {
        uint32_t jj;
        const uint32_t rr = rowof(cc, jj);
        for (uint32_t k = 0; k < ((DBG & 1) ? 0 : kb); ++k) {
            noc_async_read(xa.get_noc_addr((r0 + rr) * Kt + jj * kb + k), dst + k * xb, xb);
        }
    };

    // start: grant every weight owner of the column (fresh resident CB); owners start their first reads
    if constexpr (ncol > 1) {
        for (uint32_t s = 0; s < SW; ++s) {
            if (s != wme) {
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(WA + 2 * s), get_arg_val<uint32_t>(WA + 2 * s + 1),
                                               wready_addr),
                                  1);
            }
        }
    }
    cb_w.reserve_back(nk * WB);  // the whole resident CB (nothing else ever writes it)
    if (wme < SW && wme < nk) {
        issue_w(wme);
    }
    if (xme < S && xme < total) {
        cb_x.reserve_back((xme + 1) * kb);  // fresh ring (>= S + 1 chunks): slots 0 .. xme free, no wrap
        issue_x(xme, cb_x.get_write_ptr() + xme * kb * xb);
    }

    for (uint32_t c = 0; c < total; ++c) {
        uint32_t j;
        const uint32_t r = rowof(c, j);
        {
            if (r == 0) {  // weight block j (row 0's chunks come in K-block order)
                const uint32_t ow = j % SW;
                if (ow == wme) {
                    noc_async_read_barrier();  // block j (and any prefetched x) landed
                    if (j + SW < nk) {
                        issue_w(j + SW);  // overlaps this block's multicast
                    }
                    if constexpr (ncol > 1) {
                        if (j == wme) {
                            noc_semaphore_wait(wready, ncol - 1);
                        }
                        const uint32_t src = wbase + j * WB * wb;
                        noc_async_write_multicast(src, get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, src),
                                                  WB * wb, ncol - 1, true);
                        *wcnt = j / SW + 1;
                        noc_semaphore_set_multicast(
                            wcnt_addr, get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, wcnt_addr), ncol - 1);
                        noc_async_writes_flushed();
                    }
                } else {
                    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2 + ow)),
                                           j / SW + 1);
                }
                cb_w.push_back(WB);
            }
            // x chunk c = (row r, K-block j)
            const uint32_t o = c % S;
            const uint32_t k = c / S;
            if (o == xme) {
                const uint32_t xp = cb_x.get_write_ptr();
                noc_async_read_barrier();  // chunk c landed
                if (c + S < total) {
                    cb_x.reserve_back((S + 1) * kb);  // slots c .. c + S free
                    uint32_t nx = xp + S * kb * xb;
                    if (nx >= xlim) {
                        nx -= xsize;
                    }
                    issue_x(c + S, nx);  // overlaps the credit wait + multicast of chunk c
                } else {
                    cb_x.reserve_back(kb);
                }
                if constexpr (nrowc > 1) {
                    noc_semaphore_wait_min(xfree, (nrowc - 1) * (k + 1));
                    if constexpr (!(DBG & 2)) {
                        noc_async_write_multicast(xp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xp),
                                                  kb * xb, nrowc - 1, true);
                    }
                    *xcnt = k + 1;
                    noc_semaphore_set_multicast(
                        xcnt_addr, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xcnt_addr), nrowc - 1);
                    noc_async_writes_flushed();
                }
            } else {
                cb_x.reserve_back(kb);
                noc_semaphore_inc(
                    get_noc_addr(get_arg_val<uint32_t>(XA + 2 * o), get_arg_val<uint32_t>(XA + 2 * o + 1), xfree_addr),
                    1);
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2 + SW + o)),
                                       k + 1);
            }
            cb_x.push_back(kb);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
