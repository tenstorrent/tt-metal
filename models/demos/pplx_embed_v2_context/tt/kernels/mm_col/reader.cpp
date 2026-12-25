// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// 2D column-group row-owning matmul (tt/mm_col.py), reader / weight multicast (RISCV_0, NOC_0).
// Core (cx, cy) owns the `nrows` tile rows of grid row cy (all of K, resident in the in0 CB) and the weight panels
// [p0, p0 + np) of grid column cx (a panel = Kt x pw tiles of w, row-major in the CB). The column's sender (cx, 0)
// reads each panel from DRAM and multicasts it to the same CB slot of the other gy - 1 cores of its column
// (non-loopback multicast over the column rectangle; ready / valid semaphore handshake per column, as mm_row).
// Global panel g < P1 comes from w (Nt tiles wide), g >= P1 from w2 (Nt2 wide; DUAL), else w2 = w.
// Row passes: the rows go in passes of R (the x CB holds R rows); every pass re-streams all np panels.
// x rows (XMC): the row's x sender (0, cy) reads each tile row once (DRAM or L1) and multicasts it to the same x CB
// offset of the other gx - 1 cores of the grid row. Per pass the receivers first free their x CB (their compute popped
// the previous pass) and count themselves on the x sender (semaphore 2); then each row needs only a count (semaphore 3
// = rows valid so far, multicast after each row, monotonic over passes). XMC = 0: every core reads its own rows (12x
// replicated reads: slow). XMC negative: every core of the row sending its share of the rows with
// per-row flags was slower.
// CTAs: Kt, Nt, Nt2, P1, pw, ncol, SLOTS, nrowc, XMC, DBG, R, XS, TensorAccessorArgs(x), (w), (w2)
// RTAs: x_addr, w_addr, w2_addr, row0, nrows, is_sender, mc_x0, mc_y0, mc_x1, mc_y1, snd_x, snd_y, p0, np,
//       is_xsender, xmc_x0, xmc_y0, xmc_x1, xmc_y1, xsnd_x, xsnd_y, xme, XS x (owner x, y)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t w2_addr = get_arg_val<uint32_t>(2);
    const uint32_t row0 = get_arg_val<uint32_t>(3);
    const uint32_t nrows = get_arg_val<uint32_t>(4);
    const bool sender = get_arg_val<uint32_t>(5) != 0;
    const uint32_t mc_x0 = get_arg_val<uint32_t>(6);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(7);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(8);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(9);
    const uint32_t snd_x = get_arg_val<uint32_t>(10);
    const uint32_t snd_y = get_arg_val<uint32_t>(11);
    const uint32_t p0 = get_arg_val<uint32_t>(12);
    const uint32_t np = get_arg_val<uint32_t>(13);
    const bool xsender = get_arg_val<uint32_t>(14) != 0;
    const uint32_t xmc_x0 = get_arg_val<uint32_t>(15);
    const uint32_t xmc_y0 = get_arg_val<uint32_t>(16);
    const uint32_t xmc_x1 = get_arg_val<uint32_t>(17);
    const uint32_t xmc_y1 = get_arg_val<uint32_t>(18);
    const uint32_t xsnd_x = get_arg_val<uint32_t>(19);
    const uint32_t xsnd_y = get_arg_val<uint32_t>(20);
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Nt2 = get_compile_time_arg_val(2);
    constexpr uint32_t P1 = get_compile_time_arg_val(3);
    constexpr uint32_t pw = get_compile_time_arg_val(4);
    constexpr uint32_t ncol = get_compile_time_arg_val(5);
    constexpr uint32_t SLOTS = get_compile_time_arg_val(6);
    constexpr uint32_t nrowc = get_compile_time_arg_val(7);
    constexpr bool XMC = get_compile_time_arg_val(8) != 0 && nrowc > 1;
    constexpr uint32_t DBG = get_compile_time_arg_val(9);  // probe only: bit0 skip panel DRAM reads, bit1 skip panel
                                                           // multicast data, bit2 skip x reads, bit3 skip x mcast data
    constexpr uint32_t R = get_compile_time_arg_val(10);
    // XS > 1 = the row's x rows are owned round-robin by its first XS cores (row rr -> core rr % XS), each
    // reading (prefetching its next row) and multicasting its own rows; every core grants every owner per pass
    // (semaphore 2 on the owner), data valid = owner o's row count (semaphore 3 + o). XS = 1: the single x sender.
    constexpr uint32_t XS = get_compile_time_arg_val(11);
    constexpr auto x_args = TensorAccessorArgs<12>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t PT = Kt * pw;
    (void)SLOTS;

    if (nrows == 0 || (np == 0 && !XMC)) {
        return;  // nothing to read (a panel-less column still relays its row's x with XMC)
    }
    const uint32_t npass = (nrows + R - 1) / R;
    Noc noc;
    CircularBuffer cb_x(tt::CBIndex::c_0);
    CircularBuffer cb_w(tt::CBIndex::c_1);
    const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const auto xa = TensorAccessor(x_args, x_addr);
    const auto wa = TensorAccessor(w_args, w_addr);
    const auto wa2 = TensorAccessor(w2_args, w2_addr);
    auto wsrc = [&](uint32_t k, uint32_t g, uint32_t c) -> uint64_t {
        return g < P1 ? wa.get_noc_addr(k * Nt + g * pw + c) : wa2.get_noc_addr(k * Nt2 + (g - P1) * pw + c);
    };
    const uint32_t ready_addr = get_semaphore(0);
    const uint32_t valid_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint64_t sender_ready = get_noc_addr(snd_x, snd_y, ready_addr);
    const uint32_t xready_addr = get_semaphore(2);
    const uint32_t xcount_addr = get_semaphore(3);
    volatile tt_l1_ptr uint32_t* xready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xready_addr);
    volatile tt_l1_ptr uint32_t* xcount = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xcount_addr);
    const uint64_t xsender_ready = get_noc_addr(xsnd_x, xsnd_y, xready_addr);

    auto grant_owners = [&]() {
        const uint32_t xme = get_arg_val<uint32_t>(21);
        for (uint32_t o = 0; o < XS; ++o) {
            if (o != xme) {
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(22 + 2 * o), get_arg_val<uint32_t>(23 + 2 * o),
                                               xready_addr),
                                  1);
            }
        }
    };
    // the x rows of pass q, pushed one row at a time so the pass's first panel starts on its first row
    auto read_rows = [&](uint32_t q) {
        const uint32_t rb = q * R;
        const uint32_t rq = (nrows - rb) < R ? (nrows - rb) : R;
        cb_x.reserve_back(rq * Kt);  // pass q - 1 popped by the compute
        const uint32_t xbase = cb_x.get_write_ptr();
        if constexpr (XMC && XS > 1) {
            if (q > 0) {
                grant_owners();  // pass 0: granted at kernel start
            }
        }
        auto issue_row = [&](uint32_t r) {
            const uint32_t a = xbase + r * Kt * xb;
            for (uint32_t k = 0; k < ((DBG & 4) ? 0 : Kt); ++k) {
                noc_async_read(xa.get_noc_addr((row0 + rb + r) * Kt + k), a + k * xb, xb);
            }
        };
        if constexpr (XMC && XS > 1) {
            const uint32_t xme = get_arg_val<uint32_t>(21);
            uint32_t mine = rq;  // this core's first own row of the pass
            if (xme < XS) {
                mine = (xme + XS - (rb % XS)) % XS;
                if (mine < rq) {
                    issue_row(mine);
                }
                noc_semaphore_wait(xready, nrowc - 1);  // every other row core freed its x CB for this pass
                noc_semaphore_set(xready, 0);
            }
            for (uint32_t r = 0; r < rq; ++r) {
                const uint32_t rr = rb + r;
                const uint32_t o = rr % XS;
                const uint32_t idx = rr / XS + 1;
                if (o == xme) {
                    noc_async_read_barrier();  // row r landed
                    if (r + XS < rq) {
                        issue_row(r + XS);  // overlaps the multicast of row r
                    }
                    const uint32_t a = xbase + r * Kt * xb;
                    const uint32_t cnt_addr = get_semaphore(3 + o);
                    if constexpr (!(DBG & 8)) {
                        noc_async_write_multicast(a, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, a),
                                                  Kt * xb, nrowc - 1, true);
                    }
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_addr) = idx;
                    noc_semaphore_set_multicast(cnt_addr,
                                                get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, cnt_addr),
                                                nrowc - 1);
                    noc_async_writes_flushed();
                } else {
                    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3 + o)), idx);
                }
                cb_x.push_back(Kt);
            }
        } else if constexpr (XMC) {
            if (xsender) {
                noc_semaphore_wait(xready, nrowc - 1);  // every receiver of the row freed its x CB for this pass
                noc_semaphore_set(xready, 0);
                issue_row(0);
                for (uint32_t r = 0; r < rq; ++r) {
                    noc_async_read_barrier();  // row r landed
                    if (r + 1 < rq) {
                        issue_row(r + 1);  // overlaps the multicast of row r
                    }
                    const uint32_t a = xbase + r * Kt * xb;
                    if constexpr (!(DBG & 8)) {
                        noc_async_write_multicast(a, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, a),
                                                  Kt * xb, nrowc - 1);
                    }
                    noc_async_writes_flushed();  // the count word below is re-written per row
                    *xcount = rb + r + 1;
                    noc_semaphore_set_multicast(xcount_addr,
                                                get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xcount_addr),
                                                nrowc - 1);
                    cb_x.push_back(Kt);
                }
            } else {
                if (q > 0) {
                    noc_semaphore_inc(xsender_ready, 1);  // pass 0: signalled at kernel start
                }
                for (uint32_t r = 0; r < rq; ++r) {
                    noc_semaphore_wait_min(xcount, rb + r + 1);
                    cb_x.push_back(Kt);
                }
            }
        } else {
            for (uint32_t r = 0; r < rq; ++r) {
                issue_row(r);
                noc_async_read_barrier();
                cb_x.push_back(Kt);
            }
        }
    };
    if constexpr (XMC) {
        if constexpr (XS > 1) {
            grant_owners();  // started: the x CB (pass 0) may be written
        } else if (!xsender) {
            noc_semaphore_inc(xsender_ready, 1);  // started: the x CB (pass 0) may be written
        }
        if (np == 0) {
            for (uint32_t q = 0; q < npass; ++q) {
                read_rows(q);  // a panel-less column still relays / receives its row's x (its compute pops it)
            }
            noc_async_write_barrier();
            return;
        }
    }
    // a pass's x rows go in after the ready signal for its panel 1 (panel 0 already pushed, the next slot already
    // requested), so the column's panel 1 multicast overlaps them; with a single panel, right after panel 0
    const uint32_t prow = np > 1 ? 1 : 0;
    for (uint32_t q = 0; q < npass; ++q) {
        for (uint32_t p = 0; p < np; ++p) {
            cb_w.reserve_back(PT);
            const uint32_t wp = cb_w.get_write_ptr();
            if (!sender) {
                // slot free: tell the column's sender, then wait for its multicast
                noc_semaphore_set(valid, 0);
                noc_semaphore_inc(sender_ready, 1);
                if (p == prow && prow == 1) {
                    read_rows(q);
                }
                noc_semaphore_wait(valid, 1);
            } else {
                if (p == prow && prow == 1) {
                    read_rows(q);
                }
                const uint32_t g = p0 + p;
                for (uint32_t k = 0; k < ((DBG & 1) ? 0 : Kt); ++k) {
                    for (uint32_t c = 0; c < pw; ++c) {
                        noc_async_read(wsrc(k, g, c), wp + (k * pw + c) * wb, wb);
                    }
                }
                noc.async_read_barrier();
                if constexpr (ncol > 1) {
                    noc_semaphore_wait(ready, ncol - 1);
                    noc_semaphore_set(ready, 0);
                    if constexpr (!(DBG & 2)) {
                        noc_async_write_multicast(wp, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, wp), PT * wb,
                                                  ncol - 1);
                    }
                    *valid = 1;
                    noc_semaphore_set_multicast(valid_addr,
                                                get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr),
                                                ncol - 1);
                    noc_async_writes_flushed();
                }
            }
            cb_w.push_back(PT);
            if (p == 0 && prow == 0) {
                read_rows(q);
            }
        }
    }
    noc_async_write_barrier();
}
