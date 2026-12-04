// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// qkv_nr 2D, reader (NOC_0). Grid column cx owns head cx (q 0..NQ-1, k, v), grid row cy owns a block of
// tile rows. (1) the head's whole weight column (Kt x Dt tiles) is read once by the column's sender (cx, 0) and
// multicast down the column (cores (cx, 1..gy-1)); it stays resident. (2) Per owned row the row's sender (0, cy) reads
// the x row (Kt tiles) and its cos / signed sin (Dt tiles each) and multicasts them along the grid row (cores
// (1..NH-1, cy)). Both handshakes are the classic one-round ready / valid pair (receivers: valid = 0, ready += 1,
// wait valid; sender: wait ready == n, ready = 0, data, valid multicast); every core of a grid row runs the same
// reserve / push sequence, so the CB slots have the same address on all of them.
// Semaphores: 0 x ready (on the row sender), 1 x valid, 2 w ready (on the column sender), 3 w valid.
// CTAs: Kt, Nt, Dt, NXR (x receivers), NWR (w receivers), TensorAccessorArgs x, w, cos, sin, gamma
// RTAs: x, w, cos, sin, gamma addrs, row0, nrows, head, epi (q/k head), is_xs, xs_x, xs_y, xmc x0 y0 x1 y1,
//       is_ws, ws_x, ws_y, wmc x0 y0 x1 y1

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#include "q2_prof.hpp"

void kernel_main() {
    Q2INIT();
    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t c_addr = get_arg_val<uint32_t>(a++);
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t g_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrows = get_arg_val<uint32_t>(a++);
    const uint32_t head = get_arg_val<uint32_t>(a++);
    const uint32_t epi = get_arg_val<uint32_t>(a++);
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
    constexpr uint32_t Dt = get_compile_time_arg_val(2);
    constexpr uint32_t NXR = get_compile_time_arg_val(3);
    constexpr uint32_t NWR = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr uint32_t WT = Kt * Dt;
    // probe-only DBG bits (trailing CTA): 1 = the x sender skips the x DRAM reads, 2 = skips cos / sin reads
    constexpr uint32_t DBGX = get_compile_time_arg_val(g_args.next_compile_time_args_offset());
    // XPF: the x sender issues row r+1's DRAM reads (into its own next slot, CB reserved 2 rows deep) before it
    // multicasts row r, so the reads overlap the multicast.
    // Slot r sits at base + (r % XD) * row bytes (the CBs hold exactly XD rows; pointers start at the base).
    constexpr bool XPF = get_compile_time_arg_val(g_args.next_compile_time_args_offset() + 1) != 0;
    constexpr uint32_t XD = get_compile_time_arg_val(g_args.next_compile_time_args_offset() + 2);
    // XS2: two row senders -- (0, cy) reads + multicasts x (as before), (1, cy) reads cos / sin and multicasts
    // them to the whole grid row (loopback: itself included) with its own ready / valid pair (semaphores 4 / 5): the
    // one sender's NoC reads bound the kernel.
    constexpr bool XS2 = get_compile_time_arg_val(g_args.next_compile_time_args_offset() + 3) != 0;
    constexpr uint32_t NH = NXR + 1;  // cores of a grid row
    // XW: on the x sender the WRITER (NOC1) does the x / cos / sin DRAM reads into the slots this reader grants
    // (local sem 4 = rows granted, sem 5 = rows landed), so the reads overlap this reader's NOC0 multicasts (
    //: data movement only, reads ~3 us + multicast ~3 us per row, serial on one NoC).
    constexpr bool XW = get_compile_time_arg_val(g_args.next_compile_time_args_offset() + 4) != 0;
    // XO > 1: the grid row's x / cos / sin rows are owned round-robin by its first XO cores (row r -> core
    // r % XO, as dense's mm_col XS): each owner prefetches its next own row into its local slot (r % XD, XD >= XO + 1)
    // while the other owners multicast theirs. Every core reserves row r's slot, then counts itself on the row's owner
    // (run-ahead, per-slot ready counters 6 .. 6 + XD - 1 on the owner); data valid = owner o's row count (semaphore
    // 6 + XD + o, multicast after the row's data). RTAs (after XS2's 7): xme (owner index or XO), XO x (x, y).
    constexpr uint32_t XO = get_compile_time_arg_val(g_args.next_compile_time_args_offset() + 5);

    Noc noc;
    CircularBuffer cb_x(tt::CBIndex::c_0);
    CircularBuffer cb_w(tt::CBIndex::c_1);
    CircularBuffer cb_cos(tt::CBIndex::c_2);
    CircularBuffer cb_sin(tt::CBIndex::c_3);
    CircularBuffer cb_scaler(tt::CBIndex::c_4);
    CircularBuffer cb_g(tt::CBIndex::c_5);
    const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const uint32_t cbytes = get_tile_size(tt::CBIndex::c_2);
    const uint32_t gbytes = get_tile_size(tt::CBIndex::c_5);
    const auto xa = TensorAccessor(x_args, x_addr);
    const auto wa = TensorAccessor(w_args, w_addr);
    const auto ca = TensorAccessor(c_args, c_addr);
    const auto sa = TensorAccessor(s_args, s_addr);
    const auto ga = TensorAccessor(g_args, g_addr);
    const uint32_t xready_addr = get_semaphore(0);
    const uint32_t xvalid_addr = get_semaphore(1);
    const uint32_t wready_addr = get_semaphore(2);
    const uint32_t wvalid_addr = get_semaphore(3);
    volatile tt_l1_ptr uint32_t* xready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xready_addr);
    volatile tt_l1_ptr uint32_t* xvalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xvalid_addr);
    volatile tt_l1_ptr uint32_t* wready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wready_addr);
    volatile tt_l1_ptr uint32_t* wvalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wvalid_addr);

    // reduce scaler (bf16 1.0 in row 0 of every face), as tt/kernels/qkv_nr/reader.cpp
    cb_scaler.reserve_back(1);
    volatile tt_l1_ptr uint32_t* scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_scaler.get_write_ptr());
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = 0;
    }
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t i = 0; i < 8; ++i) {
            scaler[face * 128 + i] = 0x3F803F80;
        }
    }
    cb_scaler.push_back(1);

    if (epi) {
        cb_g.reserve_back(Dt);
        for (uint32_t j = 0; j < Dt; ++j) {
            noc.async_read(ga, cb_g, gbytes, {.page_id = j}, {.offset_bytes = j * gbytes});
        }
    }

    // (1) the head's weight column, resident
    cb_w.reserve_back(WT);
    const uint32_t wp = cb_w.get_write_ptr();
    if (is_ws) {
        for (uint32_t k = 0; k < Kt; ++k) {
            for (uint32_t c = 0; c < Dt; ++c) {
                noc_async_read(wa.get_noc_addr(k * Nt + head * Dt + c), wp + (k * Dt + c) * wb, wb);
            }
        }
        noc_async_read_barrier();
        if constexpr (NWR > 0) {
            noc_semaphore_wait(wready, NWR);
            noc_semaphore_set(wready, 0);
            noc_async_write_multicast(wp, get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, wp), WT * wb, NWR);
            *wvalid = 1;
            noc_semaphore_set_multicast(
                wvalid_addr, get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, wvalid_addr), NWR);
            noc_async_writes_flushed();
        }
    } else {
        noc_semaphore_set(wvalid, 0);
        noc_semaphore_inc(get_noc_addr(ws_x, ws_y, wready_addr), 1);
        noc_semaphore_wait(wvalid, 1);
    }
    cb_w.push_back(WT);
    if (epi) {
        noc_async_read_barrier();
        cb_g.push_back(Dt);
    }

    // (2) x rows + cos / sin rows along the grid row
    const uint64_t xs_ready = get_noc_addr(xs_x, xs_y, xready_addr);
    if constexpr (XS2) {
        const uint32_t is_cs = get_arg_val<uint32_t>(a);
        const uint32_t cs_x = get_arg_val<uint32_t>(a + 1);
        const uint32_t cs_y = get_arg_val<uint32_t>(a + 2);
        const uint32_t rmc_x0 = get_arg_val<uint32_t>(a + 3);
        const uint32_t rmc_y0 = get_arg_val<uint32_t>(a + 4);
        const uint32_t rmc_x1 = get_arg_val<uint32_t>(a + 5);
        const uint32_t rmc_y1 = get_arg_val<uint32_t>(a + 6);
        const uint32_t cready_addr = get_semaphore(4);
        const uint32_t cvalid_addr = get_semaphore(5);
        volatile tt_l1_ptr uint32_t* cready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cready_addr);
        volatile tt_l1_ptr uint32_t* cvalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cvalid_addr);
        const uint64_t cs_ready = get_noc_addr(cs_x, cs_y, cready_addr);
        for (uint32_t r = 0; r < nrows; ++r) {
            const uint32_t row = row0 + r;
            cb_x.reserve_back(Kt);
            cb_cos.reserve_back(Dt);
            cb_sin.reserve_back(Dt);
            const uint32_t xp = cb_x.get_write_ptr();
            const uint32_t cp = cb_cos.get_write_ptr();
            const uint32_t sp = cb_sin.get_write_ptr();
            if (is_xs) {
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc_async_read(xa.get_noc_addr(row * Kt + k), xp + k * xb, xb);
                }
            }
            if (is_cs) {
                for (uint32_t j = 0; j < Dt; ++j) {
                    noc_async_read(ca.get_noc_addr(row * Dt + j), cp + j * cbytes, cbytes);
                    noc_async_read(sa.get_noc_addr(row * Dt + j), sp + j * cbytes, cbytes);
                }
            }
            // x along the row from (0, cy)
            if (is_xs) {
                noc_async_read_barrier();
                noc_semaphore_wait(xready, NXR);
                noc_semaphore_set(xready, 0);
                noc_async_write_multicast(xp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xp), Kt * xb, NXR);
                *xvalid = 1;
                noc_semaphore_set_multicast(
                    xvalid_addr, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xvalid_addr), NXR);
                noc_async_writes_flushed();
            } else {
                noc_semaphore_set(xvalid, 0);
                noc_semaphore_inc(xs_ready, 1);
                noc_semaphore_wait(xvalid, 1);
            }
            // cos / sin along the row from (1, cy), loopback
            if (is_cs) {
                noc_async_read_barrier();
                noc_semaphore_wait(cready, NXR);
                noc_semaphore_set(cready, 0);
                noc_async_write_multicast_loopback_src(
                    cp, get_noc_multicast_addr(rmc_x0, rmc_y0, rmc_x1, rmc_y1, cp), Dt * cbytes, NH);
                noc_async_write_multicast_loopback_src(
                    sp, get_noc_multicast_addr(rmc_x0, rmc_y0, rmc_x1, rmc_y1, sp), Dt * cbytes, NH);
                *cvalid = 1;
                noc_semaphore_set_multicast_loopback_src(
                    cvalid_addr, get_noc_multicast_addr(rmc_x0, rmc_y0, rmc_x1, rmc_y1, cvalid_addr), NH);
                noc_async_writes_flushed();
            } else {
                noc_semaphore_set(cvalid, 0);
                noc_semaphore_inc(cs_ready, 1);
                noc_semaphore_wait(cvalid, 1);
            }
            cb_x.push_back(Kt);
            cb_cos.push_back(Dt);
            cb_sin.push_back(Dt);
        }
        noc_semaphore_set(cvalid, 0);
    }
    if constexpr (XO > 1) {
        // Run-ahead grants: a core grants row g (counts itself on g's owner) as soon as its local slot g % XD is free,
        // up to XD rows ahead, also while it waits for data -- so several owners' rows are in flight at once.
        // Ready = per-slot counter on the owner (semaphore 6 + slot). XD = XO + 1 (coprime): the (owner, slot) pair of
        // row r recurs every XO * XD rows, so the owner's u-th use of a slot (u = r / (NO * XD) + 1) needs u * NXR, and
        // no core can grant a pair's (u + 1)-th use before everyone's u-th (it needs the u-th row received first).
        // Valid = owner o's row count (semaphore 6 + XD + o, multicast after the row's data).
        static_assert(XO <= 1 || XD == XO + 1, "XO needs XD == XO + 1");
        constexpr uint32_t NO = XO > 1 ? XO : 1;  // non-zero divisor (the branch is compiled for XO = 0 too)
        const uint32_t rmc_x0 = get_arg_val<uint32_t>(a + 3);
        const uint32_t rmc_y0 = get_arg_val<uint32_t>(a + 4);
        const uint32_t rmc_x1 = get_arg_val<uint32_t>(a + 5);
        const uint32_t rmc_y1 = get_arg_val<uint32_t>(a + 6);
        const uint32_t xme = get_arg_val<uint32_t>(a + 7);
        const uint32_t xbase = cb_x.get_write_ptr();
        const uint32_t cbase = cb_cos.get_write_ptr();
        const uint32_t sbase = cb_sin.get_write_ptr();
        auto issue = [&](uint32_t r) {
            const uint32_t row = row0 + r;
            const uint32_t xo = xbase + (r % XD) * Kt * xb;
            const uint32_t co = cbase + (r % XD) * Dt * cbytes;
            const uint32_t so = sbase + (r % XD) * Dt * cbytes;
            for (uint32_t k = 0; k < Kt; ++k) {
                noc_async_read(xa.get_noc_addr(row * Kt + k), xo + k * xb, xb);
            }
            for (uint32_t j = 0; j < Dt; ++j) {
                noc_async_read(ca.get_noc_addr(row * Dt + j), co + j * cbytes, cbytes);
                noc_async_read(sa.get_noc_addr(row * Dt + j), so + j * cbytes, cbytes);
            }
        };
        // non-blocking cb_reserve_back (same arithmetic, L1 cache invalidated: Blackhole RISC L1 data cache)
        auto reservable = [&](uint32_t operand, uint32_t n) -> bool {
            invalidate_l1_cache();
            const uint16_t acked = (uint16_t)reg_read((uintptr_t)get_cb_tiles_acked_ptr(operand));
            const uint32_t received = get_cb_tiles_received_ptr(operand)[0];
            const uint16_t free_pages = get_local_cb_interface(operand).fifo_num_pages - (received - acked);
            return (uint32_t)free_pages >= n;
        };
        uint32_t granted = 0;  // rows r' < granted: slot reserved here and counted on the owner (or own read issued)
        auto grant = [&](uint32_t r, bool block) {  // r = next row to push (the write pointer's row)
            while (granted < nrows && granted < r + XD) {
                const uint32_t n = granted - r + 1;  // rows r .. granted must be free locally
                if (block && granted == r) {
                    cb_x.reserve_back(Kt);
                    cb_cos.reserve_back(Dt);
                    cb_sin.reserve_back(Dt);
                } else if (!(reservable(0, n * Kt) && reservable(2, n * Dt) &&
                             reservable(3, n * Dt))) {
                    break;
                }
                const uint32_t og = granted % NO;
                if (og == xme) {
                    issue(granted);  // own row: the read goes straight into the free local slot
                } else {
                    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(a + 8 + 2 * og),
                                                   get_arg_val<uint32_t>(a + 9 + 2 * og),
                                                   get_semaphore(6 + granted % XD)),
                                      1);
                }
                ++granted;
            }
        };
        for (uint32_t r = 0; r < nrows; ++r) {
            const uint32_t o = r % NO;
            const uint32_t idx = r / NO + 1;
            const uint32_t cnt_addr = get_semaphore(6 + XD + o);
            volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_addr);
            grant(r, true);
            if (o == xme) {
                noc_async_read_barrier();  // own row r landed (later own rows' reads too, if issued)
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6 + r % XD)),
                                       (r / (NO * XD) + 1) * NXR);  // every other core freed slot r % XD for row r
                const uint32_t xp = xbase + (r % XD) * Kt * xb;
                const uint32_t cp = cbase + (r % XD) * Dt * cbytes;
                const uint32_t sp = sbase + (r % XD) * Dt * cbytes;
                noc_async_write_multicast(xp, get_noc_multicast_addr(rmc_x0, rmc_y0, rmc_x1, rmc_y1, xp), Kt * xb, NXR);
                noc_async_write_multicast(cp, get_noc_multicast_addr(rmc_x0, rmc_y0, rmc_x1, rmc_y1, cp), Dt * cbytes, NXR);
                noc_async_write_multicast(sp, get_noc_multicast_addr(rmc_x0, rmc_y0, rmc_x1, rmc_y1, sp), Dt * cbytes, NXR);
                *cnt = idx;
                noc_semaphore_set_multicast(cnt_addr, get_noc_multicast_addr(rmc_x0, rmc_y0, rmc_x1, rmc_y1, cnt_addr),
                                            NXR);
                noc_async_writes_flushed();  // data + count left before the slot / count word can change
            } else {
                while (true) {
                    invalidate_l1_cache();
                    if (*cnt >= idx) {
                        break;
                    }
                    grant(r, false);  // keep granting ahead while waiting
                }
            }
            cb_x.push_back(Kt);
            cb_cos.push_back(Dt);
            cb_sin.push_back(Dt);
            grant(r + 1, false);
        }
        // self-cleaning: every grant / count of this launch has been consumed above
        for (uint32_t i = 0; i < XD + XO; ++i) {
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6 + i)), 0);
        }
    }
    if constexpr (XW) {
        if (is_xs) {
            volatile tt_l1_ptr uint32_t* grant = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
            volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
            const uint32_t xbase = cb_x.get_write_ptr();
            const uint32_t cbase = cb_cos.get_write_ptr();
            const uint32_t sbase = cb_sin.get_write_ptr();
            if (nrows > 0) {
                cb_x.reserve_back(Kt);
                cb_cos.reserve_back(Dt);
                cb_sin.reserve_back(Dt);
                *grant = 1;
            }
            for (uint32_t r = 0; r < nrows; ++r) {
                if (r + 1 < nrows) {
                    cb_x.reserve_back(2 * Kt);
                    cb_cos.reserve_back(2 * Dt);
                    cb_sin.reserve_back(2 * Dt);
                    *grant = r + 2;
                }
                noc_semaphore_wait_min(landed, r + 1);
                const uint32_t xp = xbase + (r % XD) * Kt * xb;
                const uint32_t cp = cbase + (r % XD) * Dt * cbytes;
                const uint32_t sp = sbase + (r % XD) * Dt * cbytes;
                if constexpr (NXR > 0) {
                    noc_semaphore_wait(xready, NXR);
                    noc_semaphore_set(xready, 0);
                    noc_async_write_multicast(xp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xp), Kt * xb, NXR);
                    noc_async_write_multicast(
                        cp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, cp), Dt * cbytes, NXR);
                    noc_async_write_multicast(
                        sp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, sp), Dt * cbytes, NXR);
                    *xvalid = 1;
                    noc_semaphore_set_multicast(
                        xvalid_addr, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xvalid_addr), NXR);
                    noc_async_writes_flushed();
                }
                cb_x.push_back(Kt);
                cb_cos.push_back(Dt);
                cb_sin.push_back(Dt);
            }
            *grant = 0;
            *landed = 0;
        }
    }
    if constexpr (XPF) {
        if (is_xs) {
            const uint32_t xbase = cb_x.get_write_ptr();
            const uint32_t cbase = cb_cos.get_write_ptr();
            const uint32_t sbase = cb_sin.get_write_ptr();
            auto issue = [&](uint32_t r) {
                const uint32_t row = row0 + r;
                const uint32_t xo = xbase + (r % XD) * Kt * xb;
                const uint32_t co = cbase + (r % XD) * Dt * cbytes;
                const uint32_t so = sbase + (r % XD) * Dt * cbytes;
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc_async_read(xa.get_noc_addr(row * Kt + k), xo + k * xb, xb);
                }
                for (uint32_t j = 0; j < Dt; ++j) {
                    noc_async_read(ca.get_noc_addr(row * Dt + j), co + j * cbytes, cbytes);
                    noc_async_read(sa.get_noc_addr(row * Dt + j), so + j * cbytes, cbytes);
                }
            };
            if (nrows > 0) {
                cb_x.reserve_back(Kt);
                cb_cos.reserve_back(Dt);
                cb_sin.reserve_back(Dt);
                issue(0);
            }
            for (uint32_t r = 0; r < nrows; ++r) {
                noc_async_read_barrier();  // row r landed (row r + 1 not issued yet)
                if (r + 1 < nrows) {
                    cb_x.reserve_back(2 * Kt);
                    cb_cos.reserve_back(2 * Dt);
                    cb_sin.reserve_back(2 * Dt);
                    issue(r + 1);
                }
                const uint32_t xp = xbase + (r % XD) * Kt * xb;
                const uint32_t cp = cbase + (r % XD) * Dt * cbytes;
                const uint32_t sp = sbase + (r % XD) * Dt * cbytes;
                if constexpr (NXR > 0) {
                    noc_semaphore_wait(xready, NXR);
                    noc_semaphore_set(xready, 0);
                    noc_async_write_multicast(xp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xp), Kt * xb, NXR);
                    noc_async_write_multicast(
                        cp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, cp), Dt * cbytes, NXR);
                    noc_async_write_multicast(
                        sp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, sp), Dt * cbytes, NXR);
                    *xvalid = 1;
                    noc_semaphore_set_multicast(
                        xvalid_addr, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xvalid_addr), NXR);
                    noc_async_writes_flushed();
                }
                cb_x.push_back(Kt);
                cb_cos.push_back(Dt);
                cb_sin.push_back(Dt);
            }
        }
    }
    Q2S(q2_tot);
    for (uint32_t r = 0; r < ((XO > 1 || XS2 || ((XPF || XW) && is_xs)) ? 0 : nrows); ++r) {
        Q2S(q2_r);
        cb_x.reserve_back(Kt);
        cb_cos.reserve_back(Dt);
        cb_sin.reserve_back(Dt);
        Q2A(0, q2_r);
        const uint32_t xp = cb_x.get_write_ptr();
        const uint32_t cp = cb_cos.get_write_ptr();
        const uint32_t sp = cb_sin.get_write_ptr();
        if (is_xs) {
            const uint32_t row = row0 + r;
            if constexpr (!(DBGX & 1)) {
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc.async_read(xa, cb_x, xb, {.page_id = row * Kt + k}, {.offset_bytes = k * xb});
                }
            }
            if constexpr (!(DBGX & 2)) {
                for (uint32_t j = 0; j < Dt; ++j) {
                    noc.async_read(ca, cb_cos, cbytes, {.page_id = row * Dt + j}, {.offset_bytes = j * cbytes});
                    noc.async_read(sa, cb_sin, cbytes, {.page_id = row * Dt + j}, {.offset_bytes = j * cbytes});
                }
            }
            Q2S(q2_b);
            noc.async_read_barrier();
            Q2A(1, q2_b);
            if constexpr (NXR > 0) {
                Q2S(q2_y);
                noc_semaphore_wait(xready, NXR);
                Q2A(2, q2_y);
                Q2S(q2_m);
                noc_semaphore_set(xready, 0);
                noc_async_write_multicast(xp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xp), Kt * xb, NXR);
                noc_async_write_multicast(cp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, cp), Dt * cbytes, NXR);
                noc_async_write_multicast(sp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, sp), Dt * cbytes, NXR);
                *xvalid = 1;
                noc_semaphore_set_multicast(
                    xvalid_addr, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xvalid_addr), NXR);
                noc_async_writes_flushed();  // the slot has left before the compute may pop it
                Q2A(3, q2_m);
            }
        } else {
            Q2S(q2_v);
            noc_semaphore_set(xvalid, 0);
            noc_semaphore_inc(xs_ready, 1);
            noc_semaphore_wait(xvalid, 1);
            Q2A(4, q2_v);
        }
        cb_x.push_back(Kt);
        cb_cos.push_back(Dt);
        cb_sin.push_back(Dt);
    }
    Q2A(6, q2_tot);
    // self-cleaning: every semaphore of this launch ends at 0
    noc_semaphore_set(xvalid, 0);
    noc_semaphore_set(wvalid, 0);
    noc_async_write_barrier();
    Q2DUMP();
}
