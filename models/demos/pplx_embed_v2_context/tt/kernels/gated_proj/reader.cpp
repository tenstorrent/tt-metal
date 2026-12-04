// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gated = attn * sigmoid(x @ w_gate) (attn role, -PPLX), reader. The weight side is the matmul role's
// row-owning reader (tt/kernels/mm_row/reader.cpp, one sender): x rows resident in L1 (read once, after panel 0's
// handshake), full-K w panels (Kt x pw) read by sender core 0 and multicast to every core (ready / valid semaphores).
// Added: per panel, the owned rows' pw attn tiles (cb 2, nrows * pw pages, double-buffered).
// cb 2 always cycles RMAX * pw pages per panel (a short push would wrap the CB mid-reservation).
// CTAs: Kt, Nt, pw, n_panels, num_cores, RMAX, DBG, S, TensorAccessorArgs(x), (w), (attn)
// S senders take alternate panels (panel p from sender p % S: one sender's DRAM read overlaps another's multicast);
// semaphore s = sender s's ready count, S + s = sender s's valid flag.
// RTAs: x_addr, w_addr, a_addr, row0, nrows, me (sender index, S = receiver only), mc_x0, mc_y0, mc_x1, mc_y1,
//       sender NOC coords x0, y0, ..., x_{S-1}, y_{S-1}
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t a_addr = get_arg_val<uint32_t>(2);
    const uint32_t row0 = get_arg_val<uint32_t>(3);
    const uint32_t nrows = get_arg_val<uint32_t>(4);
    const uint32_t me = get_arg_val<uint32_t>(5);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(6);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(7);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(8);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(9);

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t pw = get_compile_time_arg_val(2);
    constexpr uint32_t n_panels = get_compile_time_arg_val(3);
    constexpr uint32_t num_cores = get_compile_time_arg_val(4);
    constexpr uint32_t RMAX = get_compile_time_arg_val(5);
    constexpr uint32_t DBG = get_compile_time_arg_val(6);
    constexpr uint32_t S = get_compile_time_arg_val(7);  // probe only: 4 no attn DRAM reads, 16 no w DRAM reads, 32 no w multicast (handshake only), 64 no x reads
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t PT = Kt * pw;
    // bias channel: attn rows carry one pad tile after every AHD data tiles (SDPA over D + 32); 0 = none
    constexpr uint32_t AHD = get_compile_time_arg_val(a_args.next_compile_time_args_offset());
    constexpr uint32_t NtA = AHD ? Nt + Nt / (AHD ? AHD : 1) : Nt;
    // AW = 1 -> the writer reads attn (off the weight-multicast handshake chain); the reader skips it
    constexpr uint32_t AW = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 1);
    // FO = 1: o projection fused (y = gated @ w_o): after the n_panels gate panels, Nt2 / pw2 o panels of Kt2 x pw2
    // tiles (Kt2 * pw2 == PT: same weight CB pages) stream through the same multicast; w_o addr = RTA 10 + 2 S
    constexpr uint32_t FO = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t Nt2 = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 3);
    constexpr uint32_t pw2 = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 4);
    constexpr uint32_t Kt2 = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 5);
    constexpr auto o_args = TensorAccessorArgs<a_args.next_compile_time_args_offset() + 6>();
    constexpr uint32_t n_panels2 = FO ? Nt2 / pw2 : 0;
    // CREDIT (> 0, = S): credit protocol with monotonic counters (, as tt/kernels/qkv_nr/reader.cpp): every
    // core credits panel P + 1 to its sender before it waits for panel P; sender s reads its next panel P + S from DRAM
    // right after multicasting P (weight CB WD >= S + 1 panels). 0 = handshake.
    constexpr uint32_t CREDIT = get_compile_time_arg_val(o_args.next_compile_time_args_offset());
    constexpr uint32_t WD = get_compile_time_arg_val(o_args.next_compile_time_args_offset() + 1);
    // GWR (CREDIT > 0, as qkv_nr WREAD): a sender's own weight panels are read from DRAM by its WRITER (NOC1) while
    // this reader multicasts on NOC0; sender-local semaphores 2S (go: own panels granted) and 2S + 1 (landed)
    constexpr bool GWR = get_compile_time_arg_val(o_args.next_compile_time_args_offset() + 2) != 0;

    Noc noc;
    CircularBuffer cb_x(tt::CBIndex::c_0);
    CircularBuffer cb_w(tt::CBIndex::c_1);
    CircularBuffer cb_a(tt::CBIndex::c_2);
    const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const uint32_t ab = get_tile_size(tt::CBIndex::c_2);
    const auto xa = TensorAccessor(x_args, x_addr);
    const auto wa = TensorAccessor(w_args, w_addr);
    const auto aa = TensorAccessor(a_args, a_addr);

    uint64_t sender_ready[S];
    for (uint32_t s = 0; s < S; ++s) {
        sender_ready[s] = get_noc_addr(get_arg_val<uint32_t>(10 + 2 * s), get_arg_val<uint32_t>(11 + 2 * s), get_semaphore(s));
    }

    // UNITS (row, panel) ownership: RTAs after the sender list (and w_o): p_first, p_last
    const uint32_t p_first = get_arg_val<uint32_t>(10 + 2 * S + FO);
    const uint32_t p_last = get_arg_val<uint32_t>(11 + 2 * S + FO);
    auto read_attn = [&](uint32_t p) {
        if (AW || nrows == 0) {
            return;
        }
        cb_a.reserve_back(RMAX * pw);
        const uint32_t rb = p >= p_first ? 0 : 1;
        const uint32_t re = p <= p_last ? nrows : nrows - 1;
        for (uint32_t r = rb; r < ((DBG & 4) ? 0 : re); ++r) {
            for (uint32_t c = 0; c < pw; ++c) {
                noc.async_read(aa, cb_a, ab, {.page_id = (row0 + r) * NtA + p * pw + c + (AHD ? (p * pw + c) / (AHD ? AHD : 1) : 0)},
                               {.offset_bytes = (r * pw + c) * ab});
            }
        }
        noc.async_read_barrier();
        cb_a.push_back(RMAX * pw);
    };

    const auto oa = TensorAccessor(o_args, FO ? get_arg_val<uint32_t>(10 + 2 * S) : 0);
    auto read_x = [&]() {
        for (uint32_t r = 0; r < nrows; ++r) {
            cb_x.reserve_back(Kt);
            for (uint32_t k = 0; k < ((DBG & 64) ? 0 : Kt); ++k) {
                noc.async_read(xa, cb_x, xb, {.page_id = (row0 + r) * Kt + k}, {.offset_bytes = k * xb});
            }
            noc.async_read_barrier();
            cb_x.push_back(Kt);
        }
    };
    if constexpr (CREDIT > 0) {
        constexpr uint32_t NP = n_panels + n_panels2;
        const uint32_t slot0 = cb_w.get_write_ptr();
        const uint32_t slot_bytes = PT * wb;
        auto slot_addr = [&](uint32_t P) { return slot0 + (P % WD) * slot_bytes; };
        auto load = [&](uint32_t P, uint32_t dst) {
            if (P < n_panels) {
                for (uint32_t k = 0; k < ((DBG & 16) ? 0 : Kt); ++k) {
                    for (uint32_t c = 0; c < pw; ++c) {
                        noc_async_read(wa.get_noc_addr(k * Nt + P * pw + c), dst + (k * pw + c) * wb, wb);
                    }
                }
            } else {
                const uint32_t q = P - n_panels;
                for (uint32_t k = 0; k < ((DBG & 16) ? 0 : Kt2); ++k) {
                    for (uint32_t c = 0; c < pw2; ++c) {
                        noc_async_read(oa.get_noc_addr(k * Nt2 + q * pw2 + c), dst + (k * pw2 + c) * wb, wb);
                    }
                }
            }
        };
        auto sem = [&](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };
        auto credit = [&](uint32_t P) {
            const uint32_t s = P % S;
            if (s != me && num_cores > 1) {
                noc_semaphore_inc(sender_ready[s], 1);
            }
        };
        if (me < S && me < NP) {
            cb_w.reserve_back((me + 1) * PT);
            if constexpr (GWR) {
                noc_semaphore_set(sem(2 * S), 1);
            } else {
                load(me, slot_addr(me));
            }
        }
        if (NP > 0) {
            cb_w.reserve_back(PT);
            credit(0);
        }
        for (uint32_t P = 0; P < NP; ++P) {
            if (P + 1 < NP) {
                cb_w.reserve_back(2 * PT);
                credit(P + 1);
            }
            const uint32_t s = P % S;
            const uint32_t round = P / S + 1;
            if (s == me) {
                const uint32_t wp = slot_addr(P);
                if constexpr (GWR) {
                    noc_semaphore_wait_min(sem(2 * S + 1), round);  // the writer landed my panel P
                } else {
                    noc_async_read_barrier();
                }
                if constexpr (num_cores > 1) {
                    noc_semaphore_wait_min(sem(s), (num_cores - 1) * round);
                    if constexpr (!(DBG & 32)) {
                        noc_async_write_multicast(wp, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, wp), slot_bytes,
                                                  num_cores - 1);
                    }
                    *sem(S + s) = round;
                    noc_semaphore_set_multicast(get_semaphore(S + s),
                                                get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, get_semaphore(S + s)),
                                                num_cores - 1);
                }
                if (P + S < NP) {
                    cb_w.reserve_back((S + 1) * PT);
                    if constexpr (GWR) {
                        noc_semaphore_set(sem(2 * S), round + 1);
                    } else {
                        load(P + S, slot_addr(P + S));
                    }
                }
                if constexpr (num_cores > 1) {
                    noc_async_writes_flushed();
                }
            }
            if (P < n_panels) {
                read_attn(P);
            }
            if (s != me) {
                noc_semaphore_wait_min(sem(S + s), round);
            }
            cb_w.push_back(PT);
            if (P == 0) {
                read_x();
            }
        }
        for (uint32_t i = 0; i < 2 * S + (GWR ? 2 : 0); ++i) {  // (the writer set landed last and is done with both)
            noc_semaphore_set(sem(i), 0);
        }
    } else {
        for (uint32_t P = 0; P < n_panels + n_panels2; ++P) {
            const bool is_o = P >= n_panels;
            const uint32_t p = P;
            cb_w.reserve_back(PT);
            const uint32_t wp = cb_w.get_write_ptr();
            const uint32_t s = p % S;
            const uint32_t valid_addr = get_semaphore(S + s);
            volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
            const bool sender = s == me;
            if (!sender) {
                noc_semaphore_set(valid, 0);
                noc_semaphore_inc(sender_ready[s], 1);
            } else {
                volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(s));
                if (!is_o) {
                    for (uint32_t k = 0; k < ((DBG & 16) ? 0 : Kt); ++k) {
                        for (uint32_t c = 0; c < pw; ++c) {
                            noc.async_read(wa, cb_w, wb, {.page_id = k * Nt + p * pw + c}, {.offset_bytes = (k * pw + c) * wb});
                        }
                    }
                } else {
                    const uint32_t q = P - n_panels;
                    for (uint32_t k = 0; k < ((DBG & 16) ? 0 : Kt2); ++k) {
                        for (uint32_t c = 0; c < pw2; ++c) {
                            noc.async_read(oa, cb_w, wb, {.page_id = k * Nt2 + q * pw2 + c},
                                           {.offset_bytes = (k * pw2 + c) * wb});
                        }
                    }
                }
                noc.async_read_barrier();
                if constexpr (num_cores > 1) {
                    noc_semaphore_wait(ready, num_cores - 1);
                    noc_semaphore_set(ready, 0);
                    if constexpr (!(DBG & 32)) {
                        noc_async_write_multicast(wp, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, wp), PT * wb,
                                                  num_cores - 1);
                    }
                    *valid = 1;
                    noc_semaphore_set_multicast(valid_addr, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr),
                                                num_cores - 1);
                    noc_async_writes_flushed();
                }
            }
            if (!is_o) {
                read_attn(p);
            }
            if (!sender) {
                noc_semaphore_wait(valid, 1);
            }
            cb_w.push_back(PT);
            if (p == 0) {
                // x rows: all of K, once (resident for every panel); pushed one row at a time so panel 0's compute starts
                // on row 0 while the other rows stream in
                for (uint32_t r = 0; r < nrows; ++r) {
                    cb_x.reserve_back(Kt);
                    for (uint32_t k = 0; k < ((DBG & 64) ? 0 : Kt); ++k) {
                        noc.async_read(xa, cb_x, xb, {.page_id = (row0 + r) * Kt + k}, {.offset_bytes = k * xb});
                    }
                    noc.async_read_barrier();
                    cb_x.push_back(Kt);
                }
            }
        }
    }
    noc_async_write_barrier();
}
