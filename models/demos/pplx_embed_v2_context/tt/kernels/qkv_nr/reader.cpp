// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// qkv projection + qk_norm_rope fused, reader / weight multicast (RISCV_0, NOC_0).
// Weight streaming copied from the row-owning matmul (tt/kernels/mm_row/reader.cpp):
// every core owns `nrows` whole tile rows of x ([M, K], all K resident in L1); w [K, N] is streamed as full-K column
// panels (Kt x pw tiles) that the sender core reads once and multicasts to all cores (of its group, see qkv_nr.py GROUPS).
// Added: the reduce scaler tile, the q/k norm gammas (Dt fp32 tiles each) and the owned rows' cos / signed sin tiles
// (resident, Dt per row) for the norm + RoPE epilogue.
// CTAs: Kt, Nt, pw, n_panels, num_cores, Dt, TensorAccessorArgs x, w, cos, sin, gq, gk
// RTAs: x, w, cos, sin, gq, gk addrs, row0, nrows, is_sender, sender_x, sender_y, mc_x0, mc_y0, mc_x1, mc_y1

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef HEADS
#define HEADS 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
#endif
constexpr uint8_t kHead[] = {HEADS};  // place in the order of work -> head (the q heads, then the k, then the v heads)

void kernel_main() {
    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t c_addr = get_arg_val<uint32_t>(a++);
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gq_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gk_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrows = get_arg_val<uint32_t>(a++);
    const uint32_t is_sender = get_arg_val<uint32_t>(a++);
    const uint32_t sender_x = get_arg_val<uint32_t>(a++);
    const uint32_t sender_y = get_arg_val<uint32_t>(a++);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(a++);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(a++);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(a++);

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t pw = get_compile_time_arg_val(2);
    constexpr uint32_t n_panels = get_compile_time_arg_val(3);
    constexpr uint32_t num_cores = get_compile_time_arg_val(4);
    constexpr uint32_t Dt = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto gq_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<gq_args.next_compile_time_args_offset()>();
    // fp32 gammas [32, D] with equal rows -> read row 0 of faces 0 / 1 and replicate locally (no 2 x Dt full
    // tiles per core from DRAM; bit-identical)
    constexpr bool GROW0 = get_compile_time_arg_val(gk_args.next_compile_time_args_offset()) != 0;
    constexpr bool PREFETCH = get_compile_time_arg_val(gk_args.next_compile_time_args_offset() + 1) != 0;
    // WREAD (sender only): the WRITER (NCRISC, NOC1) reads the weight panels from DRAM into the CB slots while
    // this reader multicasts on NOC0 (the DRAM read and the multicast shared NOC0: PREFETCH gave nothing). Handshake on
    // the sender's local semaphores 2 (go: panels < go may be written) and 3 (landed: panels < landed are in L1).
    // Weight CB of 3 panels. Same bytes, same slots, same compute (bit-identical).
    constexpr bool WREAD = get_compile_time_arg_val(gk_args.next_compile_time_args_offset() + 2) != 0;
    // QC (with WREAD only): single-sender CREDIT handshake -- every receiver credits panel p + 1 (slot free,
    // sem 4 on the sender, monotonic) BEFORE it waits for panel p (sem 5 = panels multicast, monotonic), so the sender
    // never waits a full round trip between panels (ready for p + 1 only after valid p arrived)
    constexpr bool QC = WREAD && get_compile_time_arg_val(gk_args.next_compile_time_args_offset() + 3) != 0;
    constexpr uint32_t P0 = get_compile_time_arg_val(gk_args.next_compile_time_args_offset() + 4);  // first panel of this group
    // weight panel p of this group: HP panels per head
    constexpr uint32_t HP = Dt / pw;
    auto panel = [](uint32_t p) { return kHead[(P0 + p) / HP] * HP + (P0 + p) % HP; };
    constexpr uint32_t PT = Kt * pw;

    Noc noc;
    CircularBuffer cb_x(tt::CBIndex::c_0);
    CircularBuffer cb_w(tt::CBIndex::c_1);
    CircularBuffer cb_cos(tt::CBIndex::c_2);
    CircularBuffer cb_sin(tt::CBIndex::c_3);
    CircularBuffer cb_scaler(tt::CBIndex::c_4);
    CircularBuffer cb_gq(tt::CBIndex::c_5);
    CircularBuffer cb_gk(tt::CBIndex::c_6);
    const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const uint32_t cbytes = get_tile_size(tt::CBIndex::c_2);
    const uint32_t gbytes = get_tile_size(tt::CBIndex::c_5);
    const auto xa = TensorAccessor(x_args, x_addr);
    const auto wa = TensorAccessor(w_args, w_addr);
    const auto ca = TensorAccessor(c_args, c_addr);
    const auto sa = TensorAccessor(s_args, s_addr);
    const auto gqa = TensorAccessor(gq_args, gq_addr);
    const auto gka = TensorAccessor(gk_args, gk_addr);
    const uint32_t ready_addr = get_semaphore(0);
    const uint32_t valid_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint64_t sender_ready = get_noc_addr(sender_x, sender_y, ready_addr);

    // reduce scaler (1.0 in the first row of every face, bf16), as tt/kernels/qk_norm_rope/reader.cpp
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

    // x rows first, pushed one row at a time (the first panel's matmul starts on row 0 while the rest land);
    // gammas and cos/sin (needed only by the first epilogue, after two panels) are read after panel 0
    for (uint32_t r = 0; r < nrows; ++r) {
        cb_x.reserve_back(Kt);
        for (uint32_t k = 0; k < Kt; ++k) {
            noc.async_read(xa, cb_x, xb, {.page_id = (row0 + r) * Kt + k}, {.offset_bytes = k * xb});
        }
        noc.async_read_barrier();
        cb_x.push_back(Kt);
    }
    // PREFETCH (sender only): the DRAM read of panel p+1 is issued right after panel p's multicast, into the
    // other weight slot (the CB holds exactly 2 panels), so the read overlaps the multicast instead of following it
    // (B=8: ~24 panels x (DRAM read + multicast) serial was the op's fixed cost). Same bytes, same slots.
    const uint32_t slot0 = cb_w.get_write_ptr();
    auto read_panel = [&](uint32_t p, uint32_t dst) {
        for (uint32_t k = 0; k < Kt; ++k) {
            for (uint32_t c = 0; c < pw; ++c) {
                noc_async_read(wa.get_noc_addr(k * Nt + panel(p) * pw + c), dst + (k * pw + c) * wb, wb);
            }
        }
    };
    if (PREFETCH && is_sender && n_panels > 0) {
        cb_w.reserve_back(PT);
        read_panel(0, slot0);
    }
    // credits counted per panel parity (sems 4 even / 6 odd): a receiver credits p + 1 before it has received p, so
    // ONE summed counter could reach (N - 1)(p + 1) with a fast receiver one ahead and a slow one still holding slot p;
    // per parity no receiver can be ahead of the panel the sender waits for
    auto qc_cred = [&](uint32_t q) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(QC ? 4 + 2 * (q & 1) : 0));
    };
    volatile tt_l1_ptr uint32_t* qc_got = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(QC ? 5 : 1));
    auto qc_sender = [&](uint32_t q) { return get_noc_addr(sender_x, sender_y, get_semaphore(QC ? 4 + 2 * (q & 1) : 0)); };
    if constexpr (QC && num_cores > 1) {
        if (!is_sender && n_panels > 0) {
            cb_w.reserve_back(PT);
            noc_semaphore_inc(qc_sender(0), 1);  // credit panel 0
        }
    }
    for (uint32_t p = 0; p < n_panels; ++p) {
        if (!(PREFETCH && is_sender)) {
            cb_w.reserve_back(PT);
        }
        const uint32_t wp = cb_w.get_write_ptr();
        if (PREFETCH && is_sender) {
            noc_async_read_barrier();  // panel p (issued in the previous iteration / before the loop) has landed
            if constexpr (num_cores > 1) {
                noc_semaphore_wait(ready, num_cores - 1);
                noc_semaphore_set(ready, 0);
                noc_async_write_multicast(
                    wp, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, wp), PT * wb, num_cores - 1);
                *valid = 1;
                noc_semaphore_set_multicast(
                    valid_addr, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr), num_cores - 1);
            }
            if (p + 1 < n_panels) {
                cb_w.reserve_back(2 * PT);  // both slots free: the compute here has consumed panel p - 1
                read_panel(p + 1, wp == slot0 ? slot0 + PT * wb : slot0);
            }
            if constexpr (num_cores > 1) {
                noc_async_writes_flushed();  // panel p's multicast has left this slot before the compute may pop it
            }
        } else if (WREAD && is_sender) {
            const uint32_t q = p + 1 < n_panels ? 2 : 1;
            cb_w.reserve_back(q * PT);  // slots p (and p + 1) free
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), p + q);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), p + 1);
            if constexpr (QC && num_cores > 1) {
                noc_semaphore_wait_min(qc_cred(p), (num_cores - 1) * (p / 2 + 1));
                noc_async_write_multicast(
                    wp, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, wp), PT * wb, num_cores - 1);
                *qc_got = p + 1;
                noc_semaphore_set_multicast(get_semaphore(5),
                                            get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, get_semaphore(5)),
                                            num_cores - 1);
                noc_async_writes_flushed();
            } else if constexpr (num_cores > 1) {
                noc_semaphore_wait(ready, num_cores - 1);
                noc_semaphore_set(ready, 0);
                noc_async_write_multicast(
                    wp, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, wp), PT * wb, num_cores - 1);
                *valid = 1;
                noc_semaphore_set_multicast(
                    valid_addr, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr), num_cores - 1);
                noc_async_writes_flushed();
            }
        } else if (is_sender) {
            for (uint32_t k = 0; k < Kt; ++k) {
                for (uint32_t c = 0; c < pw; ++c) {
                    noc.async_read(wa, cb_w, wb, {.page_id = k * Nt + panel(p) * pw + c}, {.offset_bytes = (k * pw + c) * wb});
                }
            }
            noc.async_read_barrier();
            if constexpr (num_cores > 1) {
                noc_semaphore_wait(ready, num_cores - 1);
                noc_semaphore_set(ready, 0);
                noc_async_write_multicast(
                    wp, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, wp), PT * wb, num_cores - 1);
                *valid = 1;
                noc_semaphore_set_multicast(
                    valid_addr, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr), num_cores - 1);
                noc_async_writes_flushed();
            }
        } else if constexpr (QC) {
            if (p + 1 < n_panels) {
                cb_w.reserve_back(2 * PT);  // slot p + 1 free: credit it before waiting for panel p
                noc_semaphore_inc(qc_sender(p + 1), 1);
            }
            noc_semaphore_wait_min(qc_got, p + 1);
        } else {
            noc_semaphore_set(valid, 0);
            noc_semaphore_inc(sender_ready, 1);
            noc_semaphore_wait(valid, 1);
        }
        cb_w.push_back(PT);
        if (p == 0) {
            cb_gq.reserve_back(Dt);
            cb_gk.reserve_back(Dt);
            if constexpr (GROW0) {
                constexpr uint32_t ROW = 64, FACE = 1024;  // fp32 face row / face
                const uint32_t bq = cb_gq.get_write_ptr(), bk = cb_gk.get_write_ptr();
                for (uint32_t j = 0; j < Dt; ++j) {
                    noc_async_read(gqa.get_noc_addr(j, 0), bq + j * gbytes, ROW);
                    noc_async_read(gqa.get_noc_addr(j, FACE), bq + j * gbytes + FACE, ROW);
                    noc_async_read(gka.get_noc_addr(j, 0), bk + j * gbytes, ROW);
                    noc_async_read(gka.get_noc_addr(j, FACE), bk + j * gbytes + FACE, ROW);
                }
                noc_async_read_barrier();
                for (uint32_t r = 1; r < 16; r <<= 1) {
                    for (uint32_t j = 0; j < 2 * Dt; ++j) {
                        const uint32_t t = (j < Dt ? bq : bk) + (j % Dt) * gbytes;
                        noc_async_read(get_noc_addr(t), t + r * ROW, r * ROW);
                        noc_async_read(get_noc_addr(t + FACE), t + FACE + r * ROW, r * ROW);
                    }
                    noc_async_read_barrier();
                }
                for (uint32_t j = 0; j < 2 * Dt; ++j) {
                    const uint32_t t = (j < Dt ? bq : bk) + (j % Dt) * gbytes;
                    noc_async_read(get_noc_addr(t), t + 2 * FACE, 2 * FACE);
                }
                // (the barrier below also covers these)
            } else {
                for (uint32_t j = 0; j < Dt; ++j) {
                    noc.async_read(gqa, cb_gq, gbytes, {.page_id = j}, {.offset_bytes = j * gbytes});
                    noc.async_read(gka, cb_gk, gbytes, {.page_id = j}, {.offset_bytes = j * gbytes});
                }
            }
            if (nrows > 0) {
                cb_cos.reserve_back(nrows * Dt);
                cb_sin.reserve_back(nrows * Dt);
                for (uint32_t r = 0; r < nrows; ++r) {
                    for (uint32_t j = 0; j < Dt; ++j) {
                        const uint32_t off = (r * Dt + j) * cbytes;
                        noc.async_read(ca, cb_cos, cbytes, {.page_id = (row0 + r) * Dt + j}, {.offset_bytes = off});
                        noc.async_read(sa, cb_sin, cbytes, {.page_id = (row0 + r) * Dt + j}, {.offset_bytes = off});
                    }
                }
            }
            noc.async_read_barrier();
            cb_gq.push_back(Dt);
            cb_gk.push_back(Dt);
            if (nrows > 0) {
                cb_cos.push_back(nrows * Dt);
                cb_sin.push_back(nrows * Dt);
            }
        }
    }
    if constexpr (QC) {  // every credit / panel of this launch was counted by the last waits
        noc_semaphore_set(qc_cred(0), 0);
        noc_semaphore_set(qc_cred(1), 0);
        noc_semaphore_set(qc_got, 0);
    }
    if (WREAD && is_sender) {  // the writer set landed = n_panels last and touches neither again
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 0);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 0);
    }
    noc_async_write_barrier();
}
