// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Row-owning matmul (-PPLX matmul role), reader / weight multicast (RISCV_0, NOC_0).
// Every core owns `nrows` whole tile rows of x ([M, K], all K) and reads them once into the resident in0 CB. The
// weight w [K, N] is streamed as full-K column panels (Kt x pw tiles, row-major in the CB): the sender core reads a
// panel from DRAM and multicasts it to the same CB slot of every core (non-loopback multicast over the full grid
// rectangle, G - 1 destinations; the classic ready / valid semaphore handshake). x and w are each read from DRAM once.
//
// S sender cores each read a K-slice (Kt / S rows of the panel, a contiguous byte range of the CB slot) and multicast
// it; semaphore 0 on a sender counts the other cores' "slot free" increments, semaphore 1 + s is "slice s valid".
// PIPE (sender): the DRAM read of panel p + 1 (into slot (p + 1) % SLOTS) is issued right after panel p's multicast
// is issued, so read and multicast overlap (measured serial: ~5.5 us read + ~9 us multicast per 278 KB panel).
// DUAL (two weights, two outputs: GDN qkv + z over the same x): panels p < P1 come from w (Nt wide), the rest from
// w2 (Nt2 wide); P1 = n_panels and w2 = w otherwise.
// CTAs: Kt, Nt (w width in tiles), pw, n_panels, num_cores, S, DBG, SLOTS, PIPE, P1, Nt2, NORM, TensorAccessorArgs(x),
//       (w), (w2). NORM: no x reads (the writer streams h + d and the compute normalizes into the x CB). RTAs: ..., [12] w2_addr, sender coords from 13
// RTAs: x_addr, w_addr, row0, nrows, my_sender (S = not a sender), mc_x0, mc_y0, mc_x1, mc_y1 (NOC_0 coords),
//       n_ex, ex_row0, ex_row1 (global tile rows of up to 2 partial rows, loaded after the nrows full rows),
//       sender NOC coords x0, y0, ..., x_{S-1}, y_{S-1}
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t row0 = get_arg_val<uint32_t>(2);
    const uint32_t nrows = get_arg_val<uint32_t>(3);
    const uint32_t me = get_arg_val<uint32_t>(4);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(5);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(6);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(7);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(8);
    const uint32_t n_ex = get_arg_val<uint32_t>(9);
    const uint32_t ex_rows[2] = {get_arg_val<uint32_t>(10), get_arg_val<uint32_t>(11)};

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t pw = get_compile_time_arg_val(2);
    constexpr uint32_t n_panels = get_compile_time_arg_val(3);
    constexpr uint32_t num_cores = get_compile_time_arg_val(4);
    constexpr uint32_t S = get_compile_time_arg_val(5);
    constexpr uint32_t DBG = get_compile_time_arg_val(6);  // probe only: bit4 skip the NORM h+d reads, bit5 skip the NORM d reads, bit0 skip the panel DRAM read, bit1 no multicast, bit2 skip the data multicast (handshake only), bit3 skip the x row reads
    constexpr uint32_t SLOTS = get_compile_time_arg_val(7);
    constexpr bool PIPE = get_compile_time_arg_val(8) != 0 && DBG == 0 && num_cores > 1;
    constexpr uint32_t P1 = get_compile_time_arg_val(9);
    constexpr uint32_t Nt2 = get_compile_time_arg_val(10);
    constexpr bool NORM = get_compile_time_arg_val(11) != 0;  // x comes from the compute's add+norm prologue
    constexpr auto x_args = TensorAccessorArgs<12>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    // NORM: CTAs after w2's accessor: rblk, TensorAccessorArgs(h), (d), (gamma); RTAs after the sender coords: h, d, gamma
    constexpr uint32_t NA = w2_args.next_compile_time_args_offset();
    constexpr uint32_t rblk = get_compile_time_arg_val(NA);
    constexpr auto h_args = TensorAccessorArgs<NA + 1>();
    constexpr auto d_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr bool MASK = get_compile_time_arg_val(m_args.next_compile_time_args_offset()) != 0;
    // gamma [32, K] has equal rows -> read 64 B of row 0 per face and replicate locally (GROW0 = bytes per datum)
    constexpr uint32_t GROW0 = get_compile_time_arg_val(m_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t PT = Kt * pw;
    constexpr uint32_t KS = Kt / S;  // panel rows per sender slice

    Noc noc;
    CircularBuffer cb_x(tt::CBIndex::c_0);
    CircularBuffer cb_w(tt::CBIndex::c_1);
    const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const auto xa = TensorAccessor(x_args, x_addr);
    const auto wa = TensorAccessor(w_args, w_addr);
    const auto wa2 = TensorAccessor(w2_args, get_arg_val<uint32_t>(12));
    auto wsrc = [&](uint32_t k, uint32_t p, uint32_t c) -> uint64_t {
        return p < P1 ? wa.get_noc_addr(k * Nt + p * pw + c) : wa2.get_noc_addr(k * Nt2 + (p - P1) * pw + c);
    };

    const uint32_t ready_addr = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    uint64_t sender_ready[S];
    uint32_t valid_addr[S];
    for (uint32_t s = 0; s < S; ++s) {
        sender_ready[s] = get_noc_addr(get_arg_val<uint32_t>(13 + 2 * s), get_arg_val<uint32_t>(14 + 2 * s), ready_addr);
        valid_addr[s] = get_semaphore(1 + s);
    }

    // x rows: pushed one row at a time so panel 0's compute starts on row 0 while the other rows stream in; the
    // sender issues its first panel read before its own rows
    const uint32_t nall = NORM ? 0 : nrows + n_ex;
    auto read_rows = [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            const uint32_t grow = r < nrows ? row0 + r : ex_rows[r - nrows];
            cb_x.reserve_back(Kt);
            for (uint32_t k = 0; k < ((DBG & 8) ? 0 : Kt); ++k) {
                noc.async_read(xa, cb_x, xb, {.page_id = grow * Kt + k}, {.offset_bytes = k * xb});
            }
            noc.async_read_barrier();
            cb_x.push_back(Kt);
        }
    };
    const uint32_t first = nall > 0 ? 1 : 0;  // a receiver reads its row 0 right after signalling panel 0
    // NORM: scaler + gamma once, then h + d of every owned row in chunks of rblk tiles (c_2 / c_3, 2 chunks deep);
    // the compute sums and normalizes them into the x CB, the writer writes the sums back (yres)
    auto read_norm_rows = [&]() {
        if constexpr (NORM) {
            const uint32_t nb = 13 + 2 * S;
            CircularBuffer cb_a(tt::CBIndex::c_2), cb_b(tt::CBIndex::c_3), cb_scaler(tt::CBIndex::c_4),
                cb_gamma(tt::CBIndex::c_5);
            const uint32_t ab = get_tile_size(tt::CBIndex::c_2), bb = get_tile_size(tt::CBIndex::c_3),
                           gb = get_tile_size(tt::CBIndex::c_5);
            const auto ha = TensorAccessor(h_args, get_arg_val<uint32_t>(nb));
            const auto da = TensorAccessor(d_args, get_arg_val<uint32_t>(nb + 1));
            const auto ga = TensorAccessor(g_args, get_arg_val<uint32_t>(nb + 2));
            cb_scaler.reserve_back(1);
            volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_scaler.get_write_ptr());
            for (uint32_t i = 0; i < 512; ++i) {
                sc[i] = 0;
            }
            for (uint32_t f = 0; f < 4; ++f) {
                for (uint32_t i = 0; i < 8; ++i) {
                    sc[f * 128 + i] = 0x3F803F80;  // 1.0 in row 0 of every face (the 1/K scale is applied in DST)
                }
            }
            cb_scaler.push_back(1);
            cb_gamma.reserve_back(Kt);
            if constexpr (GROW0 == 8) {
                // dense-5: bf16 gamma from this core's own row-major replica page ([cores, K] DRAM, RTA after the
                // mask): one 2*K-byte read staged in the LAST gamma tile (2 KB at K = 1024), scattered into row 0 of
                // faces 0 / 1 of every tile (the last tile last: its sources live in its own faces 2 / 3), then the
                // usual doubling. All cores reading the same 64 B of one [32, K] tensor was a DRAM hot spot (the
                // add+norm op's twin of this read took 11-39 us,). Same CB bytes (bit-identical).
                static_assert(2 * Kt * 32 <= 2048, "replica row must fit in one bf16 tile");
                constexpr uint32_t ROW = 32, FACE = 512;
                const uint32_t gbase = cb_gamma.get_write_ptr();
                const uint32_t stage = gbase + (Kt - 1) * gb;
                const uint32_t gpage = get_arg_val<uint32_t>(nb + 3 + (MASK ? 1 : 0));
                noc_async_read(ga.get_noc_addr(gpage), stage, Kt * 2 * ROW);
                noc_async_read_barrier();
                for (uint32_t j = 0; j + 1 < Kt; ++j) {
                    const uint32_t dst = gbase + j * gb;
                    noc_async_read(get_noc_addr(stage + j * 2 * ROW), dst, ROW);
                    noc_async_read(get_noc_addr(stage + j * 2 * ROW + ROW), dst + FACE, ROW);
                }
                noc_async_read_barrier();
                noc_async_read(get_noc_addr(stage + (Kt - 1) * 2 * ROW), stage, ROW);
                noc_async_read(get_noc_addr(stage + (Kt - 1) * 2 * ROW + ROW), stage + FACE, ROW);
                noc_async_read_barrier();
                for (uint32_t r = 1; r < 16; r <<= 1) {
                    for (uint32_t j = 0; j < Kt; ++j) {
                        const uint32_t t = gbase + j * gb;
                        noc_async_read(get_noc_addr(t), t + r * ROW, r * ROW);
                        noc_async_read(get_noc_addr(t + FACE), t + FACE + r * ROW, r * ROW);
                    }
                    noc_async_read_barrier();
                }
                for (uint32_t j = 0; j < Kt; ++j) {
                    const uint32_t t = gbase + j * gb;
                    noc_async_read(get_noc_addr(t), t + 2 * FACE, 2 * FACE);
                }
                noc_async_read_barrier();
            } else if constexpr (GROW0 == 2 || GROW0 == 4) {
                // (as tt/kernels/add_rms_norm/reader.cpp): 64 B of the first face rows of faces 0 / 1 from
                // DRAM (rows are equal), then L1 -> L1 doubling within the faces and faces 0 / 1 -> 2 / 3
                constexpr uint32_t ROW = 16 * GROW0, FACE = 256 * GROW0;
                const uint32_t gbase = cb_gamma.get_write_ptr();
                for (uint32_t j = 0; j < Kt; ++j) {
                    const uint32_t dst = gbase + j * gb;
                    noc_async_read(ga.get_noc_addr(j, 0), dst, 64);
                    noc_async_read(ga.get_noc_addr(j, FACE), dst + FACE, 64);
                }
                noc_async_read_barrier();
                for (uint32_t r = 64 / ROW; r < 16; r <<= 1) {
                    for (uint32_t j = 0; j < Kt; ++j) {
                        const uint32_t t = gbase + j * gb;
                        noc_async_read(get_noc_addr(t), t + r * ROW, r * ROW);
                        noc_async_read(get_noc_addr(t + FACE), t + FACE + r * ROW, r * ROW);
                    }
                    noc_async_read_barrier();
                }
                for (uint32_t j = 0; j < Kt; ++j) {
                    const uint32_t t = gbase + j * gb;
                    noc_async_read(get_noc_addr(t), t + 2 * FACE, 2 * FACE);
                }
                noc_async_read_barrier();
            } else {
                for (uint32_t j = 0; j < Kt; ++j) {
                    noc.async_read(ga, cb_gamma, gb, {.page_id = j}, {.offset_bytes = j * gb});
                }
                noc.async_read_barrier();
            }
            cb_gamma.push_back(Kt);
            CircularBuffer cb_m(tt::CBIndex::c_6);
            const auto ma = TensorAccessor(m_args, MASK ? get_arg_val<uint32_t>(nb + 3) : 0);
            for (uint32_t r = 0; r < nrows; ++r) {
                if constexpr (MASK) {  // token mask [N, 1] TILE: page = tile row
                    cb_m.reserve_back(1);
                    noc.async_read(ma, cb_m, get_tile_size(tt::CBIndex::c_6), {.page_id = row0 + r}, {.offset_bytes = 0});
                }
                for (uint32_t j0 = 0; j0 < Kt; j0 += rblk) {
                    const uint32_t page = (row0 + r) * Kt + j0;
                    cb_a.reserve_back(rblk);
                    cb_b.reserve_back(rblk);
                    for (uint32_t d = 0; d < ((DBG & 16) ? 0 : rblk); ++d) {
                        if constexpr (!(DBG & 32)) {
                            noc.async_read(da, cb_b, bb, {.page_id = page + d}, {.offset_bytes = d * bb});
                        }
                        noc.async_read(ha, cb_a, ab, {.page_id = page + d}, {.offset_bytes = d * ab});
                    }
                    noc.async_read_barrier();
                    if (MASK && j0 == 0) {
                        cb_m.push_back(1);
                    }
                    cb_a.push_back(rblk);
                    cb_b.push_back(rblk);
                }
            }
        }
    };
    if (PIPE && me < S) {
        const uint32_t k0 = me * KS;
        const uint32_t wbase = cb_w.get_write_ptr();  // slot 0: nothing reserved / pushed yet
        auto slot = [&](uint32_t p) { return wbase + (p % SLOTS) * PT * wb; };
        auto issue = [&](uint32_t p) {
            const uint32_t a = slot(p);
            for (uint32_t k = k0; k < k0 + KS; ++k) {
                for (uint32_t c = 0; c < pw; ++c) {
                    noc_async_read(wsrc(k, p, c), a + (k * pw + c) * wb, wb);
                }
            }
        };
        cb_w.reserve_back(PT);
        issue(0);
        for (uint32_t p = 0; p < n_panels; ++p) {
            for (uint32_t s = 0; s < S; ++s) {
                if (s != me) {
                    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr[s]), 0);
                    noc_semaphore_inc(sender_ready[s], 1);
                }
            }
            noc_async_read_barrier();
            const uint32_t src = slot(p) + k0 * pw * wb;
            noc_semaphore_wait(ready, num_cores - 1);
            noc_semaphore_set(ready, 0);
            noc_async_write_multicast(src, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, src), KS * pw * wb,
                                      num_cores - 1);
            volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr[me]);
            *v = 1;
            noc_semaphore_set_multicast(valid_addr[me],
                                        get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr[me]),
                                        num_cores - 1);
            if (p + 1 < n_panels) {
                cb_w.reserve_back(2 * PT);  // slot p (not pushed yet) + slot p + 1
                issue(p + 1);
            }
            noc_async_writes_flushed();
            for (uint32_t s = 0; s < S; ++s) {
                if (s != me) {
                    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr[s]), 1);
                }
            }
            cb_w.push_back(PT);
            if (p == 0) {
                read_rows(0, nall);
            }
        }
        noc_async_write_barrier();
        return;
    }
    for (uint32_t p = 0; p < n_panels; ++p) {
        cb_w.reserve_back(PT);
        const uint32_t wp = cb_w.get_write_ptr();
        if constexpr (DBG & 2) {
            cb_w.push_back(PT);
            if (p == 0) {
                read_rows(0, nall);
            }
            continue;
        }
        for (uint32_t s = 0; s < S; ++s) {
            if (s != me) {
                noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr[s]), 0);
                noc_semaphore_inc(sender_ready[s], 1);
            }
        }
        if (p == 0 && me >= S) {
            read_rows(0, first);
            read_norm_rows();
        }
        if (me < S) {
            const uint32_t k0 = me * KS;
            for (uint32_t k = k0; k < k0 + ((DBG & 1) ? 0 : KS); ++k) {
                for (uint32_t c = 0; c < pw; ++c) {
                    noc_async_read(wsrc(k, p, c), wp + (k * pw + c) * wb, wb);
                }
            }
            noc.async_read_barrier();
            if constexpr (num_cores > 1) {
                const uint32_t src = wp + k0 * pw * wb;
                noc_semaphore_wait(ready, num_cores - 1);
                noc_semaphore_set(ready, 0);
                if constexpr (!(DBG & 4)) {
                    noc_async_write_multicast(src, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, src),
                                              KS * pw * wb, num_cores - 1);
                }
                volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr[me]);
                *v = 1;
                noc_semaphore_set_multicast(valid_addr[me],
                                            get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr[me]),
                                            num_cores - 1);
                noc_async_writes_flushed();
            }
        }
        for (uint32_t s = 0; s < S; ++s) {
            if (s != me) {
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr[s]), 1);
            }
        }
        cb_w.push_back(PT);
        if (p == 0) {
            read_rows(me >= S ? first : 0, nall);
            if (me < S) {
                read_norm_rows();
            }
        }
    }
    noc_async_write_barrier();
}
