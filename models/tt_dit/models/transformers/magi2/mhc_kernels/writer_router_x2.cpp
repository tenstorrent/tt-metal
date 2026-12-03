// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 router logits, two expert tiles per unit (compute_router2.cpp), x side and output. Unit u = (head * RT + r)
// * EP + ep (ep: expert-tile pair): the DT bf16 x tiles of (head, r) into a private scratch (re-read when (head, r)
// changes), then per lane l (natural order) and step m (j = l + LANES * m) one COLUMN-broadcast source tile (fp32,
// column 0 = x[head, r*32 : r*32+32, j], exact), as writer_router_x.cpp; then the unit's two output tiles.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {
FORCE_INLINE uint32_t tile_el(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t core_i = get_absolute_logical_x() * RT_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = RT_TOTAL / RT_NCORES, REM = RT_TOTAL % RT_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_xraw = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xb = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t DT = get_compile_time_arg_val(3);
    constexpr uint32_t ET = get_compile_time_arg_val(4);
    constexpr uint32_t LANES = get_compile_time_arg_val(5);
    constexpr uint32_t STEPS = DT * 32 / LANES;
    constexpr uint32_t EP = ET / 2;
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
#ifndef RT_GR
#define RT_GR 1
#endif
    // RT_GR row tiles per unit (a36 router4): unit u = (head * RTP + rp) * EP + ep, rows rp * GR + ri (a missing last
    // row computes a copy of the previous one and is not written)
    constexpr uint32_t GR = RT_GR;
    constexpr uint32_t RT = RT_ROWS;
    constexpr uint32_t RTP = (RT + GR - 1) / GR;
    const uint32_t x_page = get_local_cb_interface(cb_xraw).fifo_page_size;
    const uint32_t xb_page = get_local_cb_interface(cb_xb).fifo_page_size;
    const uint32_t out_page = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_out = TensorAccessor(out_args, out_addr);

    Noc noc;
    CircularBuffer cbraw(cb_xraw), cbxb(cb_xb), cbo(cb_out);
#if RT_EPI
    // a36 "rte": the second output (scores + bias), same pages as the first (scores)
    constexpr auto out2_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto s_out2 = TensorAccessor(out2_args, get_common_arg_val<uint32_t>(2));
    CircularBuffer cbo2(RT_CB_OUT2);
#endif
    cbraw.reserve_back(GR * DT);  // private scratch: reserved once, never pushed (row ri at ri * DT)
    const uint32_t raw_base = get_write_ptr(cb_xraw);

    uint32_t cur = 0xFFFFFFFFu;
    for (uint32_t u = start; u < start + count; ++u) {
#if RT_GRES
        // a42 "rgres": u = (head * EP + ep) * RTP + rp (reader_router_gate2.cpp); x re-read per unit (cur = hp)
        const uint32_t gk = u / RTP;
        const uint32_t hh = gk / EP, ep = gk - (gk / EP) * EP;
        const uint32_t rp = u - gk * RTP, r0 = rp * GR;
        const uint32_t hp = hh * RTP + rp;
#else
        const uint32_t hp = u / EP;
        const uint32_t ep = u - hp * EP;
        const uint32_t hh = hp / RTP, r0 = (hp - hh * RTP) * GR;
#endif
        if (hp != cur) {
            for (uint32_t ri = 0; ri < GR; ++ri) {
                const uint32_t r = r0 + ri < RT ? r0 + ri : RT - 1;
                for (uint32_t jb = 0; jb < DT; ++jb) {
                    noc.async_read(s_x, cbraw, x_page, {.page_id = (hh * RT + r) * DT + jb},
                                   {.offset_bytes = (ri * DT + jb) * x_page});
                }
            }
            noc.async_read_barrier();
            cur = hp;
        }
#if RT_COMPACT
        // a38: per 4 steps one compact x tile per row tile (magi_router_sfpu.hpp magi_router_chunk_t): plane
        // q = 8 s + frb (fr = frb / 4, band = frb % 4), lane (i, c) = x[16 fr + 4 band + i, j_s] for c = 0..7, at
        // element (q / 8) * 256 + ((q % 8) / 2 * 4 + i) * 16 + 2 c + q % 2 (fp32, exact)
        for (uint32_t lane = 0; lane < LANES; ++lane) {
            for (uint32_t ch = 0; ch < STEPS / 4; ++ch) {
                cbxb.reserve_back(GR);
                for (uint32_t ri = 0; ri < GR; ++ri) {
                    volatile tt_l1_ptr uint32_t* dst =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_xb) + ri * xb_page);
                    for (uint32_t s = 0; s < 4; ++s) {
                        const uint32_t j = lane + LANES * (4 * ch + s);
                        const uint32_t jc = j & 31;
                        volatile tt_l1_ptr uint16_t* src =
                            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw_base + (ri * DT + (j >> 5)) * x_page);
#pragma GCC unroll 1
                        for (uint32_t frb = 0; frb < 8; ++frb) {
                            const uint32_t q = 8 * s + frb;
                            const uint32_t t0 = 16 * (frb >> 2) + 4 * (frb & 3);
                            volatile tt_l1_ptr uint32_t* d = dst + (q >> 3) * 256 + ((q & 7) >> 1) * 64 + (q & 1);
#pragma GCC unroll 4
                            for (uint32_t i = 0; i < 4; ++i) {
                                const uint32_t v = static_cast<uint32_t>(src[tile_el(t0 + i, jc)]) << 16;
                                volatile tt_l1_ptr uint32_t* di = d + i * 16;
                                di[0] = v; di[2] = v; di[4] = v; di[6] = v;
                                di[8] = v; di[10] = v; di[12] = v; di[14] = v;
                            }
                        }
                    }
                }
                cbxb.push_back(GR);
            }
        }
        if (false)
#endif
#ifndef RT_B4
#define RT_B4 0
#endif
        // RT_B4 (a38): 4 steps per reserve / push (tile s * GR + ri)
#ifndef RT_XSB4
#define RT_XSB4 0  // a42: 4 steps per reserve / push with the RT_GC compute kernel (it waits for a chunk at once)
#endif
        constexpr uint32_t SB = (RT_B4 || RT_XSB4) ? 4 : 1;
        for (uint32_t lane = 0; lane < LANES; ++lane) {
            for (uint32_t m0 = 0; m0 < STEPS; m0 += SB) {
              cbxb.reserve_back(SB * GR);
              for (uint32_t s = 0; s < SB; ++s) {
                const uint32_t m = m0 + s;
                const uint32_t j = lane + LANES * m;
                const uint32_t jc = j & 31;
#if (defined(RT_DIAG) && RT_DIAG == 4) || (defined(RT_DIAGB) && (RT_DIAGB & 4))
                if (false)  // timing diagnostic: no source building
#endif
                for (uint32_t ri = 0; ri < GR; ++ri) {
                    volatile tt_l1_ptr uint16_t* src =
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw_base + (ri * DT + (j >> 5)) * x_page);
                    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        get_write_ptr(cb_xb) + (s * GR + ri) * xb_page);
#if RT_XB16
                    // a38: bf16 column-broadcast sources (CB_XB bf16): the raw values as they are
#pragma GCC unroll 1
                    for (uint32_t fr = 0; fr < 2; ++fr) {
                        volatile tt_l1_ptr uint16_t* s = src + (fr * 2 + (jc >> 4)) * 256 + (jc & 15);
                        volatile tt_l1_ptr uint16_t* dd =
                            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst) + fr * 512;
                        uint32_t v[16];
#pragma GCC unroll 16
                        for (uint32_t tt = 0; tt < 16; ++tt) {
                            v[tt] = s[tt * 16];
                        }
#pragma GCC unroll 16
                        for (uint32_t tt = 0; tt < 16; ++tt) {
                            dd[tt * 16] = v[tt];
                        }
                    }
#elif RT_DMB
                    // a38: 16 loads issued back to back, then 16 stores (volatile accesses keep program order: a
                    // load-store pair per element waits for every load's L1 latency)
#pragma GCC unroll 1
                    for (uint32_t fr = 0; fr < 2; ++fr) {
                        volatile tt_l1_ptr uint16_t* s = src + (fr * 2 + (jc >> 4)) * 256 + (jc & 15);
                        volatile tt_l1_ptr uint32_t* dd = dst + fr * 512;
                        uint32_t v[16];
#pragma GCC unroll 16
                        for (uint32_t tt = 0; tt < 16; ++tt) {
                            v[tt] = s[tt * 16];
                        }
#pragma GCC unroll 16
                        for (uint32_t tt = 0; tt < 16; ++tt) {
                            dd[tt * 16] = v[tt] << 16;  // bf16 -> fp32, exact
                        }
                    }
#else
#pragma GCC unroll 8
                    for (uint32_t t = 0; t < 32; ++t) {
                        dst[tile_el(t, 0)] = static_cast<uint32_t>(src[tile_el(t, jc)]) << 16;  // bf16 -> fp32, exact
                    }
#endif
                }
              }
              cbxb.push_back(SB * GR);
            }
        }
        for (uint32_t ri = 0; ri < GR; ++ri) {
            for (uint32_t k = 0; k < 2; ++k) {
                cbo.wait_front(1);
#if RT_EPI
                cbo2.wait_front(1);
#endif
                if (r0 + ri < RT) {
                    noc.async_write(cbo, s_out, out_page, {.offset_bytes = 0},
                                    {.page_id = (hh * RT + r0 + ri) * ET + 2 * ep + k});
#if RT_EPI
                    noc.async_write(cbo2, s_out2, out_page, {.offset_bytes = 0},
                                    {.page_id = (hh * RT + r0 + ri) * ET + 2 * ep + k});
#endif
                    noc.async_write_barrier();
                }
                cbo.pop_front(1);
#if RT_EPI
                cbo2.pop_front(1);
#endif
            }
        }
    }
}
