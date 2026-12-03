// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 router logits, two expert tiles per unit (compute_router2.cpp), gate side. Unit u = (head * RT + r) * EP +
// ep: the 2 x DT gate tiles g[head, jb, 2 ep + k] (fp32) into a private scratch (re-read when (head, ep) changes),
// then per lane l (natural order) and step m (j = l + LANES * m) two ROW-broadcast source tiles (k = 0, 1): row 0 =
// g[head, j, (2 ep + k) * 32 : + 32] (face 0 row 0 = columns 0-15, face 1 row 0 = 16-31), as reader_router_gate.cpp.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t g_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t core_i = get_absolute_logical_x() * RT_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = RT_TOTAL / RT_NCORES, REM = RT_TOTAL % RT_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_graw = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gb = get_compile_time_arg_val(1);
    constexpr uint32_t DT = get_compile_time_arg_val(2);  // d / 32
    constexpr uint32_t ET = get_compile_time_arg_val(3);  // experts / 32
    constexpr uint32_t RT = get_compile_time_arg_val(4);  // row tiles
    constexpr uint32_t LANES = get_compile_time_arg_val(5);
    constexpr uint32_t STEPS = DT * 32 / LANES;
    constexpr uint32_t EP = ET / 2;
    constexpr auto g_args = TensorAccessorArgs<7>();

    const uint32_t page = get_local_cb_interface(cb_graw).fifo_page_size;
    const auto s_g = TensorAccessor(g_args, g_addr);
#if RT_EPI
    // a36 "rte": per unit, row 0 of the expert-bias tiles 2 ep, 2 ep + 1 of its head (bias [1, h, 1, E] fp32: page
    // hh * ET + et) for the compute kernel's sigmoid + bias epilogue
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto s_b = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t cb_bias = RT_CB_BIAS;
    CircularBuffer cbbias(cb_bias);
#endif

    Noc noc;
    CircularBuffer cbraw(cb_graw), cbgb(cb_gb);
    cbraw.reserve_back(2 * DT);  // private scratch: reserved once, never pushed (tile k * DT + jb)
    const uint32_t raw_base = get_write_ptr(cb_graw);

    uint32_t cur = 0xFFFFFFFFu;
#ifndef RT_GR
#define RT_GR 1
#endif
    for (uint32_t u = start; u < start + count; ++u) {
#if RT_GRES
        // a42 "rgres": units (head, expert pair)-major, u = (head * EP + ep) * RTP + rp, so a core's consecutive units
        // share their gate: its 64 compact g pages are read ONCE per (head, ep) into CB_GB (resident, indexed by the
        // compute kernel) with one barrier, instead of 64 barriered 4 KB reads per unit
        constexpr uint32_t RTP_ = (RT + RT_GR - 1) / RT_GR;
        const uint32_t key = u / RTP_;
        const uint32_t hh = key / EP;
        const uint32_t ep = key - hh * EP;
        if (key != cur) {
            constexpr uint32_t NPG = LANES * (STEPS / 4);
            constexpr auto gc_args = TensorAccessorArgs<RT_GC_CTA>();
            const auto s_gc = TensorAccessor(gc_args, get_common_arg_val<uint32_t>(RT_GC_RTA));
            const uint32_t gb_page = get_local_cb_interface(cb_gb).fifo_page_size;
            cbgb.reserve_back(NPG);
            for (uint32_t i = 0; i < NPG; ++i) {
                noc.async_read(s_gc, cbgb, gb_page, {.page_id = key * NPG + i}, {.offset_bytes = i * gb_page});
            }
            noc.async_read_barrier();
            cbgb.push_back(NPG);
            cur = key;
        }
        (void)raw_base;
        (void)page;
        if (false)
#else
        const uint32_t hr = u / EP;
        const uint32_t ep = u - hr * EP;
        const uint32_t hh = hr / ((RT + RT_GR - 1) / RT_GR);  // unit (head * RTP + rp) * EP + ep (a36 router4)
        const uint32_t key = hh * EP + ep;
#endif
        if (key != cur) {
            for (uint32_t k = 0; k < 2; ++k) {
                for (uint32_t jb = 0; jb < DT; ++jb) {
                    noc.async_read(s_g, cbraw, page, {.page_id = (hh * DT + jb) * ET + 2 * ep + k},
                                   {.offset_bytes = (k * DT + jb) * page});
                }
            }
            noc.async_read_barrier();
            cur = key;
        }
#if RT_COMPACT
        // a38: per 4 steps one compact g tile (magi_router_sfpu.hpp magi_router_chunk_t): plane q = 8 s + 4 k + fcp
        // (fc = fcp / 2, par = fcp % 2), lane (i, c) = g[j_s, expert tile 2 ep + k, column 16 fc + 2 c + par] for
        // i = 0..3, at element (q / 8) * 256 + ((q % 8) / 2 * 4 + i) * 16 + 2 c + q % 2
        for (uint32_t lane = 0; lane < LANES; ++lane) {
            for (uint32_t ch = 0; ch < STEPS / 4; ++ch) {
                cbgb.reserve_back(1);
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_gb));
                for (uint32_t s = 0; s < 4; ++s) {
                    const uint32_t j = lane + LANES * (4 * ch + s);
                    const uint32_t jr = j & 31;
#pragma GCC unroll 1
                    for (uint32_t kf = 0; kf < 8; ++kf) {
                        const uint32_t k = kf >> 2, fc = (kf >> 1) & 1, par = kf & 1;
                        // source: raw tile (k, j / 32) element (row jr, column 16 fc + 2 c + par)
                        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                            raw_base + (k * DT + (j >> 5)) * page) + ((jr >> 4) * 2 + fc) * 256 + (jr & 15) * 16 + par;
                        const uint32_t q = 8 * s + kf;
                        volatile tt_l1_ptr uint32_t* d = dst + (q >> 3) * 256 + ((q & 7) >> 1) * 64 + (q & 1);
#pragma GCC unroll 8
                        for (uint32_t c = 0; c < 8; ++c) {
                            const uint32_t v = src[2 * c];
                            d[2 * c] = v;
                            d[16 + 2 * c] = v;
                            d[32 + 2 * c] = v;
                            d[48 + 2 * c] = v;
                        }
                    }
                }
                cbgb.push_back(1);
            }
        }
        if (false)
#endif
#if RT_GC
        // a38: the unit's precomputed compact g tiles (router_kernel._g_compact: page ((hh * EP + ep) * LANES + lane)
        // * (STEPS / 4) + ch, one 4 KB page per 4 steps), read as they are (a42 RT_GRES: once per (head, ep) above)
#if !RT_GRES
        {
            constexpr auto gc_args = TensorAccessorArgs<RT_GC_CTA>();
            const auto s_gc = TensorAccessor(gc_args, get_common_arg_val<uint32_t>(RT_GC_RTA));
            const uint32_t gb_page = get_local_cb_interface(cb_gb).fifo_page_size;
            for (uint32_t lane = 0; lane < LANES; ++lane) {
                for (uint32_t ch = 0; ch < STEPS / 4; ++ch) {
                    cbgb.reserve_back(1);
                    noc.async_read(s_gc, cbgb, gb_page, {.page_id = ((hh * EP + ep) * LANES + lane) * (STEPS / 4) + ch},
                                   {.offset_bytes = 0});
                    noc.async_read_barrier();
                    cbgb.push_back(1);
                }
            }
        }
#endif
        if (false)
#endif
        {
#ifndef RT_B4
#define RT_B4 0
#endif
        constexpr uint32_t SB = RT_B4 ? 4 : 1;  // a38 RT_B4: 4 steps per reserve / push (tile 2 s + k)
        for (uint32_t lane = 0; lane < LANES; ++lane) {
            for (uint32_t m0 = 0; m0 < STEPS; m0 += SB) {
              cbgb.reserve_back(2 * SB);
              for (uint32_t s = 0; s < SB; ++s) {
                const uint32_t m = m0 + s;
                const uint32_t j = lane + LANES * m;
                const uint32_t jr = j & 31;
#if defined(RT_DIAG) && RT_DIAG == 4
                if (false)  // timing diagnostic: no source building
#endif
                for (uint32_t k = 0; k < 2; ++k) {
                    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        raw_base + (k * DT + (j >> 5)) * page) + ((jr >> 4) * 2) * 256 + (jr & 15) * 16;
                    volatile tt_l1_ptr uint32_t* dst =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_gb) + (2 * s + k) * page);
#if RT_DMB
                    // a38: loads batched before the stores (see writer_router_x2.cpp)
                    uint32_t a[16], b[16];
#pragma GCC unroll 16
                    for (uint32_t i = 0; i < 16; ++i) {
                        a[i] = src[i];
                    }
#pragma GCC unroll 16
                    for (uint32_t i = 0; i < 16; ++i) {
                        b[i] = src[256 + i];
                    }
#pragma GCC unroll 16
                    for (uint32_t i = 0; i < 16; ++i) {
                        dst[i] = a[i];
                    }
#pragma GCC unroll 16
                    for (uint32_t i = 0; i < 16; ++i) {
                        dst[256 + i] = b[i];
                    }
#else
#pragma GCC unroll 16
                    for (uint32_t i = 0; i < 16; ++i) {
                        dst[i] = src[i];
                        dst[256 + i] = src[256 + i];
                    }
#endif
                }
              }
              cbgb.push_back(2 * SB);
            }
        }
        }
#if RT_EPI
        cbbias.reserve_back(2);
        for (uint32_t k = 0; k < 2; ++k) {
            const uint32_t dst = get_write_ptr(cb_bias) + k * page;
            noc_async_read(s_b.get_noc_addr(hh * ET + 2 * ep + k, 0), dst, 64);
            noc_async_read(s_b.get_noc_addr(hh * ET + 2 * ep + k, 1024), dst + 1024, 64);
        }
        noc_async_read_barrier();
        cbbias.push_back(2);
#endif
    }
}
