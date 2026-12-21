// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// mHC expand reader (mhc_expand5_reader.cpp, token-group layout, y bf16 token rows) with y taken from the all-reduce
// landing buffers instead of DRAM: the x rows and the zero fill (independent of the all-reduce) are done first, then
// the reader waits for the landing semaphore (role 0: this core owns the landing buffer of its column slice, tokens of
// group 0 and 1 both read it: it signals the partner) or for the partner's signal (role 1: reads the chunk from the
// partner's landing buffer). y chunk format ('compact'): NG tiles x [face 0 rows 0..7 (256 B) | face 1 rows 0..7 (256
// B)], bf16, rows = tokens.

#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

#if defined(KFT_PF) || defined(KFT_TAR)
// argument layout when kf_tail extensions ride on this reader: CT args = this reader's (0..10 + x accessor), then
// KFT_PF prefetch jobs (count, page bytes, stride + accessor each), then the extension's own; runtime args 0..4, then
// one base page per job; common args 0..2, then (source, destination) per job.
namespace kft_args {
constexpr uint32_t X_END = TensorAccessorArgs<11>().next_compile_time_args_offset();
#ifdef KFT_PF
constexpr uint32_t PF_J0_END = TensorAccessorArgs<X_END + 3>().next_compile_time_args_offset();
#if KFT_PF > 1
constexpr uint32_t PF_END = TensorAccessorArgs<PF_J0_END + 3>().next_compile_time_args_offset();
#else
constexpr uint32_t PF_END = PF_J0_END;
#endif
constexpr uint32_t NJ = KFT_PF;
#else
constexpr uint32_t PF_END = X_END;
constexpr uint32_t NJ = 0;
#endif
constexpr uint32_t CT_END = PF_END;
constexpr uint32_t RT_END = 5 + NJ;
constexpr uint32_t CM_END = 3 + 2 * NJ;
}  // namespace kft_args
#endif

void kernel_main() {
    constexpr uint32_t cb_b = get_compile_time_arg_val(0);
    constexpr uint32_t cb_s = get_compile_time_arg_val(1);
    constexpr uint32_t T = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t NGRP = get_compile_time_arg_val(4);  // token groups of 4
    constexpr uint32_t NG = get_compile_time_arg_val(5);    // column tiles per core
    constexpr uint32_t SEM_P = get_compile_time_arg_val(6);
    constexpr uint32_t TG = get_compile_time_arg_val(
        7);  // tokens per group: 4 (T <= 8) or 6 (T <= 12): 4 TG x rows + TG y rows <= 32 rows of the B tile
    constexpr uint32_t YB =
        get_compile_time_arg_val(8);  // compact y tile bytes in the landing buffer: 512 (8 rows) or 1024 (16 rows)
    constexpr uint32_t PPL =
        get_compile_time_arg_val(9);  // reducers filling the landing buffer (semaphore increments per call)
    constexpr uint32_t P =
        get_compile_time_arg_val(10);  // passes: this core serves token groups g, g + NGRP, ... (T > 12)
    constexpr auto x_args = TensorAccessorArgs<11>();
    constexpr uint32_t TILE = 4096;
    constexpr uint32_t G = P;  // B tiles per column tile: one per pass

    const uint32_t j0 = get_arg_val<uint32_t>(0);
    const uint32_t g0 = get_arg_val<uint32_t>(1);  // this core's first token group
    const uint32_t role = get_arg_val<uint32_t>(2);
    const uint32_t partner_x = get_arg_val<uint32_t>(3);
    const uint32_t partner_y = get_arg_val<uint32_t>(4);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t gsem = get_common_arg_val<uint32_t>(1);
    const uint32_t land_base = get_common_arg_val<uint32_t>(2);

    Noc noc;
    const auto x_acc = TensorAccessor(x_args, x_addr, TILE);
    experimental::CB cbb(cb_b), cbs(cb_s);

    DeviceZoneScopedN("ER_ALL");
    cbs.reserve_back(1);
    cbb.reserve_back(G * NG);
    noc.async_write_zeros(cbb, G * NG * TILE, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();

    // pass p serves token group g0 + NGRP p (B tile gi * P + p); a group past the last token (nv = 0) leaves its zero
    // tile
#ifdef FT_MIX24
    // DSV41_RFL_CP24ONE (T 17..24 in one program): the token groups of the two-program path, so every token sits at the
    // same row / K position of its B tile as there: rows 0..15 in groups of 6 ([0, 6), [6, 12), [12, 16)), rows 16..23
    // in groups of 4 ([16, 20), [20, 24)); group gg = g0 + NGRP p
    auto group_tb = [&](uint32_t p) -> uint32_t {
        const uint32_t gg = g0 + NGRP * p;
        return gg < 3 ? 6 * gg : 16 + 4 * (gg - 3);
    };
    auto group_tg = [&](uint32_t p) -> uint32_t { return (g0 + NGRP * p) < 3 ? 6u : 4u; };
    auto group_nv = [&](uint32_t p) -> uint32_t {
        const uint32_t gg = g0 + NGRP * p;
        if (gg >= 5) {
            return 0;
        }
        const uint32_t tb_p = group_tb(p);
        const uint32_t end = gg < 3 ? (gg == 2 ? 16u : tb_p + 6) : tb_p + 4;
        const uint32_t e = end < T ? end : T;
        return tb_p >= e ? 0 : e - tb_p;
    };
#else
    auto group_tb = [&](uint32_t p) -> uint32_t { return TG * (g0 + NGRP * p); };
    auto group_tg = [&](uint32_t) -> uint32_t { return TG; };
    auto group_nv = [&](uint32_t p) -> uint32_t {
        const uint32_t tb_p = group_tb(p);
        return tb_p >= T ? 0 : ((T - tb_p) < TG ? (T - tb_p) : TG);
    };
#endif
#ifdef KFT_PF
    auto kft_pf = [&]() {
        // DSV41_KF_TAIL_FPF / _RPF: weight blocks of the NEXT programs (the mHC front's projection block, the router's
        // K slice) stream into L1 buffers while this program waits for the all-reduce. Job j: count pages of `page`
        // bytes at page ids base + n * stride (base per core, 0xFFFFFFFF = none) into the buffer at dst. Transaction id
        // KFT_PF_TRID keeps the y read below independent of them.
        {
            DeviceZoneScopedN("ER_PF");
            noc_async_read_set_trid(KFT_PF_TRID);
            constexpr uint32_t J0 = kft_args::X_END;
            constexpr auto a0 = TensorAccessorArgs<J0 + 3>();
            const uint32_t b0 = get_arg_val<uint32_t>(5);
            if (b0 != 0xFFFFFFFFu) {
                constexpr uint32_t N0 = get_compile_time_arg_val(J0), P0 = get_compile_time_arg_val(J0 + 1),
                                   S0 = get_compile_time_arg_val(J0 + 2);
                const auto acc0 = TensorAccessor(a0, get_common_arg_val<uint32_t>(3), P0);
                const uint32_t d0 = get_common_arg_val<uint32_t>(4);
                for (uint32_t n = 0; n < N0; ++n) {
                    noc_async_read(acc0.get_noc_addr(b0 + n * S0), d0 + n * P0, P0);
                }
            }
#if KFT_PF > 1
            constexpr uint32_t J1 = a0.next_compile_time_args_offset();
            constexpr auto a1 = TensorAccessorArgs<J1 + 3>();
            const uint32_t b1 = get_arg_val<uint32_t>(6);
            if (b1 != 0xFFFFFFFFu) {
                constexpr uint32_t N1 = get_compile_time_arg_val(J1), P1 = get_compile_time_arg_val(J1 + 1),
                                   S1 = get_compile_time_arg_val(J1 + 2);
                const auto acc1 = TensorAccessor(a1, get_common_arg_val<uint32_t>(5), P1);
                const uint32_t d1 = get_common_arg_val<uint32_t>(6);
                for (uint32_t n = 0; n < N1; ++n) {
                    noc_async_read(acc1.get_noc_addr(b1 + n * S1), d1 + n * P1, P1);
                }
            }
#endif
            noc_async_read_set_trid(0);
        }
    };
#endif
#ifdef KFT_PF_FIRST
    // DSV41_KF_TAIL_PF_FIRST: the prefetch is issued before this program's own x reads (they still land long before the
    // all-reduce does); the x reads then wait on their own transaction id, not on the prefetch
    kft_pf();
    noc_async_read_set_trid(KFT_PF_TRID + 2);
#endif
    for (uint32_t gi = 0; gi < NG; ++gi) {
        const uint32_t j = j0 + gi;
        for (uint32_t p = 0; p < P; ++p) {
            const uint32_t tb_p = group_tb(p);
            const uint32_t nv_p = group_nv(p);
            const uint32_t bt = (gi * P + p) * TILE;
#ifdef KFT_XPACK
            // DSV41_KF_TAIL_XPACK (kf_attn/P1B_LAYOUT.md): x is the packed stream, tile (p, j) row 4 (t % 8) + i =
            // token 8 p + t % 8, stream i. An aligned group of 4 tokens is half (t / 4) % 2 of tile t / 8: two
            // contiguous 1 KiB runs, the same bytes the per-token reads below place at the same L1 offsets
            if (group_tg(p) == 4 && nv_p == 4 && (tb_p & 3) == 0) {
                const uint32_t pg = (tb_p >> 3) * NT + j, src = ((tb_p >> 2) & 1) * 2048;
                noc.async_read(x_acc, cbb, 1024, {.page_id = pg, .offset_bytes = src}, {.offset_bytes = bt});
                noc.async_read(
                    x_acc, cbb, 1024, {.page_id = pg, .offset_bytes = src + 1024}, {.offset_bytes = bt + 1024});
                continue;
            }
#endif
            for (uint32_t tl = 0; tl < nv_p; ++tl) {
                const uint32_t t = tb_p + tl;
                // token tl owns rows 4 tl .. 4 tl + 3 of the B tile: faces 0 / 1 for tl < 4, faces 2 / 3 above
                const uint32_t o0 = bt + (tl >> 2) * 2048 + (tl & 3) * 256;
#ifdef KFT_XPACK
                const uint32_t pg = (t >> 3) * NT + j, s0 = ((t & 7) >> 2) * 2048 + (t & 3) * 256;
                noc.async_read(x_acc, cbb, 256, {.page_id = pg, .offset_bytes = s0}, {.offset_bytes = o0});
                noc.async_read(
                    x_acc, cbb, 256, {.page_id = pg, .offset_bytes = s0 + 1024}, {.offset_bytes = o0 + 1024});
#else
                noc.async_read(x_acc, cbb, 256, {.page_id = t * NT + j, .offset_bytes = 0}, {.offset_bytes = o0});
                noc.async_read(
                    x_acc, cbb, 256, {.page_id = t * NT + j, .offset_bytes = 1024}, {.offset_bytes = o0 + 1024});
#endif
            }
        }
    }
#if defined(KFT_PF_FIRST)
    noc_async_read_set_trid(0);
    noc_async_read_barrier_with_trid(KFT_PF_TRID + 2);
#else
    noc.async_read_barrier();
#endif
#if defined(KFT_PF) && !defined(KFT_PF_FIRST)
#ifdef KFT_PF_GATE
    {
        // DSV41_FZTAIL_PFGATE (kft_pf_gate.cpp): report this core's x rows landed, start the prefetch once all have
        DeviceZoneScopedN("ER_PFGATE");
        noc_semaphore_inc(get_noc_addr(KFT_PF_GATE_X, KFT_PF_GATE_Y, get_semaphore(KFT_PF_GATE_SEM)), 1);
        volatile tt_l1_ptr uint32_t* rel =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KFT_PF_REL_SEM));
        noc_semaphore_wait_min(rel, 1);
        noc_semaphore_set(rel, 0);
    }
#endif
    kft_pf();
#endif

    // y from the all-reduce
    uint32_t y_l1;
    {
        DeviceZoneScopedN("ER_ywait2");
        if (role == 0) {
            volatile tt_l1_ptr uint32_t* gs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem);
            noc_semaphore_wait_min(gs, PPL);
            noc_semaphore_set(gs, 0);
            y_l1 = land_base;
            if constexpr (NGRP > 1) {
                noc_semaphore_inc(get_noc_addr(partner_x, partner_y, get_semaphore(SEM_P)), 1);
            }
        } else {
            volatile tt_l1_ptr uint32_t* ps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_P));
            noc_semaphore_wait_min(ps, 1);
            noc_semaphore_set(ps, 0);
            y_l1 = cbs.get_write_ptr();
#ifdef KFT_PF
            noc_async_read_set_trid(KFT_PF_TRID + 1);
            noc_async_read(get_noc_addr(partner_x, partner_y, land_base), y_l1, NG * YB);
            noc_async_read_set_trid(0);
            noc_async_read_barrier_with_trid(KFT_PF_TRID + 1);
#else
            noc_async_read(get_noc_addr(partner_x, partner_y, land_base), y_l1, NG * YB);
            noc_async_read_barrier();
#endif
        }
    }
#ifdef FT_ER_FAST
    // DSV41_FT_ER_FAST: the same y row copy with plain (not volatile) pointers, the 8 words of a row unrolled: the
    // loads of a row are issued back to back instead of one L1 round trip each (this copy sits between the all-reduce
    // landing and the expand compute). The compiler barriers keep it after the landing wait / read barrier and before
    // push_back.
    asm volatile("" ::: "memory");
    {
        uint32_t* B = reinterpret_cast<uint32_t*>(cbb.get_write_ptr());
        const uint32_t* Y = reinterpret_cast<const uint32_t*>(y_l1);
        for (uint32_t gi = 0; gi < NG; ++gi) {
            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t tb_p = group_tb(p);
                const uint32_t nv_p = group_nv(p);
                uint32_t* Bt = B + (gi * P + p) * (TILE / 4);
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t* src = Y + gi * (YB / 4) + h * (YB / 8) + tb_p * 8;
                    uint32_t* dst = Bt + 512 + 256 * h + (4 * group_tg(p) - 16) * 16;
                    for (uint32_t m = 0; m < nv_p; ++m) {
                        uint32_t w[8];
                        // 24 rows (YB 1536): three 8-row tiny tiles per column tile, [left 8 rows | right 8 rows] each
                        const uint32_t* srow =
                            YB == 1536 ? Y + gi * (YB / 4) + ((tb_p + m) >> 3) * 128 + h * 64 + ((tb_p + m) & 7) * 8
                                       : src + m * 8;
#pragma GCC unroll 8
                        for (uint32_t e = 0; e < 8; ++e) {
                            w[e] = srow[e];
                        }
#pragma GCC unroll 8
                        for (uint32_t e = 0; e < 8; ++e) {
                            dst[m * 16 + 2 * e] = w[e] << 16;
                            dst[m * 16 + 2 * e + 1] = w[e] & 0xFFFF0000u;
                        }
                    }
                }
            }
        }
    }
    asm volatile("" ::: "memory");
#else
    {
        volatile tt_l1_ptr uint32_t* B = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbb.get_write_ptr());
        volatile tt_l1_ptr uint32_t* Y = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(y_l1);
        for (uint32_t gi = 0; gi < NG; ++gi) {
            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t tb_p = group_tb(p);
                const uint32_t nv_p = group_nv(p);
                volatile tt_l1_ptr uint32_t* Bt = B + (gi * P + p) * (TILE / 4);
                for (uint32_t h = 0; h < 2; ++h) {
                    volatile tt_l1_ptr uint32_t* src =
                        Y + gi * (YB / 4) + h * (YB / 8) + tb_p * 8;  // YB B per tile, YB / 2 per face, 32 B per row
                    volatile tt_l1_ptr uint32_t* dst =
                        Bt + 512 + 256 * h +
                        (4 * group_tg(p) - 16) * 16;  // y row m at row 4 TG + m (face 2 / 3, 64 B per row)
                    for (uint32_t m = 0; m < nv_p; ++m) {
                        // 24 rows (YB 1536): three 8-row tiny tiles per column tile, [left 8 rows | right 8 rows] each
                        volatile tt_l1_ptr uint32_t* srow =
                            YB == 1536 ? Y + gi * (YB / 4) + ((tb_p + m) >> 3) * 128 + h * 64 + ((tb_p + m) & 7) * 8
                                       : src + m * 8;
                        for (uint32_t e = 0; e < 8; ++e) {
                            const uint32_t w = srow[e];
                            dst[m * 16 + 2 * e] = w << 16;
                            dst[m * 16 + 2 * e + 1] = w & 0xFFFF0000u;
                        }
                    }
                }
            }
        }
    }
#endif
    cbb.push_back(G * NG);
    // Atomics expect an ack on Blackhole (posted is forced off) and the next kernel snapshots the NIU ack counter at
    // its start: wait for the ack here.
    noc_async_atomic_barrier();
#ifdef KFT_PF
    noc_async_read_barrier_with_trid(KFT_PF_TRID);
#endif
}
