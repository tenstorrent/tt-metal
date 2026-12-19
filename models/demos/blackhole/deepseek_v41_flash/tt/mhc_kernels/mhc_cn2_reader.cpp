// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// MHC_XCH (DSV41_MHCPOST_XCH): each core sends its T partials as row k of R^T (one multicast, or NC - 1 unicast rows)
// and the compute transposes RT in dst on the exact 32-bit path, because building R here word by word (T x NC volatile
// loads / stores) is most of the exchange time. The compute then sees the same R tile: bit-identical.
//
// Fused mHC collapse + RMSNorm, reader v2 (DSV41_MHC_FRONT_FAST): the x rows are forwarded by the projection cores (no
// DRAM reads of x). (v1 text:) Fused mHC collapse + RMSNorm, reader (NCRISC).  NC cores (a physically contiguous worker
// rectangle); core k owns column tiles [k*GPC, (k+1)*GPC).  Token groups of 8 tokens are stacked into one x tile (row
// 4*tl + i = stream i of token tl) so that
//   h tile (rows = tokens) = sum_g A_g @ X_(g, j),   A_g[t, 4*tl + i] = pre[t, i]
// is ONE matmul per (group, column tile).  Phases:
//  1. issue the pre reads and the weight reads, zero the A tiles / unused x rows, issue the x reads, ONE barrier, build
//  A
//  2. exchange: wait for this core's partial sum of squares (compute), write its T values (+ flag word) into slot[k] of
//  every other
//     core's L1 (unicast), wait for all flags, transpose the slots into the tile R[t, k] (compute does R @ ones, + eps,
//     rsqrt)

#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

#define RW(r) ((((r) >> 4) << 9) + (((r) & 15) << 4))
#define RO(r) ((((r) >> 4) << 11) + (((r) & 15) << 6))

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_pre = get_compile_time_arg_val(3);   // scratch: T * 64 B
    constexpr uint32_t cb_p = get_compile_time_arg_val(4);     // partial sums (from compute)
    constexpr uint32_t cb_slot = get_compile_time_arg_val(5);  // NC slots
    constexpr uint32_t cb_tot = get_compile_time_arg_val(6);
    constexpr uint32_t T = get_compile_time_arg_val(7);
    constexpr uint32_t NT = get_compile_time_arg_val(8);
    constexpr uint32_t G = get_compile_time_arg_val(9);  // token groups of 8
    constexpr uint32_t GPC = get_compile_time_arg_val(10);
    constexpr uint32_t NC = get_compile_time_arg_val(11);
    constexpr uint32_t MX0 = get_compile_time_arg_val(12);
    constexpr uint32_t MY0 = get_compile_time_arg_val(13);
    constexpr uint32_t MW = get_compile_time_arg_val(14);  // rectangle width
    constexpr uint32_t SEM2 =
        get_compile_time_arg_val(15);  // arrivals of forwarded x quads (one per (column tile, token quad))
    constexpr uint32_t QN = get_compile_time_arg_val(16);  // valid token quads: ceil(T / 4)
    constexpr auto p_args = TensorAccessorArgs<17>();
    constexpr auto w_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE = 4096;
    constexpr uint32_t SW = 36;  // slot words: T data words (<= 32), pad, flag
    constexpr uint32_t FLAG = 0xC0DE1234u;

    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t j0 = k * GPC;
    const uint32_t p_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);

    Noc noc;
    const auto p_acc = TensorAccessor(p_args, p_addr, TILE);
    const auto w_acc = TensorAccessor(w_args, w_addr, TILE);
    experimental::CB cba(cb_a), cbx(cb_x), cbw(cb_w), cbpre(cb_pre), cbp(cb_p), cbslot(cb_slot), cbtot(cb_tot);

    DeviceZoneScopedN("CR_ALL");
    cbslot.reserve_back(1);
    const uint32_t slot_base = cbslot.get_write_ptr();
    volatile tt_l1_ptr uint32_t* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_base);
    // flags are reset at the END of every run (a start-of-run reset could race with an early sender)
#if !defined(MHC_XCH)
    cbtot.reserve_back(1);
#else
    // R^T: rows k < 32 = cores; T <= 16 leaves faces 1 / 3 (tokens 16..31) to nobody, so they are zeroed here (no
    // remote writer)
    experimental::CB cbrt(XCH_RT);
    cbrt.reserve_back(1);
    const uint32_t rt_base = cbrt.get_write_ptr();
#endif
    cbpre.reserve_back(1);
    cbw.reserve_back(GPC);
    cba.reserve_back(G);
    cbx.reserve_back(GPC * G);
    for (uint32_t t = 0; t < T; ++t) {
        noc.async_read(p_acc, cbpre, 64, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = t * 64});
    }
    for (uint32_t g = 0; g < GPC; ++g) {
        noc.async_read(w_acc, cbw, TILE, {.page_id = j0 + g, .offset_bytes = 0}, {.offset_bytes = g * TILE});
    }
    noc.async_write_zeros(cba, G * TILE, {.offset_bytes = 0});
#if !defined(MHC_XCH)
    noc.async_write_zeros(cbtot, TILE, {.offset_bytes = 0});
#else
    if constexpr (T <= 16) {
        noc.async_write_zeros(cbrt, 1024, {.offset_bytes = 1024});
        noc.async_write_zeros(cbrt, 1024, {.offset_bytes = 3072});
    }
#endif
    // absent token quads (no valid token): zero their x faces (the forwarded quads are written by the projection cores)
    for (uint32_t gi = 0; gi < GPC; ++gi) {
        for (uint32_t qg = QN; qg < 2 * G; ++qg) {
            noc.async_write_zeros(cbx, 2048, {.offset_bytes = (gi * G + (qg >> 1)) * TILE + (qg & 1) * 2048});
        }
    }
    noc.write_zeros_l1_barrier();
    noc.async_read_barrier();
#if !defined(FZ_EARLY_A)
    {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM2));
#if defined(FZ_FWD2)
        noc_semaphore_wait(sem, 2 * GPC * QN);  // both RISCs of every projection core have delivered their faces
#else
        noc_semaphore_wait(sem, GPC * QN);  // every projection core has delivered its x rows
#endif
        noc_semaphore_set(sem, 0);
    }
    {
        DeviceZoneScopedN("CR_xdone");
    }
#endif
    {
        volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbpre.get_write_ptr());
        volatile tt_l1_ptr uint32_t* A = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cba.get_write_ptr());
        for (uint32_t t = 0; t < T; ++t) {
            volatile tt_l1_ptr uint32_t* At = A + (t >> 3) * (TILE / 4) + RW(t);
            const uint32_t c0 = 4 * (t & 7);
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t c = c0 + i;
                At[((c >> 4) << 8) + (c & 15)] = sc[t * 16 + i];
            }
        }
    }
    cba.push_back(G);
    cbw.push_back(GPC);
#if defined(FZ_EARLY_A)
    // DSV41_FZMHC: A (pre_in only) is built and handed to the compute before the x rows arrive (FZ_FWD2: the two faces
    // of a forwarded quad come from the two RISCs of the projection core)
    {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM2));
#if defined(FZ_FWD2)
        noc_semaphore_wait(sem, 2 * GPC * QN);  // both RISCs of every projection core have delivered their faces
#else
        noc_semaphore_wait(sem, GPC * QN);  // every projection core has delivered its x rows
#endif
        noc_semaphore_set(sem, 0);
    }
    {
        DeviceZoneScopedN("CR_xdone");
    }
#endif
    cbx.push_back(GPC * G);

    // ---- exchange of the partial sums of squares ----
#if defined(MHC_XCH)
    cbp.wait_front(1);
    {
        DeviceZoneScopedN("CR_gotP");
    }
    // row k of R^T: face 2 (k >> 4) (tokens 0..15) and face 2 (k >> 4) + 1 (tokens 16..31), row k & 15; zeros past T
    const uint32_t seg0 = ((k >> 4) << 9) + ((k & 15) << 4);
    {
        volatile tt_l1_ptr uint32_t* pp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbp.get_read_ptr());
        volatile tt_l1_ptr uint32_t* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rt_base);
        for (uint32_t t = 0; t < 16; ++t) {
            rt[seg0 + t] = t < T ? pp[RW(t)] : 0u;
        }
        if constexpr (T > 16) {
            for (uint32_t t = 16; t < 32; ++t) {
                rt[seg0 + 256 + t - 16] = t < T ? pp[RW(t)] : 0u;
            }
        }
        slots[k] = FLAG;
    }
    cbp.pop_front(1);
#if MHC_XCH == 1
    // one rectangle (the cores are physically contiguous, MW x NC / MW), sender included; the flag follows the row on
    // the same NoC and VC, so it cannot overtake it
    constexpr uint32_t MX1 = MX0 + MW - 1, MY1 = MY0 + NC / MW - 1;
    const auto mcast = [&](uint32_t a) {
        return noc_index == 0 ? get_noc_multicast_addr(MX0, MY0, MX1, MY1, a)
                              : get_noc_multicast_addr(MX1, MY1, MX0, MY0, a);
    };
    noc_async_write_multicast_loopback_src(rt_base + seg0 * 4, mcast(rt_base + seg0 * 4), 64, NC);
    if constexpr (T > 16) {
        noc_async_write_multicast_loopback_src(rt_base + (seg0 + 256) * 4, mcast(rt_base + (seg0 + 256) * 4), 64, NC);
    }
    noc_semaphore_set_multicast_loopback_src(slot_base + k * 4, mcast(slot_base + k * 4), NC);
#else
    for (uint32_t d = 1; d < NC; ++d) {
        const uint32_t kk = (k + d) % NC;
        noc_async_write(rt_base + seg0 * 4, get_noc_addr(MX0 + (kk % MW), MY0 + kk / MW, rt_base + seg0 * 4), 64);
        if constexpr (T > 16) {
            noc_async_write(
                rt_base + (seg0 + 256) * 4,
                get_noc_addr(MX0 + (kk % MW), MY0 + kk / MW, rt_base + (seg0 + 256) * 4),
                64);
        }
    }
    noc_async_writes_flushed();  // the rows have left this core before the flags follow them (same route, in order)
    for (uint32_t d = 1; d < NC; ++d) {
        const uint32_t kk = (k + d) % NC;
        noc_async_write(slot_base + k * 4, get_noc_addr(MX0 + (kk % MW), MY0 + kk / MW, slot_base + k * 4), 4);
    }
#endif
    for (uint32_t kk = 0; kk < NC; ++kk) {
        // bounded spin: a lost/late flag must not wedge the device (the result is then wrong and the test catches it)
        for (uint32_t spin = 0; spin < 20000000u; ++spin) {
            invalidate_l1_cache();
            if (slots[kk] == FLAG) {
                break;
            }
        }
    }
    cbrt.push_back(1);
    {
        DeviceZoneScopedN("CR_exchdone");
    }
    // the own loopback writes must have landed before the reset, or a late own flag would survive into the next run
    noc_async_write_barrier();
    for (uint32_t kk = 0; kk < NC; ++kk) {
        slots[kk] = 0;
    }
#else
    cbp.wait_front(1);
    {
        DeviceZoneScopedN("CR_gotP");
    }
    volatile tt_l1_ptr uint32_t* pp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbp.get_read_ptr());
    for (uint32_t t = 0; t < T; ++t) {
        slots[k * SW + t] = pp[RW(t)];
    }
    slots[k * SW + SW - 1] = FLAG;
    cbp.pop_front(1);
    for (uint32_t d = 1; d < NC; ++d) {
        const uint32_t kk = (k + d) % NC;
        const uint64_t dst = get_noc_addr(MX0 + (kk % MW), MY0 + kk / MW, slot_base + k * SW * 4);
        noc_async_write(slot_base + k * SW * 4, dst, SW * 4);
    }
    for (uint32_t kk = 0; kk < NC; ++kk) {
        // bounded spin: a lost/late flag must not wedge the device (the result is then wrong and the test catches it)
        for (uint32_t spin = 0; spin < 20000000u; ++spin) {
            invalidate_l1_cache();
            if (slots[kk * SW + SW - 1] == FLAG) {
                break;
            }
        }
    }
    volatile tt_l1_ptr uint32_t* R = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbtot.get_write_ptr());
    for (uint32_t t = 0; t < T; ++t) {
        volatile tt_l1_ptr uint32_t* Rt = R + RW(t);
        volatile tt_l1_ptr uint32_t* st = slots + t;
#pragma GCC unroll 16
        for (uint32_t kk = 0; kk < 16; ++kk) {
            Rt[kk] = st[kk * SW];
        }
#pragma GCC unroll 16
        for (uint32_t kk = 16; kk < NC; ++kk) {
            Rt[256 + kk - 16] = st[kk * SW];
        }
    }
    cbtot.push_back(1);
    {
        DeviceZoneScopedN("CR_exchdone");
    }
    for (uint32_t kk = 0; kk < NC; ++kk) {
        slots[kk * SW + SW - 1] = 0;
    }
    noc_async_write_barrier();
#endif
}
