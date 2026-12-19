// SPDX-License-Identifier: Apache-2.0
// Fused decode attention (P2) reader (NCRISC): the user's position (to compute as a control word), its q tile row
// from the user core's L1 shard, then per split and chunk the K tiles (placed d-major: slot d*CK + t, the layout
// matmul_blocks wants for Q K^T) and the V tiles (slot t*DHt + d) through the page table. With AT_V_WRITER the
// writer reads V (on the other NoC) and this kernel only K.
//
// Compile-time args: cb_q, cb_k, cb_v, cb_ctrl, cb_scr, B, G, S, DHt, BT, NKV, WIN, CK, ipw, R, rounds, nlev, HPG, TH,
//                    ktb, MAXE, RB, then TensorAccessor args: k, v, page_table, pos
// Runtime args: w, q_addr, k_addr, v_addr, pt_addr, pos_addr, pt_page_bytes, knew_addr, then B user cores (x, y)
// AT_KV_UPDATE: the worker of the split that holds the current position writes the step's new K row (P1's bfp8
// copy, pre_attn.kv8_tensors) into its L1 copy of that cache tile before compute sees it, and writes the
// tile back to DRAM (replaces paged_update_cache for K; the writer does the same for V).
// AT_PRE: on the next program's (P4's) weight-streaming cores, which are not P2 workers, this kernel instead reads
// the first blocks of that core's P4 weight stream into CB 0 (the first CB here and P4's ring there: same L1
// address) and leaves the tag {PRE_MAGIC, tag, k} at tag_off (p4_reader.cpp PRE_IN). Runtime args then:
// 0xFFFFFFFE, bank_id, tag_off, tag, k, page_bytes, delay (cycles before the first read: P2's own KV reads go
// first), dst_off (bytes into CB 0: after the blocks P1 preloaded), start (those blocks; tag word 3), nseg,
// nseg x (addr, bytes).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "api/debug/assert.h"
#include "api/debug/kernel_profiler.hpp"
#include "at_geom.hpp"
#include "at_bfp.hpp"

constexpr uint32_t cb_q = get_compile_time_arg_val(0);
constexpr uint32_t cb_k = get_compile_time_arg_val(1);
constexpr uint32_t cb_v = get_compile_time_arg_val(2);
constexpr uint32_t cb_ctrl = get_compile_time_arg_val(3);
constexpr uint32_t cb_scr = get_compile_time_arg_val(4);
constexpr uint32_t B = get_compile_time_arg_val(5);
constexpr uint32_t G = get_compile_time_arg_val(6);
constexpr uint32_t S = get_compile_time_arg_val(7);
constexpr uint32_t DHt = get_compile_time_arg_val(8);
constexpr uint32_t BT = get_compile_time_arg_val(9);
constexpr uint32_t NKV = get_compile_time_arg_val(10);
constexpr uint32_t WIN = get_compile_time_arg_val(11);
constexpr uint32_t CK = get_compile_time_arg_val(12);
constexpr uint32_t ipw = get_compile_time_arg_val(13);
constexpr uint32_t TH = get_compile_time_arg_val(18);  // q-row tile height
constexpr uint32_t ktb = get_compile_time_arg_val(19);
constexpr uint32_t MAXE = get_compile_time_arg_val(20);
constexpr uint32_t RB = get_compile_time_arg_val(21);  // reads between barriers (chip-wide reads in flight bounded)
constexpr uint32_t TA0 = 22;

void kernel_main() {
    uint32_t a = 0;
    const uint32_t w = get_arg_val<uint32_t>(a++);
    if (w == 0xFFFFFFFFu) {
        return;  // not a worker (the program spans the grid so its binaries go out by multicast)
    }
#ifdef AT_PRE
    if (w == 0xFFFFFFFEu) {
        const uint32_t bank_id = get_arg_val<uint32_t>(a++);
        const uint32_t tag_off = get_arg_val<uint32_t>(a++);
        const uint32_t tag_val = get_arg_val<uint32_t>(a++);
        const uint32_t k = get_arg_val<uint32_t>(a++);
        const uint32_t page = get_arg_val<uint32_t>(a++);
        const uint32_t delay = get_arg_val<uint32_t>(a++);
        const uint32_t dst_off = get_arg_val<uint32_t>(a++);
        const uint32_t start = get_arg_val<uint32_t>(a++);
        const uint32_t nseg = get_arg_val<uint32_t>(a++);
        for (const uint32_t t0 = get_timestamp_32b(); get_timestamp_32b() - t0 < delay;) {
        }
        auto& pi = get_local_cb_interface(0);
        const uint32_t dst0 = pi.fifo_limit - pi.fifo_size;
        uint32_t dst = dst0 + dst_off;
        for (uint32_t s = 0; s < nseg; ++s) {
            const uint32_t addr = get_arg_val<uint32_t>(a++);
            const uint32_t bytes = get_arg_val<uint32_t>(a++);
            const uint64_t src = get_noc_addr_from_bank_id<true>(bank_id, addr);
            for (uint32_t off = 0; off < bytes; off += page) {
                noc_async_read(src + off, dst, page);
                dst += page;
            }
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* tag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst0 + tag_off);
        tag[1] = tag_val;
        tag[2] = k;
        tag[3] = start;
        tag[0] = 0x9E3779B9u;
        return;
    }
#endif
    const uint32_t q_addr = get_arg_val<uint32_t>(a++);
    const uint32_t k_addr = get_arg_val<uint32_t>(a++);
    const uint32_t v_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pt_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pos_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pt_page = get_arg_val<uint32_t>(a++);
    const uint32_t knew_addr = get_arg_val<uint32_t>(a++);
    const uint32_t uc0 = a;

    constexpr auto k_args = TensorAccessorArgs<TA0>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    const auto kc = TensorAccessor(k_args, k_addr, ktb);
    const auto vc = TensorAccessor(v_args, v_addr, ktb);
    const auto pt = TensorAccessor(pt_args, pt_addr, pt_page);
    const auto pos_t = TensorAccessor(pos_args, pos_addr, B * 4);
#ifdef AT_KV_UPDATE
    constexpr auto k8_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    const auto k8 = TensorAccessor(k8_args, knew_addr, 544);
#endif

    const uint32_t item0 = w * ipw;
    const uint32_t u = item0 / (G * S);
    const uint32_t g = (item0 / S) % G;
    const uint32_t j0 = item0 % S;

    // position (-> control word for compute) and q (the user's [32, hd] shard, rows = this chip's q heads)
    const uint32_t scr = get_write_ptr(cb_scr);
    cb_reserve_back(cb_q, DHt);
    noc_async_read(pos_t.get_noc_addr(0), scr, 64);
    {
        const uint32_t ux = get_arg_val<uint32_t>(uc0 + 2 * u);
        const uint32_t uy = get_arg_val<uint32_t>(uc0 + 2 * u + 1);
        // rows 0..TH-1 of each [32, 32] tile: TH rows of face 0, then of face 1
        const uint32_t qw = get_write_ptr(cb_q);
        for (uint32_t d = 0; d < DHt; ++d) {
            const uint64_t src = get_noc_addr(ux, uy, q_addr + d * 2048);
            noc_async_read(src, qw + d * TH * 64, TH * 32);
            noc_async_read(src + 512, qw + d * TH * 64 + TH * 32, TH * 32);
        }
    }
    noc_async_read_barrier();
    const int32_t pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr)[u];
    cb_reserve_back(cb_ctrl, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl))[0] = (uint32_t)pos;
    cb_push_back(cb_ctrl, 1);
    cb_push_back(cb_q, DHt);
    const AtGeom gm = at_geom(pos, WIN, S, CK);
    uint32_t nrd = 0;
#ifdef AT_KV_UPDATE
    // only the worker of the split holding the current position updates: it fetches the step's new tiles of its kv
    // head (P1's bfp8 copies, row u = this user, 576 B apart) now, under its first reads (the chunk barrier covers
    // them)
    if (pos >= 0 && gm.nne - 1 >= j0 && gm.nne - 1 < j0 + ipw) {
        for (uint32_t d = 0; d < DHt; ++d) {
            noc_async_read(k8.get_noc_addr(g * DHt + d), scr + MAXE * 4 + d * 576, 544);
        }
    }
#endif

    volatile tt_l1_ptr int32_t* ent = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr);
    for (uint32_t i = 0; i < ipw; ++i) {
        const uint32_t j = j0 + i;
        if (j >= gm.nne) {
            break;
        }
        DeviceZoneScopedN("AT-RD");
        const uint32_t start = at_split_start(gm, j);
        const uint32_t end = at_split_end(gm, j);
        const uint32_t nch = (end - start + CK - 1) / CK;
        // page-table entries of the split's blocks (64-byte aligned read of the user's row)
        const uint32_t b0 = start / BT;
        const uint32_t b1 = (end - 1) / BT;
        const uint32_t a0 = (b0 * 4) & ~63u;
        const uint32_t nb = ((b1 * 4 + 4 - a0) + 63) & ~63u;
        ASSERT(nb <= MAXE * 4);
        noc_async_read(pt.get_noc_addr(u, a0), scr, nb);
        noc_async_read_barrier();
        const uint32_t e0 = a0 / 4;
        for (uint32_t k = 0; k < nch; ++k) {
            cb_reserve_back(cb_k, CK * DHt);
            const uint32_t kw = get_write_ptr(cb_k);
#ifndef AT_V_WRITER
            cb_reserve_back(cb_v, CK * DHt);
            const uint32_t vw = get_write_ptr(cb_v);
#endif
            for (uint32_t t = 0; t < CK; ++t) {
                uint32_t tile = start + k * CK + t;
                if (tile >= end) {
                    tile = end - 1;  // padding slot: any valid tile, masked
                }
                // inactive slot (pos -1): block 0, whatever its page-table row holds
                const int32_t pe = pos < 0 ? 0 : ent[tile / BT - e0];
                const uint32_t phys = pe < 0 ? 0u : (uint32_t)pe;
                const uint32_t id0 = ((phys * NKV + g) * BT + tile % BT) * DHt;
                for (uint32_t d = 0; d < DHt; ++d) {
                    noc_async_read(kc.get_noc_addr(id0 + d), kw + (d * CK + t) * ktb, ktb);
                    if (++nrd == RB) {
                        noc_async_read_barrier();
                        nrd = 0;
                    }
#ifndef AT_V_WRITER
                    noc_async_read(vc.get_noc_addr(id0 + d), vw + (t * DHt + d) * ktb, ktb);
#endif
                }
            }
            noc_async_read_barrier();
#ifdef AT_KV_UPDATE
            if (pos >= 0 && j == gm.nne - 1 && k == nch - 1) {
                const uint32_t th = gm.t_hi;
                const uint32_t t = th - start - k * CK;
                const int32_t pe = ent[th / BT - e0];
                const uint32_t phys = pe < 0 ? 0u : (uint32_t)pe;
                const uint32_t id0 = ((phys * NKV + g) * BT + th % BT) * DHt;
                for (uint32_t d = 0; d < DHt; ++d) {
                    const uint32_t slot = kw + (d * CK + t) * ktb;
                    bfp8_copy_row(slot, scr + MAXE * 4 + d * 576, u, gm.p & 31);
                    noc_async_write(slot, kc.get_noc_addr(id0 + d), ktb);
                }
            }
#endif
            cb_push_back(cb_k, CK * DHt);
#ifndef AT_V_WRITER
            cb_push_back(cb_v, CK * DHt);
#endif
        }
    }
    noc_async_write_barrier();
}
