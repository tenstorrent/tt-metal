// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 1D: the output writer on the in0 RISC (RISCV_1, NoC1), after its in0 sender / receiver loop (CLK,
// 2026-11-26; DESIGN.md 2.18 CLK G33). The 1D writer of mm2d_in1_sender_writer.cpp (one output block per core, one batch,
// no bias, interleaved output) moved off NoC0: on NoC0 every write runs E then S down its DRAM column, so the 4 doors
// of a column share the column's southbound links on one VC (SRC probe W1: 141 cycles per 2 KB page per door with all
// 8 doors, 46 alone); on NoC1 (N then W) the last leg is the door's row. K1 holds: RISCV_0 (in1 reads) stays on NoC0,
// this RISC is already NoC1's. K2 holds: the sender core's writes start after its last multicast has left.
// Host defines: AMM_OW_NF output row stride (tiles), AMM_OW_SW / AMM_OW_SH subblock width / height, AMM_OW_TB tile
// bytes, AMM_OW_DRAM 1 / 0 (DRAM / L1 interleaved output); AMM_OUT_PERM_WB as mm2d_in1_sender_writer.cpp.
// Runtime args from rt0: output address, first page id, subblock rows, last subblock height, padded tiles to pop after
// the rows, subblocks per row, last subblock width, L1 skip after a padded subblock row, padded tiles to pop per row.
// The subblocks are flushed, not acked (AMM_OUT_WFLUSH, N11), and the writer ends with a write barrier.
// N15 (N14-4): DRAM writes to banks 4-7 (NoC1 doors at x = 9) go on static VC 3, banks 0-3 (x = 0) on VC 1. The two
// NoC1 doors of a door row share its westbound links; on one VC a page waiting for one door holds the pages for the
// other behind it (wormhole head-of-line). Flit-level model (fp_model/n15/wsim.py) and probe P41 (exabox 238931, W1's
// 84 writers alone): all on VC 1 19.0-19.8 k cycles, split by side 16.9-17.6 k (VC 0 or 3 alike), one row 17.6-17.9 ->
// 15.6-15.7 k; VC = bank & 3 instead 28 k (worse: avoid).
// AMM_OUT_POSTED (KRN, DESIGN.md 2.41; host: a DRAM output): the pages go posted and the writer completes them itself
// before it returns (amm_ow_fence.h: one 64 B read per bank of the last write there, same door and VC). Fence-early:
// the banks written before the last subblock are fenced while the compute packs it, the last subblock's banks right
// behind its writes, and the read barrier is at exit (close()).
#pragma once
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
// KRN7 zone stamps (device-profiler builds only; the code is absent otherwise): O1_OUT (the writer), O1_LWAIT (the
// last subblock's wait), O1_LFLUSH (its posted flush), O1_WBAR (the closing write barrier), and amm_ow_fence.h's F_*
#if defined(PROFILE_KERNEL)
#include "api/debug/kernel_profiler.hpp"
#define AMM_OW_ZONES 1
#endif
#ifdef AMM_OUT_POSTED
#include "amm_ow_fence.h"
#endif
#ifdef AMM_OUT_RM
#include "amm_rm.h"  // NAT12b: a row-major output's row-page writes
#endif

#ifdef AMM_OUT_PERM_WB
#define AMM_OPAGE_R1(p, nf) ((p) / (nf) * (nf) + (((p) % (nf)) % AMM_OUT_PERM_WB) * 8 + ((p) % (nf)) / AMM_OUT_PERM_WB)
#else
#define AMM_OPAGE_R1(p, nf) (p)
#endif

// PK (DESIGN.md 2.103): AMM_OW_PK = q > 0: the output is in th-row tiles (th = 32 / q, AMM_OW_PKPB bytes a page, the
// DRAM page stride) and the CB's are 32x32 (TB): 32-row tile (R, c) holds page rows q R .. q R + q - 1 of column c, of
// which the first AMM_OW_PKMT (the tensor's th-row rows) are written. th 16: page i is the tile's faces 2i, 2i + 1
// (contiguous, one write); th 8: page i's two 8x16 faces are the upper or lower halves (rows (i % 2) 8) of faces
// 2 (i / 2) and 2 (i / 2) + 1: two writes of half a page. The runtime args count 32-row subblock rows; tile0 is the
// first page column.
#ifndef AMM_OW_PK
#define AMM_OW_PK 0
#endif
#if AMM_OW_PK
template <uint32_t TB>
FORCE_INLINE void amm_ow_pk_tile(uint32_t l1, uint32_t t, uint32_t r0, uint32_t addr, void* fp) {
    constexpr uint32_t Q = AMM_OW_PK, NF = AMM_OW_NF, PB = AMM_OW_PKPB, NB = AMM_OW_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    constexpr uint32_t PS = AMM_OW_DRAM ? ((PB + DRAM_ALIGNMENT - 1) & ~(DRAM_ALIGNMENT - 1)) : PB;
    constexpr uint32_t FB = TB / 4, HB = PB / 2;
    static_assert(Q == 2 || Q == 4, "AMM_OW_PK: 16- or 8-row pages");
    static_assert(Q != 2 || PB == 2 * FB, "AMM_OW_PK 2: a 16-row page is two faces");
    static_assert(Q != 4 || HB == FB / 2, "AMM_OW_PK 4: an 8-row page is two half faces");
    (void)fp;
    for (uint32_t i = 0; i < Q && r0 + i < AMM_OW_PKMT; ++i) {
        const uint32_t p = AMM_OPAGE_R1(t + i * NF, NF);
        const uint32_t b = p % NB;
        const uint64_t d = get_noc_addr_from_bank_id<AMM_OW_DRAM == 1>(b, addr + (p / NB) * PS);
        const uint32_t vc = AMM_OW_DRAM && b >= 4 ? 3 : NOC_UNICAST_WRITE_VC;
        constexpr uint32_t NW = Q == 2 ? 1 : 2, WB = Q == 2 ? PB : HB;
        const uint32_t s0 = Q == 2 ? l1 + i * PB : l1 + (i / 2) * 2 * FB + (i % 2) * HB;
        for (uint32_t j = 0; j < NW; ++j) {
#ifdef AMM_OUT_POSTED
            static_cast<AmmOwFence*>(fp)->write(s0 + j * FB, d + j * WB, WB, b, vc);
#else
            noc_async_write(s0 + j * FB, d + j * WB, WB, noc_index, vc);
#endif
        }
    }
}
#endif

inline void amm_out_r1(uint32_t rt0) {
#if defined(PROFILE_KERNEL)
    DeviceZoneScopedN("O1_OUT");
#endif
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t NF = AMM_OW_NF, SW = AMM_OW_SW, SH = AMM_OW_SH, TB = AMM_OW_TB;
    // NAT8 (DESIGN.md 2.73): the page stride in a bank: the tile bytes DRAM-aligned (a [32, 16] bf8 / bf4 page is 544 /
    // 288 B, its DRAM page 576 / 320 B, as the buffer's aligned page size); L1 pages are 16 B-aligned already. Every
    // 32x32 tile size is a multiple of 64 (PS == TB: the same code as before)
    constexpr uint32_t PS = AMM_OW_DRAM ? ((TB + DRAM_ALIGNMENT - 1) & ~(DRAM_ALIGNMENT - 1)) : TB;
    constexpr uint32_t SUB = SW * SH;
    constexpr uint32_t NB = AMM_OW_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    const uint32_t addr = get_arg_val<uint32_t>(rt0 + 0);
    const uint32_t tile0 = get_arg_val<uint32_t>(rt0 + 1);
    const uint32_t nsbh = get_arg_val<uint32_t>(rt0 + 2);
    const uint32_t last_h = get_arg_val<uint32_t>(rt0 + 3);
    const uint32_t skip_h = get_arg_val<uint32_t>(rt0 + 4);
    const uint32_t nsbw = get_arg_val<uint32_t>(rt0 + 5);
    const uint32_t last_w = get_arg_val<uint32_t>(rt0 + 6);
    const uint32_t skip_addr = get_arg_val<uint32_t>(rt0 + 7);
    const uint32_t skip_w = get_arg_val<uint32_t>(rt0 + 8);
    uint32_t sbh_start = tile0;
#if AMM_OW_PK
    (void)PS, (void)NB;  // (PK: amm_ow_pk_tile's own page map)
#endif
#ifdef AMM_OUT_POSTED
    AmmOwFence fence;
#endif
#ifdef AMM_OUT_RM
    // NAT12b: the row-major block (compute's untilize pass) as row pages (amm_rm.h), on the same banks' doors and VCs
    (void)sbh_start, (void)last_h, (void)skip_h, (void)last_w, (void)skip_addr, (void)skip_w;
#ifdef AMM_OUT_POSTED
    AmmOwFence* fp = &fence;
#else
    int* fp = nullptr;
#endif
    amm_rm::block(AMM_OUT_RM, tile0, AMM_RM_ROWS, AMM_RM_W, NF, nsbh > 0 && nsbw > 0,
                  [](uint32_t p) { return AMM_OPAGE_R1(p, NF); }, fp, addr, [](uint32_t b) {
                      return (AMM_OW_DRAM && (b % NB) >= 4) ? 3u : uint32_t(NOC_UNICAST_WRITE_VC);
                  });
#ifdef AMM_OUT_POSTED
    fence.finish(get_write_ptr(AMM_OUT_RM));
#else
    noc_async_write_barrier();
#endif
    return;
#endif
    for (uint32_t sbh = 0; sbh < nsbh; ++sbh) {
        uint32_t sbw_start = sbh_start;
        for (uint32_t sbw = 0; sbw < nsbw; ++sbw) {
            const uint32_t h_ = sbh == nsbh - 1 ? last_h : SH;
            const bool lastw = sbw == nsbw - 1;
            const uint32_t w_ = lastw ? last_w : SW;
            const uint32_t skip = lastw ? skip_addr : 0;
#ifdef AMM_FENCE_EARLY
            const bool lastsb = lastw && sbh == nsbh - 1;
            if (lastsb) {
                // fence-early (DESIGN.md 2.41): every bank written so far gets its read now, while the compute packs
                // the last subblock (the CB holds the whole block: the landings are never refilled in this run)
                fence.issue();
            }
#endif
#if defined(PROFILE_KERNEL)
            if (lastw && sbh == nsbh - 1) {
                DeviceZoneScopedN("O1_LWAIT");
                cb_wait_front(cb_out, SUB);
            } else {
                cb_wait_front(cb_out, SUB);
            }
#else
            cb_wait_front(cb_out, SUB);
#endif
            uint32_t l1 = get_read_ptr(cb_out);
            uint32_t row = sbw_start;
            for (uint32_t h = 0; h < h_; ++h) {
                uint32_t t = row;
#if AMM_OW_PK
                for (uint32_t w = 0; w < w_; ++w) {  // PK: the tile's th-row pages (rows (sbh SH + h) q ..)
#ifdef AMM_OUT_POSTED
                    amm_ow_pk_tile<TB>(l1, t, (sbh * SH + h) * AMM_OW_PK, addr, &fence);
#else
                    amm_ow_pk_tile<TB>(l1, t, (sbh * SH + h) * AMM_OW_PK, addr, nullptr);
#endif
                    l1 += TB;
                    ++t;
                }
#else
                for (uint32_t w = 0; w < w_; ++w) {
                    const uint32_t p = AMM_OPAGE_R1(t, NF);
#ifdef AMM_OUT_POSTED
                    static_assert(AMM_OW_DRAM == 1, "AMM_OUT_POSTED: DRAM outputs only");
                    fence.write(l1, get_noc_addr_from_bank_id<true>(p % NB, addr + (p / NB) * PS), TB, p % NB,
                                (p % NB) >= 4 ? 3 : NOC_UNICAST_WRITE_VC);
#else
                    noc_async_write(l1, get_noc_addr_from_bank_id<AMM_OW_DRAM == 1>(p % NB, addr + (p / NB) * PS), TB,
                                    noc_index, AMM_OW_DRAM && (p % NB) >= 4 ? 3 : NOC_UNICAST_WRITE_VC);
#endif
                    l1 += TB;
                    ++t;
                }
#endif
                l1 += skip;
                row += NF * (AMM_OW_PK ? AMM_OW_PK : 1);  // (PK: a 32-row tile row is q page rows)
            }
#ifdef AMM_OUT_POSTED
#ifdef AMM_FENCE_EARLY
            if (lastsb) {
                fence.issue();  // the last subblock's banks, right behind its writes on their VCs (no flush wait)
            }
#endif
#if defined(PROFILE_KERNEL)
            if (lastw && sbh == nsbh - 1) {
                DeviceZoneScopedN("O1_LFLUSH");
                fence.flushed();
            } else {
                fence.flushed();
            }
#else
            fence.flushed();  // the posted data has left L1: the slot can be reused
#endif
#else
            noc_async_writes_flushed();  // the data has left L1: the slot can be reused
#endif
            cb_pop_front(cb_out, SUB);
            sbw_start += SW;
        }
        if (skip_w) {  // fully padded subblocks along the row
            cb_wait_front(cb_out, skip_w);
            cb_pop_front(cb_out, skip_w);
        }
        sbh_start += SH * NF * (AMM_OW_PK ? AMM_OW_PK : 1);  // (PK: a 32-row tile row is q page rows)
    }
    if (skip_h) {
        cb_wait_front(cb_out, skip_h);
        cb_pop_front(cb_out, skip_h);
    }
#ifdef AMM_OUT_POSTED
#ifdef AMM_FENCE_EARLY
    fence.close();  // the one read barrier, at exit (every fence read's landing is a written page's source slot)
#else
    fence.finish(get_write_ptr(cb_out));  // every output page popped: the CB's free space takes the fence reads
#endif
#endif
#if defined(PROFILE_KERNEL)
    {
        DeviceZoneScopedN("O1_WBAR");  // its own scope: O1_OUT holds the function's
        noc_async_write_barrier();
    }
#else
    noc_async_write_barrier();
#endif
}
