// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 2D path: in0 (activation) sender. Same compile-time and runtime arguments and the same handshake with
// tt-metal's reader_bmm_tile_layout_in0_receiver.cpp as tt-metal's reader_bmm_tile_layout_in0_sender_padding.cpp,
// restricted to what automatmul builds (interleaved bf16 input, one batch, one output block per core, no sparsity,
// no fused op, no K padding). What differs: a K-block's reads are issued in page order (spread over the DRAM
// channels) without waiting for the previous block's multicast, and with IN0_NSLOT >= 3 the reads of block k + 1 are
// issued before block k is multicast. tt-metal's sender reads a block, waits, multicasts it, waits, then reads the
// next: read (~60 GB/s with a block's pages in flight) and multicast (~28 GB/s per row) never overlap.
// Runtime args: 0 in0 address, 1 first tile id, 2..5 multicast rectangle (x0, y0, x1, y1), 6 valid rows of the last
// M block. Compile-time args: as tt-metal's (1 Kt, 4 in0_block_w, 5 in0_block_h, 6 block tiles, 12 K-blocks,
// 15 / 16 sender / receiver semaphore ids, 17 destinations, 18 cores), then IN0_DRAM at 28.
// X1 fused all-gather + automatmul (XAG defined): the K blocks of G are in this die's ring order [own, r-1, r+1, r+2]
// (x1/kernels/xag_common.h). Blocks of slice 0 are read from the local slice X (runtime arg 7, row stride XAG_KTL tiles):
// G's block 0 is never written. Before the first read of slice j = 1, 2, 3 the sender waits for its gate semaphore
// XAG_SEM_j to reach its target (L, L, 2 L: one increment per contributing fabric worker, x1/kernels/xag_wr.cpp); a
// prefetch of the next block is issued only if its gate is already open (waiting there would hold this block's
// multicast, which the whole row waits for). The gates are reset here at the end (no launch resets a semaphore).
// X2: XAG_ILV = 2 interleaves slice 3 too ([own | s1 b0, s2 b0, s3 b0, s1 b1, ...]), every remote K block gated.
// X2: with XAG_ILV the gather's K blocks are XAG_KBW tiles wide (the weight's interleave, fixed per weight), any
// multiple of this plan's ibw; block j of the interleaved region waits for gather block j / (XAG_KBW / ibw).
// X2 fused matmul + reduce-scatter (XRS defined): after K block nb - 2 is pushed, this core's block of the received
// partial R is read into cb_resid (xrs_resid.h; runtime args 8-12).
// X3 (XRS_STASH, multi-phase RS): the activation stays in L1 across the phases. In phase 1 the row's cores each keep
// the K blocks b with b % XRS_NBX == their column (this core: column 0) in a stash CB (XRS_STCB, never pushed or
// popped); phases 2-4 read block b from column b % XRS_NBX's stash (one NoC read along the row, NoC x of each column in
// XRS_XS) instead of the 8 DRAM banks, and multicast it as before.
// Copied from automatmul kernels/mm2d_in0_sender.cpp (2026-11-24); without XAG / XRS it is that kernel.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "amm_rd1.h"  // KRN: amm_dram_read, NoC1 DRAM reads <= 1 KiB per command (also without XRS: XAG, decoupled RS)
#ifdef XRS
#include "xrs_resid.h"
#endif
// GCL5 (C9, DESIGN.md 2.76): AMM_TERN (FusedAG): the fused addcmul's a / b block of this core (amm_tern.h), read in
// pieces after each K block's flag (outside the linked multicast), completed after the last block
#ifdef AMM_TERN
#include "amm_tern.h"
#endif
// X3: XRS_PZ (host AMM_XRS_PZ=1, profiling only) drops the per-K-block zones (4 per block: the device profiler's L1
// buffer overflows after ~40 us of a multi-phase program) and marks each phase instead (PH_START, PH_RD0: block 0 of the
// phase read, PH_END: last block multicast), so a whole FusedRS1 call fits in the buffer
#ifdef XRS_PZ
#define XZONE(n)
#else
#define XZONE(n) DeviceZoneScopedN(n)
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t ibw = get_compile_time_arg_val(4);
    constexpr uint32_t bh = get_compile_time_arg_val(5);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t nblocks = get_compile_time_arg_val(12);
    constexpr uint32_t sem_s_id = get_compile_time_arg_val(15);
    constexpr uint32_t sem_r_id = get_compile_time_arg_val(16);
    constexpr uint32_t ndests = get_compile_time_arg_val(17);
    constexpr uint32_t ncores = get_compile_time_arg_val(18);
    constexpr uint32_t IN0_DRAM = get_compile_time_arg_val(28);
    constexpr uint32_t cb_in0 = 0;
    constexpr uint32_t NB = IN0_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;

    const uint32_t in0_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile0 = get_arg_val<uint32_t>(1);
    const uint32_t x0 = get_arg_val<uint32_t>(2), y0 = get_arg_val<uint32_t>(3);
    const uint32_t x1 = get_arg_val<uint32_t>(4), y1 = get_arg_val<uint32_t>(5);
    const uint32_t rows = get_arg_val<uint32_t>(6);  // rows of this block inside the tensor (<= bh)
#ifdef XAG
    const uint32_t x_addr = get_arg_val<uint32_t>(7);
    const uint32_t row0 = tile0 / Kt;  // first row tile of this core's block
    constexpr uint32_t XKB = XAG_KTL / ibw;  // K blocks per slice
    static_assert(XAG_KTL % ibw == 0, "a K block must not straddle two slices");
#ifndef XAG_ILV
#define XAG_ILV 0
#endif
#ifndef XAG_KBW
#define XAG_KBW ibw
#endif
    // X3: one gate semaphore per (worker, kind), ids XAG_SEM_BASE + [A fwd links | A bwd links | B fwd | B bwd], each
    // raised only by its own worker, in its own order (once per gather K block). A block opens when every contributing
    // worker's count has reached it. X1 / X2 summed the L (slices 1 / 2) or 2 L (slice 3) workers' increments into one
    // semaphore against L (kb + 1) / 2 L (kb + 1): a worker ahead by a K block (the forward half of slice 3 landing
    // before the backward half, or one link ahead of the other) opened a block whose other share had not landed. Found
    // as stale K blocks in the output on a fresh G (fp_model/x3/test_fagdbg.py: slice 3, half the block, die 1).
#ifdef XAG_GEN
    // GCL (general group: n dies, ring or line): one gate per worker, ids XAG_SEM_BASE + [fwd links | bwd links], each
    // counting its worker's events (xag_common.h ev_thr). G block b (1..n-1) arrives through the forward workers'
    // received segment k, the backward workers', or both (ring: the last block, a half from each side): XAG_BT[b - 1]
    // = (directions << 8) | k. The X3 rule holds: a block opens when every contributing worker's own count reaches it.
    constexpr uint32_t NG = 2 * XAG_L;
    constexpr uint32_t BT[] = {XAG_BT};
    constexpr uint32_t NSR_[2] = {XAG_NSR0, XAG_NSR1};
#else
    constexpr uint32_t NG = 4 * XAG_L;
#endif
    volatile tt_l1_ptr uint32_t* gs[NG > 0 ? NG : 1];
    for (uint32_t i = 0; i < NG; ++i) {
        gs[i] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(XAG_SEM_BASE + i));
    }
    // every gate of group g (0 A fwd = slice 1, 1 A bwd = slice 2, 2 B fwd, 3 B bwd = slice 3 halves) >= t
    auto grp = [&](uint32_t g, uint32_t t) {
        for (uint32_t i = 0; i < XAG_L; ++i) {
            if (*gs[g * XAG_L + i] < t) {
                return false;
            }
        }
        return true;
    };
    constexpr uint32_t NKBG = XAG_KTL / XAG_KBW;  // gather K blocks per slice (gate A raises per worker)
    auto gate_open = [&](uint32_t blk) {
        if (blk < XKB) {
            return true;
        }
        const uint32_t j = blk - XKB;
#ifdef XAG_GEN
        {
            constexpr uint32_t R = XAG_KBW / ibw;
            static_assert(XAG_KBW % ibw == 0, "an in0 K block inside one gather K block");
            constexpr uint32_t NB1 = XAG_NG - 1;  // remote slices
            const uint32_t jb = j / R, sl = jb % NB1, kb = jb / NB1;
            const uint32_t e = BT[sl], seg = e & 0xff;
            bool ok = true;
            for (uint32_t d = 0; d < 2 && ok; ++d) {
                if (e & (256u << d)) {
                    ok = grp(d, XAG_SEGK1 ? seg * NKBG + kb + 1 : kb * NSR_[d] + seg + 1);
                }
            }
            return ok;
        }
#endif
        if constexpr (XAG_ILV == 2) {
            // X2 full interleave: [s1 b0, s2 b0, s3 b0, s1 b1, ...] by gather K block (XAG_KBW)
            constexpr uint32_t R = XAG_KBW / ibw;
            static_assert(XAG_KBW % ibw == 0, "an in0 K block inside one gather K block");
            const uint32_t jb = j / R, sl = jb % 3, kb = jb / 3;
            return sl == 2 ? (grp(2, kb + 1) && grp(3, kb + 1)) : grp(sl, kb + 1);
        }
        if (j >= 2 * XKB) {
            return grp(2, 1) && grp(3, 1);  // slice 3 whole: each worker raises B once
        }
        if constexpr (XAG_ILV) {
            constexpr uint32_t R = XAG_KBW / ibw;
            static_assert(XAG_KBW % ibw == 0, "an in0 K block inside one gather K block");
            const uint32_t jb = j / R;
            return grp(jb % 2, jb / 2 + 1);
        } else {
            return grp(j / XKB, NKBG);  // the whole slice
        }
    };
#endif

    const uint32_t tb = get_tile_size(cb_in0);
    const uint32_t block_bytes = block_tiles * tb;
    const uint32_t sem_s_addr = get_semaphore(sem_s_id);
    const uint32_t sem_r_addr = get_semaphore(sem_r_id);
    volatile tt_l1_ptr uint32_t* sem_s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_s_addr);
    volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r_addr);
    *sem_r = VALID;
    const uint64_t mc_flag = get_noc_multicast_addr(x0, y0, x1, y1, sem_r_addr);

#ifndef IN0_NSLOT
#define IN0_NSLOT 2
#endif
    // IN0_PFCAP = n > 0 (AMM_IN0_PFCAP): of the prefetched block k + 1, issue only the first n pages before block k's
    // multicast and the rest right after its flag. The host passes 32 by default (_mm2d.py, AMM_IN0_PFCAP; 0 turns
    // the split off and is this kernel's value when the define is absent). With a whole block issued first (n = 0),
    // the issue stalls once the row's responses saturate the path (MEAS_cp s6: 112 pages at 74 cycles each = ~8.3k cycles) and
    // holds block k's multicast, complete in L1, for that long. No read is issued between the first linked data packet
    // and the flag that closes the link (CATALOG NOC-28): the rest goes out after the flag has left.
    // Only blocks of more than IN0_PFMIN DRAM pages are split: below that the issue does not stall (MEAS_dm s10A: one
    // reader never stalls; the row stalls from ~48 requests per reader), and splitting only delays the rest of the
    // block by the multicast (W5, p02t05: qsa_kv M=1024 ibw 4 / 8 with 16 / 32 pages +9 / +3 % when split; L1 input +4 %).
#ifndef IN0_PFCAP
#define IN0_PFCAP 0
#endif
#ifndef IN0_PFMIN
#define IN0_PFMIN 48
#endif
    constexpr uint32_t PFCAP = IN0_DRAM == 1 ? IN0_PFCAP : 0;
    constexpr uint32_t PFMIN = IN0_PFMIN;
    const uint32_t npages = rows * ibw;  // pages of a block (rows past the tensor are not read)
#ifdef XRS_STASH
    constexpr uint32_t STX[XRS_NBX] = {XRS_XS};      // the row's cores: NoC x (virtual) per column
    const uint32_t sty = get_arg_val<uint32_t>(13);  // and this row's NoC y (virtual)
    const uint32_t stash = get_write_ptr(XRS_STCB);  // fresh program: the CB's base
#endif
    uint32_t cur_ph = 0;
    // reads of pages [p0, p1) of K-block blk (page p = row p / ibw, column p % ibw) into the block's slot at l1 + p * tb
    auto read_pages = [&](uint32_t blk, uint32_t l1, uint32_t p0, uint32_t p1) {
#ifdef XRS_STASH
        if (cur_ph > 0) {  // phases 2-4: the whole block from its owner's stash in one read (a later part: nothing)
            if (p0 == 0) {
                noc_async_read_set_trid((blk % 15) + 1);
                noc_async_read(get_noc_addr(STX[blk % XRS_NBX], sty, stash + (blk / XRS_NBX) * block_bytes), l1,
                               block_bytes);
                noc_async_read_set_trid(0);
            }
            return;
        }
#endif
        noc_async_read_set_trid((blk % 15) + 1);
        const uint32_t h0 = p0 / ibw, h1 = (p1 + ibw - 1) / ibw;
        // page order (bank and offset by counters, no division per page)
#ifdef XAG
        const bool own = blk < XKB;
        const uint32_t src_addr = own ? x_addr : in0_addr;
        const uint32_t rstride = own ? XAG_KTL : Kt;
#if defined(XAG_NAT)
        // GCL2 natural G (xag_common.h XAG_NAT): slice s at columns [s Ktl, (s + 1) Ktl); this die's K order reaches
        // remote K block j as (gather K block kb of slice XAG_ORD[sl], in-block column), the same K rows the in1 sender
        // reads of the natural weight (mm2d_in1_sender_writer.cpp AMM_KMAP)
        uint32_t col = blk * ibw;
        if (!own) {
            constexpr uint32_t R = XAG_KBW / ibw;
            constexpr uint32_t ORD[] = {XAG_ORD};
            constexpr uint32_t NB1 = XAG_NG - 1;
            static_assert(XAG_KBW % ibw == 0 && XAG_ILV == 2, "natural G: in0 K blocks inside gather K blocks");
            const uint32_t j = blk - XKB, jb = j / R, sl = jb % NB1, kb = jb / NB1;
            col = ORD[sl] * XAG_KTL + kb * XAG_KBW + (j - jb * R) * ibw;
        }
        uint32_t prow = (own ? row0 * XAG_KTL : tile0) + col + h0 * rstride;
#elif defined(XAG_MC)
        // GCL multicast gather: G holds the slices in absolute order (every die the same addresses); this die's K
        // order reaches remote K block j as (gather K block kb, its slice XAG_ORD[sl], in-block column)
        uint32_t col = blk * ibw;
        if (!own) {
            constexpr uint32_t R = XAG_KBW / ibw;
            constexpr uint32_t ORD[] = {XAG_ORD};
            constexpr uint32_t NB1 = XAG_NG - 1;
            const uint32_t j = blk - XKB, jb = j / R, sl = jb % NB1, kb = jb / NB1;
            col = (kb * XAG_NG + ORD[sl]) * XAG_KBW + (j - jb * R) * ibw;
        }
        uint32_t prow = (own ? row0 * XAG_KTL : tile0) + col + h0 * rstride;
#else
        uint32_t prow = (own ? row0 * XAG_KTL : tile0) + blk * ibw + h0 * rstride;
#endif
#else
        const uint32_t src_addr = in0_addr;
        constexpr uint32_t rstride = Kt;
        uint32_t prow = tile0 + blk * ibw + h0 * Kt;
#endif
        uint32_t dst = l1 + p0 * tb;
        for (uint32_t h = h0; h < h1; ++h) {
            const uint32_t wl = h == h0 ? p0 - h0 * ibw : 0;
            const uint32_t wh = (h + 1) * ibw <= p1 ? ibw : p1 - h * ibw;
            const uint32_t page = prow + wl;
#if defined(XAG) && (defined(XAG_PK4) || defined(XAG_PK2))
            // GCL11 (DESIGN.md 2.100): G in 4-tile super-pages (xag_common.h XAG_PK4); GCL12 (DESIGN.md 2.101): in
            // 2-tile pages (XAG_PK2); the own slice is read from X
            if (!own) {
                static_assert(IN0_DRAM == 1, "XAG_PK4 / XAG_PK2: G in DRAM");
#ifdef XAG_PK4
                constexpr uint32_t PG = 4, PSH = 2;
#else
                constexpr uint32_t PG = 2, PSH = 1;
#endif
                for (uint32_t w = wl; w < wh; ++w) {
                    const uint32_t pg = page + (w - wl), sp = pg >> PSH;
                    amm_dram_read(get_noc_addr_from_bank_id<true>(sp & 7u, src_addr + (sp >> 3) * (PG * tb) + (pg & (PG - 1)) * tb),
                                  dst, tb);
                    dst += tb;
                }
                prow += rstride;
                continue;
            }
#endif
            uint32_t bank = page % NB, off = src_addr + (page / NB) * tb;
            for (uint32_t w = wl; w < wh; ++w) {
                if constexpr (IN0_DRAM == 1) {  // KRN: NoC1 DRAM reads <= 1 KiB per command (amm_rd1.h)
                    amm_dram_read(get_noc_addr_from_bank_id<true>(bank, off), dst, tb);
                } else {
                    noc_async_read(get_noc_addr_from_bank_id<false>(bank, off), dst, tb);
                }
                dst += tb;
                if (++bank == NB) {
                    bank = 0;
                    off += tb;
                }
            }
            prow += rstride;
        }
        // rows past the tensor (last M block) keep whatever the slot held: their outputs are not written
        noc_async_read_set_trid(0);
    };
    const uint32_t cb_base = get_write_ptr(cb_in0);  // the CB's first slot (fresh program: write pointer at base)
    uint32_t slot = 0;
    bool prefetched = false;
#ifdef AMM_TERN
    auto tern = amm_tern::make_reader();
#endif
#ifndef XRS_NPH
#define XRS_NPH 1  // X2 multi-phase reduce-scatter: the K loop runs once per phase over the same rows
#endif
#ifndef XRS_PH0
#define XRS_PH0 0
#endif
    for (uint32_t ph = 0; ph < XRS_NPH; ++ph) {
    cur_ph = ph;
#ifdef XRS_PZ
    DeviceTimestampedData("PH_START", ph);
#endif
    for (uint32_t blk = 0; blk < nblocks; ++blk) {
        cb_reserve_back(cb_in0, block_tiles);
        const uint32_t l1 = cb_base + slot * block_bytes;
        if (!prefetched) {
#ifdef XAG
            {
                XZONE("I0_GATE");
                while (!gate_open(blk)) {
                }
            }
#endif
            read_pages(blk, l1, 0, npages);
        }
        prefetched = false;
        uint32_t rest0 = npages;  // pages of block blk + 1 still to issue after this block's flag (none: npages)
        uint32_t next_l1 = 0;
        if constexpr (IN0_NSLOT > 2) {
            // only if the next slot is already free (the sender's own compute has released block blk + 1 - IN0_NSLOT):
            // waiting for it here would hold block blk's multicast, which the whole row waits for, on this core
#ifdef XAG
            const bool next_ok = blk + 1 < nblocks && gate_open(blk + 1);
#else
            constexpr bool next_ok = true;
#endif
            if (next_ok && blk + 1 < nblocks && cb_pages_reservable_at_back(cb_in0, 2 * block_tiles)) {
                noc_async_writes_flushed();  // that slot's earlier multicast has left
                next_l1 = cb_base + ((slot + 1) % IN0_NSLOT) * block_bytes;
                rest0 = (PFCAP > 0 && npages > PFMIN && PFCAP < npages) ? PFCAP : npages;
                read_pages(blk + 1, next_l1, 0, rest0);
                prefetched = true;
            }
        }
        {
            XZONE("I0_READ");
            noc_async_read_barrier_with_trid((blk % 15) + 1);
        }
#ifdef XRS_PZ
        if (blk == 0) {
            DeviceTimestampedData("PH_RD0", ph);
        }
#endif
#ifdef XRS_STASH
        if (ph == 0 && blk % XRS_NBX == 0) {  // this core's share of the activation, kept for phases 2-4
            noc_async_write(l1, get_noc_addr(STX[0], sty, stash + (blk / XRS_NBX) * block_bytes), block_bytes);
        }
#endif
#ifndef SKIP_MCAST
        // every receiver has reserved its slot
        {
            XZONE("I0_RECV");
            noc_semaphore_wait(sem_s, ndests);
        }
        noc_semaphore_set(sem_s, 0);
        {
            XZONE("I0_MCAST");
            noc_async_write_multicast(l1, get_noc_multicast_addr(x0, y0, x1, y1, l1), block_bytes, ncores, true);
            noc_async_writes_flushed();  // BH: the data must leave before the flag is multicast
        }
        noc_semaphore_set_multicast(sem_r_addr, mc_flag, ncores);
#endif
        if constexpr (PFCAP > 0) {
            if (rest0 < npages) {
                noc_async_writes_flushed();  // the flag has left: the link is closed before any further read
                read_pages(blk + 1, next_l1, rest0, npages);
            }
        }
        cb_push_back(cb_in0, block_tiles);
        slot = (slot + 1) % IN0_NSLOT;
#ifdef AMM_TERN
        noc_async_writes_flushed();  // the flag has left: the link is closed before these reads
        tern.after_block(blk);
#endif
#ifdef XRS_PZ
        if (blk + 1 == nblocks) {
            DeviceTimestampedData("PH_END", ph);
        }
#endif
#ifdef XRS
        if (blk + 2 == nblocks && ph >= XRS_PH0) {
            noc_async_writes_flushed();  // the flag has left: no read inside an open linked multicast
            xrs::read_resid(get_arg_val<uint32_t>(8), get_arg_val<uint32_t>(9), get_arg_val<uint32_t>(10),
                            get_arg_val<uint32_t>(11), get_arg_val<uint32_t>(12), ph - XRS_PH0);
        }
#endif
    }
    }  // phases
#ifdef AMM_TERN
    tern.finish();
#endif
    noc_async_write_barrier();
#ifdef XAG
    for (uint32_t i = 0; i < NG; ++i) {
        *gs[i] = 0;
    }
#endif
}
