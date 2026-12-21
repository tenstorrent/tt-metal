// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// X1/X2 ring all-gather, NCRISC: reads this worker's packets (xag_common.h) from DRAM into an L1 ring of NSLOT packet
// slots, DEPTH packets in flight (one transaction id each), and publishes them in order through the FILLED word.
// Why DEPTH > 1: tt-metal's all_gather_async worker reads one packet then waits (one DRAM round trip, ~540 cycles, per
// packet: ~3.8 B/clk per worker, AGMM.md s9.3); a link moves ~36 B/clk, so a worker needs >= rate x round trip
// (~20 KB, 5+ packets) in flight.
// X2: the reader also writes each packet's fabric header into its ring slot (xag_common.h SLOT), with the destination
// pages, so the sender (the gather's bottleneck: zero slack at 0.27 us per packet when it built them) only ships it.
// Runtime args: 0 X address, 1 G address, 2 arrival counter address (GlobalSemaphore, this core), 3 slack-probe delay,
// 4 start delay in cycles (X6 debug hook XRS_SKEW: one die's RS sends start late, as if that die launched late).
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "xag_common.h"
#include "amm_rd1.h"  // KRN: NoC1 DRAM reads <= 1 KiB per command (fabric EDM acked writes on NoC1)

using namespace xag;

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(2));
    const uint32_t rd_delay = get_arg_val<uint32_t>(3);
    const uint32_t ring = get_write_ptr(RING_CB);  // fresh program: the CB's base
    volatile tt_l1_ptr uint32_t* filled = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_FILLED));
    volatile tt_l1_ptr uint32_t* freed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_FREED));

    if constexpr (PROBE) {
        *filled = NSEQ;  // the ring's contents are sent as they are
        return;
    }
    if (const uint32_t skew = get_arg_val<uint32_t>(4)) {
        riscv_wait(skew);  // X6 XRS_SKEW (debug): this die's sends start late
    }
    uint32_t retired = 0, rtrid = 1;  // oldest packet in flight and its trid (1..15)
    uint32_t j = 0, itrid = 1;        // next packet and its trid
    uint32_t slot = ring;             // its ring slot
    const uint32_t ring_end = ring + NSLOT * SLOT;
    constexpr uint32_t HSZ = sizeof(PACKET_HEADER_TYPE);
    static_assert(HSZ + 4 * (2 * TPP + (TPP > 2 ? 1 : 0)) <= POFF, "header and slot words fit before the payload");
#ifdef XAG_MC
    const uint64_t arr_noc = safe_get_noc_addr(my_x[0], my_y[0], MC_CNT[MC_RANK], FAB_NOC);  // this rank's counter
#else
    const uint64_t arr_noc = safe_get_noc_addr(my_x[0], my_y[0], get_arg_val<uint32_t>(2), FAB_NOC);
#endif
    uint32_t last_inc = 0;
#if defined(XAG_TPP) && XAG_TPP == 4
    // GCL3: every 4-tile data packet has the same header (1 hop, a 4-chunk scatter of PKT bytes; the sender patches the
    // 4 destination addresses): built once per ring slot here, not per packet
    for (uint32_t k = 0; k < NSLOT; ++k) {
        volatile PACKET_HEADER_TYPE* h0 = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(ring + k * SLOT + POFF - HSZ);
#ifdef XAG_MC
        // GCL7 (DESIGN.md 2.83): the multicast gather's range (a ring's two ranges: set per packet below)
        h0->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(MC_RA)});
#else
        h0->to_chip_unicast(1);
#endif
#ifdef XAG_PK4
        // GCL11 (DESIGN.md 2.100): packed G: the packet's 4 pages are one contiguous 4 TB region, a plain write
        h0->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{0}, PKT);
#elif defined(XAG_PK2)
        // GCL12 (DESIGN.md 2.100): G in 2-tile pages: the packet's tiles are two pairs, each one 2 TB page: a 2-chunk
        // scatter (the sender patches the two addresses)
        h0->to_noc_unicast_scatter_write(
            tt::tt_fabric::NocUnicastScatterCommandHeader({0, 0}, {static_cast<uint16_t>(2 * TB)}), PKT);
#else
        h0->to_noc_unicast_scatter_write(
            tt::tt_fabric::NocUnicastScatterCommandHeader(
                {0, 0, 0, 0}, {static_cast<uint16_t>(TB), static_cast<uint16_t>(TB), static_cast<uint16_t>(TB)}),
            PKT);
#endif
    }
#endif
#ifdef XAG_ROW2
    // GCL13 (DESIGN.md 2.109): the 2-tile row form. Every plain data packet has the same header (1 hop, a 2-chunk scatter
    // of PKT bytes; the sender patches the 2 destination addresses): built once per ring slot here. A packet that carries
    // the arrival increment rewrites its slot's header to the fused form and marks the slot (fmask), and the next plain
    // packet in that slot restores the plain form
    static_assert(TPP == 2 && !RS && !PROBE, "XAG_ROW2: the store-and-forward 2-tile gather");
    static_assert(W % 2 == 0, "XAG_ROW2: a packet's 2 tiles are columns c, c + 1 (c even) of one K-block row");
    static_assert(NSLOT <= 32, "XAG_ROW2: one mask bit per slot");
#if defined(XAG_MC) || defined(XAG_F2D)
#error "XAG_ROW2: the 1D store-and-forward gather only"
#endif
    for (uint32_t k = 0; k < NSLOT; ++k) {
        volatile PACKET_HEADER_TYPE* h0 = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(ring + k * SLOT + POFF - HSZ);
        h0->to_chip_unicast(1);
        h0->to_noc_unicast_scatter_write(
            tt::tt_fabric::NocUnicastScatterCommandHeader({0, 0}, {static_cast<uint16_t>(TB)}), PKT);
    }
    uint32_t fmask = 0, sbit = 1;  // slots whose header is the fused-increment form; the current slot's bit
#endif
#ifdef XAG_F2D
    // GCL9 (DESIGN.md 2.89): every slot's header gets this worker's 2D route once (runtime args 5 / 6: the neighbour's
    // fabric chip and mesh ids); the loop below writes only the NoC command fields
    if constexpr (NSS > 0) {
#ifdef XAG_MC
        constexpr uint32_t F2D_RANGE = MC_RA;
#else
        constexpr uint32_t F2D_RANGE = 0;
#endif
        const uint32_t f2d_chip = get_arg_val<uint32_t>(5), f2d_mesh = get_arg_val<uint32_t>(6);
        volatile PACKET_HEADER_TYPE* h0 = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(ring + POFF - HSZ);
        f2d_route(h0, f2d_chip, f2d_mesh, F2D_RANGE);
        for (uint32_t k = 1; k < NSLOT; ++k) {  // (TPP 4: the slots' NoC commands, built above, are identical too)
            f2d_copy(reinterpret_cast<volatile PACKET_HEADER_TYPE*>(ring + k * SLOT + POFF - HSZ), h0);
        }
    }
#endif
    auto retire_one = [&]() {
        noc_async_read_barrier_with_trid(rtrid);
        rtrid = rtrid == 15 ? 1 : rtrid + 1;
        *filled = ++retired;
    };
    Cur cur;
#ifdef XAG_LCDIR
    constexpr uint32_t LCDIR = XAG_LCDIR;  // GCL line: the direction whose worker copies X into G block 0
#else
    constexpr uint32_t LCDIR = 0;
#endif
    constexpr uint32_t NSS1 = NSS ? NSS : 1;  // a receive-only worker (NSS = 0) runs no iteration
    for (uint32_t s = 0; s < NSUB * NSS; ++s) {
        const uint32_t si = s / NSS1, sk = s - si * NSS1;  // sub-block, segment
        const Seg g = segment(si, sk);
        if (g.n == 0) {
            continue;
        }
        cur.set(s_ch(si), TPP * g.p0);
        const uint32_t phoff = RS ? si * PHP + RS_OFF : 0;  // RS multi-phase: this phase's partial / R block
        if constexpr (RS) {
            if (NWR) {
                volatile tt_l1_ptr uint32_t* wr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_WRITTEN));
                if (*wr < NWR * (si + 1)) {
                    // publish the previous phase's packets first: the neighbours' next phase waits for their last
                    // packets (its R gate), and this die's writers wait for that phase through the ring
                    while (retired < j) {
                        retire_one();
                    }
                    while (*wr < NWR * (si + 1)) {
                    }
                }
            }
        }
        const bool fromx = g.src == 0xff;
        const uint32_t base = fromx ? x_addr : g_addr;
        const bool lcopy = LOCAL_COPY && DIR == LCDIR && sk == 0;
        uint32_t need = g.need0;
        const uint32_t seg_end = j + g.n;
        for (uint32_t i = 0; i < g.n; ++i, ++j) {
            while (j - *freed >= NSLOT) {
            }
            if (need) {
                if (*arr < need) {
                    // publish every packet already read before blocking: the arrivals waited for here come from the
                    // neighbour's same loop, which may itself be waiting on this die's packets
                    while (retired < j) {
                        retire_one();
                    }
                    while (*arr < need) {
                    }
                }
                ++need;
            }
            if (rd_delay) {
                riscv_wait(rd_delay);  // slack probe (runtime arg 3): RISC cycles added per packet
            }
#if defined(XAG_TPP) && XAG_TPP == 1
            // GCL3 (DESIGN.md 2.55): a float32 x, one 4 KiB tile per packet: a plain write, every CH-th and each
            // segment's last fused with the arrival increment (NocUnicastAtomicIncFused: one write + the increment);
            // the destination page in word LC_DST (the sender patches the write address at offset 0 of both headers)
            {
                volatile tt_l1_ptr uint32_t* lc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
#ifdef XAG_NAT
                const uint32_t pg = fromx ? cur.xp() : cur.gn(nat_slice(sk));
                lc[LC_DST] = cur.gn(nat_slice(sk));
                if constexpr (LOCAL_COPY) {
                    lc[0] = lcopy ? cur.gn(NAT_RANK) : 0xffffffffu;
                }
                (void)phoff;
#else
                const uint32_t pg = (fromx ? cur.xp() : cur.gp(g.src)) + phoff;
                lc[LC_DST] = cur.gp(g.dst) + phoff;
                if constexpr (LOCAL_COPY) {
                    lc[0] = lcopy ? cur.gp(0) : 0xffffffffu;
                }
#endif
                noc_async_read_set_trid(itrid);
                amm_dram_read(page_noc(base, pg, noc_index), slot + POFF, TB);
                noc_async_read_set_trid(0);
                itrid = itrid == 15 ? 1 : itrid + 1;
                volatile PACKET_HEADER_TYPE* h = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(slot + POFF - HSZ);
                h->to_chip_unicast(1);
                if ((j + 1 - last_inc) >= CH || j + 1 == seg_end) {
                    h->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            0, arr_noc, static_cast<uint16_t>(j + 1 - last_inc), true},
                        PKT);
                    last_inc = j + 1;
                } else {
                    h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{0}, PKT);
                }
            }
#elif defined(XAG_TPP)
            // GCL3 (DESIGN.md 2.55): TPP tiles per packet, a plain TPP-chunk scatter; the increment (when due) is the
            // sender's separate packet (slot word LC_INC). Destination pages in words LC_DST.., local-copy pages in 0..
            {
                static_assert(TPP == 4, "XAG_TPP is the 4-tile packet");
                volatile tt_l1_ptr uint32_t* lc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
#ifdef XAG_ROW4
                static_assert(W % TPP == 0 && !RS, "XAG_ROW4: whole packets per K-block row");
                // GCL3 (DESIGN.md 2.55): W % 4 == 0 (host), so a packet's 4 tiles are columns c..c+3 of one row of one K
                // block: consecutive pages in X and in G (every Cur page form is linear in c). The first page's bank and
                // row offset are computed once; tile t is bank b0 + t (mod 8), the next bank row past bank 7
                {
#ifdef XAG_MC
                    // GCL7: own slice only (NSS 1: X), the same G pages on every die in range
                    const uint32_t pg0 = cur.xp();
                    const uint32_t dg0 = mc_page(cur);
                    const uint32_t lg0 = dg0;
                    (void)phoff;
#elif defined(XAG_NAT)
                    const uint32_t pg0 = fromx ? cur.xp() : cur.gn(nat_slice(sk));
                    const uint32_t dg0 = cur.gn(nat_slice(sk));
                    const uint32_t lg0 = cur.gn(NAT_RANK);
                    (void)phoff;
#else
                    const uint32_t pg0 = (fromx ? cur.xp() : cur.gp(g.src)) + phoff;
                    const uint32_t dg0 = cur.gp(g.dst) + phoff;
                    const uint32_t lg0 = cur.gp(0);
#endif
                    const uint32_t b0 = pg0 & 7u;
                    const uint32_t a0 = base + (pg0 >> 3) * TB;
                    noc_async_read_set_trid(itrid);
                    for (uint32_t t = 0; t < TPP; ++t) {
                        lc[LC_DST + t] = dg0 + t;
                        if constexpr (LOCAL_COPY) {
                            lc[t] = (t == 0 && !lcopy) ? 0xffffffffu : lg0 + t;
                        }
                        const uint32_t bt = b0 + t;
                        const bool wrap = bt >= 8u;
                        amm_dram_read(get_noc_addr_from_bank_id<true>(wrap ? bt - 8u : bt, wrap ? a0 + TB : a0, noc_index),
                                      slot + POFF + t * TB, TB);
                    }
                }
#else
                Cur ct = cur;
                noc_async_read_set_trid(itrid);
                for (uint32_t t = 0; t < TPP; ++t) {
                    if (t) {
                        ct.adv(1);
                    }
#ifdef XAG_MC
                    const uint32_t pg = ct.xp();
                    lc[LC_DST + t] = mc_page(ct);
                    if constexpr (LOCAL_COPY) {
                        lc[t] = (t == 0 && !lcopy) ? 0xffffffffu : mc_page(ct);
                    }
                    (void)phoff;
#elif defined(XAG_NAT)
                    const uint32_t pg = fromx ? ct.xp() : ct.gn(nat_slice(sk));
                    lc[LC_DST + t] = ct.gn(nat_slice(sk));
                    if constexpr (LOCAL_COPY) {
                        lc[t] = (t == 0 && !lcopy) ? 0xffffffffu : ct.gn(NAT_RANK);
                    }
                    (void)phoff;
#else
                    const uint32_t pg = (fromx ? ct.xp() : ct.gp(g.src)) + phoff;
                    lc[LC_DST + t] = ct.gp(g.dst) + phoff;
                    if constexpr (LOCAL_COPY) {
                        lc[t] = (t == 0 && !lcopy) ? 0xffffffffu : ct.gp(0);
                    }
#endif
                    amm_dram_read(page_noc(base, pg, noc_index), slot + POFF + t * TB, TB);
                }
#endif  // XAG_ROW4
                noc_async_read_set_trid(0);
                itrid = itrid == 15 ? 1 : itrid + 1;
                // (the slot's header was built before the loop)
#ifdef XAG_MC
                // GCL7 (DESIGN.md 2.83): a ring's two ranges (the first s_nlow packets of each sub-block MC_RA, the rest
                // MC_RB) and an increment at the range change; the increment word carries its range in bits 16..23
                const bool mfirst = i < s_nlow(si);
                const uint32_t mrange = mfirst ? MC_RA : MC_RB;
                if constexpr (MC_RA != MC_RB) {
                    reinterpret_cast<volatile PACKET_HEADER_TYPE*>(slot + POFF - HSZ)
                        ->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(mrange)});
                }
                const bool brk = MC_RA != MC_RB && i + 1 == s_nlow(si);
#else
                constexpr uint32_t mrange = 0;
                constexpr bool brk = false;
#endif
                if ((j + 1 - last_inc) >= CH || j + 1 == seg_end || brk) {
                    lc[LC_INC] = (j + 1 - last_inc) | (mrange << 16);
                    last_inc = j + 1;
                } else {
                    lc[LC_INC] = 0;
                }
            }
#elif defined(XAG_ROW2)
            // GCL13 (DESIGN.md 2.109): the 2-tile row form: the packet's tiles are columns c, c + 1 (c even) of one
            // K-block row, consecutive pages in X and in G (every Cur page form is linear in c): the first page's bank and
            // offset once, the second tile the next bank (the next bank row past bank 7); the destination pages likewise
            {
#ifdef XAG_NAT
                const uint32_t dg0 = cur.gn(nat_slice(sk));  // GCL2: natural G (RS is never natural)
                const uint32_t pg0 = fromx ? cur.xp() : dg0;  // (a forwarded tile sits at the same pages here)
                (void)phoff;
#else
                const uint32_t pg0 = (fromx ? cur.xp() : cur.gp(g.src)) + phoff;
                const uint32_t dg0 = cur.gp(g.dst) + phoff;
#endif
                const uint32_t b0 = pg0 & 7u;
                const uint32_t a0 = base + (pg0 >> 3) * TB;
                noc_async_read_set_trid(itrid);
                amm_dram_read(get_noc_addr_from_bank_id<true>(b0, a0, noc_index), slot + POFF, TB);
                amm_dram_read(get_noc_addr_from_bank_id<true>(b0 == 7u ? 0u : b0 + 1u, b0 == 7u ? a0 + TB : a0, noc_index),
                              slot + POFF + TB, TB);
                noc_async_read_set_trid(0);
                itrid = itrid == 15 ? 1 : itrid + 1;
                volatile tt_l1_ptr uint32_t* lc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
                lc[2] = dg0;
                lc[3] = dg0 + 1;
                if ((j + 1 - last_inc) >= CH || j + 1 == seg_end) {
                    reinterpret_cast<volatile PACKET_HEADER_TYPE*>(slot + POFF - HSZ)
                        ->to_noc_fused_unicast_scatter_write_atomic_inc(
                            tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader(
                                {0, 0}, arr_noc, {static_cast<uint16_t>(TB)}, static_cast<uint16_t>(j + 1 - last_inc), true),
                            PKT);
                    last_inc = j + 1;
                    fmask |= sbit;
                } else if (fmask & sbit) {
                    reinterpret_cast<volatile PACKET_HEADER_TYPE*>(slot + POFF - HSZ)
                        ->to_noc_unicast_scatter_write(
                            tt::tt_fabric::NocUnicastScatterCommandHeader({0, 0}, {static_cast<uint16_t>(TB)}), PKT);
                    fmask &= ~sbit;
                }
                if constexpr (LOCAL_COPY) {  // standalone gather: the forward worker also copies its own tiles to block 0
#ifdef XAG_NAT
                    const uint32_t l0 = cur.gn(NAT_RANK);
#else
                    const uint32_t l0 = cur.gp(0);
#endif
                    lc[0] = lcopy ? l0 : 0xffffffffu;
                    lc[1] = l0 + 1;
                }
            }
            sbit = sbit == (1u << (NSLOT - 1)) ? 1u : sbit << 1;
#else
            Cur c1 = cur;
            c1.adv(1);
#ifdef XAG_NAT
            const uint32_t pg0 = fromx ? cur.xp() : cur.gn(nat_slice(sk));  // GCL2: natural G (RS is never natural)
            const uint32_t pg1 = fromx ? c1.xp() : c1.gn(nat_slice(sk));
            (void)phoff;
#else
            const uint32_t pg0 = (fromx ? cur.xp() : cur.gp(g.src)) + phoff;
            const uint32_t pg1 = (fromx ? c1.xp() : c1.gp(g.src)) + phoff;
#endif
            noc_async_read_set_trid(itrid);
            amm_dram_read(page_noc(base, pg0, noc_index), slot + POFF, TB);
            amm_dram_read(page_noc(base, pg1, noc_index), slot + POFF + TB, TB);
            noc_async_read_set_trid(0);
            itrid = itrid == 15 ? 1 : itrid + 1;
            // the packet's fabric header (1 hop; 2-chunk scatter to its G pages at the neighbour; every CH-th and each
            // segment's last also increments the neighbour worker's arrival counter by the packets since the last)
            // (the destination NoC addresses are left to the sender, which patches them in from the page indices in
            // words 2 / 3: that balances the two RISCs, each near the per-die link rate)
            volatile PACKET_HEADER_TYPE* h = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(slot + POFF - HSZ);
            volatile tt_l1_ptr uint32_t* lc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
            constexpr uint64_t a0 = 0, a1 = 0;
#ifdef XAG_MC
            // one multicast to the dies in range, the same absolute G pages on each; an increment at the range change
            // too (the dies past the shorter range must not wait for a count carried by a packet that skips them)
            lc[2] = mc_page(cur);  // GCL7: natural (XAG_NAT) or absolute G
            lc[3] = mc_page(c1);
            const uint32_t nlow = s_nlow(si);
            const bool first = i < nlow;
            h->to_chip_multicast(
                tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(first ? MC_RA : MC_RB)});
            const bool brk = MC_RA != MC_RB && i + 1 == nlow;
#elif defined(XAG_NAT)
            lc[2] = cur.gn(nat_slice(sk));  // GCL2: the neighbour's natural G holds this slice at the same pages
            lc[3] = c1.gn(nat_slice(sk));
            h->to_chip_unicast(1);
            constexpr bool brk = false;
#else
            lc[2] = cur.gp(g.dst) + phoff;
            lc[3] = c1.gp(g.dst) + phoff;
            h->to_chip_unicast(1);
            constexpr bool brk = false;
#endif
            if ((j + 1 - last_inc) >= CH || j + 1 == seg_end || brk) {
                h->to_noc_fused_unicast_scatter_write_atomic_inc(
                    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader(
                        {a0, a1}, arr_noc, {static_cast<uint16_t>(TB)}, static_cast<uint16_t>(j + 1 - last_inc), true),
                    PKT);
                last_inc = j + 1;
            } else {
                h->to_noc_unicast_scatter_write(
                    tt::tt_fabric::NocUnicastScatterCommandHeader({a0, a1}, {static_cast<uint16_t>(TB)}), PKT);
            }
            if constexpr (LOCAL_COPY) {  // standalone gather: the forward worker also copies its own tiles to block 0
#ifdef XAG_MC
                lc[0] = lcopy ? mc_page(cur) : 0xffffffffu;
                lc[1] = mc_page(c1);
#elif defined(XAG_NAT)
                lc[0] = lcopy ? cur.gn(NAT_RANK) : 0xffffffffu;  // GCL2: the own slice at its natural columns
                lc[1] = c1.gn(NAT_RANK);
#else
                lc[0] = lcopy ? cur.gp(0) : 0xffffffffu;
                lc[1] = c1.gp(0);
#endif
            }
#endif  // XAG_TPP
            slot += SLOT;
            if (slot == ring_end) {
                slot = ring;
            }
            cur.adv(TPP * L);
            // retire the oldest when DEPTH packets are in flight
            if (j + 1 - retired >= DEPTH) {
                retire_one();
            }
        }
    }
    while (retired < NSEQ) {
        retire_one();
    }
    if constexpr (RS) {
        if (NWR) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_WRITTEN)) = 0;
        }
    }
}
