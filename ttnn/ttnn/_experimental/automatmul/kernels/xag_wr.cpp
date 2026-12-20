// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// X1/X2 ring all-gather, BRISC: this worker's fabric sender (one open sender channel per link per direction).
//   1. ready: one atomic increment to the neighbour's opposite-direction worker of this link (it writes into this
//      die's G), then wait for this core's ready counter (the neighbour has started this call, so its previous
//      consumer of G is done), reset it.
//   2. packets j = 0..NSEQ-1 in order as the NCRISC fills them (segments A_0, B_0, A_1, ...: xag_common.h): one scatter
//      write (2 tiles), the CH-th and each segment's last fused with the arrival increment; with LOCAL_COPY the
//      phase-A tiles also go to G block 0 here (forward workers only). Between packets: gates (mode bit1).
//   3. wait for all EXPECT arrivals, raise the remaining gates, reset the counters.
// Gates: once per K block of chunk 0's block 1 / 2 landed on this link, GATE_SEM_A + 1 on every consumer; when this
// worker's share of chunk 0's block 3 has landed, GATE_SEM_B + 1 (ILV = 2: once per K block of block 3 too).
// X2 issue loop: two packet headers in turn; before packet j only packet j - 2's writes must have left L1 (the NIU's
// sent-request count reaches the count recorded after j - 2), then slots < j - 1 are freed. X1 flushed all writes
// before and after each packet, which serialized the 4 KB drain (at the per-die Ethernet rate under load) with the
// loop's instructions: the slack probe (runtime arg 3) showed zero sender slack at 0.27 us per packet.
// Runtime args: 0 X address, 1 G address, 2 arrival counter address, 3 probe delay, 4 ready counter address,
//   5/6 the ready target's NoC (x, y) (this link's opposite-direction worker), 7.. NGATE consumer (x, y) pairs,
//   then the fabric connection.
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "xag_common.h"

using namespace tt::tt_fabric::linear::experimental;
// KRN (DESIGN.md 2.41, the collectives fix): AMM_OUT_POSTED (host: always, G is DRAM interleaved) writes the local copy
// (LOCAL_COPY, block 0 of G) posted through amm_fence (amm_ow_fence.h, NOC_UNICAST_WRITE_VC: one VC for every bank) and
// completes it with the fence before the kernel ends; a ring slot is reused once both its fabric send (non-posted
// counter) and its local-copy pages (posted counter) have left L1. The fabric sends are not DRAM writes of this die.
#ifdef AMM_OUT_POSTED
#include "amm_ow_fence.h"
#endif
using namespace xag;

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t arr_addr = get_arg_val<uint32_t>(2);
    const uint32_t ring = get_write_ptr(RING_CB);  // fresh program: the CB's base
#ifdef AMM_OUT_POSTED
    AmmOwFence amm_fence;
#endif
    const uint32_t probe_delay = get_arg_val<uint32_t>(3);  // probe: RISC wait cycles per packet (sender slack)
    const uint32_t rdy_addr = get_arg_val<uint32_t>(4);
    const uint32_t rdy_x = get_arg_val<uint32_t>(5);
    const uint32_t rdy_y = get_arg_val<uint32_t>(6);
    size_t conn_arg = 7 + 2 * NGATE;
#ifdef XAG_F2D
    // GCL9 (DESIGN.md 2.89): the neighbour's 2D fabric node (chip, mesh) ahead of the fabric connection's args
    [[maybe_unused]] const uint32_t f2d_chip = get_arg_val<uint32_t>(conn_arg);
    [[maybe_unused]] const uint32_t f2d_mesh = get_arg_val<uint32_t>(conn_arg + 1);
    conn_arg += 2;
#endif
    volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arr_addr);
    volatile tt_l1_ptr uint32_t* rdy = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rdy_addr);
    volatile tt_l1_ptr uint32_t* filled = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_FILLED));
    volatile tt_l1_ptr uint32_t* freed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_FREED));
    (void)x_addr;

#if defined(XAG_GEN) && XAG_NSS == 0
    // GCL line end (die n - 1's forward worker, die 0's backward worker): no neighbour downstream, nothing to send and
    // no fabric connection; it receives its upstream neighbour's segments and raises its consumers' gates
#define XAG_NOSEND 1
    (void)conn_arg;
    (void)rdy;
    (void)rdy_x;
    (void)rdy_y;
#else
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(conn_arg);
    conn.open();
    PacketHeaderPool::reset();
    volatile PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();
    volatile PACKET_HEADER_TYPE* hdr2 = PacketHeaderPool::allocate_header();
#ifdef XAG_F2D
    // GCL9 (DESIGN.md 2.89): both headers' 2D routes once (the ready increment, then the separate arrival increments
    // of 4-tile packets alternate between them): the multicast gather's line range (its ready range is the same), else
    // one hop to the neighbour. The API calls below set only their NoC command (their hop arguments are 1D-only)
#ifdef XAG_MC
    f2d_route(hdr, f2d_chip, f2d_mesh, MC_RA);
#else
    f2d_route(hdr, f2d_chip, f2d_mesh, 0);
#endif
    f2d_copy(hdr2, hdr);
#endif

    // 1. ready handshake
#ifdef XAG_MC
    // every die this worker's multicast writes into has started this call: one multicast increment to their
    // opposite-direction workers, then wait for the MC_RR of them that write into this die
    hdr->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(MC_RR)});
    hdr->to_noc_unicast_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(rdy_x, rdy_y, rdy_addr, FAB_NOC), 1, true});
    conn.wait_for_empty_write_slot();
    conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
    constexpr uint32_t NRDY = MC_RR;
#else
    fabric_unicast_noc_unicast_atomic_inc(
        &conn, hdr, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(rdy_x, rdy_y, rdy_addr, FAB_NOC), 1, true},
        1);
    constexpr uint32_t NRDY = 1;
#endif
    {
        DeviceZoneScopedN("XG_RDY");
        while (*rdy < NRDY) {
        }
    }
    *rdy = 0;
#endif

    const uint64_t arr_noc = safe_get_noc_addr(my_x[0], my_y[0], arr_addr, FAB_NOC);
#if defined(XAG_MC) && defined(XAG_TPP) && XAG_TPP == 4
    // GCL7: this rank's counter (the same core and address on every die; xag_rd.cpp's fused increments use it too)
    [[maybe_unused]] const uint64_t mc_arr_noc = safe_get_noc_addr(my_x[0], my_y[0], MC_CNT[MC_RANK], FAB_NOC);
#endif
    bool gate_a = !GATES, gate_b = !GATES;
    auto raise = [&](uint32_t sem_id) {
        const uint32_t a = get_semaphore(sem_id);
        for (uint32_t c = 0; c < NGATE; ++c) {
            const uint32_t x = get_arg_val<uint32_t>(7 + 2 * c), y = get_arg_val<uint32_t>(8 + 2 * c);
            noc_semaphore_inc(get_noc_addr(x, y, a), 1);
        }
    };
    uint32_t kb_done = 0;  // K blocks of chunk 0's block 1 / 2 whose gate this worker raised
    // arrivals completing the next gate event (ILV = 2: events 2 kb (A) and 2 kb + 1 (B) of chunk 0's K blocks)
    uint32_t thr = (ILV == 2 && SEGK == NKB) ? s_na(0) : link_count(PPB0);
#ifdef XAG_GEN
    // GCL: one gate per worker, raised once per event of its arrival order (xag_common.h ev_thr), thresholds tabled
    struct EvTab {
        uint32_t t[NEV > 0 ? NEV : 1];
        uint32_t k[NEV > 0 ? NEV : 1];
        constexpr EvTab() : t{}, k{} {
            for (uint32_t e = 0; e < NEV; ++e) {
#ifdef XAG_MC
                t[e] = mc_ev(e).thr;
                k[e] = mc_ev(e).k;
#else
                t[e] = ev_thr(e);
#endif
            }
        }
    };
    static constexpr EvTab EVT{};
    uint32_t ev = 0;
#endif
#ifdef XAG_MC
    // the counters of this worker's sources (by distance)
    auto src_cnt = [](uint32_t k) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MC_CNT[MC_SRC[k]]);
    };
#endif
    auto poll_gates = [&]() {
#ifdef XAG_GEN
        {
#ifdef XAG_MC
            while (ev < NEV && *src_cnt(EVT.k[ev]) >= EVT.t[ev]) {
                raise(GATE_SEM_A);
                ++ev;
            }
            if (ev == NEV && !gate_a) {
                DeviceTimestampedData("XG_GATE_A", 0);
                gate_a = gate_b = true;
            }
            return;
#endif
            const uint32_t a = *arr;
            while (ev < NEV && a >= EVT.t[ev]) {
                raise(GATE_SEM_A);
                ++ev;
            }
            if (ev == NEV && !gate_a) {
                DeviceTimestampedData("XG_GATE_A", 0);
                gate_a = gate_b = true;
            }
            return;
        }
#endif
        if constexpr (RS) {
            // one gate increment per phase whose packets on this link have all landed. FusedRS1 gives each worker
            // its own gate id (Spec per_worker, X6): a gate summed over the workers let a fast neighbour's next phase
            // stand in for the slow neighbour's missing share (DESIGN.md §2.17.X6)
            while (kb_done < NPH_RS && *arr >= (kb_done + 1) * s_na(0)) {
                DeviceTimestampedData("XG_GATE_A", kb_done);
                raise(GATE_SEM_A);
                ++kb_done;
            }
            gate_a = kb_done == NPH_RS;
            return;
        }
        if constexpr (ILV == 2 && SEGK == NKB) {
            // per K block of chunk 0: gate A when its own-slice share landed, gate B when its forwarded share did
            const uint32_t a = *arr;
            while (kb_done < 2 * NKB && a >= thr) {
                raise((kb_done & 1) ? GATE_SEM_B : GATE_SEM_A);
                ++kb_done;
                const uint32_t kb = kb_done >> 1;
                thr = (kb_done & 1) ? s_seq0(kb) + s_na(kb) + s_nh(kb) : s_seq0(kb) + s_na(kb);
            }
            if (kb_done == 2 * NKB && !gate_a) {
                DeviceTimestampedData("XG_GATE_A", 0);
                gate_a = gate_b = true;
            }
            return;
        }
        if (!gate_a) {
            const uint32_t a = *arr;
            while (kb_done < NKB && a >= thr) {
                raise(GATE_SEM_A);
                ++kb_done;
                thr = link_count((kb_done + 1) * PPB0);
            }
            if (kb_done == NKB) {
                DeviceTimestampedData("XG_GATE_A", 0);
                gate_a = true;
            }
        }
        if (!gate_b && *arr >= SEQ1) {
            DeviceTimestampedData("XG_GATE_B", 0);
            for (uint32_t n = 0; n < (ILV == 2 ? NKB : 1); ++n) {  // ILV = 2 consumers count slice 3 per K block
                raise(GATE_SEM_B);
            }
            gate_b = true;
        }
    };

    DeviceTimestampedData("XG_SEND0", 0);
#ifndef XAG_NOSEND
    if constexpr (PROBE) {
        for (uint32_t j = 0; j < NSEQ; ++j) {
            while (*filled <= j) {
            }
            const uint32_t src = ring + (j % NSLOT) * SLOT + POFF;
            if constexpr (!(MODE & 32)) {
                noc_async_writes_flushed();
            }
            // MODE bit3: plain writes, one fused write + increment (by NA) last; bit4: increments without flush
            constexpr bool PLAIN = (MODE & 8) != 0;
            constexpr bool NOFLUSH = (MODE & 16) != 0;
            const uint64_t dst = safe_get_noc_addr(my_x[0], my_y[0], src, FAB_NOC);
            constexpr bool STATEFUL = (MODE & 64) != 0;  // header set once, only the address per packet
            constexpr bool TODRAM = (MODE & 128) != 0;   // scatter the 2 halves to DRAM pages of G (64 pages)
            constexpr bool L1SCAT = (MODE & 1024) != 0;  // scatter the 2 halves to 2 L1 addresses (receiver: 2 writes)
            constexpr bool DRAM1 = (MODE & 2048) != 0;   // one 4 KB write to one DRAM bank (pages 8k, 8k + 8)
            if (probe_delay) {
                riscv_wait(probe_delay);
            }
            if (DRAM1 && PLAIN && j + 1 < NSEQ) {
                fabric_unicast_noc_unicast_write(
                    &conn, hdr, src, PKT, tt::tt_fabric::NocUnicastCommandHeader{fab_page_noc(g_addr, (16 * j) & 63)}, 1);
            } else if (L1SCAT && PLAIN && j + 1 < NSEQ) {
                fabric_unicast_noc_scatter_write(
                    &conn, hdr, src, PKT,
                    tt::tt_fabric::NocUnicastScatterCommandHeader({dst, dst + TB}, {static_cast<uint16_t>(TB)}), 1);
            } else if (TODRAM && PLAIN && j + 1 < NSEQ) {
                fabric_unicast_noc_scatter_write(
                    &conn, hdr, src, PKT,
                    tt::tt_fabric::NocUnicastScatterCommandHeader(
                        {fab_page_noc(g_addr, (2 * j) & 63), fab_page_noc(g_addr, (2 * j + 1) & 63)},
                        {static_cast<uint16_t>(TB)}),
                    1);
            } else if (STATEFUL && PLAIN && j + 1 < NSEQ) {
                if (j == 0) {
                    fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
                        hdr2, 1, nullptr, PKT);
                }
                fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                    &conn, hdr2, src, tt::tt_fabric::NocUnicastCommandHeader{dst});
            } else if (PLAIN && j + 1 < NSEQ) {
                fabric_unicast_noc_unicast_write(&conn, hdr, src, PKT, tt::tt_fabric::NocUnicastCommandHeader{dst}, 1);
            } else {
                fabric_unicast_noc_fused_unicast_with_atomic_inc(
                    &conn, hdr, src, PKT,
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, arr_noc, PLAIN ? NSEQ : 1, !NOFLUSH}, 1);
            }
            if constexpr (!(MODE & 32)) {
                noc_async_writes_flushed();
            }
            *freed = j + 1;
        }
    } else {
        // X2: the reader built every packet's header in its slot (xag_rd.cpp); per packet the sender waits for the
        // slot, for packet j - 2's writes to have left L1 (then slots < j - 1 are free), for a router buffer slot, and
        // ships [header | payload] as one NoC write plus the router's write-pointer update
        uint32_t slot = ring;
        const uint32_t ring_end = ring + NSLOT * SLOT;
        constexpr uint32_t HSZ = sizeof(PACKET_HEADER_TYPE);
        // NoC write-request count (this RISC's, NIU "non-posted writes sent") that marks packet k's writes as gone
        uint32_t sent_tgt[4] = {0, 0, 0, 0};
        auto sent_ge = [](uint32_t tgt) {
            return static_cast<int32_t>(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT) - tgt) >= 0;
        };
#ifdef AMM_OUT_POSTED
        uint32_t sent_tgtp[4] = {0, 0, 0, 0};  // the same for the posted local-copy pages (NIU "posted writes sent")
        auto sent_gep = [](uint32_t tgt) {
            return static_cast<int32_t>(NOC_STATUS_READ_REG(noc_index, NIU_MST_POSTED_WR_REQ_SENT) - tgt) >= 0;
        };
#endif
        noc_async_writes_flushed();  // the ready increment has left
        for (uint32_t j = 0; j < NSEQ; ++j) {
            if (j == SEQ_PHB) {
                DeviceTimestampedData("XG_PHB", j);
            }
#if defined(XAG_MC) && defined(XAG_PACE)
            // GCL11 (DESIGN.md 2.90): the paced line multicast. This worker's own packet j leaves only once the
            // farthest upstream source of its direction (MC_SRC[NSR - 1], counted on this core) has landed j - PACE
            // packets here, so every slice crosses the busiest link at about its fair share. Unpaced, a router serves
            // its worker channel first in each pass (router_sender.hpp), which starves the far slices until the near
            // workers finish; every die's first K block needs every slice, so the matmul waited for the far slices'
            // first half until the gather's end
            if constexpr (NSR > 0) {
                const uint32_t need = j > PACE ? j - PACE : 0u;
                const uint32_t cap = mc_total(NSR - 1);
                const uint32_t lim = need < cap ? need : cap;
                while (*src_cnt(NSR - 1) < lim) {
                    if constexpr (GATES) {
                        poll_gates();
                    }
                }
            }
#endif
            while (*filled <= j) {
                if constexpr (GATES) {
                    poll_gates();
                }
            }
            if (probe_delay) {
                riscv_wait(probe_delay);  // slack probe (runtime arg 3): RISC cycles added per packet
            }
            if (j >= 2) {
                while (!sent_ge(sent_tgt[(j - 2) & 3])) {
                }
#ifdef AMM_OUT_POSTED
                while (!sent_gep(sent_tgtp[(j - 2) & 3])) {
                }
#endif
                *freed = j - 1;
            }
            // the two destination pages (words 2 / 3 of the slot) -> the header's scatter addresses (offset 0 of the
            // command fields in both the plain and the fused-increment scatter headers)
            volatile tt_l1_ptr uint32_t* lc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
#if defined(XAG_TPP) && XAG_TPP == 1
            // GCL3 (DESIGN.md 2.55): a float32 x, 1-tile packets: the write address (offset 0 of the plain and the
            // fused write + increment headers) from word LC_DST; the local copy of the tile
            {
                const uint64_t a0 = fab_page_noc(g_addr, lc[LC_DST]);  // X7: NoC1 doors
                volatile tt_l1_ptr uint32_t* na = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot + POFF - HSZ);
                na[0] = static_cast<uint32_t>(a0);
                na[1] = static_cast<uint32_t>(a0 >> 32);
            }
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_non_blocking_from_address(slot + POFF - HSZ, HSZ + PKT);
            if constexpr (LOCAL_COPY) {
                if (lc[0] != 0xffffffffu) {
#ifdef AMM_OUT_POSTED
                    amm_fence.write(slot + POFF, page_noc(g_addr, lc[0], noc_index), TB, lc[0] & 7u, NOC_UNICAST_WRITE_VC);
#else
                    noc_async_write(slot + POFF, page_noc(g_addr, lc[0], noc_index), TB);
#endif
                }
            }
#elif defined(XAG_TPP)
            // GCL3 (DESIGN.md 2.55): TPP destination pages (words LC_DST..) -> the TPP-chunk scatter's addresses; the
            // data packet, then (when the reader asked for one, word LC_INC) the arrival increment as its own flushed
            // packet behind it on the same channel; the local copy of TPP tiles
            {
                volatile tt_l1_ptr uint32_t* na = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot + POFF - HSZ);
#ifdef XAG_PK4
                // GCL11 (DESIGN.md 2.100): packed G: one write address, the first page's (pages LC_DST.. consecutive,
                // the first a multiple of 4: xag_rd.cpp XAG_ROW4)
                const uint64_t a = pk_page_noc(g_addr, lc[LC_DST], FAB_NOC);  // X7: NoC1 doors
                na[0] = static_cast<uint32_t>(a);
                na[1] = static_cast<uint32_t>(a >> 32);
#elif defined(XAG_PK2)
                // GCL12 (DESIGN.md 2.101): G in 2-tile pages: the two pairs' addresses (pages LC_DST and LC_DST + 2,
                // each even, its pair's next page consecutive: xag_common.h XAG_PK2)
                const uint64_t a = pk_page_noc(g_addr, lc[LC_DST], FAB_NOC);  // X7: NoC1 doors
                const uint64_t b = pk_page_noc(g_addr, lc[LC_DST + 2], FAB_NOC);
                na[0] = static_cast<uint32_t>(a);
                na[1] = static_cast<uint32_t>(a >> 32);
                na[2] = static_cast<uint32_t>(b);
                na[3] = static_cast<uint32_t>(b >> 32);
#else
                for (uint32_t t = 0; t < TPP; ++t) {
                    const uint64_t a = fab_page_noc(g_addr, lc[LC_DST + t]);  // X7: NoC1 doors
                    na[2 * t] = static_cast<uint32_t>(a);
                    na[2 * t + 1] = static_cast<uint32_t>(a >> 32);
                }
#endif
            }
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_non_blocking_from_address(slot + POFF - HSZ, HSZ + PKT);
            if (const uint32_t iw = lc[LC_INC]) {
                // two increment headers in turn (the ready header, sent and flushed before the loop, and hdr2): the
                // one packet j uses was last sent with packet j - 2 or earlier, whose writes left L1 above
                const uint32_t inc = iw & 0xffffu;
#ifdef XAG_MC
                // GCL7 (DESIGN.md 2.83): the multicast gather's increment, to this rank's counter on every die of the
                // data packet's range (bits 16..23)
                fabric_multicast_noc_unicast_atomic_inc(
                    &conn, (j & 1) ? hdr2 : hdr, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{mc_arr_noc, inc, true}, 1,
                    static_cast<uint8_t>(iw >> 16));
#else
                fabric_unicast_noc_unicast_atomic_inc(
                    &conn, (j & 1) ? hdr2 : hdr, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{arr_noc, inc, true}, 1);
#endif
            }
            if constexpr (LOCAL_COPY) {
                if (lc[0] != 0xffffffffu) {
                    for (uint32_t t = 0; t < TPP; ++t) {
#if (defined(XAG_PK4) || defined(XAG_PK2)) && defined(AMM_OUT_POSTED)
                        amm_fence.write(slot + POFF + t * TB, pk_page_noc(g_addr, lc[t], noc_index), TB, pk_bank(lc[t]),
                                        NOC_UNICAST_WRITE_VC);  // GCL11 / GCL12: packed G
#elif defined(XAG_PK4) || defined(XAG_PK2)
                        noc_async_write(slot + POFF + t * TB, pk_page_noc(g_addr, lc[t], noc_index), TB);
#elif defined(AMM_OUT_POSTED)
                        amm_fence.write(slot + POFF + t * TB, page_noc(g_addr, lc[t], noc_index), TB, lc[t] & 7u,
                                        NOC_UNICAST_WRITE_VC);
#else
                        noc_async_write(slot + POFF + t * TB, page_noc(g_addr, lc[t], noc_index), TB);
#endif
                    }
                }
            }
#else
            {
                const uint64_t a0 = fab_page_noc(g_addr, lc[2]), a1 = fab_page_noc(g_addr, lc[3]);  // X7: NoC1 doors
                volatile tt_l1_ptr uint32_t* na = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot + POFF - HSZ);
                na[0] = static_cast<uint32_t>(a0);
                na[1] = static_cast<uint32_t>(a0 >> 32);
                na[2] = static_cast<uint32_t>(a1);
                na[3] = static_cast<uint32_t>(a1 >> 32);
            }
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_non_blocking_from_address(slot + POFF - HSZ, HSZ + PKT);
            if constexpr (LOCAL_COPY) {
                if (lc[0] != 0xffffffffu) {
#ifdef AMM_OUT_POSTED
                    amm_fence.write(slot + POFF, page_noc(g_addr, lc[0], noc_index), TB, lc[0] & 7u, NOC_UNICAST_WRITE_VC);
                    amm_fence.write(slot + POFF + TB, page_noc(g_addr, lc[1], noc_index), TB, lc[1] & 7u,
                                    NOC_UNICAST_WRITE_VC);
#else
                    noc_async_write(slot + POFF, page_noc(g_addr, lc[0], noc_index), TB);
                    noc_async_write(slot + POFF + TB, page_noc(g_addr, lc[1], noc_index), TB);
#endif
                }
            }
#endif  // XAG_TPP
            sent_tgt[j & 3] = noc_nonposted_writes_num_issued[noc_index];
#ifdef AMM_OUT_POSTED
            sent_tgtp[j & 3] = noc_posted_writes_num_issued[noc_index];
#endif
            slot += SLOT;
            if (slot == ring_end) {
                slot = ring;
            }
            if constexpr (GATES) {
                poll_gates();
            }
        }
        noc_async_writes_flushed();
#ifdef AMM_OUT_POSTED
        noc_async_posted_writes_flushed();
#endif
        *freed = NSEQ;
    }
#endif
    // 3. all of this worker's arrivals
    DeviceTimestampedData("XG_SENT", NSEQ);
    {
        DeviceZoneScopedN("XG_TAIL");
#ifdef XAG_MC
        for (uint32_t k = 0; k < NSR; ++k) {
            while (*src_cnt(k) < mc_total(k)) {
                if constexpr (GATES) {
                    poll_gates();
                }
            }
        }
#else
        while (*arr < EXPECT) {
            if constexpr (GATES) {
                poll_gates();
            }
        }
#endif
    }
    if constexpr (GATES) {
        poll_gates();
    }
#ifdef XAG_MC
    for (uint32_t k = 0; k < NSR; ++k) {
        *src_cnt(k) = 0;
    }
#endif
    *arr = 0;
#ifndef XAG_NOSEND
    conn.close();
#endif
#ifdef AMM_OUT_POSTED
    amm_fence.finish((ring + 63u) & ~63u);  // KRN: the local copy in DRAM before the kernel ends (the ring is idle now)
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    *filled = 0;
    *freed = 0;
}
