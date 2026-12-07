// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Fabric link microbench, sender: one worker core with its own fabric connection (no mux) sends NPKT packets of PB
// bytes from one L1 source buffer into a fixed L1 slot of the same core on the destination chip. Headers are routed
// once. The first and the last packet are fused write + atomic inc of the receiver's counter (the receiver times
// between them); with MODE bit 2 every packet is. MODE bit 0: the connection's stateful send path (command buffers
// programmed once); bit 1: posted NoC writes into the router's slots; bit 3: high_bw_all_gather's sender pattern - a
// ring of HRING headers, each packet's header rewritten, all writes flushed before a header is reused; bit 4 (with
// bit 3): each packet into DRAM page i % NPAGES of an interleaved buffer (page = PB, the banks round-robin), its
// address through the fabric's addrgen helper (the destination router's NoC endpoint of the bank).
// Bit 5 (32): multicast - every packet dropped off at the next E hops chips east / W hops west (RT 1 is then this,
// the source, chip's id: the route's anchor; RT 4 = E | W << 8, before the fabric connection's args), the same slot
// and counter on each.
// CT: 0 NPKT, 1 PB, 2 source (L1), 3 destination slot (L1), 4 destination counter (L1), 5 MODE, 6 DRAM buffer base,
//     7 NPAGES, 8 E_HOPS, 9 W_HOPS
// RT: 0 mesh id, 1 destination chip id, 2 destination core x | y << 8, 3 stamps (L1), then the fabric connection args.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
using namespace tt::tt_fabric::mesh::experimental;

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t NPKT = get_compile_time_arg_val(0);
    constexpr uint32_t PB = get_compile_time_arg_val(1);
    constexpr uint32_t src = get_compile_time_arg_val(2);
    constexpr uint32_t dslot = get_compile_time_arg_val(3);
    constexpr uint32_t dcnt = get_compile_time_arg_val(4);
    constexpr uint32_t MODE = get_compile_time_arg_val(5);
    constexpr bool STATEFUL = MODE & 1, POSTED = MODE & 2, INC_ALL = MODE & 4, RING = MODE & 8, DRAM = MODE & 16;
    constexpr uint32_t dram_base = get_compile_time_arg_val(6);
    constexpr uint32_t NPAGES = get_compile_time_arg_val(7);
    constexpr uint32_t HRING = 8;
    constexpr bool MCAST = MODE & 32;

    const uint16_t mesh = get_arg_val<uint32_t>(0);
    const uint8_t dchip = get_arg_val<uint32_t>(1);
    const uint32_t dxy = get_arg_val<uint32_t>(2);
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3));
    size_t a = 4;
    const uint32_t hops = MCAST ? get_arg_val<uint32_t>(a++) : 0;
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    conn.open();
    PacketHeaderPool::reset();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hw = PacketHeaderPool::allocate_header();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hi = PacketHeaderPool::allocate_header();
    const uint64_t slot = get_noc_addr(dxy & 0xFF, dxy >> 8, dslot);
    const uint64_t cnt = get_noc_addr(dxy & 0xFF, dxy >> 8, dcnt);
    (void)fabric_set_unicast_route(hw, dchip, mesh);
    (void)fabric_set_unicast_route(hi, dchip, mesh);
    if constexpr (MCAST) {  // (dchip: this chip, the anchor)
        tt::tt_fabric::fabric_set_mcast_route(hw, dchip, mesh, hops & 0xFF, hops >> 8, 0, 0);
        tt::tt_fabric::fabric_set_mcast_route(hi, dchip, mesh, hops & 0xFF, hops >> 8, 0, 0);
    }
    hw->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{slot}, PB);
    hi->to_noc_fused_unicast_write_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{slot, cnt, 1, false}, PB);
    if constexpr (RING) {  // (high_bw_all_gather's sender: a header per packet in flight, rewritten per packet)
        volatile tt_l1_ptr PACKET_HEADER_TYPE* ring[HRING];
        for (uint32_t k = 0; k < HRING; ++k) {
            ring[k] = PacketHeaderPool::allocate_header();
            if constexpr (MCAST) {
                tt::tt_fabric::fabric_set_mcast_route(ring[k], dchip, mesh, hops & 0xFF, hops >> 8, 0, 0);
            } else {
                (void)fabric_set_unicast_route(ring[k], dchip, mesh);
            }
        }
        const InterleavedAddrGen<true> dram{.bank_base_address = dram_base, .page_size = PB};
        uint32_t next = 0, unflushed = 0;
        const uint32_t t0 = wall();
        for (uint32_t i = 0; i < NPKT; ++i) {
            if (unflushed == HRING) {
                noc_async_writes_flushed();
                unflushed = 0;
            }
            ++unflushed;
            auto* h = ring[next];
            next = (next + 1) % HRING;
            const uint64_t dst = DRAM ? tt::tt_fabric::linear::addrgen_detail::get_noc_address(dram, i % NPAGES) : slot;
            if (i == 0 || i == NPKT - 1) {
                h->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, cnt, 1, false}, PB);
            } else {
                h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, PB);
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src, PB, reinterpret_cast<uint32_t>(h));
        }
        const uint32_t t1 = wall();
        noc_async_full_barrier();
        conn.close();
        st[0] = t0;
        st[1] = t1;
        return;
    }
    if constexpr (STATEFUL) {
        conn.setup_stateful_send_cmd_bufs<POSTED>();
    }
    const uint32_t t0 = wall();
    for (uint32_t i = 0; i < NPKT; ++i) {
        const bool inc = INC_ALL || i == 0 || i == NPKT - 1;
        const uint32_t h = reinterpret_cast<uint32_t>(inc ? hi : hw);
        conn.wait_for_empty_write_slot();
        if constexpr (STATEFUL) {
            conn.send_current_slot_stateful_non_blocking<POSTED>(src, PB, h);
        } else {
            conn.send_current_slot_non_blocking<POSTED>(src, PB, h);
        }
    }
    const uint32_t t1 = wall();
    noc_async_full_barrier();
    conn.close();
    st[0] = t0;
    st[1] = t1;
}
