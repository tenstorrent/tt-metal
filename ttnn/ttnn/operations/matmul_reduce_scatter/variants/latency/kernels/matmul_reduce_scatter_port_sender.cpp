// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC, NoC1) of port (direction d, link l): fence_ready + send (adapted from
// fabric_reduce_scatter's / the ttnn op's port sender; packing, ring and credits from the Perf 1 port_chunk_cost
// experiment).
//
// fence_ready: tell the neighbour's opposite port (the one that sends into this chip) that this chip has started the
//   call; then, if this port sends anything, wait for the same word from the neighbour and consume it. A neighbour
//   never writes into this chip's receive rings or counters before this chip's previous call has finished.
// send: an item's tiles, in the port reader's core order, go out in packets of up to pkt_tiles that never cross a
//   ring slot (RX_K core chunks) or the end of cb_port_chunks, into the receive ring of the neighbour's port
//   (back(d), l) (cb_rx: the same L1 address on every port core of every chip), each with a non-flushed fused
//   increment, by its tiles, of that core's arrival counter of d: data and counter on one core, so the router never
//   waits for a write acknowledgement. Slot g >= RX_R waits for credit g - RX_R + 1 (returned by the neighbour per
//   freed slot). Headers rotate over a small pre-routed ring; one flush before each pop (sources and headers left L1).
// credits: this core also hosts the receive ring of the items travelling back(d) that the neighbour sends here; its
//   reader publishes how many slots were freed, and this kernel returns one credit per freed slot beyond the first
//   RX_R (header-only increments on this connection, which goes to the chip they came from), in every wait.
//
// Carve-out ("dram" mode, land_dram: a line whose arrivals do not fit the receiving ports' L1; credits deadlock on a
//   line): the Phase 0 transport. Every core chunk goes to the neighbour's DRAM landing page of (piece, direction,
//   core) in packets of at most pkt_tiles; a chunk that is one packet carries the fused (flushed) increment of the
//   consuming core's arrival counter; otherwise plain writes and, after the item, one flushed header-only increment
//   per consuming core (the receiving router lands every earlier write first).
//
// Raw-API note: the CCL helper library routes by 1D hop count with a classic step schedule and has no packed send into
// a remote ring with credits; the raw sender of fabric_reduce_scatter is the reference. A non-flushed fused increment
// is safe only because the data and the counter are on the same core (as all_reduce_async's one_shot_writer).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "api/debug/kernel_profiler.hpp"
// Per-stage device zones (permanent). Compiled in only with MRS_PERF_ZONES (host: MRS_ZONES=1): the ccl_perf protocol
// holds 600 programs per profiler read, which per-entry zones would overflow, so headline numbers run without them.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_PERF_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

using namespace tt::tt_fabric;

// One hop: 2D fabrics route by destination fabric node, 1D fabrics by hop count (ROUTING_MODE from the build).
inline void route_one_hop(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(1));
#endif
}

void kernel_main() {
    constexpr uint32_t cb_port_chunks = get_compile_time_arg_val(0);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t port_depth = get_compile_time_arg_val(7);  // core chunks in cb_port_chunks
    constexpr uint32_t batch = port_depth / 2 > 0 ? port_depth / 2 : 1;
    constexpr uint32_t cb_rx = get_compile_time_arg_val(8);
    constexpr uint32_t RX_K = get_compile_time_arg_val(9);     // core chunks per ring slot
    constexpr uint32_t RX_R = get_compile_time_arg_val(10);    // ring slots
    constexpr uint32_t RX_HDR = get_compile_time_arg_val(11);  // the slot-ack words ahead of the ring's data
    constexpr uint32_t sem_credit = get_compile_time_arg_val(14);
    constexpr uint32_t sem_freed = get_compile_time_arg_val(15);
    constexpr bool land_dram = get_compile_time_arg_val(16) != 0;
    constexpr auto landing_args = TensorAccessorArgs<17>();
    constexpr uint32_t cores_per_half = get_compile_time_arg_val(5);
    constexpr uint32_t slot_bytes = P * tile_bytes;
    constexpr uint32_t rx_slot_bytes = RX_K * slot_bytes;
    constexpr uint32_t pop_tiles = batch * P;
    constexpr uint32_t num_headers = 8;

    const uint32_t arrival_sem_addr[2] = {get_common_arg_val<uint32_t>(0), get_common_arg_val<uint32_t>(1)};
    const uint32_t ready_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t landing_addr = get_common_arg_val<uint32_t>(4);

    // runtime: has_conn, send_ready, peer port xy, dst_mesh, dst_chip, then the port reader's list, then fabric args
    const uint32_t has_conn = get_arg_val<uint32_t>(0);
    const uint32_t send_ready = get_arg_val<uint32_t>(1);
    const uint32_t ready_xy = get_arg_val<uint32_t>(2);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(3));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(4));
    constexpr uint32_t base = 5;
    const uint32_t dir = get_arg_val<uint32_t>(base + 0);
    const uint32_t num_items = get_arg_val<uint32_t>(base + 1);
    const uint32_t ncores[2] = {get_arg_val<uint32_t>(base + 2), get_arg_val<uint32_t>(base + 3)};
    const uint32_t rx_items = get_arg_val<uint32_t>(base + 4);
    const uint32_t items_idx = base + 5;
    const uint32_t cores_idx[2] = {items_idx + num_items, items_idx + num_items + ncores[0]};
    const uint32_t rx_idx = cores_idx[1] + ncores[1];
    size_t arg = rx_idx + rx_items;
    if (!has_conn) {
        return;
    }

    const uint32_t peer_x = ready_xy & 0xFFFF, peer_y = ready_xy >> 16;
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    {
        MaybeDeviceZoneScope("PS-OPEN");
        for (uint32_t h = 0; h < num_headers; ++h) {
            hdrs[h] = PacketHeaderPool::allocate_header();
            route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
        }
        conn.open();
    }

    {
        MaybeDeviceZoneScope("PS-FENCE");
        if (send_ready) {
            hdrs[0]->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(peer_x, peer_y, ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        }
        if (num_items > 0) {
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
            noc_semaphore_wait_min(ready, 1);
            noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
            noc_async_atomic_barrier();
        }
    }

    uint32_t hi = 0, in_flight = 0;
    auto next_header = [&]() -> volatile tt_l1_ptr PACKET_HEADER_TYPE* {
        if (in_flight == num_headers) {
            noc_async_writes_flushed();  // every header (and source) issued so far has left L1
            in_flight = 0;
        }
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[hi];
        hi = (hi + 1 == num_headers) ? 0 : hi + 1;
        ++in_flight;
        return hdr;
    };

    // ---- credits for the items this core receives ----
    uint32_t rx_groups = 0;
    for (uint32_t j = 0; j < rx_items; ++j) {
        rx_groups += (ncores[get_arg_val<uint32_t>(rx_idx + j)] + RX_K - 1) / RX_K;
    }
    const uint32_t credits_to_send = rx_groups > RX_R ? rx_groups - RX_R : 0;
    uint32_t credits_sent = 0;
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_credit));
    volatile tt_l1_ptr uint32_t* freed_pub = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_freed));
    const uint64_t credit_dst = get_noc_addr(peer_x, peer_y, get_semaphore(sem_credit));
    auto service_credits = [&]() {
        if (credits_sent >= credits_to_send) {
            return;
        }
        invalidate_l1_cache();
        const uint32_t f = *freed_pub;
        while (credits_sent < credits_to_send && credits_sent < f) {
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = next_header();
            hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{credit_dst, 1, false});
            conn.wait_for_empty_write_slot();
            conn.send_payload_non_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
            ++credits_sent;
        }
    };

    // ---- send ----
    if constexpr (land_dram) {
        // carve-out: one DRAM landing page per core chunk (the Phase 0 transport)
        constexpr uint32_t packets_per_chunk = (P + pkt_tiles - 1) / pkt_tiles;
        constexpr uint32_t pkt_bytes = ((P + packets_per_chunk - 1) / packets_per_chunk) * tile_bytes;
        constexpr bool fused_inc = packets_per_chunk == 1;
        const auto landing = TensorAccessor(landing_args, landing_addr, slot_bytes);
        const uint32_t cb_end = get_read_ptr(cb_port_chunks) + port_depth * slot_bytes;
        uint32_t popped = 0;  // chunks popped so far: pops end at multiples of `batch` (the reader's reservations too)
        for (uint32_t it = 0; it < num_items; ++it) {
            const uint32_t item = get_arg_val<uint32_t>(items_idx + it);
            const uint32_t h = item & 0x1;
            const uint32_t gid = item >> 12;
            MaybeDeviceZoneScope("PS-SEND");
            uint32_t held = 0;
            for (uint32_t c = 0; c < ncores[h]; ++c) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx[h] + c);
                const uint32_t page = (gid * 2 + dir) * cores_per_half + (cw >> 16);
                cb_wait_front(cb_port_chunks, (held + 1) * P);
                uint32_t src0 = get_read_ptr(cb_port_chunks) + held * slot_bytes;
                if (src0 >= cb_end) {
                    src0 -= port_depth * slot_bytes;
                }
                for (uint32_t pk = 0; pk < packets_per_chunk; ++pk) {
                    const uint32_t off = pk * pkt_bytes;
                    const uint32_t bytes = (slot_bytes - off) < pkt_bytes ? (slot_bytes - off) : pkt_bytes;
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = next_header();
                    if (fused_inc) {
                        hdr->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{
                                landing.get_noc_addr(page, off),
                                get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, arrival_sem_addr[dir]),
                                1,
                                true},
                            bytes);
                    } else {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{landing.get_noc_addr(page, off)}, bytes);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(src0 + off, bytes, reinterpret_cast<uint32_t>(hdr));
                }
                if (++held == batch - popped % batch) {
                    noc_async_writes_flushed();
                    in_flight = 0;
                    cb_pop_front(cb_port_chunks, held * P);
                    popped += held;
                    held = 0;
                }
            }
            if (held) {
                noc_async_writes_flushed();
                in_flight = 0;
                cb_pop_front(cb_port_chunks, held * P);
                popped += held;
            }
            if (!fused_inc) {
                for (uint32_t c = 0; c < ncores[h]; ++c) {
                    const uint32_t cw = get_arg_val<uint32_t>(cores_idx[h] + c);
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = next_header();
                    hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{
                        get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, arrival_sem_addr[dir]), 1, true});
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_non_blocking_from_address(
                        reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
                }
            }
        }
        {
            MaybeDeviceZoneScope("PS-CLOSE");
            noc_async_writes_flushed();
            conn.close();
            noc_async_write_barrier();
        }
        return;
    }
    const uint32_t rx_data = get_write_ptr(cb_rx) + RX_HDR;  // the peer's ring (same address on every port core)
    const uint64_t peer_counter = get_noc_addr(peer_x, peer_y, arrival_sem_addr[dir]);
    const uint32_t cb_base = get_read_ptr(cb_port_chunks);
    const uint32_t cb_end = cb_base + port_depth * slot_bytes;
    uint32_t g = 0;  // ring slots (groups) started this call
    for (uint32_t it = 0; it < num_items; ++it) {
        const uint32_t item = get_arg_val<uint32_t>(items_idx + it);
        const uint32_t h = item & 0x1;
        const uint32_t T = ncores[h] * P;
        MaybeDeviceZoneScope("PS-SEND");
        uint32_t t = 0, held = 0, gbase = 0, g0 = 0, gend = 0;
        while (t < T) {
            if (t == gend) {  // a new group: its ring slot must be free
                if (g >= RX_R) {
                    MaybeDeviceZoneScope("PS-CREDIT-WAIT");
                    while (true) {
                        invalidate_l1_cache();
                        if (*credit >= g - RX_R + 1) {
                            break;
                        }
                        service_credits();
                    }
                }
                gbase = rx_data + (g % RX_R) * rx_slot_bytes;
                g0 = t;
                gend = (T - t) < RX_K * P ? T : t + RX_K * P;
                ++g;
            }
            uint32_t src = get_read_ptr(cb_port_chunks) + held * tile_bytes;
            if (src >= cb_end) {
                src -= port_depth * slot_bytes;
            }
            const uint32_t room = (cb_end - src) / tile_bytes;
            uint32_t n = pkt_tiles;
            n = (gend - t) < n ? (gend - t) : n;
            n = room < n ? room : n;
            while (!cb_pages_available_at_front(cb_port_chunks, held + n)) {
                service_credits();
            }
            cb_wait_front(cb_port_chunks, held + n);
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = next_header();
            hdr->to_noc_fused_unicast_write_atomic_inc(
                NocUnicastAtomicIncFusedCommandHeader{
                    get_noc_addr(peer_x, peer_y, gbase + (t - g0) * tile_bytes),
                    peer_counter,
                    static_cast<uint16_t>(n),
                    false},
                n * tile_bytes);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src, n * tile_bytes, reinterpret_cast<uint32_t>(hdr));
            held += n;
            t += n;
            if (held >= pop_tiles || src + n * tile_bytes == cb_end || t == T) {
                noc_async_writes_flushed();
                in_flight = 0;
                cb_pop_front(cb_port_chunks, held);
                held = 0;
            }
            service_credits();
        }
    }
    while (credits_sent < credits_to_send) {
        service_credits();
    }
    {
        MaybeDeviceZoneScope("PS-CLOSE");
        noc_async_writes_flushed();
        conn.close();
        noc_async_write_barrier();
    }
}
