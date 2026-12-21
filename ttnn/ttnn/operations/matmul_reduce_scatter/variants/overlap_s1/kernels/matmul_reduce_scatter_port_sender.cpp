// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender of port (direction d, link l), transport_pack7 candidate: fence_ready + send.
// Runs on BRISC / NoC1, or on NCRISC / NoC0 for a port the host moved off the shared NoC1 Ethernet-row links
// (place_ports): the fabric adapter and every NoC call use the kernel's NoC; the landing (DRAM) addresses are computed
// for NoC1 whatever the sender's NoC, since the receiving router writes them on NoC1.
//
// fence_ready: tell the neighbour's opposite port (the one that sends into this chip) that this chip has started the
//   call; then, if this port sends anything, wait for the same word from the neighbour and consume it. A neighbour
//   never writes into this chip's landing pages or counters before this chip's previous call has finished.
// send (pack7): an item is one tile stream of its cores' valid tiles (the port reader's ring, packet-aligned per
//   item), sent as full packets of pkt tiles into the neighbour's landing region of (piece, direction, link), one
//   landing page (interleaved) per packet; every inc_pkts-th packet of an item and its last carry a fused, flushed
//   increment, by the tiles sent since the previous one, of the landed-tile counter of the item's half on the
//   neighbour's port that faces this one (ready_xy: the core this port's fence signals). The flush makes the receiving
//   router land every earlier write of the channel first, so the counter never runs ahead of the data. Before pack7,
//   every core chunk (P tiles, garbage included) went in its own packets with its own fused increment (at P <= 7 one
//   flushed increment per packet: the router stalls on every packet).
//   Headers rotate over a small pre-routed ring; the ring is popped every 4 packets once the NoC has read them.
//
// Raw-API note: the CCL helper library routes by 1D hop count with a classic step schedule and has no fused
// increment to an arbitrary counter core; the raw sender of fabric_reduce_scatter is the measured reference.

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
    constexpr uint32_t pkt = get_compile_time_arg_val(4);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t gn = get_compile_time_arg_val(8);
    constexpr uint32_t bm = get_compile_time_arg_val(9);
    constexpr uint32_t bn = get_compile_time_arg_val(10);
    constexpr uint32_t cbt = get_compile_time_arg_val(11);
    constexpr uint32_t L = get_compile_time_arg_val(12);
    constexpr uint32_t ppr = get_compile_time_arg_val(13);
    constexpr uint32_t inc_pkts = get_compile_time_arg_val(14);  // a counter increment every inc_pkts packets
    constexpr auto landing_args = TensorAccessorArgs<15>();
    constexpr uint32_t pkt_bytes = pkt * tile_bytes;
    constexpr uint8_t landing_noc = 1;  // the receiving router's local NoC
    constexpr uint32_t num_headers = 8;

    const uint32_t landing_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t cnt_addr[2] = {get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2)};
    const uint32_t ready_addr = get_common_arg_val<uint32_t>(3);

    // runtime: has_conn, send_ready, ready_xy, dst_mesh, dst_chip, then the port reader's list, then fabric args
    const uint32_t has_conn = get_arg_val<uint32_t>(0);
    const uint32_t send_ready = get_arg_val<uint32_t>(1);
    const uint32_t ready_xy = get_arg_val<uint32_t>(2);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(3));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(4));
    constexpr uint32_t base = 5;
    const uint32_t dir = get_arg_val<uint32_t>(base + 0);
    const uint32_t link = get_arg_val<uint32_t>(base + 1);
    const uint32_t num_items = get_arg_val<uint32_t>(base + 2);
    const uint32_t ncores[2] = {get_arg_val<uint32_t>(base + 3), get_arg_val<uint32_t>(base + 4)};
    const uint32_t items_idx = base + 5;
    const uint32_t rcs_idx = items_idx + num_items;
    const uint32_t cores_idx[2] = {rcs_idx + num_items, rcs_idx + num_items + ncores[0]};
    size_t arg = cores_idx[1] + ncores[1] + 3;  // + the port reader's host-duty words
    if (!has_conn) {
        return;
    }

    const auto landing = TensorAccessor(landing_args, landing_addr, pkt_bytes);
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();

    {
        MaybeDeviceZoneScope("PS-FENCE");
        if (send_ready) {
            hdrs[0]->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_xy & 0xFFFF, ready_xy >> 16, ready_addr), 1, true});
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

    const uint32_t ring_base = get_read_ptr(cb_port_chunks);  // nothing popped yet
    uint32_t hi = 0, in_flight = 0;
    uint32_t rd = 0;  // ring read position (tiles): the next tile to pop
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
    // pop n tiles at rd (a pop never crosses the ring end: split there)
    auto pop_ring = [&](uint32_t n) {
        const uint32_t first = (cbt - rd) < n ? (cbt - rd) : n;
        cb_pop_front(cb_port_chunks, first);
        if (n > first) {
            cb_pop_front(cb_port_chunks, n - first);
        }
        rd += n;
        rd = rd >= cbt ? rd - cbt : rd;
    };

    for (uint32_t it = 0; it < num_items; ++it) {
        const uint32_t item = get_arg_val<uint32_t>(items_idx + it);
        const uint32_t rc = get_arg_val<uint32_t>(rcs_idx + it);
        const uint32_t rows = rc & 0xFFFF, cols = rc >> 16;
        const uint32_t h = item & 0x1;
        const uint32_t gid = item >> 12;
        uint32_t T = 0;  // the item's tiles: its cores' valid tiles
        for (uint32_t c = 0; c < ncores[h]; ++c) {
            const uint32_t ci = get_arg_val<uint32_t>(cores_idx[h] + c) >> 16;
            const uint32_t i = ci / gn, j = ci - (ci / gn) * gn;
            const uint32_t vr = rows > i * bm ? ((rows - i * bm) < bm ? (rows - i * bm) : bm) : 0;
            const uint32_t vc = cols > j * bn ? ((cols - j * bn) < bn ? (cols - j * bn) : bn) : 0;
            T += vr * vc;
        }
        const uint32_t npk = (T + pkt - 1) / pkt;
        const uint32_t page0 = ((gid * 2 + dir) * L + link) * ppr;
        const uint64_t counter = get_noc_addr(ready_xy & 0xFFFF, ready_xy >> 16, cnt_addr[h]);
        const uint32_t start = rd;  // the item's first tile (packet-aligned)
        {
            MaybeDeviceZoneScope("PS-ITEM-WAIT");  // the item's first packet gathered
            cb_wait_front(cb_port_chunks, (T < pkt ? T : pkt));
        }
        MaybeDeviceZoneScope("PS-SEND");
        uint32_t popped = 0;   // tiles of this item popped
        uint32_t counted = 0;  // tiles of this item already added to the counter
        uint32_t since = 0;    // packets since the last increment
        for (uint32_t k = 0; k < npk; ++k) {
            const uint32_t t0 = k * pkt;
            const uint32_t n = (T - t0) < pkt ? (T - t0) : pkt;
            cb_wait_front(cb_port_chunks, t0 + n - popped);
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = next_header();
            const uint32_t at = (start + t0) % cbt;  // an item spans several ring lengths
            const uint64_t dst = landing.get_noc_addr(page0 + k, 0, landing_noc);
            const bool inc = ++since == inc_pkts || k + 1 == npk;
            const uint32_t val = t0 + n - counted;
            if (inc) {
                since = 0;
                counted = t0 + n;
            }
#if defined(MRS_ABL_NOSEND)
            // ablation: no payload; the increments still go
            if (inc) {
                hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{counter, val, true});
                conn.wait_for_empty_write_slot();
                conn.send_payload_non_blocking_from_address(
                    reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
            }
            (void)dst;
            (void)at;
#else
            if (inc) {
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, counter, val, true}, n * tile_bytes);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, n * tile_bytes);
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(
                ring_base + at * tile_bytes, n * tile_bytes, reinterpret_cast<uint32_t>(hdr));
#endif
            if ((k & 3) == 3) {
                noc_async_writes_flushed();
                in_flight = 0;
                pop_ring(t0 + n - popped);
                popped = t0 + n;
            }
        }
        noc_async_writes_flushed();
        in_flight = 0;
        const uint32_t stride = npk * pkt;  // the item's tiles + the gather's padding
        cb_wait_front(cb_port_chunks, stride - popped);
        pop_ring(stride - popped);
    }
    noc_async_writes_flushed();
    conn.close();
    noc_async_write_barrier();
}
