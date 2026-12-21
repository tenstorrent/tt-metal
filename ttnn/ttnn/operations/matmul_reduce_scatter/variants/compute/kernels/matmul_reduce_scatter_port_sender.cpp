// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC, NoC1) of port (direction d, link l): fence_ready + send (adapted from
// fabric_reduce_scatter's / the ttnn op's port sender).
//
// fence_ready: tell the neighbour's opposite port (the one that sends into this chip) that this chip has started the
//   call; then, if this port sends anything, wait for the same word from the neighbour and consume it. A neighbour
//   never writes into this chip's landing pages or counters before this chip's previous call has finished.
// send: every core chunk of cb_port_chunks (P bf16 tiles, in the port reader's order) goes to the neighbour's landing
//   page of (piece, direction, core) in packets of at most pkt_tiles tiles; the chunk's last packet carries the fused
//   increment of the consuming core's arrival counter of direction d (one ordered sender per counter: this port).
//   Headers rotate over a small pre-routed ring; one flush before each chunk's pop (sources and headers left L1).
//
// Raw-API note: the CCL helper library routes by 1D hop count with a classic step schedule and has no per-core fused
// increment to an arbitrary consumer; the raw sender of fabric_reduce_scatter is the measured reference.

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
    constexpr uint32_t cores_per_half = get_compile_time_arg_val(5);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t port_depth = get_compile_time_arg_val(7);  // core chunks in cb_port_chunks
    constexpr uint32_t batch = port_depth / 2 > 0 ? port_depth / 2 : 1;
    constexpr auto landing_args = TensorAccessorArgs<8>();
    constexpr uint32_t slot_bytes = P * tile_bytes;
    // a chunk (one core's P tiles) goes out as packets_per_chunk equal packets of at most pkt_tiles tiles
    constexpr uint32_t packets_per_chunk = (P + pkt_tiles - 1) / pkt_tiles;
    constexpr uint32_t pkt_bytes = ((P + packets_per_chunk - 1) / packets_per_chunk) * tile_bytes;
    // One packet per chunk: the arrival increment rides on it (fused). Several: plain writes, then one flushed
    // header-only increment per core at the end of the item (fewer router stalls than one per chunk).
    constexpr bool fused_inc = packets_per_chunk == 1;
    constexpr uint32_t num_headers = 8;

    const uint32_t landing_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t arrival_sem_addr[2] = {get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2)};
    const uint32_t ready_addr = get_common_arg_val<uint32_t>(3);

    // runtime: has_conn, send_ready, ready_xy, dst_mesh, dst_chip, then the port reader's list, then fabric args
    const uint32_t has_conn = get_arg_val<uint32_t>(0);
    const uint32_t send_ready = get_arg_val<uint32_t>(1);
    const uint32_t ready_xy = get_arg_val<uint32_t>(2);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(3));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(4));
    constexpr uint32_t base = 5;
    const uint32_t dir = get_arg_val<uint32_t>(base + 0);
    const uint32_t num_items = get_arg_val<uint32_t>(base + 1);
    const uint32_t ncores[2] = {get_arg_val<uint32_t>(base + 2), get_arg_val<uint32_t>(base + 3)};
    const uint32_t items_idx = base + 4;
    const uint32_t cores_idx[2] = {items_idx + num_items, items_idx + num_items + ncores[0]};
    size_t arg = cores_idx[1] + ncores[1];
    if (!has_conn) {
        return;
    }

    const auto landing = TensorAccessor(landing_args, landing_addr, slot_bytes);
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

    // send: plain packet writes (no per-chunk increment: a fused increment stalls the receiving router until its
    // write lands); a source chunk is popped in batches once the NoC has read it; at the end of an item one
    // header-only increment per consuming core, with flush: the receiving router first waits for every write this
    // channel issued, so the counter never runs ahead of the data.
    const uint32_t cb_base = get_read_ptr(cb_port_chunks);
    const uint32_t cb_end = cb_base + port_depth * slot_bytes;
    uint32_t hi = 0, in_flight = 0;
    uint32_t popped = 0;  // chunks popped so far: pops end at multiples of `batch` (the reader's pushes do too), so
                          // a pop never runs past the CB end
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
    for (uint32_t it = 0; it < num_items; ++it) {
        const uint32_t item = get_arg_val<uint32_t>(items_idx + it);
        const uint32_t h = item & 0x1;
        const uint32_t gid = item >> 12;
        MaybeDeviceZoneScope("PS-SEND");
        uint32_t held = 0;  // chunks sent, not popped
        for (uint32_t c = 0; c < ncores[h]; ++c) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx[h] + c);
            const uint32_t ci = cw >> 16;
            const uint32_t page = (gid * 2 + dir) * cores_per_half + ci;
            cb_wait_front(cb_port_chunks, (held + 1) * P);
            uint32_t src0 = get_read_ptr(cb_port_chunks) + held * slot_bytes;
            if (src0 >= cb_end) {
                src0 -= port_depth * slot_bytes;
            }
#if defined(MRS_ABL_NOXPORT)  // ablation: no payload; a fused increment becomes a header-only one
            if (fused_inc) {
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = next_header();
                hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{
                    get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, arrival_sem_addr[dir]), 1, true});
                conn.wait_for_empty_write_slot();
                conn.send_payload_non_blocking_from_address(
                    reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
            }
            (void)page;
            (void)src0;
            for (uint32_t pk = 0; pk < 0; ++pk) {
#else
            for (uint32_t pk = 0; pk < packets_per_chunk; ++pk) {
#endif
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
        if (fused_inc) {
            continue;
        }
        for (uint32_t c = 0; c < ncores[h]; ++c) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx[h] + c);
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = next_header();
            hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{
                get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, arrival_sem_addr[dir]), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_non_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
        }
    }
    noc_async_writes_flushed();
    conn.close();
    noc_async_write_barrier();
}
