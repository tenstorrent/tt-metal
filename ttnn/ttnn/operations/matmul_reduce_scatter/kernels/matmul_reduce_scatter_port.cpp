// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC; NoC1 on the forward ports, NoC0 on the backward ports, so the four ports'
// writes into their routers do not share NoC segments: program descriptor PORT_NOC). One port core per (ring
// direction, link): the only producer of its fabric connection.
//
// The matmul cores of its half that are dealt to this link (n of them, in the host's priority order i: full-width
// cores first, then the narrow ones, row-major within) hand it their finished chunk of each relayed entry
// (e = step * C + chunk) into a fixed staging slot (slot i * C + e mod C of cb_staging) and increment their own mailbox
// word i (cb_mailbox, one 16 B word per core). The port sends chunks IN READINESS ORDER: each pick takes, among the
// cores whose next entry is in place (mailbox[i] > next_e[i]), the one with the oldest entry, ties broken by the order
// i; it first checks the first unsent core of the oldest entry (the pick whenever it is ready, so a port with a backlog
// reads one mailbox per pick, as an in-order walk does) and scans only if that one is not ready. Each chunk goes out as
// one or more packets into the same core's arrival slot e of the next chip in its direction (cb_arrival: the same L1
// address on every core and chip), the last packet fused with an atomic increment of that core's ARRIVAL counter (a
// global semaphore). Per core nothing changes: core i's entries still leave in entry order (next_e[i]), each into its
// own slot with its own increment, and core i hands in entry e + C only after its staging slot was freed (FREE). So
// the link starts on the first chunk any core hands in, not on core 0's, and a late core no longer holds up the cores
// behind it. FREE: the cores fully sent since the last flush are freed (FREE++) after the next flush; the port
// flushes when its 8 headers are in flight AND whenever no core is ready (a sent but unfreed core cannot hand in its
// next entry, so idling with unfreed cores would deadlock).
// Measured on the 1x4 Galaxy ring (perf_experiments/port_order, Perf 2; fastest / slowest chip, us): in-order walk
// 92.88 / 107.4 -> 92.53 / 103.9; the first entry starts at 30-37 us instead of 34-44, and the step-1 arrival waits
// drop from up to 14-21 us to ~1-12 us (the rest is launch skew). A scan on every pick (no first-core check) cost
// +2 us on a 6 KB-chunk shape (640x2048x2048, transport-bound).
//
// Per call: the port zeroes its mailbox, then frees all C slots of every core (FREE += C); a core hands in entry e
// only when FREE >= e + 1, so no core writes the mailbox before it is zeroed.
//
// RAW fabric API — helper bypass (kernel_lib/ccl/ccl_helpers_dataflow.hpp FabricStream / FusedWriteIncChannel):
//  * one pooled header per armed channel, re-armed per issue with_state (ccl_helpers_dataflow.inl:351, :366), with a
//    payload size fixed at arm time (:348-358): this port keeps up to 8 packets in flight over a ring of headers and
//    flushes once per ring (blackhole-fabric.md rule 3), and its chunks have two sizes (5- and 6-column cores);
//  * the send order is decided per packet from the mailboxes (readiness order), which no helper stream models;
//  * the stream routes by hop count on the linear API (fabric_set_line_unicast_route, ccl_helpers_dataflow.inl:359);
//    this op runs under FABRIC_2D_TORUS_XY and routes each packet by destination fabric node (route_one_hop below),
//    as the fabric_all_gather example does.
//
// Fence between calls (blackhole-ccl-kernels.md §6.3): on entry, tell the port that sends INTO this chip (the opposite
// direction's port on the chip this port sends to) that this chip has started the call, and send no data before the
// chip this port sends to has said the same. Each call sends and consumes exactly one READY per port.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/zones.hpp"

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
    constexpr uint32_t cb_staging = get_compile_time_arg_val(0);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(1);
    constexpr uint32_t chunk_slot = get_compile_time_arg_val(2);  // tiles per chunk slot
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t relay_entries = get_compile_time_arg_val(4);  // (G - 1) * C: the entries that travel on
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(5);      // tiles per packet (max payload / tile)
    constexpr uint32_t cb_mailbox = get_compile_time_arg_val(6);
    constexpr uint32_t mailbox_stride = get_compile_time_arg_val(7);  // bytes per core's word
    constexpr uint32_t free_sem_id = get_compile_time_arg_val(8);
    constexpr uint32_t C = get_compile_time_arg_val(9);  // chunks per core per step
    constexpr uint32_t num_headers = 8;  // packets in flight between flushes (12 headers per RISC at most)
    constexpr uint32_t slot_bytes = chunk_slot * tile_bytes;

    size_t a = 0;
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);    // my READY counter (global semaphore)
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);  // ARRIVAL counter of the matmul cores (global)
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t ready_x = get_arg_val<uint32_t>(a++);  // the port on the destination chip that sends to my chip
    const uint32_t ready_y = get_arg_val<uint32_t>(a++);
    const uint32_t n_cores = get_arg_val<uint32_t>(a++);  // core words follow: x | y << 8 | h << 16 | w << 24
    const uint32_t cores_idx = a;
    a += n_cores;
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last

    const uint32_t staging_base = get_write_ptr(cb_staging);
    const uint32_t arrival_base = get_write_ptr(cb_arrival);  // same address on every core of every chip
    const uint32_t mailbox_base = get_write_ptr(cb_mailbox);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    const uint32_t free_addr = get_semaphore(free_sem_id);
    auto core_noc = [&](uint32_t i, uint32_t l1) {
        const uint32_t word = get_arg_val<uint32_t>(cores_idx + i);
        return get_noc_addr(word & 0xFF, (word >> 8) & 0xFF, l1);
    };

    // This call's mailbox starts at 0; then every core may hand in its first C entries.
    for (uint32_t i = 0; i < n_cores; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_base + i * mailbox_stride)[0] = 0;
    }
    for (uint32_t i = 0; i < n_cores; ++i) {
        noc_semaphore_inc(core_noc(i, free_addr), C);
    }

    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    {
        MaybeDeviceZoneScope("PORT_FENCE");
        conn.open();
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(
            reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    constexpr uint32_t kMaxCores = 64;  // the host checks n_cores <= kMaxCores
    uint32_t hd = 0, in_flight = 0;
    uint8_t unfreed[kMaxCores];  // cores fully sent since the last flush: freed (FREE++) at the next flush
    uint32_t n_unfreed = 0;
    auto flush_and_free = [&]() {
        noc_async_writes_flushed();  // every packet in flight has left my L1 (payloads and headers)
        in_flight = 0;
        for (uint32_t k = 0; k < n_unfreed; ++k) {
            noc_semaphore_inc(core_noc(unfreed[k], free_addr), 1);
        }
        n_unfreed = 0;
    };
    auto mailbox = [&](uint32_t i) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_base + i * mailbox_stride);
    };
    // Send core i's chunk of entry e (it is in its staging slot).
    auto send_core = [&](uint32_t i, uint32_t e) {
        const uint32_t c = e % C;
        const uint32_t dst_slot = arrival_base + e * slot_bytes;  // the downstream core's slot for its entry e + C
        const uint32_t word = get_arg_val<uint32_t>(cores_idx + i);
        const uint32_t x = word & 0xFF, y = (word >> 8) & 0xFF, ch = (word >> 16) & 0xFF, cw = word >> 24;
        const uint32_t tiles = ch * (cw / C + (c < cw % C ? 1 : 0));
        const uint32_t src = staging_base + (i * C + c) * slot_bytes;
        for (uint32_t off = 0; off < tiles; off += pkt_tiles) {
            const uint32_t n = (tiles - off < pkt_tiles) ? tiles - off : pkt_tiles;
            const uint32_t bytes = n * tile_bytes;
            if (in_flight == num_headers) {
                flush_and_free();  // headers reusable; cores fully sent so far freed
            }
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[hd];
            hd = (hd + 1 == num_headers) ? 0 : hd + 1;
            const uint64_t dst = get_noc_addr(x, y, dst_slot + off * tile_bytes);
            if constexpr (kAblateFabric) {
                if (off + n == tiles) {
                    hdr->to_noc_unicast_atomic_inc(
                        NocUnicastAtomicIncCommandHeader{get_noc_addr(x, y, arrival_addr), 1, false});
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_flush_non_blocking_from_address(
                        reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
                    ++in_flight;
                }
                continue;
            }
            if (off + n == tiles) {
                // No router flush (flush=false): the chunk's last write and the increment go to the same core
                // from the receiving router on the same NoC and VC, so they land in order.
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, get_noc_addr(x, y, arrival_addr), 1, false}, bytes);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src + off * tile_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
            ++in_flight;
        }
        unfreed[n_unfreed++] = static_cast<uint8_t>(i);
    };

    uint8_t next_e[kMaxCores];  // core i's next entry to send
    for (uint32_t i = 0; i < n_cores; ++i) {
        next_e[i] = 0;
    }
    uint32_t left[relay_entries];  // cores not yet sent, per entry
    for (uint32_t e = 0; e < relay_entries; ++e) {
        left[e] = n_cores;
    }
    uint32_t oldest = 0;  // the oldest entry with a core left
    uint32_t cur = 0;     // the first core (in the order) not yet sent at the oldest entry
    while (oldest < relay_entries) {
        uint32_t pick = n_cores, pick_e = relay_entries;
        invalidate_l1_cache();  // the mailboxes are written by remote NoC atomics
        while (next_e[cur] != oldest) {
            ++cur;  // already sent at the oldest entry (out of order); cur < n_cores while left[oldest] > 0
        }
        if (mailbox(cur)[0] > oldest) {
            pick = cur;  // the rule's pick: oldest entry, first in the order
            pick_e = oldest;
        } else {
            for (uint32_t i = 0; i < n_cores; ++i) {  // the oldest ready entry, first in the order
                const uint32_t ne = next_e[i];
                if (ne < pick_e && mailbox(i)[0] > ne) {
                    pick = i;
                    pick_e = ne;
                    if (ne == oldest) {
                        break;
                    }
                }
            }
        }
        if (pick == n_cores) {
            if (n_unfreed > 0) {
                flush_and_free();  // nothing ready: release the sent cores so they can hand in again
            }
            continue;
        }
        switch (pick_e) {  // one zone name per entry (profiler zone names are compile-time strings)
            case 0: {
                MaybeDeviceZoneScope("PORT_SEND_E0");
                send_core(pick, pick_e);
                break;
            }
            case 1: {
                MaybeDeviceZoneScope("PORT_SEND_E1");
                send_core(pick, pick_e);
                break;
            }
            default: {
                MaybeDeviceZoneScope("PORT_SEND_E2");
                send_core(pick, pick_e);
                break;
            }
        }
        next_e[pick] = static_cast<uint8_t>(pick_e + 1);
        if (--left[pick_e] == 0) {
            while (oldest < relay_entries && left[oldest] == 0) {
                ++oldest;
            }
            cur = 0;
        }
    }
    flush_and_free();
    conn.close();
    noc_async_atomic_barrier();
}
