// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC, NoC1) on a port core (one per link and direction).
// Perf 1 (fabric_packets): the port's items (packed back to back in cb_stage by the puller) go out as ONE byte stream
// cut into full fabric packets (pkt_tiles bf16 tiles = 14,336 B) instead of one packet per tile-row:
//   * a packet inside one item is a unicast write into the item's recv slot on the neighbour, fused with an atomic
//     inc of the destination's arrival counter when it carries the item's last byte;
//   * a packet that would cross an item boundary is a fused SCATTER write: tail of item e -> e's core, head of item
//     e+1 -> e+1's core, then the inc of item e's counter (NocUnicastScatterAtomicIncFusedCommandHeader: 2 write chunks
//     + 1 inc, flushed: the receiving router increments only after both writes landed). Item e+1 never ends in the
//     same packet (one inc per packet), so every item still gets exactly one inc, after all its bytes landed.
//   * the head of e+1 is merged only if it is ALREADY staged (cb_pages_available_at_front): the sender never holds
//     item e's tail (and its inc) waiting for the next item; it then sends the tail alone, and the following packet
//     re-aligns to the packet grid of the ring (ring_tiles is a multiple of pkt_tiles, so no packet crosses its end).
// Perf 2 (row_handoff): one entry per tile-row (entries packed one word each: dst_x | dst_y << 8 | recv tile offset
// << 16 | tiles << 24), and ONE arrival counter per stream, on the receiving chip's peer port core (the fence
// target): every packet that can carry an inc adds the number of entries completed since the last inc, so packets
// stay full (7 tiles) across tile-row boundaries (per-core incs allow one entry end per packet: ~5-tile packets,
// +13 us measured). Up to 4 write chunks without an inc, up to 2 with one; a 3-4 chunk packet defers its
// completions to the next packet's inc; a trailing header-only inc flushes the rest.
// Ready fence, routing, bounded waits: as in the op.
// raw API: WorkerToFabricEdmSender + packet-header setters (no kernel-lib fabric helper; the fused scatter header has
// no sender-pointer wrapper in mesh/api.h).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
// Stage zones (permanent): compiled in when the host sets MRS_ZONES=1 (per-stage breakdown runs). Off by default:
// at this granularity (per K-block, per item) they overflow the device profiler's per-RISC buffer under the
// perf_measure protocol (600 calls per read), which then drops programs.
#if defined(MRS_ZONES)
#if __has_include("ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp")
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#endif
#ifndef MaybeDeviceZoneScope
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
#else
#define MaybeDeviceZoneScope(name)
#endif

using namespace tt::tt_fabric;

// ~1 s of polling: far above any legitimate wait. Sticky: after one timed-out wait (a protocol fault) every later
// wait of this kernel gives up after a few polls, so a fault costs one timeout, not one per wait.
static uint32_t MRS_WAIT_LIMIT = 1u << 26;
FORCE_INLINE void rh_timed_out() { MRS_WAIT_LIMIT = 64; }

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
    constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
    constexpr uint32_t ring_tiles = get_compile_time_arg_val(1);  // multiple of pkt_tiles
    constexpr uint32_t block_m = get_compile_time_arg_val(2);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t nhdr = 2;  // packets between flushes (= pops)
    static_assert(ring_tiles % pkt_tiles == 0, "packets must not cross the ring end");

    size_t a = 0;
    const uint32_t recv_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ctr_addr = get_arg_val<uint32_t>(a++);  // the stream counter on the peer port (ready_x, ready_y)
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ready_x = get_arg_val<uint32_t>(a++);  // the peer chip's opposite port
    const uint32_t ready_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t num_entries = get_arg_val<uint32_t>(a++);
    const uint32_t entry_args = a;  // per entry, one word: dst_x | dst_y << 8 | recv tile offset << 16 | tiles << 24
    a += num_entries;

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[nhdr];
    for (uint32_t h = 0; h < nhdr; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();
    {
        MaybeDeviceZoneScope("fence");
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        uint32_t polls = 0;
        do {
            invalidate_l1_cache();
        } while (*ready < 1 && ++polls < MRS_WAIT_LIMIT);
        if (*ready < 1) {
            rh_timed_out();
        }
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    const uint32_t ring_base = get_read_ptr(cb_stage);  // CB pointers start at the CB base every launch
    uint32_t pend[nhdr];                                 // tiles of the packets sent but not yet popped
    uint32_t hk = 0, pending = 0;
#if defined(MRS_ZONES)
    uint64_t t_stage = 0, t_slot = 0, t_flush = 0;
#define MRS_T0() const uint64_t _t0 = get_timestamp()
#define MRS_ACC(v) v += get_timestamp() - _t0
#else
#define MRS_T0()
#define MRS_ACC(v)
#endif
    auto flush_pop = [&]() {
        {
            MRS_T0();
            noc_async_writes_flushed();  // payloads and headers have left L1
            MRS_ACC(t_flush);
        }
        for (uint32_t h = 0; h < hk; ++h) {
            cb_pop_front(cb_stage, pend[h]);  // one pop per packet: none crosses the ring end
        }
        hk = 0;
        pending = 0;
    };
    auto send = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint32_t src, uint32_t tiles) {
        {
            MRS_T0();
            conn.wait_for_empty_write_slot();
            MRS_ACC(t_slot);
        }
#if !defined(MRS_ABL_NOFABRIC)  // perf-only ablation: items pulled and dropped, nothing crosses the fabric
        conn.send_current_slot_non_blocking(src, tiles * page_bytes, reinterpret_cast<uint32_t>(hdr));
#endif
        pend[hk++] = tiles;
        pending += tiles;
    };
    // row_handoff: entries packed one word each (row entries double the entry count; packed, the args stay under
    // the 341-word inline runtime-arg limit)
    auto entry = [&](uint32_t e, uint32_t& x, uint32_t& y, uint32_t& off, uint32_t& tiles) {
        const uint32_t w = get_arg_val<uint32_t>(entry_args + e);
        x = w & 0xff;
        y = (w >> 8) & 0xff;
        off = ((w >> 16) & 0xff) * page_bytes;
        tiles = w >> 24;
    };
    (void)block_m;

    // row_handoff stream mode: ONE arrival counter per incoming stream, on the receiving chip's peer port core
    // (ready_x, ready_y, ctr_addr); every packet that can carry an inc adds the number of entries completed since the
    // last inc (in this packet or earlier ones). A count means every earlier entry of this port's stream has landed
    // (packets are delivered in order; the inc is flushed after the packet's writes). Packets fill the 7-tile packet
    // grid across entry boundaries: up to 4 write chunks without an inc, up to 2 with one (the fused scatter header);
    // a packet with 3-4 chunks defers its completions to the next packet's inc. Only staged pages are merged (the
    // sender never holds a completed entry waiting for the next one).
    {
        const uint64_t ctr_noc = get_noc_addr(ready_x, ready_y, ctr_addr);
        uint32_t e = 0, done = 0, pos = 0, pend_inc = 0;
        MaybeDeviceZoneScope("send");
        while (e < num_entries) {
            if (hk == nhdr) {
                flush_pop();
            }
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[hk];
            const uint32_t room = pkt_tiles - (pos % pkt_tiles);
            uint32_t x, y, doff, tiles;
            entry(e, x, y, doff, tiles);
            uint64_t addrs[NOC_SCATTER_WRITE_MAX_CHUNKS];
            uint16_t sizes[NOC_SCATTER_WRITE_MAX_CHUNKS];
            uint32_t nch = 1;
            const uint32_t c0 = (tiles - done) < room ? (tiles - done) : room;
            addrs[0] = get_noc_addr(x, y, recv_addr + doff + done * page_bytes);
            sizes[0] = static_cast<uint16_t>(c0 * page_bytes);
            {
                MRS_T0();
                cb_wait_front(cb_stage, pending + c0);
                MRS_ACC(t_stage);
            }
            uint32_t n = c0;
            uint32_t completed = 0;
            uint32_t ne = e, ndone = done + c0;  // where the next packet starts
            if (ndone == tiles) {
                completed = 1;
                ne = e + 1;
                ndone = 0;
                // merge the following entries while they are staged, the packet has room and chunks remain
                while (n < room && nch < NOC_SCATTER_WRITE_MAX_CHUNKS && ne < num_entries) {
                    uint32_t x1, y1, doff1, tiles1;
                    entry(ne, x1, y1, doff1, tiles1);
                    const uint32_t t = tiles1 < (room - n) ? tiles1 : (room - n);
                    if (!cb_pages_available_at_front(cb_stage, pending + n + t)) {
                        break;
                    }
                    addrs[nch] = get_noc_addr(x1, y1, recv_addr + doff1);
                    sizes[nch] = static_cast<uint16_t>(t * page_bytes);
                    ++nch;
                    n += t;
                    if (t == tiles1) {
                        ++completed;
                        ++ne;
                    } else {
                        ndone = t;
                        break;
                    }
                }
            }
            const uint32_t inc = pend_inc + completed;
            if (inc > 0 && nch == 1) {
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{addrs[0], ctr_noc, inc, true}, n * page_bytes);
                pend_inc = 0;
            } else if (inc > 0 && nch == 2) {
                hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                    NocUnicastScatterAtomicIncFusedCommandHeader(
                        {addrs[0], addrs[1]}, ctr_noc, {sizes[0]}, static_cast<uint16_t>(inc), true),
                    n * page_bytes);
                pend_inc = 0;
            } else if (nch == 1) {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{addrs[0]}, n * page_bytes);
                pend_inc = inc;
            } else {
                hdr->to_noc_unicast_scatter_write(
                    NocUnicastScatterCommandHeader(addrs, sizes, static_cast<uint8_t>(nch)), n * page_bytes);
                pend_inc = inc;
            }
            send(hdr, ring_base + pos * page_bytes, n);
            pos += n;
            if (pos == ring_tiles) {
                pos = 0;
            }
            e = ne;
            done = ndone;
        }
        flush_pop();
        if (pend_inc > 0) {
            // the last packets carried 3-4 chunks: signal their completions with a header-only inc
            hdrs[0]->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{ctr_noc, pend_inc, true});
            conn.wait_for_empty_write_slot();
#if !defined(MRS_ABL_NOFABRIC)
            conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
#endif
        }
    }
    flush_pop();
    conn.close();
#if defined(MRS_ZONES)
    DeviceTimestampedData("snd-stage-wait", t_stage);
    DeviceTimestampedData("snd-slot-wait", t_slot);
    DeviceTimestampedData("snd-flush", t_flush);
#endif
}
