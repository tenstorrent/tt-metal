// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC, NoC1): fence_ready + send_unit (adapted from
// fabric_reduce_scatter's port sender).
//
// fence_ready: tell the peer's opposite port (which writes into this chip) that this chip has started the call, then,
// if this port sends anything, wait for the same word from the downstream chip and consume it.
// send_unit: every packet slot of cb_port_chunks (in the reader's order) is one fabric packet into the downstream
// matmul cores' zone slots (same logical cores, same staging address on every chip). The unit's valid tiles are packed
// into full packets across core boundaries (mrs_pack, the reader's packer, in the unit's (core, handoff group) walk:
// mrs_trim::walk_unit): a packet writes one core's run (unicast write) or two (scatter write), and the packet holding a
// core's last tile (in its last group with a valid row) carries the fused increment of that core's arrival counter as
// its last chunk (one ordered sender per counter: this port), so the downstream thresholds and slot offsets do not
// depend on the groups or the packing. Headers rotate over `group`
// pre-routed headers; flush once per batch, popping in the reader's batch boundaries.
// The fused increment is NOT flushed (Perf 1): a flushed one makes the receiving router wait until every earlier local
// write of its ERISC is acked before it issues the increment, a stall on every core slot (half the packets). Unflushed,
// the order still holds: the router issues the packet's write, then the increment, both on its local-delivery NoC on
// one VC (router_local_delivery.hpp LOCAL_DELIVERY_NOC_VC: "the NoC keeps order within a VC, so a packet's data still
// lands before the increment that announces it"), and a core's data (earlier chunks and this one) and its counter sit
// on the same downstream core, one NoC path. Measured (perf_experiments/transport_batched_inc, kimi_k31_o_proj, Galaxy
// row): fastest chip -4.0 us; two input sets alternating over 600 traced calls bit-exact, while an increment sent
// before its data fails at PCC 0.70. (Batching header-only increments behind one flush measured +21 us: each extra
// packet costs a router slot like a data packet.)
// Chunks: the unit walk repeats once per output chunk and the downstream zone slots are a ring of zone_sets chunks'
// arrivals, so before the first unit of chunk c >= zone_sets this port waits for the downstream's credit "chunk
// c - zone_sets consumed". Symmetrically it forwards, upstream to the peer it sends to, one credit per chunk this
// chip's matmul cores (its link) consumed of that peer's arrivals (they report to the program semaphore `freed`). Every
// wait for a credit or for the port reader's chunks polls the forwarding, and a poll forwards every credit that is
// ready: this port's credits gate the peer's arrivals, which this chip's matmul cores need before they finish the
// sub-blocks this port is waiting for, so a credit held back while blocked could close a cycle between neighbouring
// chips.
// Packing (Perf 2, perf_experiments/transport_rate): the fabric pays per packet slot. On the kimi_k31_o_proj Galaxy
// row a port's stream costs ~0.6 us per 7-tile packet and ~0.52 us per 5-tile one with all four ports running (link
// ~24.6 GB/s per direction), so a 12-tile core as 7 + 5 paid two slots for 1.71 packets of bytes: transport alone
// 28.4 -> 25.0 us per unit (~24 GB/s per port, the bare one-hop stream's rate).
//
// Raw-API note (design "Helpers considered and rejected"): the CCL helper library is unmeasured and routes by 1D hop
// count with a classic step schedule; the measured raw sender of fabric_reduce_scatter is the reference. The fused
// scatter write + atomic increment (2 writes, then the increment) has no helper either.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_trim.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_pack.hpp"

using namespace tt::tt_fabric;
namespace mrs = matmul_reduce_scatter;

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
    namespace ct = mrs::port_ct;
    namespace rt = mrs::port_sender_rt;
    namespace common = mrs::port_sender_common;
    constexpr uint32_t cb_port_chunks = get_compile_time_arg_val(ct::CB_PORT_CHUNKS);
    constexpr uint32_t P = get_compile_time_arg_val(ct::P);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(ct::CHUNK_TILES);
    constexpr uint32_t group = get_compile_time_arg_val(ct::GROUP);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t chunk_bytes = chunk_tiles * tile_bytes;
    constexpr uint32_t num_headers = group;
    constexpr uint32_t slot_bytes = P * tile_bytes;
    constexpr uint32_t num_waves = get_compile_time_arg_val(ct::NUM_WAVES);  // entry e is wave e mod num_waves
    // 1: every unit's last chunk per core carries the arrival increment; 0: only the block's last wave does (its
    // flush covers the earlier waves' chunks to the same core)
    constexpr bool inc_every_wave = get_compile_time_arg_val(ct::INC_EVERY_WAVE) != 0;
    constexpr uint32_t num_chunks = get_compile_time_arg_val(ct::NUM_CHUNKS);
    constexpr uint32_t zone_sets = get_compile_time_arg_val(ct::ZONE_SETS);
    constexpr uint32_t trim_base = ct::COUNT;  // mrs_trim::ct args follow the port args
    constexpr uint32_t core_cols = get_compile_time_arg_val(trim_base + mrs_trim::ct::CORE_COLS);
    static_assert(num_waves == 1, "valid-tile sends assume one wave per entry (the descriptor's num_waves)");

    // downstream zone of this direction: its arrival CB, at the same address on every core and chip
    const uint32_t zone_base = get_write_ptr(get_arg_val<uint32_t>(rt::ZONE_CB));
    const uint32_t arrival_addr = get_arg_val<uint32_t>(rt::ARRIVAL_ADDR);  // global arr_d on the downstream cores
    const uint32_t ready_addr = get_common_arg_val<uint32_t>(common::READY_ADDR);
    const uint32_t send_ready = get_arg_val<uint32_t>(rt::SEND_READY);
    const uint32_t ready_x = get_arg_val<uint32_t>(rt::READY_X);
    const uint32_t ready_y = get_arg_val<uint32_t>(rt::READY_Y);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(rt::DST_MESH_ID));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(rt::DST_CHIP_ID));
    const uint32_t num_cores = get_arg_val<uint32_t>(rt::NUM_CORES);
    const uint32_t num_units = get_arg_val<uint32_t>(rt::NUM_UNITS);
    // global credit counter (same address on every port)
    const uint32_t credit_addr = get_common_arg_val<uint32_t>(common::CREDIT_ADDR);
    const uint32_t wait_credits = get_arg_val<uint32_t>(rt::WAIT_CREDITS);  // credits this port waits for this call
    const uint32_t expect = get_arg_val<uint32_t>(rt::EXPECT);              // `freed` reports per consumed chunk
    const uint32_t fwd_total = get_arg_val<uint32_t>(rt::FWD_TOTAL);        // credits this port forwards this call
    const uint32_t ring_slots = get_arg_val<uint32_t>(rt::RING_SLOTS);      // downstream zone slots of this direction
    // downstream arrivals per chunk, half 0 / 1
    const uint32_t down_per_chunk0 = get_arg_val<uint32_t>(rt::DOWN_PER_CHUNK0);
    const uint32_t down_per_chunk1 = get_arg_val<uint32_t>(rt::DOWN_PER_CHUNK1);
    size_t arg = rt::COUNT;
    const uint32_t wave_tiles_idx = arg;  // per wave: tiles one core sends (<= P), dense at the front of its slot
    const uint32_t cores_idx = arg + num_waves;
    const uint32_t units_idx = cores_idx + num_cores;
    arg = units_idx + num_units;  // fabric connection args follow

    if (num_units == 0 && !send_ready && fwd_total == 0) {
        return;
    }
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* credit_hdr = nullptr;
    if (fwd_total > 0) {
        credit_hdr = PacketHeaderPool::allocate_header();
        route_one_hop(credit_hdr, dst_chip_id, dst_mesh_id);
    }
    conn.open();

    // chunk credits (see header): forward one per chunk of the peer's arrivals my matmul cores consumed
    volatile tt_l1_ptr uint32_t* freed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(mrs::sem::FREED));
    volatile tt_l1_ptr uint32_t* credits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_addr);
    uint32_t forwarded = 0;
    auto forward_poll = [&]() {
        if (forwarded >= fwd_total) {
            return;
        }
        invalidate_l1_cache();
        while (forwarded < fwd_total && *freed >= (forwarded + 1) * expect) {
            credit_hdr->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, credit_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(credit_hdr), sizeof(PACKET_HEADER_TYPE));
            ++forwarded;
        }
    };

    // fence_ready
    {
    MaybeDeviceZoneScope("PS-FENCE");  // tell the peer this chip started; wait for the downstream's ready
    if (send_ready) {
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
    }
    if (num_units > 0) {
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }
    }

    // send_unit, mirroring the reader's walk and batch boundaries
    uint32_t rpos = 0, u = 0, lim = group, h = 0;
    auto pop_batch = [&]() {
        noc_async_writes_flushed();  // sources + headers of the in-flight packets have left L1
        cb_pop_front(cb_port_chunks, u * chunk_tiles);
        rpos += u;
        u = 0;
        lim = group - rpos % group;
    };
    {
    MaybeDeviceZoneScope("PS-SEND");  // every unit's packets (waits on the port reader's batches inside)
    for (uint32_t ug = 0; ug < num_chunks * num_units; ++ug) {
        const uint32_t un = ug % num_units;
        const uint32_t chunk = ug / num_units;
#ifdef MRS_FINE_ZONES  // per-unit transport zones for a breakdown run (off: the harness marker budget)
        DeviceZoneScopedN("PS-UNIT");
#endif
        if (un == 0 && chunk >= zone_sets) {
            invalidate_l1_cache();
            while (*credits < chunk - zone_sets + 1) {  // the downstream consumed chunk - zone_sets
                forward_poll();
                invalidate_l1_cache();
            }
        }
        forward_poll();
        const uint32_t unit = get_arg_val<uint32_t>(units_idx + un);
        const uint32_t half_mask = (unit >> 8) & 0x3;
        const uint32_t slot0 = (unit >> 16) & 0xFF;
        const uint32_t slot1 = (unit >> 24) & 0xFF;
        const uint32_t first_half = (unit >> 10) & 0x1;
        const bool carries_inc = inc_every_wave || (unit & 0xFF) % num_waves == num_waves - 1;
        // the unit's valid tiles in full packets across core boundaries (mrs_pack, the reader's packer): a packet
        // writes one or two cores' runs and carries the arrival increment of the core whose last tile it holds
        mrs_pack::UnitPacker<trim_base, core_cols> packer(cores_idx, num_cores, half_mask, first_half, chunk,
                                                          chunk_tiles);
        mrs_pack::Packet pkt;
        while (packer.next(pkt)) {
            while (!cb_pages_available_at_front(cb_port_chunks, chunk_tiles * (u + 1))) {
                forward_poll();
            }
            const uint32_t src = get_read_ptr(cb_port_chunks) + u * chunk_bytes;
            uint64_t dst[2];
            uint64_t ctr = 0;
            for (uint32_t q = 0; q < pkt.count; ++q) {
                const uint32_t cw = pkt.c[q].cw;
                const uint32_t hf = (cw >> 16) & 0xF;
                const uint32_t x = cw & 0xFF, y = (cw >> 8) & 0xFF;
                // the downstream core's arrival ordinal (its half, this direction) on the zone ring
                const uint32_t ordinal = chunk * (hf ? down_per_chunk1 : down_per_chunk0) + (hf ? slot1 : slot0);
                const uint32_t dst_base = zone_base + (ordinal % ring_slots) * slot_bytes;
                dst[q] = get_noc_addr(x, y, dst_base + pkt.c[q].off * tile_bytes);
                if (pkt.inc == static_cast<int32_t>(q)) {
                    ctr = get_noc_addr(x, y, arrival_addr);
                }
            }
            const uint32_t bytes = pkt.tiles * tile_bytes;
            const bool inc = carries_inc && pkt.inc >= 0;
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
            h = (h + 1 == num_headers) ? 0 : h + 1;
            // the increment is NOT flushed (see header): it rides after the packet's writes, on the router's one
            // local-delivery VC, to the core that received every earlier chunk of that core's data
            if (pkt.count == 1) {
                if (inc) {
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst[0], ctr, 1, false /* unflushed: header */}, bytes);
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst[0]}, bytes);
                }
            } else {
                const uint16_t bytes0 = static_cast<uint16_t>(pkt.c[0].n * tile_bytes);
                if (inc) {
                    hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                        NocUnicastScatterAtomicIncFusedCommandHeader({dst[0], dst[1]}, ctr, {bytes0}, 1, false),
                        bytes);
                } else {
                    hdr->to_noc_unicast_scatter_write(NocUnicastScatterCommandHeader({dst[0], dst[1]}, {bytes0}), bytes);
                }
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
            if (++u == lim) {
                pop_batch();
            }
        }
        if (u > 0) {
            pop_batch();  // end of unit (the reader flushed there too)
        }
    }
    }
    MaybeDeviceZoneScope("PS-CLOSE");
    while (forwarded < fwd_total) {
        forward_poll();
    }
    conn.close();
    if (wait_credits > 0) {  // re-arm: every credit of this call has landed (the last chunk's was waited for)
        noc_semaphore_wait_min(credits, wait_credits);
        noc_semaphore_inc(get_noc_addr(credit_addr), 0u - wait_credits);
        noc_async_atomic_barrier();
    }
}
