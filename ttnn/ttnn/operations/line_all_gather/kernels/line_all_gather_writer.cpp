// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// line_all_gather port sender (BRISC, NoC1): one per (direction, link) on every chip.
//
// Fence first: tell the peer port that writes into this chip that it may (a `ready`), and wait for the downstream
// peer's ready before writing into its output (each call sends and consumes one ready per port). Then send every
// chunk the reader pushed into the same pages of the downstream neighbour's output, one packet per chunk; every
// inc_every-th packet and each entry's last is a fused write + increment of the downstream port's arrival counter.
// Finally wait for everything upstream sends to me, and re-arm my counter for the next call.
//
// Raw fabric sender (WorkerToFabricEdmSender): no kernel_lib helper covers fabric packets; the route is one hop,
// by destination node on 2D fabrics and by hop count on 1D fabrics.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "line_all_gather_walk.hpp"

using namespace tt::tt_fabric;

inline void route_one_hop(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(1));
#endif
}

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t run_pages = get_compile_time_arg_val(2);
    constexpr uint32_t num_banks = get_compile_time_arg_val(3);
    constexpr uint32_t group = get_compile_time_arg_val(4);      // chunks per flush; the CB holds 2 x group chunks
    constexpr uint32_t inc_every = get_compile_time_arg_val(5);  // fused write+increment once per this many chunks
    constexpr auto out_args = TensorAccessorArgs<6>();
    constexpr uint32_t chunk_bytes = run_pages * page_bytes;
    constexpr uint32_t num_headers = group;

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rows = get_arg_val<uint32_t>(a++);
    const uint32_t row_pages = get_arg_val<uint32_t>(a++);
    const uint32_t out_row_stride = get_arg_val<uint32_t>(a++);
    const uint32_t first_bank = get_arg_val<uint32_t>(a++);
    const uint32_t bank_stride = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr =
        get_arg_val<uint32_t>(a++);                         // my counter; the downstream port's is at the same address
    const uint32_t expect_in = get_arg_val<uint32_t>(a++);  // increments I receive from upstream
    const uint32_t total = get_arg_val<uint32_t>(a++);      // chunks I send
    uint32_t entry_chunks[3];                               // chunks of one entry: whole shard, first half, second half
    entry_chunks[0] = get_arg_val<uint32_t>(a++);
    entry_chunks[1] = get_arg_val<uint32_t>(a++);
    entry_chunks[2] = get_arg_val<uint32_t>(a++);
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);  // my ready counter; the peer's is at the same address
    const uint32_t send_ready = get_arg_val<uint32_t>(a++);  // 1 = tell the peer port that sends to me I've started
    const uint32_t ready_x = get_arg_val<uint32_t>(a++);     // that port core (NoC coords)
    const uint32_t ready_y = get_arg_val<uint32_t>(a++);
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);  // downstream port core (NoC coords)
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t num_entries = get_arg_val<uint32_t>(a++);  // 0 = nothing to send; entries: (slot_base, part)
    const uint32_t entries_idx = a;
    a += 2 * num_entries;
    const uint32_t has_conn = get_arg_val<uint32_t>(a++);  // fabric connection args follow (appended last)
    const auto out = TensorAccessor(out_args, out_addr, page_bytes);

    if (has_conn) {
        MaybeDeviceZoneScope("LAG-TX");
        auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
        for (uint32_t h = 0; h < num_headers; ++h) {
            hdrs[h] = PacketHeaderPool::allocate_header();
            route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
        }
        // Standalone arrival increment after a 3- or 4-run scatter packet (the fused scatter + increment carries
        // exactly 2 writes); sent blocking, so the header is free again on return.
        // Allocated (and routed) only when the walk packs 3+ rows a chunk: the setup is not free on the one-row path.
        volatile tt_l1_ptr PACKET_HEADER_TYPE* inc_hdr = nullptr;
#if defined(LAG_MULTI_ROW)
        if (rows_per_chunk(rows, row_pages, num_banks, run_pages) > 2) {
            inc_hdr = PacketHeaderPool::allocate_header();
            route_one_hop(inc_hdr, dst_chip_id, dst_mesh_id);
        }
#endif
        conn.open();
        // Fence between calls: this program running means everything before it on this chip is done, so the peer may
        // write into my (new) output. Say so, then send nothing until the downstream peer has said the same.
        if (send_ready) {
            hdrs[0]->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        }
        if (num_entries > 0) {
            MaybeDeviceZoneScope("LAG-TX-READY-WAIT");
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
            noc_semaphore_wait_min(ready, 1);
            noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
            noc_async_atomic_barrier();
        }
        const uint64_t arrival_noc = get_noc_addr(peer_x, peer_y, arrival_addr);
        uint32_t chunks_left = total;
        uint32_t sent = 0;
        uint32_t h = 0, unflushed = 0;
        for (uint32_t k = 0; k < num_entries; ++k) {
            const uint32_t slot_base = get_arg_val<uint32_t>(entries_idx + 2 * k);
            const uint32_t part = get_arg_val<uint32_t>(entries_idx + 2 * k + 1);
            const uint32_t entry_total = entry_chunks[part];
            uint32_t entry_sent = 0;
            for_each_chunk<num_banks>(
                rows,
                row_pages,
                out_row_stride,
                first_bank,
                bank_stride,
                run_pages,
                part,
                [&](const auto& chk, uint32_t) {
                    cb_wait_front(cb, run_pages * (unflushed + 1));
                    const uint32_t src = get_read_ptr(cb) + unflushed * chunk_bytes;
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
                    h = (h + 1 == num_headers) ? 0 : h + 1;
                    ++entry_sent;
                    const bool inc = (++sent % inc_every) == 0 || entry_sent == entry_total;
                    bool inc_after = false;
                    uint32_t bytes;
                    if (chk.runs == 1) {
                        bytes = chk.n[0] * page_bytes;
                        const uint64_t dst = out.get_noc_addr(slot_base + chk.out_rel[0], 0, 0);
                        if (inc) {
                            hdr->to_noc_fused_unicast_write_atomic_inc(
                                NocUnicastAtomicIncFusedCommandHeader{dst, arrival_noc, 1, true}, bytes);
                        } else {
                            hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                        }
                    } else {
                        uint64_t dsts[kMaxRuns];
                        uint16_t sizes[kMaxRuns];
                        bytes = 0;
                        for (uint32_t j = 0; j < chk.runs; ++j) {
                            dsts[j] = out.get_noc_addr(slot_base + chk.out_rel[j], 0, 0);
                            sizes[j] = static_cast<uint16_t>(chk.n[j] * page_bytes);
                            bytes += sizes[j];
                        }
                        if (inc && chk.runs == 2) {
                            hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                                NocUnicastScatterAtomicIncFusedCommandHeader{
                                    {dsts[0], dsts[1]}, arrival_noc, {sizes[0]}, 1, true},
                                bytes);
                        } else {
                            hdr->to_noc_unicast_scatter_write(
                                NocUnicastScatterCommandHeader(dsts, sizes, static_cast<uint8_t>(chk.runs)), bytes);
                            inc_after = inc;
                        }
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
                    if (inc_after) {
                        inc_hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{arrival_noc, 1, true});
                        conn.wait_for_empty_write_slot();
                        conn.send_payload_flush_blocking_from_address(
                            reinterpret_cast<uint32_t>(inc_hdr), sizeof(PACKET_HEADER_TYPE));
                    }
                    --chunks_left;
                    if (++unflushed == group || chunks_left == 0) {
                        noc_async_writes_flushed();  // sources + headers of the in-flight chunks have left L1
                        cb_pop_front(cb, run_pages * unflushed);
                        unflushed = 0;
                    }
                });
        }
        conn.close();
    }

    // Everything from upstream has landed (the relays needed part of it already); then re-arm for the next call.
    if (expect_in > 0) {
        MaybeDeviceZoneScope("LAG-DRAIN-WAIT");
        volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
        noc_semaphore_wait_min(arrived, expect_in);
        noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - expect_in);
        noc_async_atomic_barrier();
    }
}
