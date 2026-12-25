// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — port sender (RISCV_0 / NoC1), one per (direction, link). Adapted from the fabric_all_gather
// example's port sender (one fabric connection, a ring of pre-routed one-hop headers, fused write + increment of the
// peer port's arrival counter every inc_every-th chunk and at each entry's end, ready fence between calls).
//
//   fence  : tell the peer port that writes into this chip that it may (ready), wait for my own peer's ready;
//   stats  : (link 0 only) once the hub has every worker's partials, copy S[p] from the hub into my landing slot p
//            (the same scratch address on every core of every chip) and send it to the peer's landing slot p; then
//            for every stats block arriving from upstream (entry i, in order): relay it on if my schedule does,
//            forward it to the hub's S[q] and increment the hub. fp32 bytes end to end;
//   data   : the chunks the port reader stages: own normalized slice, then relays, into the same output pages of the
//            peer;
//   drain  : wait for everything I expect from upstream, re-arm the counters by what was consumed (trace-safe).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "all_gather_rms_norm_chunk_walk.hpp"

using namespace tt::tt_fabric;

namespace {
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
}  // namespace

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t run_pages = get_compile_time_arg_val(2);
    constexpr uint32_t num_banks = get_compile_time_arg_val(3);
    constexpr uint32_t group = get_compile_time_arg_val(4);        // chunks per flush; the CB holds 2 x group chunks
    constexpr uint32_t inc_every = get_compile_time_arg_val(5);    // fused write + increment once per this many chunks
    constexpr uint32_t has_stats = get_compile_time_arg_val(6);    // link-0 port: carries the stats exchange
    constexpr uint32_t stats_block = get_compile_time_arg_val(7);  // bytes of one chip's partials (Mt * NG * 128)
    constexpr uint32_t payload = get_compile_time_arg_val(8);      // fabric max payload
    constexpr uint32_t sem_own_stats = get_compile_time_arg_val(9);
    constexpr uint32_t sem_remote_stats = get_compile_time_arg_val(10);  // on the hub
    constexpr uint32_t sem_gathered = get_compile_time_arg_val(11);      // on the hub (re-tile pass only)
    constexpr uint32_t has_retile = get_compile_time_arg_val(12);
    constexpr auto out_args = TensorAccessorArgs<13>();
    constexpr uint32_t chunk_bytes = run_pages * page_bytes;
    constexpr uint32_t num_headers = group;

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rows = get_arg_val<uint32_t>(a++);
    const uint32_t GWt = get_arg_val<uint32_t>(a++);
    const uint32_t Wt = get_arg_val<uint32_t>(a++);
    const uint32_t link = get_arg_val<uint32_t>(a++);
    const uint32_t num_links = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr =
        get_arg_val<uint32_t>(a++);                          // my data counter; the peer port's is at the same address
    const uint32_t expect_in = get_arg_val<uint32_t>(a++);   // data increments I receive from upstream
    const uint32_t total = get_arg_val<uint32_t>(a++);       // data chunks I send (host-counted)
    const uint32_t full = get_arg_val<uint32_t>(a++);        // chunks of one slice for this port
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);  // my ready counter; the peer's is at the same address
    const uint32_t send_ready = get_arg_val<uint32_t>(a++);  // 1 = tell the peer port that sends to me I've started
    const uint32_t ready_x = get_arg_val<uint32_t>(a++);
    const uint32_t ready_y = get_arg_val<uint32_t>(a++);
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);  // downstream port core (NoC coords)
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    // stats (used when has_stats)
    const uint32_t landing = get_arg_val<uint32_t>(a++);             // stats scratch base (same address everywhere)
    const uint32_t stats_arrival_addr = get_arg_val<uint32_t>(a++);  // my stats counter (global semaphore)
    const uint32_t hub_x = get_arg_val<uint32_t>(a++);
    const uint32_t hub_y = get_arg_val<uint32_t>(a++);
    const uint32_t my_pos = get_arg_val<uint32_t>(a++);
    const uint32_t n_up = get_arg_val<uint32_t>(a++);  // stats blocks arriving from upstream, in order
    const uint32_t up_idx = a;
    a += n_up;
    const uint32_t num_entries = get_arg_val<uint32_t>(a++);  // 0 = nothing to send; entries: slice index
    const uint32_t entries_idx = a;
    a += num_entries;
    const auto out = TensorAccessor(out_args, out_addr, page_bytes);

    volatile tt_l1_ptr uint32_t* stats_arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stats_arrival_addr);
    const uint64_t hub_remote_sem = get_noc_addr(hub_x, hub_y, get_semaphore(sem_remote_stats));
    // Forward a landed stats block to the hub (write, then increment: the hub multicasts S once all have landed).
    auto forward_to_hub = [&](uint32_t q) {
        const uint32_t slot = landing + q * stats_block;
        noc_async_write(slot, get_noc_addr(hub_x, hub_y, slot), stats_block);
        noc_async_write_barrier();
        noc_semaphore_inc(hub_remote_sem, 1);
    };

    if (num_entries > 0 || send_ready) {
        auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
        for (uint32_t h = 0; h < num_headers; ++h) {
            hdrs[h] = PacketHeaderPool::allocate_header();
            route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
        }
        conn.open();
        {
            MaybeDeviceZoneScope("AGR-PS-FENCE");
            // Fence between calls: this program running here means every earlier command on this chip is done; the
            // peer may now write into my output and my stats landing. Then send nothing until the peer said the same.
            if (send_ready) {
                hdrs[0]->to_noc_unicast_atomic_inc(
                    NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
                conn.wait_for_empty_write_slot();
                conn.send_payload_flush_blocking_from_address(
                    reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
            }
            if (num_entries > 0) {
                volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
                noc_semaphore_wait_min(ready, 1);
                noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
                noc_async_atomic_barrier();
            }
        }

        const uint64_t peer_stats_arrival = get_noc_addr(peer_x, peer_y, stats_arrival_addr);
        // One stats block from my landing slot q to the peer's landing slot q; the last packet increments the peer's
        // stats counter (one increment per block).
        auto send_stats_block = [&](uint32_t q) {
            const uint32_t slot = landing + q * stats_block;
            for (uint32_t off = 0; off < stats_block; off += payload) {
                const uint32_t n = (stats_block - off) < payload ? (stats_block - off) : payload;
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[0];
                const uint64_t dst = get_noc_addr(peer_x, peer_y, slot + off);
                if (off + n == stats_block) {
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst, peer_stats_arrival, 1, true}, n);
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, n);
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(slot + off, n, reinterpret_cast<uint32_t>(hdr));
                noc_async_writes_flushed();  // header 0 and the source left L1 before reuse
            }
        };

        if constexpr (has_stats) {
            MaybeDeviceZoneScope("AGR-PS-STATS");
            if (num_entries > 0) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_own_stats)), 1);
                const uint32_t slot = landing + my_pos * stats_block;
                noc_async_read(get_noc_addr(hub_x, hub_y, slot), slot, stats_block);
                noc_async_read_barrier();
                send_stats_block(my_pos);
            }
            for (uint32_t i = 0; i < n_up; ++i) {
                const uint32_t q = get_arg_val<uint32_t>(up_idx + i);
                noc_semaphore_wait_min(stats_arrived, i + 1);
                if (i + 1 < num_entries) {
                    send_stats_block(q);  // relay on (my entry i + 1 is upstream's entry i)
                }
                forward_to_hub(q);
            }
        }

        {
            MaybeDeviceZoneScope("AGR-PS-DATA");
            const uint64_t arrival_noc = get_noc_addr(peer_x, peer_y, arrival_addr);
            uint32_t chunks_left = total;
            uint32_t sent = 0;
            uint32_t h = 0, unflushed = 0;
            for (uint32_t k = 0; k < num_entries; ++k) {
                const uint32_t slice = get_arg_val<uint32_t>(entries_idx + k);
                uint32_t entry_sent = 0;
                for_each_chunk(
                    rows,
                    GWt,
                    Wt,
                    slice,
                    num_banks,
                    run_pages,
                    link,
                    num_links,
                    [&](uint32_t page, uint32_t n, uint32_t) {
                        cb_wait_front(cb, run_pages * (unflushed + 1));
                        const uint32_t src = get_read_ptr(cb) + unflushed * chunk_bytes;
                        const uint32_t bytes = n * page_bytes;
                        const uint64_t dst = out.get_noc_addr(page, 0, 0);
                        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
                        h = (h + 1 == num_headers) ? 0 : h + 1;
                        ++entry_sent;
                        if ((++sent % inc_every) == 0 || entry_sent == full) {
                            hdr->to_noc_fused_unicast_write_atomic_inc(
                                NocUnicastAtomicIncFusedCommandHeader{dst, arrival_noc, 1, true}, bytes);
                        } else {
                            hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                        }
                        conn.wait_for_empty_write_slot();
                        conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
                        --chunks_left;
                        if (++unflushed == group || chunks_left == 0) {
                            noc_async_writes_flushed();
                            cb_pop_front(cb, run_pages * unflushed);
                            unflushed = 0;
                        }
                    });
            }
        }
        conn.close();
    } else if constexpr (has_stats) {
        // Receive-only port (line end): forward what arrives.
        MaybeDeviceZoneScope("AGR-PS-STATS");
        for (uint32_t i = 0; i < n_up; ++i) {
            noc_semaphore_wait_min(stats_arrived, i + 1);
            forward_to_hub(get_arg_val<uint32_t>(up_idx + i));
        }
    }

    {
        MaybeDeviceZoneScope("AGR-PS-DRAIN");
        if constexpr (has_stats) {
            if (n_up > 0) {
                noc_semaphore_inc(get_noc_addr(stats_arrival_addr), 0u - n_up);
            }
        }
        if (expect_in > 0) {
            volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
            noc_semaphore_wait_min(arrived, expect_in);
            noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - expect_in);
        }
        if constexpr (has_retile) {
            noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(sem_gathered)), 1);  // my arrivals landed
        }
        noc_async_atomic_barrier();
    }
}
