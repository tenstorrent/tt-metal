// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// line_all_gather MULTICAST port sender (BRISC, NoC1): one per (direction, link) on every chip. EXPERIMENT.
//
// Each port sends only its own chip's shard (its bank subset), as multicast packets the fabric routers drop on every
// chip toward that end of the line (range = hops to the end). Port (d, l) sits on the same logical core on every chip,
// so one NoC address names the same port on every destination chip.
//
// Fence: send one header-only multicast atomic inc toward d to the ready counter of port (opp d, l) on every chip
// toward d (those ports write into me), then wait until all `range` chips toward d have said the same to me.
// Data: one packet per chunk; the last one is a fused write + increment of port (d, l)'s arrival counter on every
// destination chip (in-order on the connection, so it lands after all the data).
// Drain: wait for one increment from every chip upstream in direction d (`expect_in`), then re-arm.
//
// Raw fabric sender (WorkerToFabricEdmSender): no kernel_lib helper covers fabric packets.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "line_all_gather_walk.hpp"

using namespace tt::tt_fabric;

inline void route_mcast(
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id, uint32_t dir, uint32_t range) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
    uint16_t h[4] = {0, 0, 0, 0};  // E, W, N, S (eth_chan_directions order)
    h[dir] = static_cast<uint16_t>(range);
    fabric_set_mcast_route(hdr, chip_id, mesh_id, h[0], h[1], h[2], h[3]);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)dir;
    reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr)->to_chip_multicast(
        MulticastRoutingCommandHeader{1, static_cast<uint8_t>(range)});
#endif
}

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t run_pages = get_compile_time_arg_val(2);
    constexpr uint32_t num_banks = get_compile_time_arg_val(3);
    constexpr uint32_t group = get_compile_time_arg_val(4);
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
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);  // same address on port (d, l) of every chip
    const uint32_t expect_in = get_arg_val<uint32_t>(a++);     // chips upstream in direction d (one inc each)
    const uint32_t total = get_arg_val<uint32_t>(a++);         // chunks I send (my own shard's bank subset)
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t opp_x = get_arg_val<uint32_t>(a++);  // port (opp d, l) core: same NoC coords on every chip
    const uint32_t opp_y = get_arg_val<uint32_t>(a++);
    const uint32_t my_x = get_arg_val<uint32_t>(a++);  // port (d, l) core (me), same on every chip
    const uint32_t my_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t dir = get_arg_val<uint32_t>(a++);    // eth_chan_directions of the connection
    const uint32_t range = get_arg_val<uint32_t>(a++);  // chips toward d (0 = no connection)
    const uint32_t slot_base = get_arg_val<uint32_t>(a++);
    const auto out = TensorAccessor(out_args, out_addr, page_bytes);

    if (range > 0) {
        MaybeDeviceZoneScope("LAG-TX");
        auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
        for (uint32_t h = 0; h < num_headers; ++h) {
            hdrs[h] = PacketHeaderPool::allocate_header();
            route_mcast(hdrs[h], dst_chip_id, dst_mesh_id, dir, range);
        }
        conn.open();
        // Ready: every chip toward d may now write into my output through its port (opp d, l).
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(opp_x, opp_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        {
            MaybeDeviceZoneScope("LAG-TX-READY-WAIT");
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
            noc_semaphore_wait_min(ready, range);
            noc_semaphore_inc(get_noc_addr(ready_addr), 0u - range);
            noc_async_atomic_barrier();
        }
        const uint64_t arrival_noc = get_noc_addr(my_x, my_y, arrival_addr);
        uint32_t chunks_left = total;
        uint32_t h = 0, unflushed = 0;
        for_each_chunk<num_banks>(
            rows,
            row_pages,
            out_row_stride,
            first_bank,
            bank_stride,
            run_pages,
            0,
            [&](uint32_t, uint32_t out_rel, uint32_t n, uint32_t) {
                cb_wait_front(cb, run_pages * (unflushed + 1));
                const uint32_t src = get_read_ptr(cb) + unflushed * chunk_bytes;
                const uint32_t bytes = n * page_bytes;
                const uint64_t dst = out.get_noc_addr(slot_base + out_rel, 0, 0);
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
                h = (h + 1 == num_headers) ? 0 : h + 1;
                if (chunks_left == 1) {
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
        conn.close();
    }

    if (expect_in > 0) {
        MaybeDeviceZoneScope("LAG-DRAIN-WAIT");
        volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
        noc_semaphore_wait_min(arrived, expect_in);
        noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - expect_in);
        noc_async_atomic_barrier();
    }
}
