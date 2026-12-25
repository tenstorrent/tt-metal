// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/debug/assert.h"
#include "api/debug/dprint.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"
#include "ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"

// FABRIC_2D vs 1D dispatch is handled portably via ccl_routing_utils::fabric_set_line_unicast_route
// (templated on packet-header type). Under 1D the helper consumes route_info.distance_in_hops,
// under 2D it consumes route_info.dst_chip_id + dst_mesh_id. The 2D fabric_route (EDM index)
// still has to be recomputed from dest_mesh_ids/dest_chip_ids — see note in writer_sender_dispatch.cpp.

#define ENABLE_COMBINE_DEBUG 0
#if ENABLE_COMBINE_DEBUG
#define DPRINT_COMBINE(...) DPRINT(__VA_ARGS__)
#else
#define DPRINT_COMBINE(...)
#endif

constexpr uint32_t ROUTE_INFO_SENTINEL = 0xFFFFFFFF;

void kernel_main() {
    using namespace ttnn::operations::ccl::common;

    // ===== Compile Time Args =====
    // CB IDs (indices 0-4)
    constexpr uint32_t cb_dispatched_buffer_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dispatched_metadata_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_experts_tok_counter_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_route_info_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_packet_header_id = get_compile_time_arg_val(4);

    // Page counts (indices 5-8)
    constexpr uint32_t dispatched_buffer_pages = get_compile_time_arg_val(5);
    constexpr uint32_t dispatched_metadata_pages = get_compile_time_arg_val(6);
    constexpr uint32_t experts_tok_counter_pages = get_compile_time_arg_val(7);
    constexpr uint32_t output_pages = get_compile_time_arg_val(8);

    // Page sizes (indices 9-12)
    constexpr uint32_t dispatched_buffer_page_size = get_compile_time_arg_val(9);
    constexpr uint32_t dispatched_metadata_page_size = get_compile_time_arg_val(10);
    constexpr uint32_t experts_tok_counter_page_size = get_compile_time_arg_val(11);
    constexpr uint32_t output_page_size = get_compile_time_arg_val(12);

    // Operation parameters (indices 13-16)
    constexpr uint32_t num_chips = get_compile_time_arg_val(13);
    constexpr uint32_t experts_per_chip = get_compile_time_arg_val(14);
    constexpr uint32_t num_experts_per_tok = get_compile_time_arg_val(15);
    constexpr uint32_t seq_len_per_chip = get_compile_time_arg_val(16);

    // Hidden dimension (index 17)
    constexpr uint32_t hidden_size = get_compile_time_arg_val(17);

    // Aligned page sizes (indices 18-21)
    constexpr uint32_t aligned_dispatched_buffer_page_size = get_compile_time_arg_val(18);
    constexpr uint32_t aligned_dispatched_metadata_page_size = get_compile_time_arg_val(19);
    constexpr uint32_t aligned_experts_tok_counter_page_size = get_compile_time_arg_val(20);
    constexpr uint32_t aligned_output_page_size = get_compile_time_arg_val(21);

    // Mesh information (indices 22-26)
    constexpr uint32_t src_mesh_id = get_compile_time_arg_val(22);
    constexpr uint32_t src_chip_id = get_compile_time_arg_val(23);
    constexpr uint32_t mesh_rows = get_compile_time_arg_val(24);
    constexpr uint32_t mesh_cols = get_compile_time_arg_val(25);
    constexpr uint32_t linearized_mesh_coord = get_compile_time_arg_val(26);

    // Fabric configuration (indices 27-30)
    constexpr uint32_t fabric_max_packet_size = get_compile_time_arg_val(27);
    constexpr uint32_t l1_alignment = get_compile_time_arg_val(28);
    constexpr uint32_t num_links = get_compile_time_arg_val(29);
    [[maybe_unused]] constexpr tt::tt_fabric::Topology topology =
        (tt::tt_fabric::Topology)get_compile_time_arg_val(30);  // used by the FABRIC_1D #else handshake

    // Batch configuration (index 31)
    constexpr uint32_t read_batch_size = get_compile_time_arg_val(31);
    // Number of dispatch groups (index 32)
    constexpr uint32_t num_dispatch_groups = get_compile_time_arg_val(32);

    // Expert region offsets tensor metadata (indices 33-36)
    constexpr uint32_t cb_expert_region_offsets_id = get_compile_time_arg_val(33);
    constexpr uint32_t expert_region_offsets_pages = get_compile_time_arg_val(34);
    constexpr uint32_t expert_region_offsets_page_size = get_compile_time_arg_val(35);
    constexpr uint32_t aligned_expert_region_offsets_page_size = get_compile_time_arg_val(36);

    // Index 37 (max_dispatch_buffer_token_size) is consumed by reader_combine only;
    // writer_combine skips over it and continues with TensorAccessorArgs at index 38.

    // TensorAccessorArgs for all 5 tensors (starting at index 38)
    constexpr auto dispatched_buffer_args = TensorAccessorArgs<38>();
    constexpr auto dispatched_metadata_args =
        TensorAccessorArgs<dispatched_buffer_args.next_compile_time_args_offset()>();
    constexpr auto experts_tok_counter_args =
        TensorAccessorArgs<dispatched_metadata_args.next_compile_time_args_offset()>();
    constexpr auto output_args = TensorAccessorArgs<experts_tok_counter_args.next_compile_time_args_offset()>();

    // ===== Runtime Args =====
    size_t rt_args_idx = 0;
    uint32_t dispatched_buffer_addr = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t dispatched_metadata_addr = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t experts_tok_counter_addr = get_arg_val<uint32_t>(rt_args_idx++);
    rt_args_idx++;  // expert_region_offsets_addr — consumed by reader only
    uint32_t output_addr = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t output_init_complete_semaphore_id = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t init_semaphore_address = get_arg_val<uint32_t>(rt_args_idx++);
    // Separate semaphore for the exit handshake. Reusing init_semaphore_address
    // for both phases is racy
    uint32_t exit_semaphore_address = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t output_init_barrier_semaphore_id = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t num_cores = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t expert_start_idx = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t expert_end_idx = get_arg_val<uint32_t>(rt_args_idx++);

    uint32_t output_init_barrier_l1_offset = get_semaphore(output_init_barrier_semaphore_id);

    // Read NOC coordinates for all cores (for inter-core barrier signaling).
    // num_cores = effective_num_links = min(num_links, 4).
    constexpr uint32_t MAX_WORKER_CORES = 4;
    ASSERT(num_cores <= MAX_WORKER_CORES);
#if INIT_ZEROS
    uint64_t all_core_barrier_noc_addrs[MAX_WORKER_CORES];
#endif
    for (uint32_t c = 0; c < num_cores; c++) {
#if INIT_ZEROS
        uint32_t noc_x = get_arg_val<uint32_t>(rt_args_idx++);
        uint32_t noc_y = get_arg_val<uint32_t>(rt_args_idx++);
        all_core_barrier_noc_addrs[c] = get_noc_addr(noc_x, noc_y, output_init_barrier_l1_offset);
#else
        rt_args_idx += 2;
#endif
    }

#ifdef AXIS
    constexpr ReplicateGroup axis = ReplicateGroup(AXIS);
    constexpr uint32_t combine_devices = axis == ReplicateGroup::COLS ? mesh_rows : mesh_cols;
#else
    constexpr ReplicateGroup axis = ReplicateGroup::NONE;
    constexpr uint32_t combine_devices = num_chips;
#endif

    DPRINT_COMBINE(
        "Combine Writer: experts=[{}, {}) linearized_mesh_coord={}\n",
        expert_start_idx,
        expert_end_idx,
        linearized_mesh_coord);

#if INIT_ZEROS
    // Wait for reader to complete output-zeroing
    Semaphore<> output_init_complete_sem(output_init_complete_semaphore_id);
    output_init_complete_sem.wait(1);
    output_init_complete_sem.set(0);
#endif

#ifdef DEST_CHIP_ID
    constexpr uint32_t total_mesh_devices = mesh_rows * mesh_cols;
    constexpr uint8_t dest_chip_ids[total_mesh_devices] = DEST_CHIP_ID;
    constexpr uint8_t dest_mesh_ids[total_mesh_devices] = DEST_MESH_ID;

    uint32_t packet_header_buffer_address = get_read_ptr(cb_packet_header_id);
    auto* unicast_packet_header = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(packet_header_buffer_address);

#ifdef FABRIC_2D
    // Portable FABRIC_2D connections: one RoutingPlaneConnectionManager slot per physical first-hop
    // direction needed by the combine group, opened on its correct routing plane by the host.
    // Required for multi-hop forwarding along the combine axis; the legacy fixed-link
    // array connection only forwards a single hop (deadlocks on e.g. the 4-device column of a 4x2
    // mesh). FABRIC_1D keeps the legacy array + per-target unicast handshake in the #else branch.
    static_assert(axis != ReplicateGroup::NONE, "FABRIC_2D combine requires a concrete cluster_axis");
#ifdef SENDERS_PER_DIRECTION
    // ONE connection (none at a line end): one routing plane, toward the peers on this sender's side of the
    // line. The init / exit handshakes go on it to the mirror sender (same plane, other side) of each of those
    // peers, which handshakes back on its own single connection to this core: this core sends and expects one
    // handshake per peer on its side.
    const uint32_t mirror_noc_x = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t mirror_noc_y = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t handshakes_sent = 0;
#endif
    uint32_t num_connections = get_arg_val<uint32_t>(rt_args_idx++);
    auto fabric_connections = tt::tt_fabric::RoutingPlaneConnectionManager::build_from_args<
        tt::tt_fabric::RoutingPlaneConnectionManager::BUILD_AND_OPEN_CONNECTION>(rt_args_idx, num_connections);

    // dir_to_slot maps a fabric routing direction -> the connection slot opened in that direction.
    // DIR_TO_SLOT_EMPTY (> MaxConnections, so never a valid slot index) marks "no connection opened in
    // this direction"; it must never be used as a slot index at send time.
    constexpr uint8_t DIR_TO_SLOT_EMPTY = 0xFF;
    uint8_t dir_to_slot[eth_chan_directions::COUNT];
    for (uint32_t d = 0; d < static_cast<uint32_t>(eth_chan_directions::COUNT); ++d) {
        dir_to_slot[d] = DIR_TO_SLOT_EMPTY;
    }
    for (uint32_t i = 0; i < num_connections; ++i) {
        dir_to_slot[fabric_connections.get_tag(i)] = static_cast<uint8_t>(i);
    }

    // A logical combine axis can turn through the physical Fabric2D graph. Explicit per-peer unicasts
    // preserve that route, unlike a multi-hop multicast range that assumes a straight physical axis.
    constexpr uint32_t combine_group_begin = axis == ReplicateGroup::COLS
                                                 ? linearized_mesh_coord % mesh_cols
                                                 : (linearized_mesh_coord / mesh_cols) * mesh_cols;
    constexpr uint32_t combine_group_stride = axis == ReplicateGroup::COLS ? mesh_cols : 1;
    auto combine_2d_unicast_handshake = [&](uint64_t sem_addr, bool flush) {
        for (uint32_t peer = 0; peer < combine_devices; ++peer) {
            const uint32_t dst_chip_index = combine_group_begin + peer * combine_group_stride;
            if (dst_chip_index == linearized_mesh_coord) {
                continue;
            }

            ccl_routing_utils::line_unicast_route_info_t route_info{};
            route_info.dst_chip_id = dest_chip_ids[dst_chip_index];
            route_info.dst_mesh_id = dest_mesh_ids[dst_chip_index];
            const uint32_t fabric_route =
                static_cast<uint32_t>(get_next_hop_router_direction(route_info.dst_mesh_id, route_info.dst_chip_id));
            ASSERT(fabric_route < static_cast<uint32_t>(eth_chan_directions::COUNT));
            if (fabric_route >= static_cast<uint32_t>(eth_chan_directions::COUNT)) {
                return;
            }
            const uint8_t connection_slot = dir_to_slot[fabric_route];
#ifdef SENDERS_PER_DIRECTION
            if (connection_slot == DIR_TO_SLOT_EMPTY) {
                continue;  // a peer on the other side: the other sender of this plane handshakes with it
            }
            handshakes_sent++;
#endif
            ASSERT(connection_slot != DIR_TO_SLOT_EMPTY);
            if (connection_slot == DIR_TO_SLOT_EMPTY) {
                return;
            }

            ccl_routing_utils::fabric_set_line_unicast_route(
                pkt_hdr_for_route_helper(unicast_packet_header), route_info);
            unicast_packet_header->to_noc_unicast_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem_addr, 1, flush});
            auto& sender = fabric_connections.get(connection_slot).sender;
            sender.wait_for_empty_write_slot();
            sender.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(unicast_packet_header), sizeof(PACKET_HEADER_TYPE));
        }
    };
#else
#ifdef SENDERS_PER_DIRECTION
#error "SENDERS_PER_DIRECTION requires FABRIC_2D"
#endif
    constexpr std::array<bool, 4> directions = DIRECTIONS;
    std::array<tt::tt_fabric::WorkerToFabricEdmSender, 4> fabric_connections;
    open_direction_connections_async(directions, fabric_connections, rt_args_idx);
    auto* sem_packet_header =
        reinterpret_cast<volatile PACKET_HEADER_TYPE*>(packet_header_buffer_address + sizeof(PACKET_HEADER_TYPE));
    open_direction_connections_barrier(directions, fabric_connections);
#endif

    // Init semaphore exchange
#ifdef SENDERS_PER_DIRECTION
    const uint64_t init_noc_semaphore_addr = get_noc_addr(mirror_noc_x, mirror_noc_y, init_semaphore_address);
#else
    const uint64_t init_noc_semaphore_addr = get_noc_addr(init_semaphore_address);
#endif
#ifdef FABRIC_2D
    combine_2d_unicast_handshake(init_noc_semaphore_addr, /*flush=*/false);
#else
    send_init_semaphore_to_configured_targets<
        linearized_mesh_coord,
        topology,
        src_chip_id,
        mesh_rows,
        mesh_cols,
        axis,
        total_mesh_devices>(
        fabric_connections, sem_packet_header, dest_chip_ids, dest_mesh_ids, init_noc_semaphore_addr);
#endif

#ifdef SENDERS_PER_DIRECTION
    const uint32_t handshake_count = handshakes_sent;  // == the peers on this side (the exit exchange repeats it)
#else
    constexpr uint32_t handshake_count = combine_devices - 1;
#endif
    volatile tt_l1_ptr uint32_t* init_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(init_semaphore_address);
    noc_semaphore_wait(init_sem_ptr, handshake_count);
    noc_semaphore_set(init_sem_ptr, 0);

    DPRINT_COMBINE("Fabric setup complete\n");
#endif

#if INIT_ZEROS
    // Signal ALL readers that global init exchange is done.
    // Each writer increments every reader's barrier sem so each reader
    // collects num_cores signals before proceeding.
    for (uint32_t c = 0; c < num_cores; c++) {
        noc_semaphore_inc(all_core_barrier_noc_addrs[c], 1);
    }
    noc_async_atomic_barrier();
#endif

    const auto output_addr_gen = TensorAccessor(output_args, output_addr);

    // Pipelined row sends: a row (one c_3 page) is issued to the fabric without waiting for it to leave
    // L1; its page is popped only at the next row's send, after a flush (the row drains from L1 while
    // the next one is prepared), after a poll that finds no next row queued, or when the loop ends.
    // At most one page is held: c_3 has 2 pages, so the reader can always fill the other one.
    bool row_pending = false;
    auto release_pending_row = [&]() {
        if (row_pending) {
#ifdef DEST_CHIP_ID
            noc_async_writes_flushed(tt::tt_fabric::get_fabric_worker_noc());  // payload + header left L1
#endif
            cb_pop_front(cb_route_info_id, 1);
            row_pending = false;
        }
    };

#ifdef DEST_CHIP_ID
    // A row fits one fabric packet (always true for the 3 KB bf16 rows); larger rows keep the original
    // split, flush-blocking send.
    constexpr bool pipeline_rows = aligned_output_page_size <= fabric_max_packet_size;
    // Both packet-header slots of cb_packet_header_id, alternated so the next row's header can be built
    // while the previous row's header may still be in flight. Slot 1 is only used outside this loop
    // otherwise (FABRIC_1D handshakes): flush its init-handshake use before reusing it here.
    volatile PACKET_HEADER_TYPE* row_packet_headers[2] = {
        unicast_packet_header,
        reinterpret_cast<volatile PACKET_HEADER_TYPE*>(packet_header_buffer_address + sizeof(PACKET_HEADER_TYPE))};
    uint32_t row_header_idx = 0;
    noc_async_writes_flushed(tt::tt_fabric::get_fabric_worker_noc());
#endif

    {
        // DeviceZoneScopedN("combine-ethernet-flow");
        //  Sentinel-terminated fabric send loop
        while (true) {
            // With a row pending, the next row is the second page from the front of c_3. If the reader
            // has not pushed it yet, release the pending row first rather than holding it while idle.
            if (row_pending && !cb_pages_available_at_front(cb_route_info_id, 2)) {
                release_pending_row();
            }
            cb_wait_front(cb_route_info_id, row_pending ? 2 : 1);  // cumulative: the held page + the next
            uint32_t cb_base = get_read_ptr(cb_route_info_id);
            if (row_pending) {
                const auto& cb_if = get_local_cb_interface(cb_route_info_id);
                cb_base += cb_if.fifo_page_size;
                if (cb_base >= cb_if.fifo_limit) {
                    cb_base -= cb_if.fifo_size;
                }
            }
            volatile tt_l1_ptr uint32_t* route_info = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base);
            uint32_t route = route_info[0];
            {
                // DeviceZoneScopedN("combine-waiting-for-route-info");
                if (route == ROUTE_INFO_SENTINEL) {
                    release_pending_row();  // FIFO order: the held row's page first, then the sentinel
                    cb_pop_front(cb_route_info_id, 1);
                    break;
                }
            }
            uint32_t distance = route_info[1];
            uint32_t output_page_idx = route_info[2];
            uint32_t output_data_addr = cb_base + l1_alignment;

            DPRINT_COMBINE("Fabric send: route={} distance={} page_idx={}\n", route, distance, output_page_idx);

#ifdef DEST_CHIP_ID
            {
                // DeviceZoneScopedN("FABRIC-send");
                // CB layout (written by reader_combine): [0]=route (1D EDM index), [1]=distance_hops,
                // [2]=page_idx, [3]=dst_chip_index (2D only). Under 2D recompute the EDM direction
                // from the destination since route_info[0] is 1D-style and doesn't match the 2D index.
                ccl_routing_utils::line_unicast_route_info_t pkt_route_info{};
                uint32_t fabric_route;
                if constexpr (
                    std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::HybridMeshPacketHeader> ||
                    std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::UDMHybridMeshPacketHeader>) {
                    const uint32_t dst_chip_device_id = route_info[3];
                    pkt_route_info.dst_chip_id = dest_chip_ids[dst_chip_device_id];
                    pkt_route_info.dst_mesh_id = dest_mesh_ids[dst_chip_device_id];
                    // TODO(#46174): drop the private tt_fabric_api.h dependency once
                    // RoutingPlaneConnectionManager exposes a portable (mesh, chip) -> slot lookup.
                    fabric_route = static_cast<uint32_t>(get_next_hop_router_direction(
                        dest_mesh_ids[dst_chip_device_id], dest_chip_ids[dst_chip_device_id]));
                } else {
                    pkt_route_info.distance_in_hops = static_cast<uint16_t>(distance);
                    fabric_route = route;
                }

#ifdef FABRIC_2D
                ASSERT(dir_to_slot[fabric_route] != DIR_TO_SLOT_EMPTY);  // first-hop direction must have an open slot
                auto& payload_sender = fabric_connections.get(dir_to_slot[fabric_route]).sender;
#else
                auto& payload_sender = fabric_connections[fabric_route];
#endif
                if constexpr (pipeline_rows) {
                    // Same header fields and payload bytes as fabric_send_noc_unicast's single-packet case.
                    volatile PACKET_HEADER_TYPE* row_header = row_packet_headers[row_header_idx];
                    ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_for_route_helper(row_header), pkt_route_info);
                    tt::tt_fabric::linear::to_noc_unicast_write(
                        align(aligned_output_page_size, l1_alignment), row_header, output_page_idx, output_addr_gen, 0);

                    payload_sender.wait_for_empty_write_slot();
                    release_pending_row();  // previous row drained while this one was prepared

                    payload_sender.send_payload_without_header_non_blocking_from_address(
                        output_data_addr, aligned_output_page_size);
                    payload_sender.send_payload_non_blocking_from_address(
                        reinterpret_cast<uint32_t>(row_header), sizeof(PACKET_HEADER_TYPE));
                    row_header_idx ^= 1;
                    row_pending = true;  // page popped at the next send / empty poll / loop end
                } else {
                    release_pending_row();  // never set on this path; keeps the page order trivially FIFO
                    ccl_routing_utils::fabric_set_line_unicast_route(
                        pkt_hdr_for_route_helper(unicast_packet_header), pkt_route_info);
                    fabric_send_noc_unicast<fabric_max_packet_size>(
                        output_addr_gen,
                        payload_sender,
                        unicast_packet_header,
                        output_data_addr,
                        output_page_idx,
                        (int)aligned_output_page_size,
                        l1_alignment);
                    noc_async_writes_flushed();  // Ensure output data departed L1 before freeing CB slot
                }
            }
#endif

            // Pop the route-info CB, which also carries the output payload (merged CB), unless the row
            // was issued pipelined (popped later by release_pending_row once it has left L1).
            if (!row_pending) {
                cb_pop_front(cb_route_info_id, 1);
            }
        }
    }
    release_pending_row();  // defensive: the sentinel path has already released (flushed + popped) it

#ifdef DEST_CHIP_ID
    // Defensive: drain pending local NOC writes before fabric atomic-inc traffic,
    // so the exit-sem signal cannot reach peers ahead of the last data writes.
    noc_async_write_barrier();

    // Exit semaphore exchange on a dedicated semaphore (exit_semaphore_address). The exit-inc must not
    // be observed before our prior fabric writes to that chip have landed, or a peer could see
    // sem-reached-threshold before the data is in DRAM. The two paths enforce this differently:
    //   - FABRIC_2D: the noc_async_write_barrier() above drains local writes, and each 2D unicast
    //     handshake packet is issued with flush=true so the receiver EDM holds the atomic-inc until our
    //     prior fabric writes commit (init uses flush=false: no prior writes to order against).
    //   - FABRIC_1D (#else): send_init_semaphore_to_configured_targets is called with /*flush=*/true so
    //     the receiver EDM holds the atomic-inc until our prior writes commit (the init handshake uses
    //     the default flush=false since it has no prior writes to order against).
    {
#ifdef SENDERS_PER_DIRECTION
        const uint64_t exit_noc_semaphore_addr = get_noc_addr(mirror_noc_x, mirror_noc_y, exit_semaphore_address);
#else
        const uint64_t exit_noc_semaphore_addr = get_noc_addr(exit_semaphore_address);
#endif
#ifdef FABRIC_2D
        combine_2d_unicast_handshake(exit_noc_semaphore_addr, /*flush=*/true);
#else
        send_init_semaphore_to_configured_targets<
            linearized_mesh_coord,
            topology,
            src_chip_id,
            mesh_rows,
            mesh_cols,
            axis,
            total_mesh_devices>(
            fabric_connections,
            sem_packet_header,
            dest_chip_ids,
            dest_mesh_ids,
            exit_noc_semaphore_addr,
            /*flush=*/true);
#endif

        volatile tt_l1_ptr uint32_t* exit_sem_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(exit_semaphore_address);
        noc_semaphore_wait(exit_sem_ptr, handshake_count);
        noc_semaphore_set(exit_sem_ptr, 0);
    }

    // FABRIC_2D's FLUSH_BLOCKING handshake sends drain the source before packet-header reuse, but do
    // not prove arrival in the EDM inbox; FABRIC_1D's per-target helper sends are non-blocking. Keep a
    // full barrier before either connection path closes so every prior write and atomic has arrived.
    noc_async_full_barrier();

#ifdef FABRIC_2D
    fabric_connections.close();
#else
    close_direction_connections(directions, fabric_connections);
#endif
#endif
}
