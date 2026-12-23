// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/global_semaphore.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include "cpp/ttnn/operations/ccl/common/kernels/moe_utils.hpp"
#include "cpp/ttnn/operations/ccl/common/types/fabric_directions.hpp"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "cpp/ttnn/operations/data_movement/common/kernels/common.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "ckernel.h"
#include "all_to_all_tilize_common.hpp"
#include <algorithm>
#include <cstdint>

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////
// This chip's index on the axis, set at kernel start.
uint32_t current_device_id = 0;
constexpr uint32_t num_devices = get_arg(args::num_devices);
constexpr uint32_t concat_dim_size = get_arg(args::concat_dim_size);
constexpr uint32_t inner_dims_size = get_arg(args::inner_dims_size);
constexpr uint32_t has_half_tile = get_arg(args::has_half_tile);
constexpr uint32_t output_page_size = get_arg(args::output_page_size);
constexpr uint32_t semaphore_expected_value = get_arg(args::semaphore_expected_value);
constexpr uint32_t concat_num_tiles = get_arg(args::concat_num_tiles);
constexpr auto topology = static_cast<tt::tt_fabric::Topology>(get_arg(args::topology));
constexpr auto replicate_axis =
    static_cast<ttnn::operations::ccl::common::ReplicateGroup>(get_arg(args::replicate_axis));
// This chip's fabric chip id, set at kernel start.
uint16_t source_chip_id = 0;
constexpr uint16_t source_mesh_id = get_arg(args::source_mesh_id);
constexpr bool is_fabric_2d = get_arg(args::is_fabric_2d);
constexpr uint32_t fabric_direction_mask = get_arg(args::fabric_direction_mask);
constexpr uint32_t max_pages_per_packet = get_arg(args::max_pages_per_packet);
constexpr bool use_multicast_initialization = get_arg(args::use_multicast_initialization);
// Physical fabric slots (eth_chan_directions) toward the +1 / -1 ends of the axis, resolved on the host.
constexpr uint32_t mcast_positive_direction = get_arg(args::mcast_positive_direction);
constexpr uint32_t mcast_negative_direction = get_arg(args::mcast_negative_direction);
// The streams of a direction with several workers share its fabric mux; other streams bind their own connections, or
// none when they send nothing over the fabric.
constexpr const auto* mux_token = fabric_mux::v2::get_token_if_present<"mux">();
constexpr bool stream_uses_mux = mux_token != nullptr;
constexpr uint32_t mux_num_clients = get_arg(args::mux_num_clients);
constexpr uint32_t compile_safe_mux_num_clients = mux_num_clients == 0 ? 1 : mux_num_clients;
constexpr bool has_fabric_connections = fabric_direction_mask != 0;
// Base record: offset, block range/stride, completion, mesh and chip. Fabric2D adds the destination's harvested drain
// coordinate.
constexpr uint32_t target_drain_args = is_fabric_2d ? 2 : 0;
constexpr uint32_t target_runtime_args = 7 + target_drain_args;
constexpr uint32_t target_drain_args_idx = 7;
constexpr auto fabric_directions =
    ttnn::operations::ccl::common::fabric_direction_mask_to_directions(fabric_direction_mask);
using Fabric2DConnections = tt::tt_fabric::RoutingPlaneConnectionManager;
using FabricMuxSender = tt::tt_fabric::FabricMuxV2Sender</*EAGER_STAGING=*/true>;
struct FabricMuxConnection {
    FabricMuxSender sender;
};
using DirectFabricConnections = std::conditional_t<is_fabric_2d, Fabric2DConnections, FabricConnectionManager>;
using FabricConnections = std::conditional_t<stream_uses_mux, FabricMuxConnection, DirectFabricConnections>;
constexpr bool fabric2d_multicast_initialization_is_safe = is_fabric_2d && use_multicast_initialization;

// Multicast range for one physical slot: `range` hops when the packet travels along `slot`, else 0.
FORCE_INLINE uint16_t mcast_range_for(uint32_t slot, uint32_t travel_direction, uint32_t range) {
    return slot == travel_direction ? static_cast<uint16_t>(range) : 0;
}

template <uint32_t travel_direction, typename PacketHeader>
FORCE_INLINE void set_fabric2d_line_mcast_route(volatile PacketHeader* header, uint32_t range) {
    tt::tt_fabric::fabric_set_mcast_route(
        header,
        source_chip_id,
        source_mesh_id,
        mcast_range_for(eth_chan_directions::EAST, travel_direction, range),
        mcast_range_for(eth_chan_directions::WEST, travel_direction, range),
        mcast_range_for(eth_chan_directions::NORTH, travel_direction, range),
        mcast_range_for(eth_chan_directions::SOUTH, travel_direction, range));
}

[[noreturn]] FORCE_INLINE void fail_stop_invalid_fabric_route() {
    // ASSERT gives watcher builds a precise failure signal. The explicit trap and spin remain the production fallback:
    // an invalid route must not inject on an arbitrary egress and corrupt the collective's completion count.
    ASSERT(false);
    asm volatile("ebreak");
    while (true) {
    }
}

inline FabricMuxSender& select_connection(
    FabricMuxConnection& fabric_connection,
    [[maybe_unused]] int device_offset,
    [[maybe_unused]] uint16_t dest_mesh_id,
    [[maybe_unused]] uint16_t dest_chip_id) {
    return fabric_connection.sender;
}

inline tt::tt_fabric::WorkerToFabricEdmSender& select_connection_by_direction(
    Fabric2DConnections& fabric_connections, uint32_t direction) {
    for (uint32_t slot = 0; slot < fabric_connections.active_count(); ++slot) {
        if (fabric_connections.get_tag(slot) == direction) {
            return fabric_connections.get(slot).sender;
        }
    }
    fail_stop_invalid_fabric_route();
}

inline tt::tt_fabric::WorkerToFabricEdmSender& select_connection(
    Fabric2DConnections& fabric_connections,
    [[maybe_unused]] int device_offset,
    uint16_t dest_mesh_id,
    uint16_t dest_chip_id) {
    const uint32_t direction = static_cast<uint32_t>(get_next_hop_router_direction(dest_mesh_id, dest_chip_id));
    return select_connection_by_direction(fabric_connections, direction);
}

inline tt::tt_fabric::WorkerToFabricEdmSender& select_connection(
    FabricConnectionManager& fabric_connections,
    int device_offset,
    [[maybe_unused]] uint16_t dest_mesh_id,
    [[maybe_unused]] uint16_t dest_chip_id) {
    return (device_offset > 0) ? fabric_connections.get_forward_connection()
                               : fabric_connections.get_backward_connection();
}

inline void finish_all_to_all_connections(Fabric2DConnections& fabric_connections) { fabric_connections.open_finish(); }

inline void finish_all_to_all_connections(FabricConnectionManager& fabric_connections) {
    fabric_connections.open_finish();
}

inline void finish_all_to_all_connections(FabricMuxConnection& fabric_connection) {
    fabric_connection.sender.flush</*Blocking=*/true>();
}

inline void close_all_to_all_connections(Fabric2DConnections& fabric_connections) { fabric_connections.close(); }

inline void close_all_to_all_connections(FabricConnectionManager& fabric_connections) { fabric_connections.close(); }

inline void close_all_to_all_connections(FabricMuxConnection& fabric_connection) { fabric_connection.sender.close(); }

inline void send_mux_packet_blocking(
    FabricMuxConnection& fabric_connection, uint32_t packet_header_address, size_t packet_header_size) {
    fabric_connection.sender.wait_for_empty_write_slot();
    fabric_connection.sender.send_payload_flush_non_blocking_from_address(packet_header_address, packet_header_size);
    noc_async_writes_flushed();
}

template <tt::tt_fabric::Topology Topology, typename PacketHeader, typename Targets>
void send_initialization(
    FabricMuxConnection& fabric_connection,
    uint32_t core_id,
    uint32_t link_id,
    uint32_t local_num_devices,
    const Targets& targets,
    uint64_t init_semaphore_noc_addr_in_pkt,
    uint32_t global_init_semaphore_addr,
    volatile PacketHeader* pkt_hdr_sema_forward,
    volatile PacketHeader* pkt_hdr_sema_backward,
    uint32_t packet_header_buffer_addr_sema_forward,
    uint32_t packet_header_buffer_addr_sema_backward) {
    using ttnn::operations::ccl::common::ReplicateGroup;
    static_assert(
        Topology == tt::tt_fabric::Topology::Linear || Topology == tt::tt_fabric::Topology::Ring,
        "Muxed all-to-all supports only Linear or Ring topology");
    static_assert(
        !is_fabric_2d || replicate_axis == ReplicateGroup::COLS || replicate_axis == ReplicateGroup::ROWS,
        "Fabric2D muxed all-to-all requires a concrete cluster axis");

    if (link_id != 0) {
        return;
    }
    if constexpr (
        (Topology == tt::tt_fabric::Topology::Ring || is_fabric_2d) && !fabric2d_multicast_initialization_is_safe) {
        // Ring destinations and folded Fabric2D Linear axes are split across direction-specific mux workers. Have link
        // 0 send one unicast initialization increment for each unique destination owned by this worker. Bank schedules
        // are striped across mux clients; the client owning destination bank 0 is the single initialization owner.
        // Per-target unicast avoids assuming that a logical Linear axis follows one physical mesh row or column.
        for (uint32_t did = 0; did < local_num_devices; ++did) {
            const uint32_t target_idx = did * target_runtime_args;
            const int32_t device_offset = static_cast<int32_t>(targets[target_idx]);
            const uint32_t block_start = targets[target_idx + 1];
            if (device_offset == 0 || block_start != 0) {
                continue;
            }

            const ccl_routing_utils::line_unicast_route_info_t route_info = {
                .dst_mesh_id = static_cast<uint16_t>(targets[target_idx + 5]),
                .dst_chip_id = static_cast<uint16_t>(targets[target_idx + 6])};
            const uint64_t target_init_semaphore_noc_addr = is_fabric_2d
                                                                ? safe_get_noc_addr(
                                                                      targets[target_idx + target_drain_args_idx],
                                                                      targets[target_idx + target_drain_args_idx + 1],
                                                                      global_init_semaphore_addr)
                                                                : init_semaphore_noc_addr_in_pkt;
            auto* packet_header = device_offset > 0 ? pkt_hdr_sema_forward : pkt_hdr_sema_backward;
            const uint32_t packet_header_address =
                device_offset > 0 ? packet_header_buffer_addr_sema_forward : packet_header_buffer_addr_sema_backward;
            ccl_routing_utils::fabric_set_line_unicast_route(packet_header, route_info);
            packet_header->to_noc_unicast_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{target_init_semaphore_noc_addr, 1});
            send_mux_packet_blocking(fabric_connection, packet_header_address, sizeof(PacketHeader));
        }
    } else {
        // A straight, uniformly harvested Fabric2D axis and Fabric1D Linear use one multicast per direction, so only
        // one Mux V2 client owns initialization.
        if (core_id % compile_safe_mux_num_clients != 0) {
            return;
        }
        const uint32_t positive_range = num_devices - current_device_id - 1;
        const uint32_t negative_range = current_device_id;
        constexpr uint32_t positive_direction = is_fabric_2d ? mcast_positive_direction : eth_chan_directions::EAST;
        constexpr uint32_t negative_direction = is_fabric_2d ? mcast_negative_direction : eth_chan_directions::WEST;
        constexpr bool owns_positive_targets = fabric_directions[positive_direction];
        constexpr bool owns_negative_targets = fabric_directions[negative_direction];

        if (positive_range > 0) {
            if (owns_positive_targets) {
                if constexpr (is_fabric_2d) {
                    set_fabric2d_line_mcast_route<positive_direction>(pkt_hdr_sema_forward, positive_range);
                } else {
                    pkt_hdr_sema_forward->to_chip_multicast(
                        tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(positive_range)});
                }
                pkt_hdr_sema_forward->to_noc_unicast_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_semaphore_noc_addr_in_pkt, 1});
                send_mux_packet_blocking(
                    fabric_connection, packet_header_buffer_addr_sema_forward, sizeof(PacketHeader));
            }
        }
        if (negative_range > 0) {
            if (owns_negative_targets) {
                if constexpr (is_fabric_2d) {
                    set_fabric2d_line_mcast_route<negative_direction>(pkt_hdr_sema_backward, negative_range);
                } else {
                    pkt_hdr_sema_backward->to_chip_multicast(
                        tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(negative_range)});
                }
                pkt_hdr_sema_backward->to_noc_unicast_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_semaphore_noc_addr_in_pkt, 1});
                send_mux_packet_blocking(
                    fabric_connection, packet_header_buffer_addr_sema_backward, sizeof(PacketHeader));
            }
        }
    }
}

template <tt::tt_fabric::Topology Topology, typename PacketHeader, typename Targets>
void send_initialization(
    Fabric2DConnections& fabric_connections,
    [[maybe_unused]] uint32_t core_id,
    uint32_t link_id,
    uint32_t local_num_devices,
    const Targets& targets,
    uint64_t init_semaphore_noc_addr_in_pkt,
    uint32_t global_init_semaphore_addr,
    volatile PacketHeader* pkt_hdr_sema_forward,
    volatile PacketHeader* pkt_hdr_sema_backward,
    uint32_t packet_header_buffer_addr_sema_forward,
    uint32_t packet_header_buffer_addr_sema_backward) {
    using ttnn::operations::ccl::common::ReplicateGroup;
    static_assert(
        Topology == tt::tt_fabric::Topology::Linear || Topology == tt::tt_fabric::Topology::Ring,
        "FABRIC_2D all-to-all supports only Linear or Ring topology");
    static_assert(
        replicate_axis == ReplicateGroup::COLS || replicate_axis == ReplicateGroup::ROWS,
        "FABRIC_2D all-to-all requires a concrete cluster axis");

    if (link_id != 0) {
        return;
    }

    if constexpr (fabric2d_multicast_initialization_is_safe) {
        const uint32_t positive_range = num_devices - current_device_id - 1;
        const uint32_t negative_range = current_device_id;
        constexpr uint32_t positive_direction = mcast_positive_direction;
        constexpr uint32_t negative_direction = mcast_negative_direction;

        if constexpr (fabric_directions[positive_direction]) {
            if (positive_range > 0) {
                set_fabric2d_line_mcast_route<positive_direction>(pkt_hdr_sema_forward, positive_range);
                pkt_hdr_sema_forward->to_noc_unicast_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_semaphore_noc_addr_in_pkt, 1});
                auto& connection = select_connection_by_direction(fabric_connections, positive_direction);
                connection.wait_for_empty_write_slot();
                connection.send_payload_flush_blocking_from_address(
                    packet_header_buffer_addr_sema_forward, sizeof(PacketHeader));
            }
        }
        if constexpr (fabric_directions[negative_direction]) {
            if (negative_range > 0) {
                set_fabric2d_line_mcast_route<negative_direction>(pkt_hdr_sema_backward, negative_range);
                pkt_hdr_sema_backward->to_noc_unicast_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_semaphore_noc_addr_in_pkt, 1});
                auto& connection = select_connection_by_direction(fabric_connections, negative_direction);
                connection.wait_for_empty_write_slot();
                connection.send_payload_flush_blocking_from_address(
                    packet_header_buffer_addr_sema_backward, sizeof(PacketHeader));
            }
        }
        return;
    }

    // A logical ring can turn through several physical directions. Send one initialization increment to every unique
    // destination owned by this stream, using the connection selected from the destination's actual first hop. Bank
    // schedules are striped across streams, so the stream owning destination bank 0 is the single initialization owner.
    for (uint32_t did = 0; did < local_num_devices; ++did) {
        const uint32_t target_idx = did * target_runtime_args;
        const int32_t device_offset = static_cast<int32_t>(targets[target_idx]);
        const uint32_t block_start = targets[target_idx + 1];
        if (device_offset == 0 || block_start != 0) {
            continue;
        }

        const ccl_routing_utils::line_unicast_route_info_t route_info = {
            .dst_mesh_id = static_cast<uint16_t>(targets[target_idx + 5]),
            .dst_chip_id = static_cast<uint16_t>(targets[target_idx + 6])};
        const uint64_t target_init_semaphore_noc_addr = safe_get_noc_addr(
            targets[target_idx + target_drain_args_idx],
            targets[target_idx + target_drain_args_idx + 1],
            global_init_semaphore_addr);
        auto* packet_header = device_offset > 0 ? pkt_hdr_sema_forward : pkt_hdr_sema_backward;
        const uint32_t packet_header_address =
            device_offset > 0 ? packet_header_buffer_addr_sema_forward : packet_header_buffer_addr_sema_backward;
        ccl_routing_utils::fabric_set_line_unicast_route(packet_header, route_info);
        packet_header->to_noc_unicast_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{target_init_semaphore_noc_addr, 1});
        auto& connection =
            select_connection(fabric_connections, device_offset, route_info.dst_mesh_id, route_info.dst_chip_id);
        connection.wait_for_empty_write_slot();
        connection.send_payload_flush_blocking_from_address(packet_header_address, sizeof(PacketHeader));
    }
}

template <tt::tt_fabric::Topology Topology, typename PacketHeader, typename Targets>
void send_initialization(
    FabricConnectionManager& fabric_connections,
    [[maybe_unused]] uint32_t core_id,
    uint32_t link_id,
    [[maybe_unused]] uint32_t local_num_devices,
    [[maybe_unused]] const Targets& targets,
    uint64_t init_semaphore_noc_addr_in_pkt,
    [[maybe_unused]] uint32_t global_init_semaphore_addr,
    volatile PacketHeader* pkt_hdr_sema_forward,
    volatile PacketHeader* pkt_hdr_sema_backward,
    uint32_t packet_header_buffer_addr_sema_forward,
    uint32_t packet_header_buffer_addr_sema_backward) {
    static_assert(
        Topology == tt::tt_fabric::Topology::Linear || Topology == tt::tt_fabric::Topology::Ring,
        "all_to_all_async_generic supports only Linear or Ring topology");
    if (link_id != 0) {
        return;
    }

    if constexpr (Topology == tt::tt_fabric::Topology::Linear) {
        if (fabric_connections.has_forward_connection()) {
            pkt_hdr_sema_forward->to_noc_unicast_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_semaphore_noc_addr_in_pkt, 1});
            fabric_connections.get_forward_connection().wait_for_empty_write_slot();
            pkt_hdr_sema_forward->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{
                1, static_cast<uint8_t>(num_devices - current_device_id - 1)});
            fabric_connections.get_forward_connection().send_payload_flush_blocking_from_address(
                packet_header_buffer_addr_sema_forward, sizeof(PacketHeader));
        }
        if (fabric_connections.has_backward_connection()) {
            pkt_hdr_sema_backward->to_noc_unicast_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_semaphore_noc_addr_in_pkt, 1});
            pkt_hdr_sema_backward->to_chip_multicast(
                tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(current_device_id)});
            fabric_connections.get_backward_connection().wait_for_empty_write_slot();
            fabric_connections.get_backward_connection().send_payload_flush_blocking_from_address(
                packet_header_buffer_addr_sema_backward, sizeof(PacketHeader));
        }
    } else {
        if (fabric_connections.has_forward_connection()) {
            pkt_hdr_sema_forward->to_noc_unicast_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_semaphore_noc_addr_in_pkt, 1});
            fabric_connections.get_forward_connection().wait_for_empty_write_slot();
            pkt_hdr_sema_forward->to_chip_multicast(
                tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(num_devices / 2)});
            fabric_connections.get_forward_connection().send_payload_flush_blocking_from_address(
                packet_header_buffer_addr_sema_forward, sizeof(PacketHeader));
        }
        if (fabric_connections.has_backward_connection()) {
            pkt_hdr_sema_backward->to_noc_unicast_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_semaphore_noc_addr_in_pkt, 1});
            fabric_connections.get_backward_connection().wait_for_empty_write_slot();
            pkt_hdr_sema_backward->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{
                1, static_cast<uint8_t>(num_devices - num_devices / 2 - 1)});
            fabric_connections.get_backward_connection().send_payload_flush_blocking_from_address(
                packet_header_buffer_addr_sema_backward, sizeof(PacketHeader));
        }
    }
}

template <typename FabricSender>
void write_data(
    const Noc& noc_obj,
    uint64_t dest_addrs[4],
    uint16_t payload_sizes[4],
    uint32_t parts_count,
    volatile PACKET_HEADER_TYPE* pkt_hdr,
    FabricSender* target_connection,
    size_t l1_read_addr,
    GlobalSemaphore& final_barrier,
    uint32_t drain_core_x,
    uint32_t drain_core_y,
    int device_offset,
    bool last) {
    bool local = device_offset == 0;
    if (local) {
        if (last) {
            final_barrier.up(noc_obj, drain_core_x, drain_core_y);
        }
        for (uint32_t part = 0; part < parts_count; ++part) {
            noc_obj.async_write(
                CoreLocalMem<uint8_t>(l1_read_addr),
                PrecomposedUnicastEndpoint{},
                payload_sizes[part],
                {},
                {.noc_addr = dest_addrs[part]});
            l1_read_addr += payload_sizes[part];
        }
    } else {
        ASSERT(target_connection != nullptr);
        if (last) {
            // TODO: reduce number of packages when atomic fused with scatter will be introduced
            if (parts_count > 1) {
                if (parts_count > 2) {
                    uint32_t scatter_payload = 0;
                    for (uint32_t part = 0; part < parts_count - 1; ++part) {
                        scatter_payload += payload_sizes[part];
                    }
                    pkt_hdr->to_noc_unicast_scatter_write(
                        NocUnicastScatterCommandHeader(dest_addrs, payload_sizes, parts_count - 1), scatter_payload);
                    perform_payload_send(*target_connection, l1_read_addr, scatter_payload, pkt_hdr);
                    l1_read_addr += scatter_payload;
                } else {
                    pkt_hdr->to_noc_unicast_write(NocUnicastCommandHeader({dest_addrs[0]}), payload_sizes[0]);
                    perform_payload_send(*target_connection, l1_read_addr, payload_sizes[0], pkt_hdr);
                    l1_read_addr += payload_sizes[0];
                }
                noc_obj.async_writes_flushed();
            }

            pkt_hdr->to_noc_fused_unicast_write_atomic_inc(
                NocUnicastAtomicIncFusedCommandHeader(
                    {dest_addrs[parts_count - 1],
                     safe_get_noc_addr(drain_core_x, drain_core_y, final_barrier.address()),
                     1,
                     false}),
                payload_sizes[parts_count - 1]);
            perform_payload_send(*target_connection, l1_read_addr, payload_sizes[parts_count - 1], pkt_hdr);
        } else {
            uint32_t scatter_payload = 0;
            for (uint32_t part = 0; part < parts_count; ++part) {
                scatter_payload += payload_sizes[part];
            }
            if (parts_count == 1) {
                pkt_hdr->to_noc_unicast_write(NocUnicastCommandHeader({dest_addrs[0]}), payload_sizes[0]);
            } else {
                pkt_hdr->to_noc_unicast_scatter_write(
                    NocUnicastScatterCommandHeader(dest_addrs, payload_sizes, parts_count), scatter_payload);
            }
            perform_payload_send(*target_connection, l1_read_addr, scatter_payload, pkt_hdr);
        }
    }
    noc_obj.async_writes_flushed();
}

void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////
    current_device_id = get_arg(args::device_index);
    source_chip_id = static_cast<uint16_t>(get_arg(args::source_chip_id));
    const uint32_t full_block_offset = get_arg(args::full_block_offset);
    const uint32_t mcast_dest_noc_start_x = get_arg(args::mcast_dest_noc_start_x);
    const uint32_t mcast_dest_noc_start_y = get_arg(args::mcast_dest_noc_start_y);
    const uint32_t mcast_dest_noc_end_x = get_arg(args::mcast_dest_noc_end_x);
    const uint32_t mcast_dest_noc_end_y = get_arg(args::mcast_dest_noc_end_y);
    const uint32_t mcast_size = get_arg(args::mcast_size);
    const uint32_t sender_core_x = get_arg(args::drain_core_x);
    const uint32_t sender_core_y = get_arg(args::drain_core_y);

    const uint32_t core_id = get_arg(args::stream);
    const uint32_t link_id = get_arg(args::link);
    const uint32_t local_num_devices = get_arg(args::num_targets);
    // Per target: target_runtime_args words (see above).
    const auto targets = get_arg(args::targets);
    uint32_t target_idx = 0;

    GlobalSemaphore init_barrier(global_sem::init_barrier);
    GlobalSemaphore final_barrier(global_sem::final_barrier);
    const auto output_addrgen = TensorAccessor(tensor::output);

    auto fabric_connections = [&]() {
        if constexpr (stream_uses_mux) {
            auto sender = FabricMuxSender::build_from_binding(*mux_token);
            // Match the direct-fabric connection lifecycle: begin the mux handshake before local setup, then wait for
            // readiness at finish_all_to_all_connections() immediately before issuing initialization traffic.
            sender.open();
            return FabricMuxConnection{.sender = sender};
        } else if constexpr (is_fabric_2d) {
            constexpr const auto* routes_token = fabric::get_token_if_present<"routes">();
            if constexpr (routes_token != nullptr) {
                return Fabric2DConnections::build_from_binding<
                    Fabric2DConnections::BUILD_AND_OPEN_CONNECTION_START_ONLY>(*routes_token);
            } else {
                return Fabric2DConnections{};
            }
        } else {
            return FabricConnectionManager::build_from_optional_bindings<
                FabricConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(
                fabric::get_token_if_present<"forward">(), fabric::get_token_if_present<"backward">());
        }
    }();
    const uint64_t init_semaphore_noc_addr_in_pkt =
        safe_get_noc_addr(sender_core_x, sender_core_y, init_barrier.address());

    Noc noc_obj;
    DataflowBuffer dfb_packet(dfb::packet);

    volatile PACKET_HEADER_TYPE* pkt_hdr_forward = PacketHeaderPool::allocate_header();
    volatile PACKET_HEADER_TYPE* pkt_hdr_backward = PacketHeaderPool::allocate_header();
    volatile PACKET_HEADER_TYPE* pkt_hdr_sema_forward = PacketHeaderPool::allocate_header();
    volatile PACKET_HEADER_TYPE* pkt_hdr_sema_backward = PacketHeaderPool::allocate_header();

    {
        if constexpr ((is_fabric_2d && !stream_uses_mux) || has_fabric_connections) {
            finish_all_to_all_connections(fabric_connections);
        }
    }

    const bool has_pre_half_tile = has_half_tile && current_device_id % 2 == 1;
    const bool has_post_half_tile = has_half_tile && current_device_id % 2 == 0;

    {
        send_initialization<topology>(
            fabric_connections,
            core_id,
            link_id,
            local_num_devices,
            targets,
            init_semaphore_noc_addr_in_pkt,
            init_barrier.address(),
            pkt_hdr_sema_forward,
            pkt_hdr_sema_backward,
            reinterpret_cast<uint32_t>(pkt_hdr_sema_forward),
            reinterpret_cast<uint32_t>(pkt_hdr_sema_backward));

        if (core_id == 0 && link_id == 0) {
            if (mcast_size > 1) {
                init_barrier.wait(num_devices - 1);
                init_barrier.set_multicast<NocOptions::MCAST_INCL_SRC>(
                    noc_obj,
                    mcast_dest_noc_start_x,
                    mcast_dest_noc_start_y,
                    mcast_dest_noc_end_x,
                    mcast_dest_noc_end_y,
                    mcast_size);
                noc_obj.async_write_barrier();
            }
        }

        init_barrier.wait(num_devices - 1);
        init_barrier.set(0);
    }

    {
        for (uint32_t did = 0; did < local_num_devices; ++did) {
            const int32_t device_offset = static_cast<int32_t>(targets[target_idx++]);
            uint32_t block_idx = targets[target_idx++];
            const uint32_t block_end_id = targets[target_idx++];
            const uint32_t block_stride = targets[target_idx++];
            const bool signal_completion = targets[target_idx++] != 0;
            const ccl_routing_utils::line_unicast_route_info_t route_info = {
                .dst_mesh_id = static_cast<uint16_t>(targets[target_idx++]),
                .dst_chip_id = static_cast<uint16_t>(targets[target_idx++])};
            uint32_t target_drain_sync_core_x = sender_core_x;
            uint32_t target_drain_sync_core_y = sender_core_y;
            if constexpr (is_fabric_2d) {
                target_drain_sync_core_x = targets[target_idx++];
                target_drain_sync_core_y = targets[target_idx++];
            }
            const uint32_t device_id = (current_device_id + device_offset + num_devices) % num_devices;

            volatile PACKET_HEADER_TYPE* pkt_hdr = nullptr;
            if (device_offset > 0) {
                pkt_hdr = pkt_hdr_forward;
            } else if (device_offset < 0) {
                pkt_hdr = pkt_hdr_backward;
            }
            if (device_offset != 0) {
                ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr, route_info);
            }
            auto* target_connection =
                device_offset == 0
                    ? nullptr
                    : &select_connection(
                          fabric_connections, device_offset, route_info.dst_mesh_id, route_info.dst_chip_id);

            auto calculate_params = [&](int b) {
                const uint32_t o = b / (concat_num_tiles * inner_dims_size);
                const uint32_t c = (b / inner_dims_size) % concat_num_tiles;
                const uint32_t i = b % inner_dims_size;
                const uint32_t dest_tile_id =
                    o * inner_dims_size * concat_dim_size + (c + full_block_offset) * inner_dims_size + i;
                uint16_t payload_size =
                    ((has_pre_half_tile && c == 0) || (has_post_half_tile && c == concat_num_tiles - 1))
                        ? output_page_size / 2
                        : output_page_size;
                uint32_t offset = (has_pre_half_tile && c == 0) ? (current_device_id % 2) * output_page_size / 2 : 0;
                uint64_t dst_addr =
                    (current_device_id == device_id)
                        ? output_addrgen.get_noc_addr(dest_tile_id, offset)
                        : tt::tt_fabric::linear::addrgen_detail::get_noc_address(output_addrgen, dest_tile_id, offset);
                return std::tuple{dst_addr, payload_size};
            };

            // The generic work split can assign an empty range when there are fewer blocks than links. The reader
            // publishes no entry for that range, and the host excludes it from the completion-semaphore count.
            if (block_idx >= block_end_id) {
                continue;
            }

            // Entries of the packet starting at block `from`: one, or with TILIZE_INPUT one per tile, where a range's
            // last packet holds the tiles left (such ranges have stride 1).
            auto entries_of_packet = [&](uint32_t from) {
#ifdef TILIZE_INPUT
                return std::min<uint32_t>(max_pages_per_packet, block_end_id - from);
#else
                return 1u;
#endif
            };
            [[maybe_unused]] const uint32_t range_start = block_idx;
            uint32_t packet_entries = entries_of_packet(block_idx);
            dfb_packet.wait_front(packet_entries);
            size_t l1_read_addr = dfb_packet.get_read_ptr();
            uint32_t pages_in_packet = 0;
            uint32_t current_package_payload = 0;
            uint32_t current_part = 0;
            uint64_t dst_addrs[4] = {0};
            uint16_t payload_sizes[4] = {0};
            auto flush_packet = [&](bool last) {
                write_data(
                    noc_obj,
                    dst_addrs,
                    payload_sizes,
                    current_part,
                    pkt_hdr,
                    target_connection,
                    l1_read_addr,
                    final_barrier,
                    target_drain_sync_core_x,
                    target_drain_sync_core_y,
                    device_offset,
                    last);
                l1_read_addr += current_package_payload;
                current_package_payload = 0;
                current_part = 0;
            };

            while (block_idx < block_end_id) {
                auto [dst_addr, payload_size] = calculate_params(block_idx);
                const bool extends_previous_run =
                    current_part > 0 && dst_addr == dst_addrs[current_part - 1] + payload_sizes[current_part - 1];
                if (!extends_previous_run && current_part == 4) {
                    // Four is a scatter-header limit, not a page limit. Flush these runs and continue consuming the
                    // same entry; a bank-owned batch normally remains one run for all seven pages.
                    flush_packet(false);
                }
                current_package_payload += payload_size;
                if (extends_previous_run) {
                    payload_sizes[current_part - 1] += payload_size;
                } else {
                    payload_sizes[current_part] = payload_size;
                    dst_addrs[current_part] = dst_addr;
                    current_part++;
                }
                pages_in_packet++;
                block_idx += block_stride;

                const bool schedule_complete = block_idx >= block_end_id;
                if (pages_in_packet == max_pages_per_packet || schedule_complete) {
                    flush_packet(schedule_complete && signal_completion);
                    dfb_packet.pop_front(packet_entries);
                    pages_in_packet = 0;
                    if (!schedule_complete) {
                        packet_entries = entries_of_packet(block_idx);
                        dfb_packet.wait_front(packet_entries);
                        l1_read_addr = dfb_packet.get_read_ptr();
                    }
                }
            }
#ifdef TILIZE_INPUT
            // Drop the empty pages the tilize kernel pads this range with (all_to_all_tilize_common.hpp).
            const uint32_t pad_tiles = range_pad_tiles(block_end_id - range_start, get_arg(args::range_align_tiles));
            if (pad_tiles > 0) {
                dfb_packet.wait_front(pad_tiles);
                dfb_packet.pop_front(pad_tiles);
            }
#endif
        }
    }

    noc_obj.async_write_barrier();
    {
        if constexpr ((is_fabric_2d && !stream_uses_mux) || has_fabric_connections) {
            close_all_to_all_connections(fabric_connections);
        }
    }
    if (core_id == 0 && link_id == 0) {
        final_barrier.wait(semaphore_expected_value);
        final_barrier.set(0);
    }
}
