// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar Saturn implementation of the linear (1D) fabric API (included by linear/api.h under
// ARCH_QUASAR && IP_VARIANT_SATURN). Every declaration in linear/api.h is defined here, with its exact signature.
//
// Saturn has no EDM channels and nothing forwards: a worker publishes requests to the fabric router on its module's DE
// core, which reaches every fabric node in one hop. A 1D route only names destinations, so each call translates it
// into a peer mask (saturn/route_translation.hpp) and forwards to the Saturn a2a implementation, as Horizon's mesh
// implementation forwards to its a2a one (see saturn/fabric_api_saturn.hpp):
// - Hop counts walk from this core's fabric node along a direction over the system's logical shape (from its worker
//   connection record): East/West along its row, North/South along its column; a 1D line is 1 x N with East =
//   increasing node id. A Ring wraps; a Linear route that walks off the end is an error (ASSERT).
// - The direction of a client_interface call is its sender's: client_interface must be a SaturnWorkerSender, whose
//   `direction` (eth_chan_directions) stands in for which push-fabric connection it is. A connection-manager call takes
//   each connection's direction from its tag (the slot senders themselves are not used: every Saturn sender DM has one
//   router queue).
// - Unicast is the one node num_hops away; multicast the nodes start_distance .. start_distance + range - 1 away;
//   sparse multicast the nodes (i + 1) hops away for each set bit i of `hops`.
// - Completion follows the a2a rules: a payload call returns once the router has read the payload (src_addr may be
//   reused), destinations land later in per-DM publish order, a destination on this core's own node (a ring lap) is
//   written by this core over the NoC.
// - packet_header carries the state of the stateful calls only. _set_state stores the command fields, payload size and
//   the 1D route (resolved by _with_state against its sender's direction); a non-stateful call leaves the header
//   untouched. Every call has the same completion, stateful or not: requests go out through
//   SaturnWorkerSender::publish() under the sender's own transaction id (these calls have no transaction-id parameter).
// - Destination NoC addresses are used as given: Quasar has one NoC, so there is no NoC-1 translation.
//
// Definitions only: default template and function arguments live on the declarations in linear/api.h.

#include <cstdint>
#include <type_traits>

#include "hostdev/fabric_edm_packet_header.hpp"
#include "hostdev/saturn_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/api_common.h"
#include "tt_metal/fabric/hw/inc/saturn/fabric_api_saturn.hpp"

static_assert(
    std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::SaturnPacketHeader>,
    "Quasar Saturn device builds use SaturnPacketHeader as PACKET_HEADER_TYPE");

using namespace tt::tt_fabric::common::experimental;
namespace tt::tt_fabric::linear::experimental {

namespace saturn_api = tt::tt_fabric::saturn::api;
namespace saturn_a2a = tt::tt_fabric::a2a::experimental::detail;
using saturn_api::StatefulOp;

namespace detail {

// The direction of connection i of a connection manager (its tag).
FORCE_INLINE uint8_t connection_direction(tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager, uint8_t i) {
    return static_cast<uint8_t>(connection_manager.get(i).tag);
}

}  // namespace detail

// ============================================================================
// Route helpers
// ============================================================================

// 1D: a stateful header's route is its hop count (or start + range), which the stateful calls set themselves; there is
// nothing to set from the connection, as on the push fabric's 1D build. 2D (FABRIC_2D): the connection's destination
// chip, or the connection's direction's extent from range[i].
static FORCE_INLINE void fabric_set_unicast_route(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t i) {
#if defined(FABRIC_2D)
    const auto& slot = connection_manager.get(i);
    saturn_api::set_peer_route(packet_header, saturn_api::mesh_unicast_mask(slot.dst_dev_id, slot.dst_mesh_id));
#else
    (void)connection_manager;
    (void)packet_header;
    (void)i;
#endif
}

static FORCE_INLINE void fabric_set_mcast_route(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t* range,
    uint8_t i) {
#if defined(FABRIC_2D)
    if (range[i] != 0) {
        const auto& slot = connection_manager.get(i);
        const uint8_t hops = range[i];
        const uint8_t dir = static_cast<uint8_t>(slot.tag);
        ASSERT(dir <= eth_chan_directions::SOUTH);
        saturn_api::set_peer_route(
            packet_header,
            saturn_api::mesh_mcast_mask(
                slot.dst_mesh_id,
                dir == eth_chan_directions::EAST ? hops : 0,
                dir == eth_chan_directions::WEST ? hops : 0,
                dir == eth_chan_directions::NORTH ? hops : 0,
                dir == eth_chan_directions::SOUTH ? hops : 0));
    }
#else
    (void)connection_manager;
    (void)packet_header;
    (void)range;
    (void)i;
#endif
}

// ============================================================================
// Unicast write
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_unicast_noc_unicast_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header,
    uint8_t num_hops) {
    (void)packet_header;
    saturn_a2a::unicast_write(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), num_hops, 1),
        src_addr,
        size,
        noc_unicast_command_header);
}

FORCE_INLINE void fabric_unicast_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header,
    uint8_t* num_hops) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::unicast_write(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), num_hops[i], 1),
            src_addr,
            size,
            noc_unicast_command_header);
    });
}

template <UnicastWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    saturn_api::update_unicast_write<UpdateMask>(packet_header, noc_unicast_command_header, packet_size_bytes);
    saturn_api::publish_stateful<StatefulOp::UnicastWrite>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), src_addr);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_unicast_write<UpdateMask>(packet_header, noc_unicast_command_header, packet_size_bytes);
        saturn_api::publish_stateful_from_record<StatefulOp::UnicastWrite>(
            packet_header, detail::connection_direction(connection_manager, i), src_addr);
    });
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t num_hops,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_WRITE;
    saturn_api::update_unicast_write<UpdateMask>(packet_header, command_header, packet_size_bytes);
    saturn_api::set_line_route(packet_header, num_hops, 1);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* num_hops,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_unicast_noc_unicast_write_set_state<UpdateMask>(
            packet_header, num_hops[i], command_header, packet_size_bytes);
    });
}

// ============================================================================
// Unicast atomic inc
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header,
    uint8_t num_hops) {
    (void)packet_header;
    saturn_a2a::unicast_atomic_inc(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), num_hops, 1),
        noc_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header,
    uint8_t* num_hops) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::unicast_atomic_inc(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), num_hops[i], 1),
            noc_unicast_atomic_inc_command_header);
    });
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    saturn_api::update_atomic_inc<UpdateMask>(packet_header, noc_unicast_atomic_inc_command_header);
    saturn_api::publish_stateful<StatefulOp::AtomicInc>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), 0);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_atomic_inc<UpdateMask>(packet_header, noc_unicast_atomic_inc_command_header);
        saturn_api::publish_stateful_from_record<StatefulOp::AtomicInc>(
            packet_header, detail::connection_direction(connection_manager, i), 0);
    });
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header, uint8_t num_hops, CommandHeaderT command_header) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_ATOMIC_INC;
    packet_header->payload_size_bytes = 0;
    saturn_api::update_atomic_inc<UpdateMask>(packet_header, command_header);
    saturn_api::set_line_route(packet_header, num_hops, 1);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* num_hops,
    CommandHeaderT command_header) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_unicast_noc_unicast_atomic_inc_set_state<UpdateMask>(packet_header, num_hops[i], command_header);
    });
}

// ============================================================================
// Unicast scatter write
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_unicast_noc_scatter_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header,
    uint8_t num_hops) {
    (void)packet_header;
    saturn_a2a::scatter_write(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), num_hops, 1),
        src_addr,
        size,
        noc_unicast_scatter_command_header);
}

FORCE_INLINE void fabric_unicast_noc_scatter_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header,
    uint8_t* num_hops) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::scatter_write(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), num_hops[i], 1),
            src_addr,
            size,
            noc_unicast_scatter_command_header);
    });
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    saturn_api::update_scatter_write<UpdateMask>(packet_header, noc_unicast_scatter_command_header, packet_size_bytes);
    saturn_api::publish_stateful<StatefulOp::ScatterWrite>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), src_addr);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_scatter_write<UpdateMask>(
            packet_header, noc_unicast_scatter_command_header, packet_size_bytes);
        saturn_api::publish_stateful_from_record<StatefulOp::ScatterWrite>(
            packet_header, detail::connection_direction(connection_manager, i), src_addr);
    });
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t num_hops,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE;
    saturn_api::update_scatter_write<UpdateMask>(packet_header, command_header, packet_size_bytes);
    saturn_api::set_line_route(packet_header, num_hops, 1);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* num_hops,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_unicast_noc_scatter_write_set_state<UpdateMask>(
            packet_header, num_hops[i], command_header, packet_size_bytes);
    });
}

// ============================================================================
// Unicast fused scatter write + atomic inc
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header,
    uint8_t num_hops) {
    (void)packet_header;
    saturn_a2a::fused_scatter_write_atomic_inc(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), num_hops, 1),
        src_addr,
        size,
        noc_unicast_scatter_atomic_inc_fused_command_header);
}

FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header,
    uint8_t* num_hops) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::fused_scatter_write_atomic_inc(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), num_hops[i], 1),
            src_addr,
            size,
            noc_unicast_scatter_atomic_inc_fused_command_header);
    });
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
    saturn_api::update_fused_scatter_write_atomic_inc<UpdateMask>(
        packet_header, noc_unicast_scatter_atomic_inc_fused_command_header, packet_size_bytes);
    saturn_api::publish_stateful<StatefulOp::FusedScatterWriteAtomicInc>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), src_addr);
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_fused_scatter_write_atomic_inc<UpdateMask>(
            packet_header, noc_unicast_scatter_atomic_inc_fused_command_header, packet_size_bytes);
        saturn_api::publish_stateful_from_record<StatefulOp::FusedScatterWriteAtomicInc>(
            packet_header, detail::connection_direction(connection_manager, i), src_addr);
    });
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t num_hops,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE;
    saturn_api::update_fused_scatter_write_atomic_inc<UpdateMask>(packet_header, command_header, packet_size_bytes);
    saturn_api::set_line_route(packet_header, num_hops, 1);
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* num_hops,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state<UpdateMask>(
            packet_header, num_hops[i], command_header, packet_size_bytes);
    });
}

// ============================================================================
// Unicast inline write
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header,
    uint8_t num_hops) {
    (void)packet_header;
    saturn_a2a::unicast_inline_write(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), num_hops, 1),
        noc_unicast_inline_write_command_header);
}

FORCE_INLINE void fabric_unicast_noc_unicast_inline_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header,
    uint8_t* num_hops) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::unicast_inline_write(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), num_hops[i], 1),
            noc_unicast_inline_write_command_header);
    });
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    saturn_api::update_inline_write<UpdateMask>(packet_header, noc_unicast_inline_write_command_header);
    saturn_api::publish_stateful<StatefulOp::InlineWrite>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), 0);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_inline_write<UpdateMask>(packet_header, noc_unicast_inline_write_command_header);
        saturn_api::publish_stateful_from_record<StatefulOp::InlineWrite>(
            packet_header, detail::connection_direction(connection_manager, i), 0);
    });
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header, uint8_t num_hops, CommandHeaderT command_header) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_INLINE_WRITE;
    packet_header->payload_size_bytes = 0;
    saturn_api::update_inline_write<UpdateMask>(packet_header, command_header);
    saturn_api::set_line_route(packet_header, num_hops, 1);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* num_hops,
    CommandHeaderT command_header) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_unicast_noc_unicast_inline_write_set_state<UpdateMask>(packet_header, num_hops[i], command_header);
    });
}

// ============================================================================
// Unicast fused write + atomic inc
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header,
    uint8_t num_hops) {
    (void)packet_header;
    saturn_a2a::fused_unicast_with_atomic_inc(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), num_hops, 1),
        src_addr,
        size,
        noc_fused_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header,
    uint8_t* num_hops) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::fused_unicast_with_atomic_inc(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), num_hops[i], 1),
            src_addr,
            size,
            noc_fused_unicast_atomic_inc_command_header);
    });
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    saturn_api::update_fused_atomic_inc<UpdateMask>(
        packet_header, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
    saturn_api::publish_stateful<StatefulOp::FusedWriteAtomicInc>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), src_addr);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_fused_atomic_inc<UpdateMask>(
            packet_header, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
        saturn_api::publish_stateful_from_record<StatefulOp::FusedWriteAtomicInc>(
            packet_header, detail::connection_direction(connection_manager, i), src_addr);
    });
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t num_hops,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC;
    saturn_api::update_fused_atomic_inc<UpdateMask>(packet_header, command_header, packet_size_bytes);
    saturn_api::set_line_route(packet_header, num_hops, 1);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* num_hops,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<UpdateMask>(
            packet_header, num_hops[i], command_header, packet_size_bytes);
    });
}

// ============================================================================
// Multicast write
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_unicast_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header,
    uint8_t start_distance,
    uint8_t range) {
    (void)packet_header;
    saturn_a2a::unicast_write(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), start_distance, range),
        src_addr,
        size,
        noc_unicast_command_header);
}

FORCE_INLINE void fabric_multicast_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header,
    uint8_t* start_distance,
    uint8_t* range) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::unicast_write(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), start_distance[i], range[i]),
            src_addr,
            size,
            noc_unicast_command_header);
    });
}

template <UnicastWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    saturn_api::update_unicast_write<UpdateMask>(packet_header, noc_unicast_command_header, packet_size_bytes);
    saturn_api::publish_stateful<StatefulOp::UnicastWrite>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), src_addr);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_unicast_write<UpdateMask>(packet_header, noc_unicast_command_header, packet_size_bytes);
        saturn_api::publish_stateful_from_record<StatefulOp::UnicastWrite>(
            packet_header, detail::connection_direction(connection_manager, i), src_addr);
    });
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t start_distance,
    uint8_t range,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_WRITE;
    saturn_api::update_unicast_write<UpdateMask>(packet_header, command_header, packet_size_bytes);
    saturn_api::set_line_route(packet_header, start_distance, range);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* start_distance,
    uint8_t* range,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_multicast_noc_unicast_write_set_state<UpdateMask>(
            packet_header, start_distance[i], range[i], command_header, packet_size_bytes);
    });
}

// ============================================================================
// Multicast atomic inc
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header,
    uint8_t start_distance,
    uint8_t range) {
    (void)packet_header;
    saturn_a2a::unicast_atomic_inc(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), start_distance, range),
        noc_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header,
    uint8_t* start_distance,
    uint8_t* range) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::unicast_atomic_inc(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), start_distance[i], range[i]),
            noc_unicast_atomic_inc_command_header);
    });
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    saturn_api::update_atomic_inc<UpdateMask>(packet_header, noc_unicast_atomic_inc_command_header);
    saturn_api::publish_stateful<StatefulOp::AtomicInc>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), 0);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_atomic_inc<UpdateMask>(packet_header, noc_unicast_atomic_inc_command_header);
        saturn_api::publish_stateful_from_record<StatefulOp::AtomicInc>(
            packet_header, detail::connection_direction(connection_manager, i), 0);
    });
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header, uint8_t start_distance, uint8_t range, CommandHeaderT command_header) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_ATOMIC_INC;
    packet_header->payload_size_bytes = 0;
    saturn_api::update_atomic_inc<UpdateMask>(packet_header, command_header);
    saturn_api::set_line_route(packet_header, start_distance, range);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* start_distance,
    uint8_t* range,
    CommandHeaderT command_header) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_multicast_noc_unicast_atomic_inc_set_state<UpdateMask>(
            packet_header, start_distance[i], range[i], command_header);
    });
}

// ============================================================================
// Multicast scatter write
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_scatter_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header,
    uint8_t start_distance,
    uint8_t range) {
    (void)packet_header;
    saturn_a2a::scatter_write(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), start_distance, range),
        src_addr,
        size,
        noc_unicast_scatter_command_header);
}

FORCE_INLINE void fabric_multicast_noc_scatter_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header,
    uint8_t* start_distance,
    uint8_t* range) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::scatter_write(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), start_distance[i], range[i]),
            src_addr,
            size,
            noc_unicast_scatter_command_header);
    });
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    saturn_api::update_scatter_write<UpdateMask>(packet_header, noc_unicast_scatter_command_header, packet_size_bytes);
    saturn_api::publish_stateful<StatefulOp::ScatterWrite>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), src_addr);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_scatter_write<UpdateMask>(
            packet_header, noc_unicast_scatter_command_header, packet_size_bytes);
        saturn_api::publish_stateful_from_record<StatefulOp::ScatterWrite>(
            packet_header, detail::connection_direction(connection_manager, i), src_addr);
    });
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t start_distance,
    uint8_t range,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE;
    saturn_api::update_scatter_write<UpdateMask>(packet_header, command_header, packet_size_bytes);
    saturn_api::set_line_route(packet_header, start_distance, range);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* start_distance,
    uint8_t* range,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_multicast_noc_scatter_write_set_state<UpdateMask>(
            packet_header, start_distance[i], range[i], command_header, packet_size_bytes);
    });
}

// ============================================================================
// Multicast inline write
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header,
    uint8_t start_distance,
    uint8_t range) {
    (void)packet_header;
    saturn_a2a::unicast_inline_write(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), start_distance, range),
        noc_unicast_inline_write_command_header);
}

FORCE_INLINE void fabric_multicast_noc_unicast_inline_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header,
    uint8_t* start_distance,
    uint8_t* range) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::unicast_inline_write(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), start_distance[i], range[i]),
            noc_unicast_inline_write_command_header);
    });
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    saturn_api::update_inline_write<UpdateMask>(packet_header, noc_unicast_inline_write_command_header);
    saturn_api::publish_stateful<StatefulOp::InlineWrite>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), 0);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_inline_write<UpdateMask>(packet_header, noc_unicast_inline_write_command_header);
        saturn_api::publish_stateful_from_record<StatefulOp::InlineWrite>(
            packet_header, detail::connection_direction(connection_manager, i), 0);
    });
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header, uint8_t start_distance, uint8_t range, CommandHeaderT command_header) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_INLINE_WRITE;
    packet_header->payload_size_bytes = 0;
    saturn_api::update_inline_write<UpdateMask>(packet_header, command_header);
    saturn_api::set_line_route(packet_header, start_distance, range);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* start_distance,
    uint8_t* range,
    CommandHeaderT command_header) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_multicast_noc_unicast_inline_write_set_state<UpdateMask>(
            packet_header, start_distance[i], range[i], command_header);
    });
}

// ============================================================================
// Multicast fused write + atomic inc
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header,
    uint8_t start_distance,
    uint8_t range) {
    (void)packet_header;
    saturn_a2a::fused_unicast_with_atomic_inc(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), start_distance, range),
        src_addr,
        size,
        noc_fused_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header,
    uint8_t* start_distance,
    uint8_t* range) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::fused_unicast_with_atomic_inc(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), start_distance[i], range[i]),
            src_addr,
            size,
            noc_fused_unicast_atomic_inc_command_header);
    });
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    saturn_api::update_fused_atomic_inc<UpdateMask>(
        packet_header, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
    saturn_api::publish_stateful<StatefulOp::FusedWriteAtomicInc>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), src_addr);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_fused_atomic_inc<UpdateMask>(
            packet_header, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
        saturn_api::publish_stateful_from_record<StatefulOp::FusedWriteAtomicInc>(
            packet_header, detail::connection_direction(connection_manager, i), src_addr);
    });
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t start_distance,
    uint8_t range,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC;
    saturn_api::update_fused_atomic_inc<UpdateMask>(packet_header, command_header, packet_size_bytes);
    saturn_api::set_line_route(packet_header, start_distance, range);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* start_distance,
    uint8_t* range,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UpdateMask>(
            packet_header, start_distance[i], range[i], command_header, packet_size_bytes);
    });
}

// ============================================================================
// Multicast fused scatter write + atomic inc
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header,
    uint8_t start_distance,
    uint8_t range) {
    (void)packet_header;
    saturn_a2a::fused_scatter_write_atomic_inc(
        saturn_api::line_mask(saturn_api::sender_direction(client_interface), start_distance, range),
        src_addr,
        size,
        noc_unicast_scatter_atomic_inc_fused_command_header);
}

FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header,
    uint8_t* start_distance,
    uint8_t* range) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::fused_scatter_write_atomic_inc(
            saturn_api::line_mask(detail::connection_direction(connection_manager, i), start_distance[i], range[i]),
            src_addr,
            size,
            noc_unicast_scatter_atomic_inc_fused_command_header);
    });
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
    saturn_api::update_fused_scatter_write_atomic_inc<UpdateMask>(
        packet_header, noc_unicast_scatter_atomic_inc_fused_command_header, packet_size_bytes);
    saturn_api::publish_stateful<StatefulOp::FusedScatterWriteAtomicInc>(
        client_interface, packet_header, saturn_api::sender_direction(client_interface), src_addr);
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        saturn_api::update_fused_scatter_write_atomic_inc<UpdateMask>(
            packet_header, noc_unicast_scatter_atomic_inc_fused_command_header, packet_size_bytes);
        saturn_api::publish_stateful_from_record<StatefulOp::FusedScatterWriteAtomicInc>(
            packet_header, detail::connection_direction(connection_manager, i), src_addr);
    });
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t start_distance,
    uint8_t range,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE;
    saturn_api::update_fused_scatter_write_atomic_inc<UpdateMask>(packet_header, command_header, packet_size_bytes);
    saturn_api::set_line_route(packet_header, start_distance, range);
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint8_t* start_distance,
    uint8_t* range,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)connection_manager;
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state<UpdateMask>(
            packet_header, start_distance[i], range[i], command_header, packet_size_bytes);
    });
}

// ============================================================================
// Sparse multicast
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_sparse_multicast_noc_unicast_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header,
    uint16_t hops) {
    (void)packet_header;
    saturn_a2a::unicast_write(
        saturn_api::sparse_line_mask(saturn_api::sender_direction(client_interface), hops),
        src_addr,
        size,
        noc_unicast_command_header);
}

FORCE_INLINE void fabric_sparse_multicast_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header,
    uint16_t* hops) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE*, uint8_t i) {
        saturn_a2a::unicast_write(
            saturn_api::sparse_line_mask(detail::connection_direction(connection_manager, i), hops[i]),
            src_addr,
            size,
            noc_unicast_command_header);
    });
}

// Each writing chip (in hop order) gets the payload at each of its own counts[chip] addresses: one request per
// address, since the router has no sparse request.
template <typename FabricSenderType>
FORCE_INLINE void fabric_sparse_multicast_noc_scatter_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocSparseMulticastWriteCommandHeader sparse_mcast_command_header,
    uint16_t hops) {
    (void)packet_header;
    saturn_api::sparse_multicast_scatter_write(
        saturn_api::sender_direction(client_interface), src_addr, size, sparse_mcast_command_header, hops);
}

}  // namespace tt::tt_fabric::linear::experimental
