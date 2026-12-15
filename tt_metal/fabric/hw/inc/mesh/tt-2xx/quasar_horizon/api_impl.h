// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Horizon (Quasar 2xx) mesh API implementation.
// Uses Horizon crossbar routing via the a2a API (tt_metal/fabric/hw/inc/a2a/api.h).
// Implemented: fabric_unicast_noc_unicast_write (stateless + ConnectionManager overload),
//              fabric_unicast_noc_unicast_write_{set,with}_state,
//              fabric_unicast_noc_scatter_write (stateless),
//              fabric_unicast_noc_scatter_write_{set,with}_state.
// All other functions are TODO stubs.

#pragma once

#ifndef NOC_ATT_ENABLED
#error "quasar_horizon/api_impl.h requires ATT-enabled builds (TT_METAL_NOC_ATT must be set)"
#endif

#include <cstdint>
#include <type_traits>
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/api_common.h"
#include "tt_metal/fabric/hw/inc/mesh/addrgen_api.h"
// Horizon mesh API delegates sends to the a2a crossbar API.
#include "tt_metal/fabric/hw/inc/a2a/api.h"

using namespace tt::tt_fabric::common::experimental;
namespace tt::tt_fabric::mesh::experimental {

namespace horizon_detail {
// set_state field population. Horizon resolves addresses at send time, so headers hold the caller's ATT-encoded NoC
// addresses unchanged.
template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
static FORCE_INLINE void populate_atomic_inc(volatile PACKET_HEADER_TYPE* packet_header, const CommandHeaderT& hdr) {
    if constexpr (has_flag(UpdateMask, UnicastAtomicIncUpdateMask::DstAddr)) {
        packet_header->command_fields.unicast_seminc.noc_address = hdr.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastAtomicIncUpdateMask::Val)) {
        packet_header->command_fields.unicast_seminc.val = hdr.val;
    }
    if constexpr (has_flag(UpdateMask, UnicastAtomicIncUpdateMask::Flush)) {
        packet_header->command_fields.unicast_seminc.flush = hdr.flush;
    }
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
static FORCE_INLINE void populate_fused_atomic_inc(
    volatile PACKET_HEADER_TYPE* packet_header, uint16_t packet_size_bytes, const CommandHeaderT& hdr) {
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::WriteDstAddr)) {
        packet_header->command_fields.unicast_seminc_fused.noc_address = hdr.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::SemaphoreAddr)) {
        packet_header->command_fields.unicast_seminc_fused.semaphore_noc_address = hdr.semaphore_noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::Val)) {
        packet_header->command_fields.unicast_seminc_fused.val = hdr.val;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::Flush)) {
        packet_header->command_fields.unicast_seminc_fused.flush = hdr.flush;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
}

// Same layout as the tt-1xx fused scatter header: noc_address[0..1] are the write chunks, noc_address[2] the semaphore,
// chunk_size[0] the first chunk and chunk_size[2] the increment value. The second chunk takes the rest of the payload.
template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
static FORCE_INLINE void populate_fused_scatter_atomic_inc(
    volatile PACKET_HEADER_TYPE* packet_header, uint16_t packet_size_bytes, const CommandHeaderT& hdr) {
    constexpr uint8_t kSem = NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS;
    packet_header->command_fields.unicast_scatter_write.chunk_count = kSem + 1;
    if constexpr (has_flag(UpdateMask, UnicastFusedScatterWriteAtomicIncUpdateMask::WriteDstAddrs)) {
        for (uint8_t i = 0; i < kSem; ++i) {
            packet_header->command_fields.unicast_scatter_write.noc_address[i] = hdr.noc_address[i];
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedScatterWriteAtomicIncUpdateMask::SemaphoreDstAddr)) {
        packet_header->command_fields.unicast_scatter_write.noc_address[kSem] = hdr.semaphore_noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedScatterWriteAtomicIncUpdateMask::WriteChunkSizes)) {
        packet_header->command_fields.unicast_scatter_write.chunk_size[0] = hdr.chunk_size[0];
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedScatterWriteAtomicIncUpdateMask::Val)) {
        packet_header->command_fields.unicast_scatter_write.chunk_size[kSem] = hdr.val;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedScatterWriteAtomicIncUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
}

// Rebuild the command headers a set_state header holds.
static FORCE_INLINE tt::tt_fabric::NocUnicastAtomicIncCommandHeader stored_atomic_inc(
    volatile PACKET_HEADER_TYPE* packet_header) {
    return tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
        packet_header->command_fields.unicast_seminc.noc_address,
        packet_header->command_fields.unicast_seminc.val,
        packet_header->command_fields.unicast_seminc.flush};
}

static FORCE_INLINE tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader stored_fused_atomic_inc(
    volatile PACKET_HEADER_TYPE* packet_header) {
    return tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
        packet_header->command_fields.unicast_seminc_fused.noc_address,
        packet_header->command_fields.unicast_seminc_fused.semaphore_noc_address,
        packet_header->command_fields.unicast_seminc_fused.val,
        packet_header->command_fields.unicast_seminc_fused.flush};
}

static FORCE_INLINE tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader stored_fused_scatter_atomic_inc(
    volatile PACKET_HEADER_TYPE* packet_header) {
    constexpr uint8_t kSem = NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS;
    return tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader(
        {packet_header->command_fields.unicast_scatter_write.noc_address[0],
         packet_header->command_fields.unicast_scatter_write.noc_address[1]},
        packet_header->command_fields.unicast_scatter_write.noc_address[kSem],
        {packet_header->command_fields.unicast_scatter_write.chunk_size[0]},
        packet_header->command_fields.unicast_scatter_write.chunk_size[kSem]);
}

static FORCE_INLINE void set_dst(volatile PACKET_HEADER_TYPE* packet_header, uint8_t dst_dev_id, uint16_t dst_mesh_id) {
    packet_header->dst_start_chip_id = dst_dev_id;
    packet_header->dst_start_mesh_id = dst_mesh_id;
}

static FORCE_INLINE void store_mcast_ranges(volatile PACKET_HEADER_TYPE* packet_header, const MeshMcastRange& r) {
    packet_header->mcast_params[0] = r.e;
    packet_header->mcast_params[1] = r.w;
    packet_header->mcast_params[2] = r.n;
    packet_header->mcast_params[3] = r.s;
}

static FORCE_INLINE MeshMcastRange load_mcast_ranges(volatile PACKET_HEADER_TYPE* packet_header) {
    return MeshMcastRange{
        static_cast<uint8_t>(packet_header->mcast_params[0]),
        static_cast<uint8_t>(packet_header->mcast_params[1]),
        static_cast<uint8_t>(packet_header->mcast_params[2]),
        static_cast<uint8_t>(packet_header->mcast_params[3])};
}
}  // namespace horizon_detail

// FABRIC_MAX_PACKET_SIZE is available via macro from addrgen_api.h

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_unicast_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    [[maybe_unused]] CheckFabricSenderType<FabricSenderType> check;
    [[maybe_unused]] auto* _ci = client_interface;
    [[maybe_unused]] auto* _ph = packet_header;
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_unicast_write(
        dst_dev_id, dst_mesh_id, src_addr, size, noc_unicast_command_header);
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_unicast_write(
        static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, src_addr, size, noc_unicast_command_header);
#else
    static_assert(!SetRoute, "Horizon ConnectionManager unicast write requires FABRIC_2D or FABRIC_ALL_TO_ALL");
#endif
}

template <UnicastWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    [[maybe_unused]] auto* _ci = client_interface;
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::DstAddr)) {
        packet_header->command_fields.unicast_write.noc_address = noc_unicast_command_header.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_unicast_write(
        static_cast<uint8_t>(packet_header->dst_start_chip_id),
        packet_header->dst_start_mesh_id,
        src_addr,
        packet_header->payload_size_bytes,
        tt::tt_fabric::NocUnicastCommandHeader{packet_header->command_fields.unicast_write.noc_address});
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_unicast_write_with_state<UpdateMask>(
        &slot.sender, packet_header, src_addr, noc_unicast_command_header, packet_size_bytes);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    // HybridMeshPacketHeader::dst_start_chip_id/dst_start_mesh_id repurposed as
    // dst_dev_id/dst_mesh_id for Horizon crossbar routing.
    packet_header->dst_start_chip_id = dst_dev_id;
    packet_header->dst_start_mesh_id = dst_mesh_id;
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_WRITE;
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::DstAddr)) {
        packet_header->command_fields.unicast_write.noc_address = command_header.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    auto& slot = connection_manager.get(route_id);
    fabric_unicast_noc_unicast_write_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, command_header, packet_size_bytes);
#else
    static_assert(
        sizeof(CommandHeaderT) == 0, "Horizon ConnectionManager set_state requires FABRIC_2D or FABRIC_ALL_TO_ALL");
#endif
}

template <typename FabricSenderType>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    [[maybe_unused]] CheckFabricSenderType<FabricSenderType> check;
    [[maybe_unused]] auto* _ci = client_interface;
    [[maybe_unused]] auto* _ph = packet_header;
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_unicast_atomic_inc(
        dst_dev_id, dst_mesh_id, noc_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_unicast_atomic_inc(
        static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, noc_unicast_atomic_inc_command_header);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    [[maybe_unused]] auto* _ci = client_interface;
    horizon_detail::populate_atomic_inc<UpdateMask>(packet_header, noc_unicast_atomic_inc_command_header);
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_unicast_atomic_inc(
        static_cast<uint8_t>(packet_header->dst_start_chip_id),
        packet_header->dst_start_mesh_id,
        horizon_detail::stored_atomic_inc(packet_header));
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_unicast_atomic_inc_with_state<UpdateMask>(
        &slot.sender, packet_header, noc_unicast_atomic_inc_command_header);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header) {
    horizon_detail::set_dst(packet_header, dst_dev_id, dst_mesh_id);
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_ATOMIC_INC;
    packet_header->payload_size_bytes = 0;
    horizon_detail::populate_atomic_inc<UpdateMask>(packet_header, command_header);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager, uint8_t route_id, CommandHeaderT command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_unicast_atomic_inc_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, command_header);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_scatter_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
    [[maybe_unused]] auto* _ci = client_interface;
    [[maybe_unused]] auto* _ph = packet_header;
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_scatter_write(
        dst_dev_id, dst_mesh_id, src_addr, size, noc_unicast_scatter_command_header);
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_scatter_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_scatter_write(
        static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, src_addr, size, noc_unicast_scatter_command_header);
#else
    static_assert(!SetRoute, "Horizon ConnectionManager scatter write requires FABRIC_2D or FABRIC_ALL_TO_ALL");
#endif
}

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    [[maybe_unused]] CheckFabricSenderType<FabricSenderType> check;
    [[maybe_unused]] auto* _ci = client_interface;
    [[maybe_unused]] auto* _ph = packet_header;
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_fused_scatter_write_atomic_inc(
        dst_dev_id, dst_mesh_id, src_addr, size, noc_unicast_scatter_atomic_inc_fused_command_header);
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_fused_scatter_write_atomic_inc(
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        src_addr,
        size,
        noc_unicast_scatter_atomic_inc_fused_command_header);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
    [[maybe_unused]] auto* _ci = client_interface;
    horizon_detail::populate_fused_scatter_atomic_inc<UpdateMask>(
        packet_header, packet_size_bytes, noc_unicast_scatter_atomic_inc_fused_command_header);
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_fused_scatter_write_atomic_inc(
        static_cast<uint8_t>(packet_header->dst_start_chip_id),
        packet_header->dst_start_mesh_id,
        src_addr,
        packet_header->payload_size_bytes,
        horizon_detail::stored_fused_scatter_atomic_inc(packet_header));
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state<UpdateMask>(
        &slot.sender,
        packet_header,
        src_addr,
        noc_unicast_scatter_atomic_inc_fused_command_header,
        packet_size_bytes);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    horizon_detail::set_dst(packet_header, dst_dev_id, dst_mesh_id);
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE;
    horizon_detail::populate_fused_scatter_atomic_inc<UpdateMask>(packet_header, packet_size_bytes, command_header);
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, command_header, packet_size_bytes);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    [[maybe_unused]] auto* _ci = client_interface;
    if constexpr (
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs) ||
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes)) {
        ASSERT(
            noc_unicast_scatter_command_header.chunk_count >= NOC_SCATTER_WRITE_MIN_CHUNKS &&
            noc_unicast_scatter_command_header.chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS);
        packet_header->command_fields.unicast_scatter_write.chunk_count =
            noc_unicast_scatter_command_header.chunk_count;
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs)) {
        for (uint8_t i = 0; i < noc_unicast_scatter_command_header.chunk_count; ++i) {
            packet_header->command_fields.unicast_scatter_write.noc_address[i] =
                noc_unicast_scatter_command_header.noc_address[i];
        }
        for (uint8_t i = noc_unicast_scatter_command_header.chunk_count; i < NOC_SCATTER_WRITE_MAX_CHUNKS; ++i) {
            packet_header->command_fields.unicast_scatter_write.noc_address[i] = 0;
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes)) {
        [[maybe_unused]] size_t accumulated = 0;
        const uint8_t chunk_size_count = static_cast<uint8_t>(noc_unicast_scatter_command_header.chunk_count - 1);
        for (uint8_t i = 0; i < chunk_size_count; ++i) {
            uint16_t chunk = noc_unicast_scatter_command_header.chunk_size[i];
            ASSERT(chunk > 0);
            accumulated += chunk;
            packet_header->command_fields.unicast_scatter_write.chunk_size[i] = chunk;
        }
        if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::PayloadSize)) {
            ASSERT(accumulated < packet_size_bytes);
        }
        for (uint8_t i = chunk_size_count; i < NOC_SCATTER_WRITE_MAX_CHUNKS - 1; ++i) {
            packet_header->command_fields.unicast_scatter_write.chunk_size[i] = 0;
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
    if constexpr (
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs) ||
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes)) {
        packet_header->command_fields.unicast_scatter_write.chunk_encoding =
            expand_encoding_to_all_chunks(NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE);
    }
    // NocUnicastScatterCommandHeader's only constructor takes std::initializer_list, so it cannot be
    // constructed from the runtime arrays stored in packet_header. We therefore issue each chunk as a
    // separate unicast write, which is identical to what fabric_unicast_noc_scatter_write does internally.
    const uint8_t n = packet_header->command_fields.unicast_scatter_write.chunk_count;
    const uint8_t dev_id = static_cast<uint8_t>(packet_header->dst_start_chip_id);
    const uint16_t mesh_id = packet_header->dst_start_mesh_id;
    const uint16_t total = packet_header->payload_size_bytes;
    uint32_t src_offset = 0;
    for (uint8_t i = 0; i < n; ++i) {
        const uint16_t chunk_size = (i < static_cast<uint8_t>(n - 1))
                                        ? packet_header->command_fields.unicast_scatter_write.chunk_size[i]
                                        : static_cast<uint16_t>(total - src_offset);
        tt::tt_fabric::a2a::experimental::fabric_unicast_noc_unicast_write(
            dev_id,
            mesh_id,
            src_addr + src_offset,
            chunk_size,
            tt::tt_fabric::NocUnicastCommandHeader{packet_header->command_fields.unicast_scatter_write.noc_address[i]});
        src_offset += chunk_size;
    }
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_scatter_write_with_state<UpdateMask>(
        &slot.sender, packet_header, src_addr, noc_unicast_scatter_command_header, packet_size_bytes);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    // HybridMeshPacketHeader::dst_start_chip_id/dst_start_mesh_id repurposed as
    // dst_dev_id/dst_mesh_id for Horizon crossbar routing.
    packet_header->dst_start_chip_id = dst_dev_id;
    packet_header->dst_start_mesh_id = dst_mesh_id;
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE;
    if constexpr (
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs) ||
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes)) {
        ASSERT(
            command_header.chunk_count >= NOC_SCATTER_WRITE_MIN_CHUNKS &&
            command_header.chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS);
        packet_header->command_fields.unicast_scatter_write.chunk_count = command_header.chunk_count;
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs)) {
        for (uint8_t i = 0; i < command_header.chunk_count; ++i) {
            packet_header->command_fields.unicast_scatter_write.noc_address[i] = command_header.noc_address[i];
        }
        for (uint8_t i = command_header.chunk_count; i < NOC_SCATTER_WRITE_MAX_CHUNKS; ++i) {
            packet_header->command_fields.unicast_scatter_write.noc_address[i] = 0;
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes)) {
        [[maybe_unused]] size_t accumulated = 0;
        const uint8_t chunk_size_count = static_cast<uint8_t>(command_header.chunk_count - 1);
        for (uint8_t i = 0; i < chunk_size_count; ++i) {
            uint16_t chunk = command_header.chunk_size[i];
            ASSERT(chunk > 0);
            accumulated += chunk;
            packet_header->command_fields.unicast_scatter_write.chunk_size[i] = chunk;
        }
        if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::PayloadSize)) {
            ASSERT(accumulated < packet_size_bytes);
        }
        for (uint8_t i = chunk_size_count; i < NOC_SCATTER_WRITE_MAX_CHUNKS - 1; ++i) {
            packet_header->command_fields.unicast_scatter_write.chunk_size[i] = 0;
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
    if constexpr (
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs) ||
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes)) {
        packet_header->command_fields.unicast_scatter_write.chunk_encoding =
            expand_encoding_to_all_chunks(NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE);
    }
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    auto& slot = connection_manager.get(route_id);
    fabric_unicast_noc_scatter_write_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, command_header, packet_size_bytes);
#else
    static_assert(
        sizeof(CommandHeaderT) == 0, "Horizon ConnectionManager set_state requires FABRIC_2D or FABRIC_ALL_TO_ALL");
#endif
}

template <typename FabricSenderType>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

FORCE_INLINE void fabric_unicast_noc_unicast_inline_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager, uint8_t route_id, CommandHeaderT command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    [[maybe_unused]] CheckFabricSenderType<FabricSenderType> check;
    [[maybe_unused]] auto* _ci = client_interface;
    [[maybe_unused]] auto* _ph = packet_header;
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc(
        dst_dev_id, dst_mesh_id, src_addr, size, noc_fused_unicast_atomic_inc_command_header);
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc(
        static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, src_addr, size, noc_fused_unicast_atomic_inc_command_header);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    [[maybe_unused]] auto* _ci = client_interface;
    horizon_detail::populate_fused_atomic_inc<UpdateMask>(
        packet_header, packet_size_bytes, noc_fused_unicast_atomic_inc_command_header);
    tt::tt_fabric::a2a::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc(
        static_cast<uint8_t>(packet_header->dst_start_chip_id),
        packet_header->dst_start_mesh_id,
        src_addr,
        packet_header->payload_size_bytes,
        horizon_detail::stored_fused_atomic_inc(packet_header));
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<UpdateMask>(
        &slot.sender, packet_header, src_addr, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    horizon_detail::set_dst(packet_header, dst_dev_id, dst_mesh_id);
    packet_header->noc_send_type = tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC;
    horizon_detail::populate_fused_atomic_inc<UpdateMask>(packet_header, packet_size_bytes, command_header);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, command_header, packet_size_bytes);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

// ---- Horizon multicast helpers ----
// Converts an anchor device ID + MeshMcastRange hop counts into a flat list of destination
// device IDs using row-major chip_id = row * ew_dim + col arithmetic. N/S supported when
// mesh_ns_dim > 1 (future topologies).
struct HorizonMcastDevList {
    uint8_t ids[tt::tt_fabric::MAX_HORIZON_DEVS_PER_MESH];
    uint8_t n;
};

FORCE_INLINE HorizonMcastDevList
mcast_range_to_dst_dev_ids(uint8_t anchor_dev_id, uint16_t anchor_mesh_id, const MeshMcastRange& r) {
    const auto* rt =
        reinterpret_cast<const tt_l1_ptr tt::tt_fabric::fabric_flat_address_routing_l1_info_t*>(ROUTING_TABLE_BASE);
    const uint8_t ew = rt->mesh_ew_dim;
    const uint8_t ns = rt->mesh_ns_dim;
    ASSERT(ew > 0 && ns > 0);
    const uint8_t anchor_col = anchor_dev_id % ew;
    const uint8_t anchor_row = anchor_dev_id / ew;
    HorizonMcastDevList result = {};
    for (uint8_t e = 1; e <= r.e; ++e) {
        const uint8_t col = anchor_col + e;
        if (col < ew) {
            result.ids[result.n++] = anchor_row * ew + col;
        }
    }
    for (uint8_t w = 1; w <= r.w; ++w) {
        if (anchor_col >= w) {
            result.ids[result.n++] = anchor_row * ew + (anchor_col - w);
        }
    }
    for (uint8_t s = 1; s <= r.s; ++s) {
        const uint8_t row = anchor_row + s;
        if (row < ns) {
            result.ids[result.n++] = row * ew + anchor_col;
        }
    }
    for (uint8_t n = 1; n <= r.n; ++n) {
        if (anchor_row >= n) {
            result.ids[result.n++] = (anchor_row - n) * ew + anchor_col;
        }
    }
    ASSERT(result.n > 0);
    return result;
}

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_multicast_noc_unicast_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    [[maybe_unused]] auto* _ci = client_interface;
    [[maybe_unused]] auto* _ph = packet_header;
    const auto devs = mcast_range_to_dst_dev_ids(dst_dev_id, dst_mesh_id, ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_unicast_write(
        devs.ids, devs.n, dst_mesh_id, src_addr, size, noc_unicast_command_header);
}

FORCE_INLINE void fabric_multicast_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    const auto devs = mcast_range_to_dst_dev_ids(static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, *ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_unicast_write(
        devs.ids, devs.n, slot.dst_mesh_id, src_addr, size, noc_unicast_command_header);
#else
    static_assert(sizeof(route_id) == 0, Horizon CM multicast requires FABRIC_2D or FABRIC_ALL_TO_ALL);
#endif
}

#if defined(FABRIC_2D)
namespace mcast_detail {

struct PreparedMulticastBranchFanout {
    volatile PACKET_HEADER_TYPE* packet_header;
    uint8_t root_outputs;
};

// One call represents one branch of the existing client decomposition: E-only, W-only, N with
// optional E/W teeth, or S with optional E/W teeth. Z is never specified by the client; an express
// reverse tree may select it in addition to, or instead of, the branch's cardinal root output.
FORCE_INLINE bool is_valid_multicast_branch(const MeshMcastRange& branch) {
    const bool has_vertical_trunk = branch.n != 0 || branch.s != 0;
    if (has_vertical_trunk) {
        return (branch.n != 0) != (branch.s != 0);
    }
    return (branch.e != 0) != (branch.w != 0);
}

FORCE_INLINE uint8_t multicast_branch_allowed_root_outputs(const MeshMcastRange& branch) {
    if (branch.n != 0) {
        return Routing2DCodec::ACTION_NORTH | Routing2DCodec::ACTION_Z;
    }
    if (branch.s != 0) {
        return Routing2DCodec::ACTION_SOUTH | Routing2DCodec::ACTION_Z;
    }
    return branch.e != 0 ? Routing2DCodec::ACTION_EAST : Routing2DCodec::ACTION_WEST;
}

// Acquires one shared header and encodes one same-mesh multicast branch, anchored at the manager's
// source chip. Inter-mesh multicast retains its explicit anchor in the lower-level API.
FORCE_INLINE PreparedMulticastBranchFanout prepare_multicast_branch_fanout(
    uint8_t route_id,
    const tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    const MeshMcastRange& branch) {
    ASSERT(is_valid_multicast_branch(branch));

    auto [packet_header, num_headers] = PacketHeaderPool::header_table[route_id];
    ASSERT(num_headers == 1);

    const uint8_t root_action = fabric_set_2d_mcast_route(
        packet_header,
        connection_manager.my_chip_id,
        connection_manager.my_mesh_id,
        branch.e,
        branch.w,
        branch.n,
        branch.s);
    const uint8_t root_outputs = root_action & Routing2DCodec::ACTION_ETH_MASK;
    ASSERT(root_outputs != 0);
    const uint8_t allowed_root_outputs = multicast_branch_allowed_root_outputs(branch);
    ASSERT((root_outputs | allowed_root_outputs) == allowed_root_outputs);
    return {packet_header, root_outputs};
}

template <bool SendPayload>
FORCE_INLINE void submit_multicast_branch_fanout_impl(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    const PreparedMulticastBranchFanout& fanout,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

FORCE_INLINE void submit_multicast_branch_fanout_with_payload(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    const PreparedMulticastBranchFanout& fanout,
    uint32_t src_addr,
    uint32_t size) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

FORCE_INLINE void submit_multicast_branch_fanout_header_only(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager, const PreparedMulticastBranchFanout& fanout) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

}  // namespace mcast_detail

FORCE_INLINE void fabric_multicast_source_inject_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange& branch,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

FORCE_INLINE void fabric_multicast_source_inject_noc_unicast_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange& branch,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    /* TODO: To be implemented (tracked in issue #63264) */
    ASSERT(false);
}

FORCE_INLINE void fabric_multicast_source_inject_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange& branch,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    /* TODO: To be implemented (tracked in issue #63264) */
    ASSERT(false);
}

FORCE_INLINE void fabric_multicast_source_inject_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange& branch,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    /* TODO: To be implemented (tracked in issue #63264) */
    ASSERT(false);
}
#endif

template <UnicastWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    [[maybe_unused]] auto* _ci = client_interface;
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::DstAddr)) {
        packet_header->command_fields.unicast_write.noc_address = noc_unicast_command_header.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
    const uint8_t dev_id = static_cast<uint8_t>(packet_header->dst_start_chip_id);
    const uint16_t mesh_id = packet_header->dst_start_mesh_id;
    const MeshMcastRange ranges{
        static_cast<uint8_t>(packet_header->mcast_params[0]),
        static_cast<uint8_t>(packet_header->mcast_params[1]),
        static_cast<uint8_t>(packet_header->mcast_params[2]),
        static_cast<uint8_t>(packet_header->mcast_params[3])};
    const auto devs = mcast_range_to_dst_dev_ids(dev_id, mesh_id, ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_unicast_write(
        devs.ids,
        devs.n,
        mesh_id,
        src_addr,
        packet_header->payload_size_bytes,
        tt::tt_fabric::NocUnicastCommandHeader{packet_header->command_fields.unicast_write.noc_address});
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_unicast_write_with_state<UpdateMask>(
        &slot.sender, packet_header, src_addr, noc_unicast_command_header, packet_size_bytes);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    packet_header->dst_start_chip_id = dst_dev_id;
    packet_header->dst_start_mesh_id = dst_mesh_id;
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_WRITE;
    packet_header->mcast_params[0] = ranges.e;
    packet_header->mcast_params[1] = ranges.w;
    packet_header->mcast_params[2] = ranges.n;
    packet_header->mcast_params[3] = ranges.s;
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::DstAddr)) {
        packet_header->command_fields.unicast_write.noc_address = command_header.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    auto& slot = connection_manager.get(route_id);
    fabric_multicast_noc_unicast_write_set_state<UpdateMask>(
        packet_header,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        *ranges,
        command_header,
        packet_size_bytes);
#else
    static_assert(sizeof(CommandHeaderT) == 0, Horizon CM multicast requires FABRIC_2D or FABRIC_ALL_TO_ALL);
#endif
}

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    [[maybe_unused]] CheckFabricSenderType<FabricSenderType> check;
    [[maybe_unused]] auto* _ci = client_interface;
    [[maybe_unused]] auto* _ph = packet_header;
    const auto devs = mcast_range_to_dst_dev_ids(dst_dev_id, dst_mesh_id, ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_unicast_atomic_inc(devs.ids, devs.n, dst_mesh_id, noc_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    const auto devs = mcast_range_to_dst_dev_ids(static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, *ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_unicast_atomic_inc(
        devs.ids, devs.n, slot.dst_mesh_id, noc_unicast_atomic_inc_command_header);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    [[maybe_unused]] auto* _ci = client_interface;
    horizon_detail::populate_atomic_inc<UpdateMask>(packet_header, noc_unicast_atomic_inc_command_header);
    const uint16_t mesh_id = packet_header->dst_start_mesh_id;
    const auto devs = mcast_range_to_dst_dev_ids(
        static_cast<uint8_t>(packet_header->dst_start_chip_id), mesh_id, horizon_detail::load_mcast_ranges(packet_header));
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_unicast_atomic_inc(
        devs.ids, devs.n, mesh_id, horizon_detail::stored_atomic_inc(packet_header));
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_unicast_atomic_inc_with_state<UpdateMask>(
        &slot.sender, packet_header, noc_unicast_atomic_inc_command_header);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header) {
    horizon_detail::set_dst(packet_header, dst_dev_id, dst_mesh_id);
    horizon_detail::store_mcast_ranges(packet_header, ranges);
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_ATOMIC_INC;
    packet_header->payload_size_bytes = 0;
    horizon_detail::populate_atomic_inc<UpdateMask>(packet_header, command_header);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_unicast_atomic_inc_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, *ranges, command_header);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_scatter_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
    [[maybe_unused]] auto* _ci = client_interface;
    [[maybe_unused]] auto* _ph = packet_header;
    const auto devs = mcast_range_to_dst_dev_ids(dst_dev_id, dst_mesh_id, ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_scatter_write(
        devs.ids, devs.n, dst_mesh_id, src_addr, size, noc_unicast_scatter_command_header);
}

FORCE_INLINE void fabric_multicast_noc_scatter_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    const auto devs = mcast_range_to_dst_dev_ids(static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, *ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_scatter_write(
        devs.ids, devs.n, slot.dst_mesh_id, src_addr, size, noc_unicast_scatter_command_header);
#else
    static_assert(sizeof(route_id) == 0, Horizon CM multicast requires FABRIC_2D or FABRIC_ALL_TO_ALL);
#endif
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    [[maybe_unused]] auto* _ci = client_interface;
    if constexpr (
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs) ||
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes)) {
        packet_header->command_fields.unicast_scatter_write.chunk_count =
            noc_unicast_scatter_command_header.chunk_count;
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs)) {
        for (uint8_t i = 0; i < noc_unicast_scatter_command_header.chunk_count; ++i) {
            packet_header->command_fields.unicast_scatter_write.noc_address[i] =
                noc_unicast_scatter_command_header.noc_address[i];
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes)) {
        const uint8_t sz_count = static_cast<uint8_t>(noc_unicast_scatter_command_header.chunk_count - 1);
        for (uint8_t i = 0; i < sz_count; ++i) {
            packet_header->command_fields.unicast_scatter_write.chunk_size[i] =
                noc_unicast_scatter_command_header.chunk_size[i];
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
    const uint8_t dev_id = static_cast<uint8_t>(packet_header->dst_start_chip_id);
    const uint16_t mesh_id = packet_header->dst_start_mesh_id;
    const MeshMcastRange ranges{
        static_cast<uint8_t>(packet_header->mcast_params[0]),
        static_cast<uint8_t>(packet_header->mcast_params[1]),
        static_cast<uint8_t>(packet_header->mcast_params[2]),
        static_cast<uint8_t>(packet_header->mcast_params[3])};
    const auto devs = mcast_range_to_dst_dev_ids(dev_id, mesh_id, ranges);
    const uint8_t n = packet_header->command_fields.unicast_scatter_write.chunk_count;
    const uint16_t total = packet_header->payload_size_bytes;
    uint32_t src_offset = 0;
    for (uint8_t chunk = 0; chunk < n; ++chunk) {
        const uint16_t chunk_size = (chunk < static_cast<uint8_t>(n - 1))
                                        ? packet_header->command_fields.unicast_scatter_write.chunk_size[chunk]
                                        : static_cast<uint16_t>(total - src_offset);
        tt::tt_fabric::a2a::experimental::fabric_multicast_noc_unicast_write(
            devs.ids,
            devs.n,
            mesh_id,
            src_addr + src_offset,
            chunk_size,
            tt::tt_fabric::NocUnicastCommandHeader{
                packet_header->command_fields.unicast_scatter_write.noc_address[chunk]});
        src_offset += chunk_size;
    }
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_scatter_write_with_state<UpdateMask>(
        &slot.sender, packet_header, src_addr, noc_unicast_scatter_command_header, packet_size_bytes);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    packet_header->dst_start_chip_id = dst_dev_id;
    packet_header->dst_start_mesh_id = dst_mesh_id;
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE;
    packet_header->mcast_params[0] = ranges.e;
    packet_header->mcast_params[1] = ranges.w;
    packet_header->mcast_params[2] = ranges.n;
    packet_header->mcast_params[3] = ranges.s;
    if constexpr (
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs) ||
        has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes)) {
        packet_header->command_fields.unicast_scatter_write.chunk_count = command_header.chunk_count;
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs)) {
        for (uint8_t i = 0; i < command_header.chunk_count; ++i) {
            packet_header->command_fields.unicast_scatter_write.noc_address[i] = command_header.noc_address[i];
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes)) {
        const uint8_t sz_count = static_cast<uint8_t>(command_header.chunk_count - 1);
        for (uint8_t i = 0; i < sz_count; ++i) {
            packet_header->command_fields.unicast_scatter_write.chunk_size[i] = command_header.chunk_size[i];
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    auto& slot = connection_manager.get(route_id);
    fabric_multicast_noc_scatter_write_set_state<UpdateMask>(
        packet_header,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        *ranges,
        command_header,
        packet_size_bytes);
#else
    static_assert(sizeof(CommandHeaderT) == 0, Horizon CM multicast requires FABRIC_2D or FABRIC_ALL_TO_ALL);
#endif
}

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

FORCE_INLINE void fabric_multicast_noc_unicast_inline_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    [[maybe_unused]] CheckFabricSenderType<FabricSenderType> check;
    [[maybe_unused]] auto* _ci = client_interface;
    [[maybe_unused]] auto* _ph = packet_header;
    const auto devs = mcast_range_to_dst_dev_ids(dst_dev_id, dst_mesh_id, ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_fused_unicast_with_atomic_inc(
        devs.ids, devs.n, dst_mesh_id, src_addr, size, noc_fused_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    const auto devs = mcast_range_to_dst_dev_ids(static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, *ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_fused_unicast_with_atomic_inc(
        devs.ids, devs.n, slot.dst_mesh_id, src_addr, size, noc_fused_unicast_atomic_inc_command_header);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    [[maybe_unused]] CheckFabricSenderType<FabricSenderType> check;
    [[maybe_unused]] auto* _ci = client_interface;
    [[maybe_unused]] auto* _ph = packet_header;
    const auto devs = mcast_range_to_dst_dev_ids(dst_dev_id, dst_mesh_id, ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_fused_scatter_write_atomic_inc(
        devs.ids, devs.n, dst_mesh_id, src_addr, size, noc_unicast_scatter_atomic_inc_fused_command_header);
}

FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    const auto devs = mcast_range_to_dst_dev_ids(static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, *ranges);
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_fused_scatter_write_atomic_inc(
        devs.ids, devs.n, slot.dst_mesh_id, src_addr, size, noc_unicast_scatter_atomic_inc_fused_command_header);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
    [[maybe_unused]] auto* _ci = client_interface;
    horizon_detail::populate_fused_scatter_atomic_inc<UpdateMask>(
        packet_header, packet_size_bytes, noc_unicast_scatter_atomic_inc_fused_command_header);
    const uint16_t mesh_id = packet_header->dst_start_mesh_id;
    const auto devs = mcast_range_to_dst_dev_ids(
        static_cast<uint8_t>(packet_header->dst_start_chip_id), mesh_id, horizon_detail::load_mcast_ranges(packet_header));
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_fused_scatter_write_atomic_inc(
        devs.ids,
        devs.n,
        mesh_id,
        src_addr,
        packet_header->payload_size_bytes,
        horizon_detail::stored_fused_scatter_atomic_inc(packet_header));
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state<UpdateMask>(
        &slot.sender,
        packet_header,
        src_addr,
        noc_unicast_scatter_atomic_inc_fused_command_header,
        packet_size_bytes);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    horizon_detail::set_dst(packet_header, dst_dev_id, dst_mesh_id);
    horizon_detail::store_mcast_ranges(packet_header, ranges);
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE;
    horizon_detail::populate_fused_scatter_atomic_inc<UpdateMask>(packet_header, packet_size_bytes, command_header);
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state<UpdateMask>(
        packet_header,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        *ranges,
        command_header,
        packet_size_bytes);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    [[maybe_unused]] auto* _ci = client_interface;
    horizon_detail::populate_fused_atomic_inc<UpdateMask>(
        packet_header, packet_size_bytes, noc_fused_unicast_atomic_inc_command_header);
    const uint16_t mesh_id = packet_header->dst_start_mesh_id;
    const auto devs = mcast_range_to_dst_dev_ids(
        static_cast<uint8_t>(packet_header->dst_start_chip_id), mesh_id, horizon_detail::load_mcast_ranges(packet_header));
    tt::tt_fabric::a2a::experimental::fabric_multicast_noc_fused_unicast_with_atomic_inc(
        devs.ids,
        devs.n,
        mesh_id,
        src_addr,
        packet_header->payload_size_bytes,
        horizon_detail::stored_fused_atomic_inc(packet_header));
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<UpdateMask>(
        &slot.sender, packet_header, src_addr, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    horizon_detail::set_dst(packet_header, dst_dev_id, dst_mesh_id);
    horizon_detail::store_mcast_ranges(packet_header, ranges);
    packet_header->noc_send_type = tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC;
    horizon_detail::populate_fused_atomic_inc<UpdateMask>(packet_header, packet_size_bytes, command_header);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
#if defined(FABRIC_2D) || defined(FABRIC_ALL_TO_ALL)
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UpdateMask>(
        packet_header,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        *ranges,
        command_header,
        packet_size_bytes);
#else
    ASSERT(false);  // Horizon ConnectionManager APIs require FABRIC_2D or FABRIC_ALL_TO_ALL
#endif
}

// ============================================================================
// Addrgen API Overloads
// ============================================================================

// Unicast Write Addrgen Overloads
template <typename FabricSenderType, typename AddrGenType>
FORCE_INLINE void fabric_unicast_noc_unicast_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint32_t offset) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastWriteUpdateMask UpdateMask, typename FabricSenderType, typename AddrGenType, typename>
FORCE_INLINE void fabric_unicast_noc_unicast_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint32_t offset) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastWriteUpdateMask UpdateMask, typename AddrGenType, typename>
FORCE_INLINE void fabric_unicast_noc_unicast_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint32_t offset) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

// Fused Unicast Write + Atomic Inc Addrgen Overloads
template <typename FabricSenderType, typename AddrGenType>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint64_t semaphore_noc_address,
    uint16_t val,
    uint32_t offset,
    bool flush) {
    /* TODO: To be implemented (tracked in issue #63264) */
    ASSERT(false);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename AddrGenType, typename>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint64_t semaphore_noc_address,
    uint16_t val,
    uint32_t offset,
    bool flush) {
    /* TODO: To be implemented (tracked in issue #63264) */
    ASSERT(false);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename AddrGenType, typename>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint64_t semaphore_noc_address,
    uint16_t val,
    uint32_t offset,
    bool flush) {
    /* TODO: To be implemented (tracked in issue #63264) */
    ASSERT(false);
}

template <typename FabricSenderType, typename AddrGenType>
FORCE_INLINE void fabric_unicast_noc_scatter_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id0,
    uint32_t page_id1,
    uint32_t offset0,
    uint32_t offset1) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename FabricSenderType, typename AddrGenType, typename>
FORCE_INLINE void fabric_unicast_noc_scatter_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id0,
    uint32_t page_id1,
    uint32_t offset0,
    uint32_t offset1) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename AddrGenType, typename>
FORCE_INLINE void fabric_unicast_noc_scatter_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const AddrGenType& addrgen,
    uint32_t page_id0,
    uint32_t page_id1,
    uint32_t offset0,
    uint32_t offset1) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <typename FabricSenderType, typename AddrGenType>
FORCE_INLINE void fabric_multicast_noc_unicast_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint32_t offset) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastWriteUpdateMask UpdateMask, typename FabricSenderType, typename AddrGenType, typename>
FORCE_INLINE void fabric_multicast_noc_unicast_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint32_t offset) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastWriteUpdateMask UpdateMask, typename AddrGenType, typename>
FORCE_INLINE void fabric_multicast_noc_unicast_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint32_t offset) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <typename FabricSenderType, typename AddrGenType>
FORCE_INLINE void fabric_multicast_noc_scatter_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id0,
    uint32_t page_id1,
    uint32_t offset0,
    uint32_t offset1) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename FabricSenderType, typename AddrGenType, typename>
FORCE_INLINE void fabric_multicast_noc_scatter_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id0,
    uint32_t page_id1,
    uint32_t offset0,
    uint32_t offset1) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename AddrGenType, typename>
FORCE_INLINE void fabric_multicast_noc_scatter_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    const AddrGenType& addrgen,
    uint32_t page_id0,
    uint32_t page_id1,
    uint32_t offset0,
    uint32_t offset1) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <typename FabricSenderType, typename AddrGenType>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint64_t semaphore_noc_address,
    uint16_t val,
    uint32_t offset,
    bool flush) {
    /* TODO: To be implemented (tracked in issue #63264) */
    ASSERT(false);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename AddrGenType, typename>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint64_t semaphore_noc_address,
    uint16_t val,
    uint32_t offset,
    bool flush) {
    /* TODO: To be implemented (tracked in issue #63264) */
    ASSERT(false);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename AddrGenType, typename>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint64_t semaphore_noc_address,
    uint16_t val,
    uint32_t offset,
    bool flush) {
    /* TODO: To be implemented (tracked in issue #63264) */
    ASSERT(false);
}

}  // namespace tt::tt_fabric::mesh::experimental
