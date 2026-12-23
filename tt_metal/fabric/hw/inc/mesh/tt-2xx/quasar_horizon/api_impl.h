// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Horizon (Quasar 2xx) mesh API implementation.
// Uses Horizon crossbar routing via fabric_flat_address_routing_l1_info_t::flat_addr + noc_async_write.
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

using namespace tt::tt_fabric::common::experimental;
namespace tt::tt_fabric::mesh::experimental {

// ATT endpoint parameters for Horizon x2 (values from horizon_2x3_att_config.h).
// Defined here as constexpr to avoid pulling in the config header into kernel code.
static constexpr uint32_t HORIZON_ATT_WORKER_GRID_X = 2;
static constexpr uint32_t HORIZON_ATT_ENDPOINT_SHIFT = 26;
static constexpr uint64_t HORIZON_ATT_OFFSET_MASK = (uint64_t(1) << HORIZON_ATT_ENDPOINT_SHIFT) - 1;
// A cross-chip routing table entry is a tile's 4 MB slot of flat addresses, its whole L1.
static constexpr uint64_t HORIZON_TILE_SLOT_BYTES = uint64_t(1) << 22;

namespace horizon_detail {
// Decodes a Horizon ATT-encoded noc_address (bits [25:0] = local offset, bits [31:26] = ATT selector)
// and looks up the flat crossbar address for the given destination device and mesh.
static FORCE_INLINE uint64_t
resolve_destination_flat_address(uint64_t att_noc_addr, uint8_t dst_dev_id, uint16_t dst_mesh_id) {
    const uint64_t local_offset = att_noc_addr & HORIZON_ATT_OFFSET_MASK;
    const uint32_t selector = static_cast<uint32_t>((att_noc_addr >> HORIZON_ATT_ENDPOINT_SHIFT) & 0x3F);
    const uint32_t tile_x = selector % HORIZON_ATT_WORKER_GRID_X;
    const uint32_t tile_y = selector / HORIZON_ATT_WORKER_GRID_X;
    ASSERT(dst_mesh_id < tt::tt_fabric::MAX_HORIZON_MESHES);
    ASSERT(dst_dev_id < tt::tt_fabric::MAX_HORIZON_DEVS_PER_MESH);
    ASSERT(tile_x < HORIZON_ATT_WORKER_GRID_X);
    ASSERT(tile_y < tt::tt_fabric::MAX_HORIZON_NOC_Y);
    const auto* rt =
        reinterpret_cast<const tt_l1_ptr tt::tt_fabric::fabric_flat_address_routing_l1_info_t*>(ROUTING_TABLE_BASE);
    const uint64_t base = rt->flat_addr[dst_mesh_id][dst_dev_id][tile_x][tile_y];
    ASSERT(base != 0);  // unfilled routing table slot
    return base + local_offset;
}

// A routing table entry is a REMOTE address on the sender's own device and a GLOBAL one on any other.
static FORCE_INLINE bool is_global(uint64_t flat_addr) {
    return (flat_addr >> tt::tt_fabric::HORIZON_GLOBAL_WINDOW_MASK_BITS) ==
           (tt::tt_fabric::HORIZON_GLOBAL_WINDOW_COMPARE >> tt::tt_fabric::HORIZON_GLOBAL_WINDOW_MASK_BITS);
}

static FORCE_INLINE const tt_l1_ptr tt::tt_fabric::fabric_flat_address_routing_l1_info_t* routing_table() {
    return reinterpret_cast<const tt_l1_ptr tt::tt_fabric::fabric_flat_address_routing_l1_info_t*>(ROUTING_TABLE_BASE);
}

// Adds val to the 32-bit word at a routing table flat address.
static FORCE_INLINE void atomic_inc_flat(uint64_t flat, uint32_t val) {
    if (!is_global(flat)) {
        // On the sender's own device, the NoC increments the word itself.
        noc_semaphore_inc(flat, val);
        return;
    }
    // Another device's word: the NOC2AXI it is reached through turns a write to its posted-atomic window into an
    // increment by the written value. The window sits at a fixed offset from the word's unicast flat address.
    ASSERT(routing_table()->atomic_window_offset != 0);
    noc_inline_dw_write(flat + routing_table()->atomic_window_offset, val);
}

// Writes size bytes from src_addr to an ATT-encoded NoC address on another (or this) device.
static FORCE_INLINE void write(
    uint32_t src_addr, uint64_t noc_addr, uint8_t dst_dev_id, uint16_t dst_mesh_id, uint32_t size) {
    ASSERT((noc_addr & HORIZON_ATT_OFFSET_MASK) + size <= HORIZON_TILE_SLOT_BYTES);
    noc_async_write(src_addr, resolve_destination_flat_address(noc_addr, dst_dev_id, dst_mesh_id), size);
}

// Adds val to the 32-bit word at an ATT-encoded NoC address. With flush, this core's earlier writes land before
// the increment does, so a receiver that sees the increment also sees the data.
static FORCE_INLINE void atomic_inc(
    uint64_t noc_addr, uint8_t dst_dev_id, uint16_t dst_mesh_id, uint32_t val, bool flush) {
    if (flush) {
        // The payload write and the increment go through different crossbar windows, so their order is not
        // guaranteed; wait for the writes' acks rather than only for them to leave this core.
        noc_async_write_barrier();
    }
    atomic_inc_flat(resolve_destination_flat_address(noc_addr, dst_dev_id, dst_mesh_id), val);
}

// Fused unicast write + atomic increment: the write, a flush, then the increment.
static FORCE_INLINE void fused_unicast_write_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    uint64_t noc_addr,
    uint64_t semaphore_noc_addr,
    uint32_t val) {
    write(src_addr, noc_addr, dst_dev_id, dst_mesh_id, size);
    atomic_inc(semaphore_noc_addr, dst_dev_id, dst_mesh_id, val, /*flush=*/true);
}

// Fused scatter write + atomic increment: two chunks (the second takes the rest of size), a flush, then the
// increment.
static FORCE_INLINE void fused_scatter_write_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    uint64_t noc_addr_0,
    uint64_t noc_addr_1,
    uint32_t chunk_size_0,
    uint64_t semaphore_noc_addr,
    uint32_t val) {
    static_assert(NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS == 2, "Horizon fused scatter expects 2 chunks");
    ASSERT(chunk_size_0 > 0 && chunk_size_0 < size);
    write(src_addr, noc_addr_0, dst_dev_id, dst_mesh_id, chunk_size_0);
    write(src_addr + chunk_size_0, noc_addr_1, dst_dev_id, dst_mesh_id, size - chunk_size_0);
    atomic_inc(semaphore_noc_addr, dst_dev_id, dst_mesh_id, val, /*flush=*/true);
}

// This device's id within its mesh.
static FORCE_INLINE uint32_t my_device_id() { return routing_table()->my_device_id; }

// Destination devices of a same-mesh fabric multicast. As in the tt-1xx 2D fabric, the multicast is anchored at
// the sender's own device and covers the rectangle of its E/W/N/S extents, without the sender itself.
struct McastDevList {
    uint8_t ids[tt::tt_fabric::MAX_HORIZON_DEVS_PER_MESH];
    uint8_t n;
};

static FORCE_INLINE McastDevList mcast_dst_dev_ids(const MeshMcastRange& ranges) {
    const uint32_t ew = routing_table()->mesh_ew_dim;
    const uint32_t ns = routing_table()->mesh_ns_dim;
    ASSERT(ew > 0 && ns > 0);
    const uint32_t me = my_device_id();
    const uint32_t x = me % ew;
    const uint32_t y = me / ew;
    ASSERT(x + ranges.e < ew && x >= ranges.w && y + ranges.s < ns && y >= ranges.n);
    McastDevList out{};
    for (uint32_t row = y - ranges.n; row <= y + ranges.s; ++row) {
        for (uint32_t col = x - ranges.w; col <= x + ranges.e; ++col) {
            const uint32_t id = row * ew + col;
            if (id != me) {
                out.ids[out.n++] = static_cast<uint8_t>(id);
            }
        }
    }
    return out;
}

// Multicast ranges live in the packet header between set_state and with_state.
static FORCE_INLINE void store_mcast_ranges(volatile PACKET_HEADER_TYPE* packet_header, const MeshMcastRange& r) {
    packet_header->mcast_params_64 = (uint64_t(r.s) << 48) | (uint64_t(r.n) << 32) | (uint64_t(r.w) << 16) | r.e;
}

static FORCE_INLINE MeshMcastRange load_mcast_ranges(volatile PACKET_HEADER_TYPE* packet_header) {
    return MeshMcastRange{
        static_cast<uint8_t>(packet_header->mcast_params[0]),
        static_cast<uint8_t>(packet_header->mcast_params[1]),
        static_cast<uint8_t>(packet_header->mcast_params[2]),
        static_cast<uint8_t>(packet_header->mcast_params[3])};
}

// set_state field population. Horizon resolves addresses at send time, so headers hold the caller's ATT-encoded
// NoC addresses unchanged.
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

// Same layout as the tt-1xx fused scatter header: noc_address[0..1] are the write chunks, noc_address[2] the
// semaphore, chunk_size[0] the first chunk and chunk_size[2] the increment value. The second chunk takes the
// rest of the payload when sent.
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

// Sends what a set_state header holds, to the devices given.
static FORCE_INLINE void send_atomic_inc_state(
    volatile PACKET_HEADER_TYPE* packet_header, const uint8_t* dev_ids, uint8_t num_devs) {
    const uint16_t mesh_id = packet_header->dst_start_mesh_id;
    const uint64_t addr = packet_header->command_fields.unicast_seminc.noc_address;
    const uint32_t val = packet_header->command_fields.unicast_seminc.val;
    const bool flush = packet_header->command_fields.unicast_seminc.flush;
    for (uint8_t i = 0; i < num_devs; ++i) {
        atomic_inc(addr, dev_ids[i], mesh_id, val, flush);
    }
}

static FORCE_INLINE void send_fused_atomic_inc_state(
    volatile PACKET_HEADER_TYPE* packet_header, const uint8_t* dev_ids, uint8_t num_devs, uint32_t src_addr) {
    const uint16_t mesh_id = packet_header->dst_start_mesh_id;
    for (uint8_t i = 0; i < num_devs; ++i) {
        fused_unicast_write_atomic_inc(
            dev_ids[i],
            mesh_id,
            src_addr,
            packet_header->payload_size_bytes,
            packet_header->command_fields.unicast_seminc_fused.noc_address,
            packet_header->command_fields.unicast_seminc_fused.semaphore_noc_address,
            packet_header->command_fields.unicast_seminc_fused.val);
    }
}

static FORCE_INLINE void send_fused_scatter_atomic_inc_state(
    volatile PACKET_HEADER_TYPE* packet_header, const uint8_t* dev_ids, uint8_t num_devs, uint32_t src_addr) {
    constexpr uint8_t kSem = NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS;
    const uint16_t mesh_id = packet_header->dst_start_mesh_id;
    for (uint8_t i = 0; i < num_devs; ++i) {
        fused_scatter_write_atomic_inc(
            dev_ids[i],
            mesh_id,
            src_addr,
            packet_header->payload_size_bytes,
            packet_header->command_fields.unicast_scatter_write.noc_address[0],
            packet_header->command_fields.unicast_scatter_write.noc_address[1],
            packet_header->command_fields.unicast_scatter_write.chunk_size[0],
            packet_header->command_fields.unicast_scatter_write.noc_address[kSem],
            packet_header->command_fields.unicast_scatter_write.chunk_size[kSem]);
    }
}

static FORCE_INLINE void set_dst(volatile PACKET_HEADER_TYPE* packet_header, uint8_t dst_dev_id, uint16_t dst_mesh_id) {
    // HybridMeshPacketHeader::dst_start_chip_id/dst_start_mesh_id repurposed as dst_dev_id/dst_mesh_id for Horizon
    // crossbar routing.
    packet_header->dst_start_chip_id = dst_dev_id;
    packet_header->dst_start_mesh_id = dst_mesh_id;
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

    const uint64_t noc_addr = noc_unicast_command_header.noc_address;
    const uint64_t local_offset = noc_addr & HORIZON_ATT_OFFSET_MASK;
    ASSERT(local_offset + size <= HORIZON_TILE_SLOT_BYTES);
    const uint64_t remote_addr = horizon_detail::resolve_destination_flat_address(noc_addr, dst_dev_id, dst_mesh_id);
    noc_async_write(src_addr, remote_addr, size);
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
#ifdef FABRIC_2D
    auto& slot = connection_manager.get(route_id);
    fabric_unicast_noc_unicast_write<decltype(slot.sender), SetRoute>(
        &slot.sender,
        (volatile PACKET_HEADER_TYPE*)nullptr,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        src_addr,
        size,
        noc_unicast_command_header);
#else
    static_assert(!SetRoute, "Horizon ConnectionManager unicast write requires FABRIC_2D");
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
    ASSERT(
        (packet_header->command_fields.unicast_write.noc_address & HORIZON_ATT_OFFSET_MASK) +
            packet_header->payload_size_bytes <=
        HORIZON_TILE_SLOT_BYTES);
    const uint64_t flat = horizon_detail::resolve_destination_flat_address(
        packet_header->command_fields.unicast_write.noc_address,
        static_cast<uint8_t>(packet_header->dst_start_chip_id),
        packet_header->dst_start_mesh_id);
    noc_async_write(src_addr, flat, packet_header->payload_size_bytes);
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
#ifdef FABRIC_2D
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    auto& slot = connection_manager.get(route_id);
    fabric_unicast_noc_unicast_write_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, command_header, packet_size_bytes);
#else
    static_assert(sizeof(CommandHeaderT) == 0, "Horizon ConnectionManager set_state requires FABRIC_2D");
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
    horizon_detail::atomic_inc(
        noc_unicast_atomic_inc_command_header.noc_address,
        dst_dev_id,
        dst_mesh_id,
        noc_unicast_atomic_inc_command_header.val,
        noc_unicast_atomic_inc_command_header.flush);
}

FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    auto& slot = connection_manager.get(route_id);
    fabric_unicast_noc_unicast_atomic_inc<decltype(slot.sender)>(
        &slot.sender,
        (volatile PACKET_HEADER_TYPE*)nullptr,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        noc_unicast_atomic_inc_command_header);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    [[maybe_unused]] auto* _ci = client_interface;
    horizon_detail::populate_atomic_inc<UpdateMask>(packet_header, noc_unicast_atomic_inc_command_header);
    const uint8_t dev_id = static_cast<uint8_t>(packet_header->dst_start_chip_id);
    horizon_detail::send_atomic_inc_state(packet_header, &dev_id, 1);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_unicast_atomic_inc_with_state<UpdateMask>(
        &slot.sender, packet_header, noc_unicast_atomic_inc_command_header);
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
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_unicast_atomic_inc_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, command_header);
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
    uint32_t src_offset = 0;
    const uint8_t chunk_count = noc_unicast_scatter_command_header.chunk_count;
    ASSERT(chunk_count >= NOC_SCATTER_WRITE_MIN_CHUNKS && chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS);
    for (uint8_t i = 0; i < chunk_count; ++i) {
        const uint16_t chunk_size = (i < static_cast<uint8_t>(chunk_count - 1))
                                        ? noc_unicast_scatter_command_header.chunk_size[i]
                                        : static_cast<uint16_t>(size - src_offset);
        ASSERT(
            (noc_unicast_scatter_command_header.noc_address[i] & HORIZON_ATT_OFFSET_MASK) + chunk_size <=
            HORIZON_TILE_SLOT_BYTES);
        const uint64_t flat = horizon_detail::resolve_destination_flat_address(
            noc_unicast_scatter_command_header.noc_address[i], dst_dev_id, dst_mesh_id);
        noc_async_write(src_addr + src_offset, flat, chunk_size);
        src_offset += chunk_size;
    }
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_scatter_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
#ifdef FABRIC_2D
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_scatter_write<decltype(slot.sender), SetRoute>(
        &slot.sender,
        packet_header,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        src_addr,
        size,
        noc_unicast_scatter_command_header);
#else
    static_assert(!SetRoute, "Horizon ConnectionManager scatter write requires FABRIC_2D");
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
    const auto& hdr = noc_unicast_scatter_atomic_inc_fused_command_header;
    horizon_detail::fused_scatter_write_atomic_inc(
        dst_dev_id,
        dst_mesh_id,
        src_addr,
        size,
        hdr.noc_address[0],
        hdr.noc_address[1],
        hdr.chunk_size[0],
        hdr.semaphore_noc_address,
        hdr.val);
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    auto& slot = connection_manager.get(route_id);
    fabric_unicast_noc_fused_scatter_write_atomic_inc<decltype(slot.sender), SetRoute>(
        &slot.sender,
        (volatile PACKET_HEADER_TYPE*)nullptr,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        src_addr,
        size,
        noc_unicast_scatter_atomic_inc_fused_command_header);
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
    const uint8_t dev_id = static_cast<uint8_t>(packet_header->dst_start_chip_id);
    horizon_detail::send_fused_scatter_atomic_inc_state(packet_header, &dev_id, 1, src_addr);
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state<UpdateMask>(
        &slot.sender,
        packet_header,
        src_addr,
        noc_unicast_scatter_atomic_inc_fused_command_header,
        packet_size_bytes);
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
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, command_header, packet_size_bytes);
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
    const uint8_t n = packet_header->command_fields.unicast_scatter_write.chunk_count;
    const uint8_t dev_id = static_cast<uint8_t>(packet_header->dst_start_chip_id);
    const uint16_t mesh_id = packet_header->dst_start_mesh_id;
    const uint16_t total = packet_header->payload_size_bytes;
    uint32_t src_offset = 0;
    for (uint8_t i = 0; i < n; ++i) {
        const uint16_t chunk_size = (i < static_cast<uint8_t>(n - 1))
                                        ? packet_header->command_fields.unicast_scatter_write.chunk_size[i]
                                        : static_cast<uint16_t>(total - src_offset);
        ASSERT(
            (packet_header->command_fields.unicast_scatter_write.noc_address[i] & HORIZON_ATT_OFFSET_MASK) +
                chunk_size <=
            HORIZON_TILE_SLOT_BYTES);
        const uint64_t flat = horizon_detail::resolve_destination_flat_address(
            packet_header->command_fields.unicast_scatter_write.noc_address[i], dev_id, mesh_id);
        noc_async_write(src_addr + src_offset, flat, chunk_size);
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
#ifdef FABRIC_2D
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    auto& slot = connection_manager.get(route_id);
    fabric_unicast_noc_scatter_write_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, command_header, packet_size_bytes);
#else
    static_assert(sizeof(CommandHeaderT) == 0, "Horizon ConnectionManager set_state requires FABRIC_2D");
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
    horizon_detail::fused_unicast_write_atomic_inc(
        dst_dev_id,
        dst_mesh_id,
        src_addr,
        size,
        noc_fused_unicast_atomic_inc_command_header.noc_address,
        noc_fused_unicast_atomic_inc_command_header.semaphore_noc_address,
        noc_fused_unicast_atomic_inc_command_header.val);
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    auto& slot = connection_manager.get(route_id);
    fabric_unicast_noc_fused_unicast_with_atomic_inc<decltype(slot.sender), SetRoute>(
        &slot.sender,
        (volatile PACKET_HEADER_TYPE*)nullptr,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        src_addr,
        size,
        noc_fused_unicast_atomic_inc_command_header);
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
    const uint8_t dev_id = static_cast<uint8_t>(packet_header->dst_start_chip_id);
    horizon_detail::send_fused_atomic_inc_state(packet_header, &dev_id, 1, src_addr);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<UpdateMask>(
        &slot.sender, packet_header, src_addr, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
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
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, command_header, packet_size_bytes);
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
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

FORCE_INLINE void fabric_multicast_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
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
    // Horizon reaches every device over the crossbar: there are no root outputs to fan out over, so a branch is a
    // plain same-mesh multicast from this device.
    auto& slot = connection_manager.get(route_id);
    fabric_multicast_noc_unicast_atomic_inc<decltype(slot.sender)>(
        &slot.sender,
        (volatile PACKET_HEADER_TYPE*)nullptr,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        branch,
        noc_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_multicast_source_inject_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange& branch,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    // Horizon reaches every device over the crossbar: there are no root outputs to fan out over, so a branch is a
    // plain same-mesh multicast from this device.
    auto& slot = connection_manager.get(route_id);
    fabric_multicast_noc_fused_unicast_with_atomic_inc<decltype(slot.sender), false>(
        &slot.sender,
        (volatile PACKET_HEADER_TYPE*)nullptr,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        branch,
        src_addr,
        size,
        noc_fused_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_multicast_source_inject_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange& branch,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    // Horizon reaches every device over the crossbar: there are no root outputs to fan out over, so a branch is a
    // plain same-mesh multicast from this device.
    auto& slot = connection_manager.get(route_id);
    fabric_multicast_noc_fused_scatter_write_atomic_inc<decltype(slot.sender), false>(
        &slot.sender,
        (volatile PACKET_HEADER_TYPE*)nullptr,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        branch,
        src_addr,
        size,
        noc_unicast_scatter_atomic_inc_fused_command_header);
}
#endif

template <UnicastWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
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
    // dst_dev_id is unused: a same-mesh multicast is anchored at the sender.
    const auto devs = horizon_detail::mcast_dst_dev_ids(ranges);
    for (uint8_t i = 0; i < devs.n; ++i) {
        horizon_detail::atomic_inc(
            noc_unicast_atomic_inc_command_header.noc_address,
            devs.ids[i],
            dst_mesh_id,
            noc_unicast_atomic_inc_command_header.val,
            noc_unicast_atomic_inc_command_header.flush);
    }
}

FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    auto& slot = connection_manager.get(route_id);
    fabric_multicast_noc_unicast_atomic_inc<decltype(slot.sender)>(
        &slot.sender,
        (volatile PACKET_HEADER_TYPE*)nullptr,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        *ranges,
        noc_unicast_atomic_inc_command_header);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    [[maybe_unused]] auto* _ci = client_interface;
    horizon_detail::populate_atomic_inc<UpdateMask>(packet_header, noc_unicast_atomic_inc_command_header);
    const auto devs = horizon_detail::mcast_dst_dev_ids(horizon_detail::load_mcast_ranges(packet_header));
    horizon_detail::send_atomic_inc_state(packet_header, devs.ids, devs.n);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_unicast_atomic_inc_with_state<UpdateMask>(
        &slot.sender, packet_header, noc_unicast_atomic_inc_command_header);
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
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_unicast_atomic_inc_set_state<UpdateMask>(
        packet_header, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id, *ranges, command_header);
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
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

FORCE_INLINE void fabric_multicast_noc_scatter_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    /* TODO: To be implemented (tracked in issue #61516) */
    ASSERT(false);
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
    // dst_dev_id is unused: a same-mesh multicast is anchored at the sender.
    const auto devs = horizon_detail::mcast_dst_dev_ids(ranges);
    for (uint8_t i = 0; i < devs.n; ++i) {
        horizon_detail::fused_unicast_write_atomic_inc(
            devs.ids[i],
            dst_mesh_id,
            src_addr,
            size,
            noc_fused_unicast_atomic_inc_command_header.noc_address,
            noc_fused_unicast_atomic_inc_command_header.semaphore_noc_address,
            noc_fused_unicast_atomic_inc_command_header.val);
    }
}

FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    auto& slot = connection_manager.get(route_id);
    fabric_multicast_noc_fused_unicast_with_atomic_inc<decltype(slot.sender), true>(
        &slot.sender,
        (volatile PACKET_HEADER_TYPE*)nullptr,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        *ranges,
        src_addr,
        size,
        noc_fused_unicast_atomic_inc_command_header);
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
    // dst_dev_id is unused: a same-mesh multicast is anchored at the sender.
    const auto& hdr = noc_unicast_scatter_atomic_inc_fused_command_header;
    const auto devs = horizon_detail::mcast_dst_dev_ids(ranges);
    for (uint8_t i = 0; i < devs.n; ++i) {
        horizon_detail::fused_scatter_write_atomic_inc(
            devs.ids[i],
            dst_mesh_id,
            src_addr,
            size,
            hdr.noc_address[0],
            hdr.noc_address[1],
            hdr.chunk_size[0],
            hdr.semaphore_noc_address,
            hdr.val);
    }
}

FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    auto& slot = connection_manager.get(route_id);
    fabric_multicast_noc_fused_scatter_write_atomic_inc<decltype(slot.sender), true>(
        &slot.sender,
        (volatile PACKET_HEADER_TYPE*)nullptr,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        *ranges,
        src_addr,
        size,
        noc_unicast_scatter_atomic_inc_fused_command_header);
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
    const auto devs = horizon_detail::mcast_dst_dev_ids(horizon_detail::load_mcast_ranges(packet_header));
    horizon_detail::send_fused_scatter_atomic_inc_state(packet_header, devs.ids, devs.n, src_addr);
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state<UpdateMask>(
        &slot.sender,
        packet_header,
        src_addr,
        noc_unicast_scatter_atomic_inc_fused_command_header,
        packet_size_bytes);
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
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state<UpdateMask>(
        packet_header,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        *ranges,
        command_header,
        packet_size_bytes);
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
    const auto devs = horizon_detail::mcast_dst_dev_ids(horizon_detail::load_mcast_ranges(packet_header));
    horizon_detail::send_fused_atomic_inc_state(packet_header, devs.ids, devs.n, src_addr);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<UpdateMask>(
        &slot.sender, packet_header, src_addr, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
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
    auto& slot = connection_manager.get(route_id);
    volatile PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::header_table[route_id].first;
    fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UpdateMask>(
        packet_header,
        static_cast<uint8_t>(slot.dst_dev_id),
        slot.dst_mesh_id,
        *ranges,
        command_header,
        packet_size_bytes);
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
