// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar Saturn implementation of the mesh (2D) fabric API (included by mesh/api.h under
// ARCH_QUASAR && IP_VARIANT_SATURN). Every declaration in mesh/api.h is defined here, with its exact signature.
//
// Saturn reaches every fabric node in one hop, so a 2D route only names destinations. Each call translates it into a
// peer mask (saturn/route_translation.hpp) from this core's node and the logical mesh shape in its worker connection
// record, and forwards to the Saturn a2a implementation, as Horizon's mesh implementation forwards to its a2a one
// (see saturn/fabric_api_saturn.hpp):
// - Unicast: chip dst_dev_id (= row * ew_dim + col) of mesh dst_mesh_id (Saturn is one mesh: 0). A destination on this
//   core's own node is written by this core.
// - Multicast (MeshMcastRange): the rectangle the 2D action-map encoder delivers to, measured from the sender: the
//   sender's row (n = s = 0) or the n rows north and s rows south of it, times the sender's column plus e columns east
//   and w west; never the sender itself unless a torus lap lands on it. The anchor (dst_dev_id) only names the mesh for
//   a same-mesh send. A Torus wraps; a Mesh extent past an edge is an error (ASSERT).
// - Source-inject multicast: one branch, one request (the router fans out; there is no per-direction injection).
// - client_interface and packet_header: only the stateful calls use the header (command fields, payload size, the
//   route resolved into peer_mask by _set_state). Every call, stateful or not,
//   publishes through SaturnWorkerSender::publish() under the sender's own transaction id (as the a2a calls do).
// - Connection-manager calls take each connection's destination from the connection (FABRIC_2D builds: the manager
//   carries dst_dev_id / dst_mesh_id only there, as on every fabric), and are defined only on FABRIC_2D builds.
// - Addrgen calls send a whole page as one call (the a2a layer splits payloads above 32 KiB); the stateful ones split
// it
//   into pieces of at most 32 KiB, since a header's payload size is 16-bit.
// - Completion follows the a2a rules (src reusable on return, per-DM ordering).
//
// Definitions only: default template and function arguments live on the declarations in mesh/api.h.

#include <cstdint>
#include <type_traits>

#include "hostdev/fabric_edm_packet_header.hpp"
#include "hostdev/saturn_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/api_common.h"
#include "tt_metal/fabric/hw/inc/mesh/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/saturn/fabric_api_saturn.hpp"

static_assert(
    std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::SaturnPacketHeader>,
    "Quasar Saturn device builds use SaturnPacketHeader as PACKET_HEADER_TYPE");

using namespace tt::tt_fabric::common::experimental;
namespace tt::tt_fabric::mesh::experimental {

namespace saturn_mesh {

namespace api = tt::tt_fabric::saturn::api;
using Op = api::StatefulOp;

FORCE_INLINE uint32_t unicast_mask(uint8_t dst_dev_id, uint16_t dst_mesh_id) {
    return api::mesh_unicast_mask(dst_dev_id, dst_mesh_id);
}

FORCE_INLINE uint32_t mcast_mask(uint16_t dst_mesh_id, const MeshMcastRange& ranges) {
    return api::mesh_mcast_mask(dst_mesh_id, ranges.e, ranges.w, ranges.n, ranges.s);
}

// The mask a non-stateful unicast sends to: its destination, or (SetRoute = false) the route already in the header.
template <bool SetRoute>
FORCE_INLINE uint32_t
unicast_route(volatile PACKET_HEADER_TYPE* packet_header, uint8_t dst_dev_id, uint16_t dst_mesh_id) {
    if constexpr (SetRoute) {
        return unicast_mask(dst_dev_id, dst_mesh_id);
    } else {
        return api::route_mask(packet_header, 0);
    }
}

template <bool SetRoute>
FORCE_INLINE uint32_t
mcast_route(volatile PACKET_HEADER_TYPE* packet_header, uint16_t dst_mesh_id, const MeshMcastRange& ranges) {
    if constexpr (SetRoute) {
        return mcast_mask(dst_mesh_id, ranges);
    } else {
        return api::route_mask(packet_header, 0);
    }
}

// A stateful write of `size` bytes from `src_addr` to `noc_address`, in pieces a header can describe. Every piece but
// the last is a plain write; the last is op `last_op` built by `last` (a write or a fused write + increment).
template <typename SenderT>
FORCE_INLINE void stateful_write_pieces(
    SenderT* sender,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    uint64_t noc_address,
    uint32_t size,
    uint32_t& last_src,
    uint64_t& last_noc,
    uint32_t& last_size) {
    while (size > api::kMaxStatefulPieceBytes) {
        // A piece is a plain write whatever the header describes; the write and fused write keep their destination in
        // the same command-field word, so the header's own op is restored afterwards.
        const auto send_type = packet_header->noc_send_type;
        packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_WRITE;
        api::with_state<Op::UnicastWrite, UnicastWriteUpdateMask::DstAddr | UnicastWriteUpdateMask::PayloadSize>(
            sender,
            packet_header,
            src_addr,
            tt::tt_fabric::NocUnicastCommandHeader{noc_address},
            static_cast<uint16_t>(api::kMaxStatefulPieceBytes));
        packet_header->noc_send_type = send_type;
        src_addr += api::kMaxStatefulPieceBytes;
        noc_address += api::kMaxStatefulPieceBytes;
        size -= api::kMaxStatefulPieceBytes;
    }
    last_src = src_addr;
    last_noc = noc_address;
    last_size = size;
}

FORCE_INLINE uint16_t capped_piece(uint32_t size) {
    return static_cast<uint16_t>(size > api::kMaxStatefulPieceBytes ? api::kMaxStatefulPieceBytes : size);
}

}  // namespace saturn_mesh

// ============================================================================
// Unicast write
// ============================================================================

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_unicast_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    (void)client_interface;
    saturn_mesh::api::send<saturn_mesh::Op::UnicastWrite>(
        saturn_mesh::unicast_route<SetRoute>(packet_header, dst_dev_id, dst_mesh_id),
        src_addr,
        size,
        noc_unicast_command_header);
}

template <UnicastWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::api::with_state<saturn_mesh::Op::UnicastWrite, UpdateMask>(
        client_interface, packet_header, src_addr, noc_unicast_command_header, packet_size_bytes);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::api::set_state<saturn_mesh::Op::UnicastWrite, UpdateMask>(
        packet_header, saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id), command_header, packet_size_bytes);
}

// ============================================================================
// Unicast atomic inc
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    (void)client_interface;
    (void)packet_header;
    saturn_mesh::api::send<saturn_mesh::Op::AtomicInc>(
        saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id), 0, 0, noc_unicast_atomic_inc_command_header);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    saturn_mesh::api::with_state<saturn_mesh::Op::AtomicInc, UpdateMask>(
        client_interface, packet_header, 0, noc_unicast_atomic_inc_command_header, 0);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header) {
    saturn_mesh::api::set_state<saturn_mesh::Op::AtomicInc, UpdateMask>(
        packet_header, saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id), command_header, 0);
}

// ============================================================================
// Unicast scatter write
// ============================================================================

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_scatter_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
    (void)client_interface;
    saturn_mesh::api::send<saturn_mesh::Op::ScatterWrite>(
        saturn_mesh::unicast_route<SetRoute>(packet_header, dst_dev_id, dst_mesh_id),
        src_addr,
        size,
        noc_unicast_scatter_command_header);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::api::with_state<saturn_mesh::Op::ScatterWrite, UpdateMask>(
        client_interface, packet_header, src_addr, noc_unicast_scatter_command_header, packet_size_bytes);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::api::set_state<saturn_mesh::Op::ScatterWrite, UpdateMask>(
        packet_header, saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id), command_header, packet_size_bytes);
}

// ============================================================================
// Unicast fused scatter write + atomic inc
// ============================================================================

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    (void)client_interface;
    saturn_mesh::api::send<saturn_mesh::Op::FusedScatterWriteAtomicInc>(
        saturn_mesh::unicast_route<SetRoute>(packet_header, dst_dev_id, dst_mesh_id),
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
    saturn_mesh::api::with_state<saturn_mesh::Op::FusedScatterWriteAtomicInc, UpdateMask>(
        client_interface,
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
    saturn_mesh::api::set_state<saturn_mesh::Op::FusedScatterWriteAtomicInc, UpdateMask>(
        packet_header, saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id), command_header, packet_size_bytes);
}

// ============================================================================
// Unicast inline write
// ============================================================================

template <typename FabricSenderType>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header) {
    (void)client_interface;
    (void)packet_header;
    saturn_mesh::api::send<saturn_mesh::Op::InlineWrite>(
        saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id), 0, 0, noc_unicast_inline_write_command_header);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    saturn_mesh::api::with_state<saturn_mesh::Op::InlineWrite, UpdateMask>(
        client_interface, packet_header, 0, noc_unicast_inline_write_command_header, 0);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header) {
    saturn_mesh::api::set_state<saturn_mesh::Op::InlineWrite, UpdateMask>(
        packet_header, saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id), command_header, 0);
}

// ============================================================================
// Unicast fused write + atomic inc
// ============================================================================

template <typename FabricSenderType, bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    (void)client_interface;
    saturn_mesh::api::send<saturn_mesh::Op::FusedWriteAtomicInc>(
        saturn_mesh::unicast_route<SetRoute>(packet_header, dst_dev_id, dst_mesh_id),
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
    saturn_mesh::api::with_state<saturn_mesh::Op::FusedWriteAtomicInc, UpdateMask>(
        client_interface, packet_header, src_addr, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::api::set_state<saturn_mesh::Op::FusedWriteAtomicInc, UpdateMask>(
        packet_header, saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id), command_header, packet_size_bytes);
}

// ============================================================================
// Multicast
// ============================================================================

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
    (void)client_interface;
    (void)dst_dev_id;
    saturn_mesh::api::send<saturn_mesh::Op::UnicastWrite>(
        saturn_mesh::mcast_route<SetRoute>(packet_header, dst_mesh_id, ranges),
        src_addr,
        size,
        noc_unicast_command_header);
}

template <UnicastWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::api::with_state<saturn_mesh::Op::UnicastWrite, UpdateMask>(
        client_interface, packet_header, src_addr, noc_unicast_command_header, packet_size_bytes);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)dst_dev_id;
    saturn_mesh::api::set_state<saturn_mesh::Op::UnicastWrite, UpdateMask>(
        packet_header, saturn_mesh::mcast_mask(dst_mesh_id, ranges), command_header, packet_size_bytes);
}

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    (void)client_interface;
    (void)packet_header;
    (void)dst_dev_id;
    saturn_mesh::api::send<saturn_mesh::Op::AtomicInc>(
        saturn_mesh::mcast_mask(dst_mesh_id, ranges), 0, 0, noc_unicast_atomic_inc_command_header);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    saturn_mesh::api::with_state<saturn_mesh::Op::AtomicInc, UpdateMask>(
        client_interface, packet_header, 0, noc_unicast_atomic_inc_command_header, 0);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header) {
    (void)dst_dev_id;
    saturn_mesh::api::set_state<saturn_mesh::Op::AtomicInc, UpdateMask>(
        packet_header, saturn_mesh::mcast_mask(dst_mesh_id, ranges), command_header, 0);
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
    (void)client_interface;
    (void)packet_header;
    (void)dst_dev_id;
    saturn_mesh::api::send<saturn_mesh::Op::ScatterWrite>(
        saturn_mesh::mcast_mask(dst_mesh_id, ranges), src_addr, size, noc_unicast_scatter_command_header);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::api::with_state<saturn_mesh::Op::ScatterWrite, UpdateMask>(
        client_interface, packet_header, src_addr, noc_unicast_scatter_command_header, packet_size_bytes);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)dst_dev_id;
    saturn_mesh::api::set_state<saturn_mesh::Op::ScatterWrite, UpdateMask>(
        packet_header, saturn_mesh::mcast_mask(dst_mesh_id, ranges), command_header, packet_size_bytes);
}

template <typename FabricSenderType>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header) {
    (void)client_interface;
    (void)packet_header;
    (void)dst_dev_id;
    saturn_mesh::api::send<saturn_mesh::Op::InlineWrite>(
        saturn_mesh::mcast_mask(dst_mesh_id, ranges), 0, 0, noc_unicast_inline_write_command_header);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    saturn_mesh::api::with_state<saturn_mesh::Op::InlineWrite, UpdateMask>(
        client_interface, packet_header, 0, noc_unicast_inline_write_command_header, 0);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header) {
    (void)dst_dev_id;
    saturn_mesh::api::set_state<saturn_mesh::Op::InlineWrite, UpdateMask>(
        packet_header, saturn_mesh::mcast_mask(dst_mesh_id, ranges), command_header, 0);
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
    (void)client_interface;
    (void)dst_dev_id;
    saturn_mesh::api::send<saturn_mesh::Op::FusedWriteAtomicInc>(
        saturn_mesh::mcast_route<SetRoute>(packet_header, dst_mesh_id, ranges),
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
    (void)client_interface;
    (void)dst_dev_id;
    saturn_mesh::api::send<saturn_mesh::Op::FusedScatterWriteAtomicInc>(
        saturn_mesh::mcast_route<SetRoute>(packet_header, dst_mesh_id, ranges),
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
    saturn_mesh::api::with_state<saturn_mesh::Op::FusedScatterWriteAtomicInc, UpdateMask>(
        client_interface,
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
    (void)dst_dev_id;
    saturn_mesh::api::set_state<saturn_mesh::Op::FusedScatterWriteAtomicInc, UpdateMask>(
        packet_header, saturn_mesh::mcast_mask(dst_mesh_id, ranges), command_header, packet_size_bytes);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::api::with_state<saturn_mesh::Op::FusedWriteAtomicInc, UpdateMask>(
        client_interface, packet_header, src_addr, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const MeshMcastRange& ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    (void)dst_dev_id;
    saturn_mesh::api::set_state<saturn_mesh::Op::FusedWriteAtomicInc, UpdateMask>(
        packet_header, saturn_mesh::mcast_mask(dst_mesh_id, ranges), command_header, packet_size_bytes);
}

// ============================================================================
// Connection-manager calls. The manager carries each connection's destination (dst_dev_id / dst_mesh_id) only on
// FABRIC_2D builds, as on every fabric, so these are defined only there; a non-FABRIC_2D kernel that calls one fails
// to build (always-inline call to an undefined function).
// ============================================================================

#if defined(FABRIC_2D)

namespace saturn_mesh {

// For each connection of the route: its header and destination chip.
template <typename Fn>
FORCE_INLINE void for_each_connection(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager, uint8_t route_id, Fn&& fn) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t i) {
        const auto& slot = connection_manager.get(i);
        fn(packet_header, i, static_cast<uint8_t>(slot.dst_dev_id), slot.dst_mesh_id);
    });
}

}  // namespace saturn_mesh

// Source inject: the branch's rectangle from this node, as one request (nothing to inject per direction: the router
// reaches every node directly).
FORCE_INLINE void fabric_multicast_source_inject_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange& branch,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    (void)connection_manager;
    (void)route_id;
    saturn_mesh::api::send<saturn_mesh::Op::UnicastWrite>(
        saturn_mesh::mcast_mask(0, branch), src_addr, size, noc_unicast_command_header);
}

FORCE_INLINE void fabric_multicast_source_inject_noc_unicast_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange& branch,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    (void)connection_manager;
    (void)route_id;
    saturn_mesh::api::send<saturn_mesh::Op::AtomicInc>(
        saturn_mesh::mcast_mask(0, branch), 0, 0, noc_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_multicast_source_inject_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange& branch,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    (void)connection_manager;
    (void)route_id;
    saturn_mesh::api::send<saturn_mesh::Op::FusedWriteAtomicInc>(
        saturn_mesh::mcast_mask(0, branch), src_addr, size, noc_fused_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_multicast_source_inject_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange& branch,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    (void)connection_manager;
    (void)route_id;
    saturn_mesh::api::send<saturn_mesh::Op::FusedScatterWriteAtomicInc>(
        saturn_mesh::mcast_mask(0, branch), src_addr, size, noc_unicast_scatter_atomic_inc_fused_command_header);
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t, uint8_t dev, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::UnicastWrite>(
            saturn_mesh::unicast_route<SetRoute>(h, dev, mesh), src_addr, size, noc_unicast_command_header);
    });
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t) {
        saturn_mesh::api::update<saturn_mesh::Op::UnicastWrite, UpdateMask>(
            packet_header, noc_unicast_command_header, packet_size_bytes);
        saturn_mesh::api::publish_stateful_from_record<saturn_mesh::Op::UnicastWrite>(packet_header, 0, src_addr);
    });
    (void)connection_manager;
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t, uint8_t dev, uint16_t mesh) {
        fabric_unicast_noc_unicast_write_set_state<UpdateMask>(h, dev, mesh, command_header, packet_size_bytes);
    });
}

FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto*, uint8_t, uint8_t dev, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::AtomicInc>(
            saturn_mesh::unicast_mask(dev, mesh), 0, 0, noc_unicast_atomic_inc_command_header);
    });
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t) {
        saturn_mesh::api::update<saturn_mesh::Op::AtomicInc, UpdateMask>(
            packet_header, noc_unicast_atomic_inc_command_header, 0);
        saturn_mesh::api::publish_stateful_from_record<saturn_mesh::Op::AtomicInc>(packet_header, 0, 0);
    });
    (void)connection_manager;
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager, uint8_t route_id, CommandHeaderT command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t, uint8_t dev, uint16_t mesh) {
        fabric_unicast_noc_unicast_atomic_inc_set_state<UpdateMask>(h, dev, mesh, command_header);
    });
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_scatter_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t, uint8_t dev, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::ScatterWrite>(
            saturn_mesh::unicast_route<SetRoute>(h, dev, mesh), src_addr, size, noc_unicast_scatter_command_header);
    });
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t, uint8_t dev, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::FusedScatterWriteAtomicInc>(
            saturn_mesh::unicast_route<SetRoute>(h, dev, mesh),
            src_addr,
            size,
            noc_unicast_scatter_atomic_inc_fused_command_header);
    });
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t) {
        saturn_mesh::api::update<saturn_mesh::Op::FusedScatterWriteAtomicInc, UpdateMask>(
            packet_header, noc_unicast_scatter_atomic_inc_fused_command_header, packet_size_bytes);
        saturn_mesh::api::publish_stateful_from_record<saturn_mesh::Op::FusedScatterWriteAtomicInc>(
            packet_header, 0, src_addr);
    });
    (void)connection_manager;
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t, uint8_t dev, uint16_t mesh) {
        fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state<UpdateMask>(
            h, dev, mesh, command_header, packet_size_bytes);
    });
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t) {
        saturn_mesh::api::update<saturn_mesh::Op::ScatterWrite, UpdateMask>(
            packet_header, noc_unicast_scatter_command_header, packet_size_bytes);
        saturn_mesh::api::publish_stateful_from_record<saturn_mesh::Op::ScatterWrite>(packet_header, 0, src_addr);
    });
    (void)connection_manager;
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_scatter_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t, uint8_t dev, uint16_t mesh) {
        fabric_unicast_noc_scatter_write_set_state<UpdateMask>(h, dev, mesh, command_header, packet_size_bytes);
    });
}

FORCE_INLINE void fabric_unicast_noc_unicast_inline_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto*, uint8_t, uint8_t dev, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::InlineWrite>(
            saturn_mesh::unicast_mask(dev, mesh), 0, 0, noc_unicast_inline_write_command_header);
    });
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t) {
        saturn_mesh::api::update<saturn_mesh::Op::InlineWrite, UpdateMask>(
            packet_header, noc_unicast_inline_write_command_header, 0);
        saturn_mesh::api::publish_stateful_from_record<saturn_mesh::Op::InlineWrite>(packet_header, 0, 0);
    });
    (void)connection_manager;
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_unicast_inline_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager, uint8_t route_id, CommandHeaderT command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t, uint8_t dev, uint16_t mesh) {
        fabric_unicast_noc_unicast_inline_write_set_state<UpdateMask>(h, dev, mesh, command_header);
    });
}

template <bool SetRoute>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t, uint8_t dev, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::FusedWriteAtomicInc>(
            saturn_mesh::unicast_route<SetRoute>(h, dev, mesh),
            src_addr,
            size,
            noc_fused_unicast_atomic_inc_command_header);
    });
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    PacketHeaderPool::for_each_header(route_id, [&](volatile PACKET_HEADER_TYPE* packet_header, uint8_t) {
        saturn_mesh::api::update<saturn_mesh::Op::FusedWriteAtomicInc, UpdateMask>(
            packet_header, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
        saturn_mesh::api::publish_stateful_from_record<saturn_mesh::Op::FusedWriteAtomicInc>(
            packet_header, 0, src_addr);
    });
    (void)connection_manager;
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t, uint8_t dev, uint16_t mesh) {
        fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<UpdateMask>(
            h, dev, mesh, command_header, packet_size_bytes);
    });
}

FORCE_INLINE void fabric_multicast_noc_unicast_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto*, uint8_t i, uint8_t, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::UnicastWrite>(
            saturn_mesh::mcast_mask(mesh, ranges[i]), src_addr, size, noc_unicast_command_header);
    });
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    fabric_unicast_noc_unicast_write_with_state<UpdateMask>(
        connection_manager, route_id, src_addr, noc_unicast_command_header, packet_size_bytes);
}

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t i, uint8_t dev, uint16_t mesh) {
        fabric_multicast_noc_unicast_write_set_state<UpdateMask>(
            h, dev, mesh, ranges[i], command_header, packet_size_bytes);
    });
}

FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto*, uint8_t i, uint8_t, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::AtomicInc>(
            saturn_mesh::mcast_mask(mesh, ranges[i]), 0, 0, noc_unicast_atomic_inc_command_header);
    });
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    fabric_unicast_noc_unicast_atomic_inc_with_state<UpdateMask>(
        connection_manager, route_id, noc_unicast_atomic_inc_command_header);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t i, uint8_t dev, uint16_t mesh) {
        fabric_multicast_noc_unicast_atomic_inc_set_state<UpdateMask>(h, dev, mesh, ranges[i], command_header);
    });
}

FORCE_INLINE void fabric_multicast_noc_scatter_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto*, uint8_t i, uint8_t, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::ScatterWrite>(
            saturn_mesh::mcast_mask(mesh, ranges[i]), src_addr, size, noc_unicast_scatter_command_header);
    });
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    fabric_unicast_noc_scatter_write_with_state<UpdateMask>(
        connection_manager, route_id, src_addr, noc_unicast_scatter_command_header, packet_size_bytes);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t i, uint8_t dev, uint16_t mesh) {
        fabric_multicast_noc_scatter_write_set_state<UpdateMask>(
            h, dev, mesh, ranges[i], command_header, packet_size_bytes);
    });
}

FORCE_INLINE void fabric_multicast_noc_unicast_inline_write(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto*, uint8_t i, uint8_t, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::InlineWrite>(
            saturn_mesh::mcast_mask(mesh, ranges[i]), 0, 0, noc_unicast_inline_write_command_header);
    });
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    fabric_unicast_noc_unicast_inline_write_with_state<UpdateMask>(
        connection_manager, route_id, noc_unicast_inline_write_command_header);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t i, uint8_t dev, uint16_t mesh) {
        fabric_multicast_noc_unicast_inline_write_set_state<UpdateMask>(h, dev, mesh, ranges[i], command_header);
    });
}

FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto*, uint8_t i, uint8_t, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::FusedWriteAtomicInc>(
            saturn_mesh::mcast_mask(mesh, ranges[i]), src_addr, size, noc_fused_unicast_atomic_inc_command_header);
    });
}

FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto*, uint8_t i, uint8_t, uint16_t mesh) {
        saturn_mesh::api::send<saturn_mesh::Op::FusedScatterWriteAtomicInc>(
            saturn_mesh::mcast_mask(mesh, ranges[i]),
            src_addr,
            size,
            noc_unicast_scatter_atomic_inc_fused_command_header);
    });
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_atomic_inc_fused_command_header,
    uint16_t packet_size_bytes) {
    fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state<UpdateMask>(
        connection_manager, route_id, src_addr, noc_unicast_scatter_atomic_inc_fused_command_header, packet_size_bytes);
}

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t i, uint8_t dev, uint16_t mesh) {
        fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state<UpdateMask>(
            h, dev, mesh, ranges[i], command_header, packet_size_bytes);
    });
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<UpdateMask>(
        connection_manager, route_id, src_addr, noc_fused_unicast_atomic_inc_command_header, packet_size_bytes);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state(
    tt::tt_fabric::RoutingPlaneConnectionManager& connection_manager,
    uint8_t route_id,
    const MeshMcastRange* ranges,
    CommandHeaderT command_header,
    uint16_t packet_size_bytes) {
    saturn_mesh::for_each_connection(connection_manager, route_id, [&](auto* h, uint8_t i, uint8_t dev, uint16_t mesh) {
        fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UpdateMask>(
            h, dev, mesh, ranges[i], command_header, packet_size_bytes);
    });
}

#endif  // FABRIC_2D

// ============================================================================
// Addrgen overloads: one page (two for scatter) through an address generator.
// ============================================================================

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
    (void)client_interface;
    (void)packet_header;
    saturn_mesh::api::send<saturn_mesh::Op::UnicastWrite>(
        saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id),
        src_addr,
        tt::tt_fabric::addrgen_detail::get_page_size(addrgen),
        tt::tt_fabric::NocUnicastCommandHeader{
            tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id, offset)});
}

// The page in stateful pieces of at most 32 KiB, from the header's route.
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
    (void)dst_dev_id;
    (void)dst_mesh_id;
    uint32_t last_src;
    uint64_t last_noc;
    uint32_t last_size;
    saturn_mesh::stateful_write_pieces(
        client_interface,
        packet_header,
        src_addr,
        tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id, offset),
        tt::tt_fabric::addrgen_detail::get_page_size(addrgen),
        last_src,
        last_noc,
        last_size);
    saturn_mesh::api::with_state<saturn_mesh::Op::UnicastWrite, UpdateMask>(
        client_interface,
        packet_header,
        last_src,
        tt::tt_fabric::NocUnicastCommandHeader{last_noc},
        static_cast<uint16_t>(last_size));
}

template <UnicastWriteUpdateMask UpdateMask, typename AddrGenType, typename>
FORCE_INLINE void fabric_unicast_noc_unicast_write_set_state(
    volatile PACKET_HEADER_TYPE* packet_header,
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    const AddrGenType& addrgen,
    uint32_t page_id,
    uint32_t offset) {
    fabric_unicast_noc_unicast_write_set_state<UpdateMask>(
        packet_header,
        dst_dev_id,
        dst_mesh_id,
        tt::tt_fabric::NocUnicastCommandHeader{
            tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id, offset)},
        saturn_mesh::capped_piece(tt::tt_fabric::addrgen_detail::get_page_size(addrgen)));
}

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
    (void)client_interface;
    (void)packet_header;
    saturn_mesh::api::send<saturn_mesh::Op::FusedWriteAtomicInc>(
        saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id),
        src_addr,
        tt::tt_fabric::addrgen_detail::get_page_size(addrgen),
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
            tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id, offset),
            semaphore_noc_address,
            val,
            flush});
}

// Every piece but the last is a plain write; the last carries the increment.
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
    (void)dst_dev_id;
    (void)dst_mesh_id;
    uint32_t last_src;
    uint64_t last_noc;
    uint32_t last_size;
    saturn_mesh::stateful_write_pieces(
        client_interface,
        packet_header,
        src_addr,
        tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id, offset),
        tt::tt_fabric::addrgen_detail::get_page_size(addrgen),
        last_src,
        last_noc,
        last_size);
    saturn_mesh::api::with_state<saturn_mesh::Op::FusedWriteAtomicInc, UpdateMask>(
        client_interface,
        packet_header,
        last_src,
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{last_noc, semaphore_noc_address, val, flush},
        static_cast<uint16_t>(last_size));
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
    fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<UpdateMask>(
        packet_header,
        dst_dev_id,
        dst_mesh_id,
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
            tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id, offset),
            semaphore_noc_address,
            val,
            flush},
        saturn_mesh::capped_piece(tt::tt_fabric::addrgen_detail::get_page_size(addrgen)));
}

namespace saturn_mesh {

// Two pages as one scatter write when they fit one request, else as two writes.
FORCE_INLINE bool pages_fit_one_scatter(uint32_t page_size) {
    return page_size * 2 <= tt::tt_fabric::a2a::experimental::detail::kMaxScatterPayloadBytes;
}

template <typename AddrGenType>
FORCE_INLINE tt::tt_fabric::NocUnicastScatterCommandHeader two_page_scatter(
    const AddrGenType& addrgen, uint32_t page_id0, uint32_t page_id1, uint32_t offset0, uint32_t offset1) {
    return tt::tt_fabric::NocUnicastScatterCommandHeader(
        {tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id0, offset0),
         tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id1, offset1)},
        {static_cast<uint16_t>(tt::tt_fabric::addrgen_detail::get_page_size(addrgen))});
}

template <typename AddrGenType>
FORCE_INLINE void send_two_pages(
    uint32_t mask,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id0,
    uint32_t page_id1,
    uint32_t offset0,
    uint32_t offset1) {
    const uint32_t page_size = tt::tt_fabric::addrgen_detail::get_page_size(addrgen);
    if (pages_fit_one_scatter(page_size)) {
        api::send<Op::ScatterWrite>(
            mask, src_addr, page_size * 2, two_page_scatter(addrgen, page_id0, page_id1, offset0, offset1));
    } else {
        api::send<Op::UnicastWrite>(
            mask,
            src_addr,
            page_size,
            tt::tt_fabric::NocUnicastCommandHeader{
                tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id0, offset0)});
        api::send<Op::UnicastWrite>(
            mask,
            src_addr + page_size,
            page_size,
            tt::tt_fabric::NocUnicastCommandHeader{
                tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id1, offset1)});
    }
}

// The stateful form, on the header's route. Pages that do not fit one scatter go as stateful write pieces.
template <UnicastScatterWriteUpdateMask UpdateMask, typename SenderT, typename AddrGenType>
FORCE_INLINE void two_pages_with_state(
    SenderT* sender,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    const AddrGenType& addrgen,
    uint32_t page_id0,
    uint32_t page_id1,
    uint32_t offset0,
    uint32_t offset1) {
    const uint32_t page_size = tt::tt_fabric::addrgen_detail::get_page_size(addrgen);
    if (pages_fit_one_scatter(page_size)) {
        api::with_state<Op::ScatterWrite, UpdateMask>(
            sender,
            packet_header,
            src_addr,
            two_page_scatter(addrgen, page_id0, page_id1, offset0, offset1),
            static_cast<uint16_t>(page_size * 2));
        return;
    }
    const auto send_type = packet_header->noc_send_type;
    packet_header->noc_send_type = tt::tt_fabric::NOC_UNICAST_WRITE;
    for (uint32_t p = 0; p < 2; p++) {
        uint32_t last_src;
        uint64_t last_noc;
        uint32_t last_size;
        stateful_write_pieces(
            sender,
            packet_header,
            src_addr + p * page_size,
            tt::tt_fabric::addrgen_detail::get_noc_address(
                addrgen, p == 0 ? page_id0 : page_id1, p == 0 ? offset0 : offset1),
            page_size,
            last_src,
            last_noc,
            last_size);
        api::with_state<Op::UnicastWrite, UnicastWriteUpdateMask::DstAddr | UnicastWriteUpdateMask::PayloadSize>(
            sender,
            packet_header,
            last_src,
            tt::tt_fabric::NocUnicastCommandHeader{last_noc},
            static_cast<uint16_t>(last_size));
    }
    packet_header->noc_send_type = send_type;
}

}  // namespace saturn_mesh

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
    (void)client_interface;
    (void)packet_header;
    saturn_mesh::send_two_pages(
        saturn_mesh::unicast_mask(dst_dev_id, dst_mesh_id), src_addr, addrgen, page_id0, page_id1, offset0, offset1);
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
    (void)dst_dev_id;
    (void)dst_mesh_id;
    saturn_mesh::two_pages_with_state<UpdateMask>(
        client_interface, packet_header, src_addr, addrgen, page_id0, page_id1, offset0, offset1);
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
    const uint32_t page_size = tt::tt_fabric::addrgen_detail::get_page_size(addrgen);
    fabric_unicast_noc_scatter_write_set_state<UpdateMask>(
        packet_header,
        dst_dev_id,
        dst_mesh_id,
        saturn_mesh::two_page_scatter(addrgen, page_id0, page_id1, offset0, offset1),
        saturn_mesh::capped_piece(page_size * 2));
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
    (void)client_interface;
    (void)packet_header;
    (void)dst_dev_id;
    saturn_mesh::api::send<saturn_mesh::Op::UnicastWrite>(
        saturn_mesh::mcast_mask(dst_mesh_id, ranges),
        src_addr,
        tt::tt_fabric::addrgen_detail::get_page_size(addrgen),
        tt::tt_fabric::NocUnicastCommandHeader{
            tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id, offset)});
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
    (void)ranges;
    fabric_unicast_noc_unicast_write_with_state<UpdateMask>(
        client_interface, packet_header, dst_dev_id, dst_mesh_id, src_addr, addrgen, page_id, offset);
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
    fabric_multicast_noc_unicast_write_set_state<UpdateMask>(
        packet_header,
        dst_dev_id,
        dst_mesh_id,
        ranges,
        tt::tt_fabric::NocUnicastCommandHeader{
            tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id, offset)},
        saturn_mesh::capped_piece(tt::tt_fabric::addrgen_detail::get_page_size(addrgen)));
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
    (void)client_interface;
    (void)packet_header;
    (void)dst_dev_id;
    saturn_mesh::send_two_pages(
        saturn_mesh::mcast_mask(dst_mesh_id, ranges), src_addr, addrgen, page_id0, page_id1, offset0, offset1);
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
    (void)dst_dev_id;
    (void)dst_mesh_id;
    (void)ranges;
    saturn_mesh::two_pages_with_state<UpdateMask>(
        client_interface, packet_header, src_addr, addrgen, page_id0, page_id1, offset0, offset1);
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
    const uint32_t page_size = tt::tt_fabric::addrgen_detail::get_page_size(addrgen);
    fabric_multicast_noc_scatter_write_set_state<UpdateMask>(
        packet_header,
        dst_dev_id,
        dst_mesh_id,
        ranges,
        saturn_mesh::two_page_scatter(addrgen, page_id0, page_id1, offset0, offset1),
        saturn_mesh::capped_piece(page_size * 2));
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
    (void)client_interface;
    (void)packet_header;
    (void)dst_dev_id;
    saturn_mesh::api::send<saturn_mesh::Op::FusedWriteAtomicInc>(
        saturn_mesh::mcast_mask(dst_mesh_id, ranges),
        src_addr,
        tt::tt_fabric::addrgen_detail::get_page_size(addrgen),
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
            tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id, offset),
            semaphore_noc_address,
            val,
            flush});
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
    fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<UpdateMask>(
        client_interface, packet_header, 0, 0, src_addr, addrgen, page_id, semaphore_noc_address, val, offset, flush);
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
    fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UpdateMask>(
        packet_header,
        dst_dev_id,
        dst_mesh_id,
        ranges,
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
            tt::tt_fabric::addrgen_detail::get_noc_address(addrgen, page_id, offset),
            semaphore_noc_address,
            val,
            flush},
        saturn_mesh::capped_piece(tt::tt_fabric::addrgen_detail::get_page_size(addrgen)));
}

}  // namespace tt::tt_fabric::mesh::experimental
