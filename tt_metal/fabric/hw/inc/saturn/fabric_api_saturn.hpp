// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared device-side plumbing of the linear (1D) and mesh (2D) fabric API implementations on Saturn
// (linear/tt-2xx/quasar_saturn/api_impl.h, mesh/tt-2xx/quasar_saturn/api_impl.h). Not a public API.
//
// Every call translates its route into a peer mask (route_translation.hpp) from this core's own fabric node and the
// logical shape in its worker connection record, then hands the mask to the Saturn a2a implementation
// (a2a/tt-2xx/quasar_saturn/api_impl.h), which publishes one request to this DM's router queue and writes a
// destination on this core's own node itself. So the linear and mesh calls complete exactly like the a2a ones: a call
// that carries a payload returns once the router has read the payload, so the source may be reused on return.
//
// Stateful calls (_set_state, then _with_state) keep their state in the caller's packet header, as on every other
// fabric: the command fields, payload size and route. A 1D route is kept unresolved (line_route_*) until _with_state
// knows its sender's direction; a 2D route is resolved into peer_mask by _set_state. _with_state forwards to the a2a op
// like a non-stateful call, so every call publishes through SaturnWorkerSender::publish() under the sender's own
// transaction id. The header carries no transaction-id state.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "api/debug/assert.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "hostdev/saturn_packet_header.hpp"
#include "hostdevcommon/fabric_common.h"
#include "tt_metal/fabric/hw/inc/api_common.h"
#include "tt_metal/fabric/hw/inc/a2a/api.h"
#include "tt_metal/fabric/hw/inc/saturn/route_translation.hpp"
#include "tt_metal/fabric/hw/inc/saturn/router_types.hpp"
#include "tt_metal/fabric/hw/inc/saturn/saturn_worker_sender.hpp"

namespace tt::tt_fabric::saturn::api {

static_assert(
    eth_chan_directions::EAST == kRouteEast && eth_chan_directions::WEST == kRouteWest &&
        eth_chan_directions::NORTH == kRouteNorth && eth_chan_directions::SOUTH == kRouteSouth,
    "route_translation.hpp numbers directions as eth_chan_directions");

using Header = volatile tt::tt_fabric::SaturnPacketHeader;
namespace a2a_detail = tt::tt_fabric::a2a::experimental::detail;
using namespace tt::tt_fabric::common::experimental;

// ---- This core's node and the system's logical shape (host-filled worker connection record) ----

FORCE_INLINE LogicalTopology logical_topology() {
    volatile tt_l1_ptr SaturnWorkerConnectionL1* record = worker_connection_record();
    return LogicalTopology{record->num_nodes, record->mesh_ew_dim, record->mesh_ns_dim, record->mesh_wrap};
}

FORCE_INLINE uint32_t local_node() { return worker_connection_record()->local_node; }

// ---- Route -> peer mask. An invalid route (off an unwrapped edge, zero hops / range, another mesh) is an error. ----

FORCE_INLINE uint32_t line_mask(uint8_t direction, uint32_t start_distance, uint32_t range) {
    const uint32_t mask = line_peer_mask(logical_topology(), local_node(), direction, start_distance, range);
    ASSERT(mask != 0);
    return mask;
}

// Sparse 1D multicast: bit i of `hops` names the node i + 1 hops along `direction`.
FORCE_INLINE uint32_t sparse_line_mask(uint8_t direction, uint16_t hops) {
    ASSERT(hops != 0);
    uint32_t mask = 0;
    for (uint32_t i = 0; i < 16; i++) {
        if ((hops >> i) & 1u) {
            mask |= line_mask(direction, i + 1, 1);
        }
    }
    return mask;
}

FORCE_INLINE uint32_t mesh_unicast_mask(uint32_t dst_dev_id, uint32_t dst_mesh_id) {
    const uint32_t mask = mesh_unicast_peer_mask(logical_topology(), dst_dev_id, dst_mesh_id);
    ASSERT(mask != 0);
    return mask;
}

// MeshMcastRange extents around this core's node. A same-mesh rectangle is measured from the sender (as the 2D
// action-map encoder does), so the anchor names only the mesh.
FORCE_INLINE uint32_t mesh_mcast_mask(uint32_t dst_mesh_id, uint8_t e, uint8_t w, uint8_t n, uint8_t s) {
    ASSERT(dst_mesh_id == 0);
    const uint32_t mask = dst_mesh_id == 0 ? mesh_mcast_peer_mask(logical_topology(), local_node(), e, w, n, s) : 0;
    ASSERT(mask != 0);
    return mask;
}

// The direction a linear API client_interface walks: a SaturnWorkerSender's `direction`.
template <typename SenderT, typename = void>
struct has_direction : std::false_type {};
template <typename SenderT>
struct has_direction<SenderT, std::void_t<decltype(std::declval<const SenderT&>().direction)>> : std::true_type {};

template <typename SenderT>
FORCE_INLINE uint8_t sender_direction(const SenderT* sender) {
    static_assert(
        has_direction<SenderT>::value,
        "Saturn linear API: client_interface must be a tt::tt_fabric::saturn::SaturnWorkerSender (its `direction` "
        "names the way hop counts walk)");
    return static_cast<uint8_t>(sender->direction);
}

// ---- Stateful header route ----

FORCE_INLINE void set_line_route(Header* header, uint8_t start_distance, uint8_t range) {
    header->to_chip_line_route(start_distance, range);
}

FORCE_INLINE void set_peer_route(Header* header, uint32_t mask) { header->to_chip_peer_multicast(mask); }

FORCE_INLINE uint32_t route_mask(Header* header, uint8_t direction) {
    if (header->line_route_kind == tt::tt_fabric::SaturnPacketHeader::kLineRoutePending) {
        return line_mask(direction, header->line_route_start, header->line_route_range);
    }
    return header->peer_mask;
}

// ---- Command field updates (the UpdateMask contract of api_common.h). Destination NoC addresses are stored as given:
// Quasar has one NoC, so a caller's get_noc_addr() result is already in the router's coordinate frame. ----

template <UnicastWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void update_unicast_write(Header* header, const CommandHeaderT& command, uint16_t packet_size_bytes) {
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !has_flag(UpdateMask, UnicastWriteUpdateMask::DstAddr),
            "UnicastWriteUpdateMask requires command_header but std::nullptr_t was provided");
    }
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::DstAddr)) {
        header->command_fields.unicast_write.noc_address = command.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::PayloadSize)) {
        header->payload_size_bytes = packet_size_bytes;
    }
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void update_atomic_inc(Header* header, const CommandHeaderT& command) {
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !has_flag(UpdateMask, UnicastAtomicIncUpdateMask::DstAddr) &&
                !has_flag(UpdateMask, UnicastAtomicIncUpdateMask::Val) &&
                !has_flag(UpdateMask, UnicastAtomicIncUpdateMask::Flush),
            "UnicastAtomicIncUpdateMask requires command_header but std::nullptr_t was provided");
    }
    if constexpr (has_flag(UpdateMask, UnicastAtomicIncUpdateMask::DstAddr)) {
        header->command_fields.unicast_seminc.noc_address = command.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastAtomicIncUpdateMask::Val)) {
        header->command_fields.unicast_seminc.val = command.val;
    }
    if constexpr (has_flag(UpdateMask, UnicastAtomicIncUpdateMask::Flush)) {
        header->command_fields.unicast_seminc.flush = command.flush;
    }
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void update_inline_write(Header* header, const CommandHeaderT& command) {
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !has_flag(UpdateMask, UnicastInlineWriteUpdateMask::DstAddr) &&
                !has_flag(UpdateMask, UnicastInlineWriteUpdateMask::Value),
            "UnicastInlineWriteUpdateMask requires command_header but std::nullptr_t was provided");
    }
    if constexpr (has_flag(UpdateMask, UnicastInlineWriteUpdateMask::DstAddr)) {
        header->command_fields.unicast_inline_write.noc_address = command.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastInlineWriteUpdateMask::Value)) {
        header->command_fields.unicast_inline_write.value = command.value;
    }
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void update_fused_atomic_inc(Header* header, const CommandHeaderT& command, uint16_t packet_size_bytes) {
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::WriteDstAddr) &&
                !has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::SemaphoreAddr) &&
                !has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::Val) &&
                !has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::Flush),
            "UnicastFusedAtomicIncUpdateMask requires command_header but std::nullptr_t was provided");
    }
    auto& fused = header->command_fields.unicast_seminc_fused;
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::WriteDstAddr)) {
        fused.noc_address = command.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::SemaphoreAddr)) {
        fused.semaphore_noc_address = command.semaphore_noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::Val)) {
        fused.val = command.val;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::Flush)) {
        fused.flush = command.flush;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::PayloadSize)) {
        header->payload_size_bytes = packet_size_bytes;
    }
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void update_scatter_write(Header* header, const CommandHeaderT& command, uint16_t packet_size_bytes) {
    constexpr bool update_addresses = has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs);
    constexpr bool update_chunk_sizes = has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes);
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !update_addresses && !update_chunk_sizes,
            "UnicastScatterWriteUpdateMask requires command_header but std::nullptr_t was provided");
    }
    auto& scatter = header->command_fields.unicast_scatter_write;
    if constexpr (update_addresses || update_chunk_sizes) {
        const uint8_t chunk_count = command.chunk_count;
        ASSERT(chunk_count >= NOC_SCATTER_WRITE_MIN_CHUNKS && chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS);
        scatter.chunk_count = chunk_count;
    }
    if constexpr (update_addresses) {
        for (uint8_t i = 0; i < NOC_SCATTER_WRITE_MAX_CHUNKS; i++) {
            scatter.noc_address[i] = i < command.chunk_count ? command.noc_address[i] : 0;
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::PayloadSize)) {
        header->payload_size_bytes = packet_size_bytes;
    }
    if constexpr (update_chunk_sizes) {
        // The last chunk's size is implicit: whatever of the payload the explicit chunks leave.
        const uint8_t chunk_size_count = command.chunk_count - 1;
        for (uint8_t i = 0; i < NOC_SCATTER_WRITE_MAX_CHUNKS - 1; i++) {
            scatter.chunk_size[i] = i < chunk_size_count ? command.chunk_size[i] : 0;
        }
    }
    scatter.chunk_encoding = tt::tt_fabric::expand_encoding_to_all_chunks(
        tt::tt_fabric::NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE);
}

// The fused scatter write + atomic inc keeps its state the way the push fabric does (to_noc_fused_unicast_scatter_
// write_atomic_inc): a 3-chunk scatter whose chunks 0 and 1 are the writes and chunk 2 is the increment (its address in
// noc_address[2], its value in chunk_size[2], flush in chunk 2's encoding).
constexpr uint8_t kFusedScatterWrites = NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS;

template <UnicastFusedScatterWriteAtomicIncUpdateMask UpdateMask, typename CommandHeaderT>
FORCE_INLINE void update_fused_scatter_write_atomic_inc(
    Header* header, const CommandHeaderT& command, uint16_t packet_size_bytes) {
    using Mask = UnicastFusedScatterWriteAtomicIncUpdateMask;
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !has_flag(UpdateMask, Mask::WriteDstAddrs) && !has_flag(UpdateMask, Mask::SemaphoreDstAddr) &&
                !has_flag(UpdateMask, Mask::WriteChunkSizes) && !has_flag(UpdateMask, Mask::Val) &&
                !has_flag(UpdateMask, Mask::Flush),
            "UnicastFusedScatterWriteAtomicIncUpdateMask requires command_header but std::nullptr_t was provided");
    }
    auto& scatter = header->command_fields.unicast_scatter_write;
    scatter.chunk_count = kFusedScatterWrites + 1;
    if constexpr (has_flag(UpdateMask, Mask::WriteDstAddrs)) {
        for (uint8_t i = 0; i < kFusedScatterWrites; i++) {
            scatter.noc_address[i] = command.noc_address[i];
        }
    }
    if constexpr (has_flag(UpdateMask, Mask::SemaphoreDstAddr)) {
        scatter.noc_address[kFusedScatterWrites] = command.semaphore_noc_address;
    }
    if constexpr (has_flag(UpdateMask, Mask::WriteChunkSizes)) {
        for (uint8_t i = 0; i < kFusedScatterWrites - 1; i++) {
            scatter.chunk_size[i] = command.chunk_size[i];
        }
    }
    if constexpr (has_flag(UpdateMask, Mask::Val)) {
        scatter.chunk_size[kFusedScatterWrites] = command.val;
    }
    if constexpr (has_flag(UpdateMask, Mask::Flush)) {
        uint8_t encodings = 0;
        for (uint8_t i = 0; i < kFusedScatterWrites; i++) {
            set_chunk_encoding(encodings, NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE, i);
        }
        set_chunk_encoding(
            encodings,
            command.flush ? NocScatterWriteChunkEncoding::CHUNK_ENCODING_SEMINC_FLUSH
                          : NocScatterWriteChunkEncoding::CHUNK_ENCODING_SEMINC_NO_FLUSH,
            kFusedScatterWrites);
        scatter.chunk_encoding = encodings;
    }
    if constexpr (has_flag(UpdateMask, Mask::PayloadSize)) {
        header->payload_size_bytes = packet_size_bytes;
    }
}

// ---- Publishing a stateful header ----

enum class StatefulOp : uint8_t {
    UnicastWrite,
    AtomicInc,
    InlineWrite,
    ScatterWrite,
    FusedWriteAtomicInc,
    FusedScatterWriteAtomicInc,
};

constexpr bool is_header_only(StatefulOp op) { return op == StatefulOp::AtomicInc || op == StatefulOp::InlineWrite; }

// The a2a op the header describes, on `mask`. The source of a payload op may be reused when this returns.
template <StatefulOp op>
FORCE_INLINE void forward_to_a2a(uint32_t mask, Header* header, uint32_t src_addr) {
    const uint32_t size = header->payload_size_bytes;
    const auto& fields = header->command_fields;
    if constexpr (op == StatefulOp::UnicastWrite) {
        a2a_detail::unicast_write(
            mask, src_addr, size, tt::tt_fabric::NocUnicastCommandHeader{fields.unicast_write.noc_address});
    } else if constexpr (op == StatefulOp::AtomicInc) {
        a2a_detail::unicast_atomic_inc(
            mask,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader(
                fields.unicast_seminc.noc_address, fields.unicast_seminc.val, fields.unicast_seminc.flush));
    } else if constexpr (op == StatefulOp::InlineWrite) {
        a2a_detail::unicast_inline_write(
            mask,
            tt::tt_fabric::NocUnicastInlineWriteCommandHeader{
                fields.unicast_inline_write.noc_address, fields.unicast_inline_write.value});
    } else if constexpr (op == StatefulOp::FusedWriteAtomicInc) {
        a2a_detail::fused_unicast_with_atomic_inc(
            mask,
            src_addr,
            size,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader(
                fields.unicast_seminc_fused.noc_address,
                fields.unicast_seminc_fused.semaphore_noc_address,
                fields.unicast_seminc_fused.val,
                fields.unicast_seminc_fused.flush));
    } else if constexpr (op == StatefulOp::ScatterWrite) {
        const uint8_t chunk_count = fields.unicast_scatter_write.chunk_count;
        uint64_t addresses[NOC_SCATTER_WRITE_MAX_CHUNKS];
        uint16_t chunk_sizes[NOC_SCATTER_WRITE_MAX_CHUNKS - 1];
        for (uint8_t i = 0; i < NOC_SCATTER_WRITE_MAX_CHUNKS; i++) {
            addresses[i] = fields.unicast_scatter_write.noc_address[i];
        }
        for (uint8_t i = 0; i < NOC_SCATTER_WRITE_MAX_CHUNKS - 1; i++) {
            chunk_sizes[i] = fields.unicast_scatter_write.chunk_size[i];
        }
        a2a_detail::scatter_write(
            mask, src_addr, size, tt::tt_fabric::NocUnicastScatterCommandHeader(addresses, chunk_sizes, chunk_count));
    } else {
        static_assert(op == StatefulOp::FusedScatterWriteAtomicInc);
        const auto& scatter = fields.unicast_scatter_write;
        const uint8_t seminc_encoding =
            (scatter.chunk_encoding >> (kFusedScatterWrites * NOC_SCATTER_CHUNK_ENCODING_BITS)) &
            NOC_SCATTER_CHUNK_ENCODING_MASK;
        a2a_detail::fused_scatter_write_atomic_inc(
            mask,
            src_addr,
            size,
            tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader(
                {scatter.noc_address[0], scatter.noc_address[1]},
                scatter.noc_address[kFusedScatterWrites],
                {scatter.chunk_size[0]},
                scatter.chunk_size[kFusedScatterWrites],
                seminc_encoding == NocScatterWriteChunkEncoding::CHUNK_ENCODING_SEMINC_FLUSH));
    }
}

// _with_state: the header's route (resolved against `direction` if it is a 1D route), then the op it describes.
template <StatefulOp op, typename SenderT>
FORCE_INLINE void publish_stateful(SenderT* sender, Header* header, uint8_t direction, uint32_t src_addr) {
    (void)sender;  // the a2a op publishes through this DM's one router queue
    forward_to_a2a<op>(route_mask(header, direction), header, src_addr);
}

// The same for a connection-manager call (its slot senders are not used: every Saturn sender DM has one router queue).
template <StatefulOp op>
FORCE_INLINE void publish_stateful_from_record(Header* header, uint8_t direction, uint32_t src_addr) {
    forward_to_a2a<op>(route_mask(header, direction), header, src_addr);
}

// ---- Op-generic helpers (the mesh implementation names its op once per call) ----

// The non-stateful op on `mask`.
template <StatefulOp op, typename CommandHeaderT>
FORCE_INLINE void send(uint32_t mask, uint32_t src_addr, uint32_t size, const CommandHeaderT& command) {
    if constexpr (op == StatefulOp::UnicastWrite) {
        a2a_detail::unicast_write(mask, src_addr, size, command);
    } else if constexpr (op == StatefulOp::AtomicInc) {
        a2a_detail::unicast_atomic_inc(mask, command);
    } else if constexpr (op == StatefulOp::InlineWrite) {
        a2a_detail::unicast_inline_write(mask, command);
    } else if constexpr (op == StatefulOp::ScatterWrite) {
        a2a_detail::scatter_write(mask, src_addr, size, command);
    } else if constexpr (op == StatefulOp::FusedWriteAtomicInc) {
        a2a_detail::fused_unicast_with_atomic_inc(mask, src_addr, size, command);
    } else {
        static_assert(op == StatefulOp::FusedScatterWriteAtomicInc);
        a2a_detail::fused_scatter_write_atomic_inc(mask, src_addr, size, command);
    }
}

// The command-field update of op `op` under its UpdateMask type.
template <StatefulOp op, auto UpdateMask, typename CommandHeaderT>
FORCE_INLINE void update(Header* header, const CommandHeaderT& command, uint16_t packet_size_bytes) {
    if constexpr (op == StatefulOp::UnicastWrite) {
        update_unicast_write<UpdateMask>(header, command, packet_size_bytes);
    } else if constexpr (op == StatefulOp::AtomicInc) {
        update_atomic_inc<UpdateMask>(header, command);
    } else if constexpr (op == StatefulOp::InlineWrite) {
        update_inline_write<UpdateMask>(header, command);
    } else if constexpr (op == StatefulOp::ScatterWrite) {
        update_scatter_write<UpdateMask>(header, command, packet_size_bytes);
    } else if constexpr (op == StatefulOp::FusedWriteAtomicInc) {
        update_fused_atomic_inc<UpdateMask>(header, command, packet_size_bytes);
    } else {
        static_assert(op == StatefulOp::FusedScatterWriteAtomicInc);
        update_fused_scatter_write_atomic_inc<UpdateMask>(header, command, packet_size_bytes);
    }
}

constexpr tt::tt_fabric::NocSendType noc_send_type_of(StatefulOp op) {
    switch (op) {
        case StatefulOp::UnicastWrite: return tt::tt_fabric::NOC_UNICAST_WRITE;
        case StatefulOp::AtomicInc: return tt::tt_fabric::NOC_UNICAST_ATOMIC_INC;
        case StatefulOp::InlineWrite: return tt::tt_fabric::NOC_UNICAST_INLINE_WRITE;
        case StatefulOp::FusedWriteAtomicInc: return tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC;
        case StatefulOp::ScatterWrite:
        case StatefulOp::FusedScatterWriteAtomicInc: return tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE;
    }
    return tt::tt_fabric::NOC_UNICAST_WRITE;
}

// _set_state with a route already resolved to `mask` (2D): the op type, its fields under UpdateMask, the route.
template <StatefulOp op, auto UpdateMask, typename CommandHeaderT>
FORCE_INLINE void set_state(Header* header, uint32_t mask, const CommandHeaderT& command, uint16_t packet_size_bytes) {
    header->noc_send_type = noc_send_type_of(op);
    if constexpr (is_header_only(op)) {
        header->payload_size_bytes = 0;
    }
    update<op, UpdateMask>(header, command, packet_size_bytes);
    set_peer_route(header, mask);
}

// _with_state on a client_interface: the fields under UpdateMask, then the header's own route.
template <StatefulOp op, auto UpdateMask, typename SenderT, typename CommandHeaderT>
FORCE_INLINE void with_state(
    SenderT* sender, Header* header, uint32_t src_addr, const CommandHeaderT& command, uint16_t packet_size_bytes) {
    update<op, UpdateMask>(header, command, packet_size_bytes);
    publish_stateful<op>(sender, header, /*direction=*/0, src_addr);
}

// Largest piece the addrgen calls put in one stateful request (the header's payload size is 16-bit).
constexpr uint32_t kMaxStatefulPieceBytes = a2a_detail::kMaxRequestPayloadBytes;

// ---- Sparse 1D multicast scatter: each writing chip gets the payload at each of its own addresses ----

FORCE_INLINE void sparse_multicast_scatter_write(
    uint8_t direction,
    uint32_t src_addr,
    uint32_t size,
    const tt::tt_fabric::NocSparseMulticastWriteCommandHeader& command,
    uint16_t hops) {
    ASSERT(command.num_dests <= NOC_SPARSE_MCAST_WRITE_MAX_DESTS);
    ASSERT(static_cast<uint32_t>(__builtin_popcount(hops)) == command.num_chips);
    uint32_t write_idx = 0;
    uint32_t chip_idx = 0;
    for (uint32_t i = 0; i < 16; i++) {
        if (((hops >> i) & 1u) == 0) {
            continue;
        }
        const uint32_t mask = line_mask(direction, i + 1, 1);
        for (uint32_t page = 0; page < command.counts[chip_idx]; page++) {
            ASSERT(write_idx < command.num_dests);
            a2a_detail::unicast_write(
                mask, src_addr, size, tt::tt_fabric::NocUnicastCommandHeader{command.noc_address[write_idx]});
            write_idx++;
        }
        chip_idx++;
    }
    ASSERT(write_idx == command.num_dests);
}

}  // namespace tt::tt_fabric::saturn::api
