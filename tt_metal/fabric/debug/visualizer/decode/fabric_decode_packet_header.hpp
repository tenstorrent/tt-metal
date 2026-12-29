// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A ring buffer slot's packet header: what the packet does where it delivers (its command) and where it's going (its
// route, as the header holds it). The header interpreters (fabric_decode_interpret.hpp) put these together into
// PacketHeaderView. Each part reads the header the way the router kernel does, through the kernel's own types.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <variant>
#include <vector>

#include <hostdevcommon/fabric_common.h>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"

namespace tt::tt_fabric::decode {

struct ValueContext;

struct NocCoordinates {
    uint32_t x = 0;
    uint32_t y = 0;
};

// A NOC address split into the core's NOC coordinates and the address on that core, by the manifest's layout: the
// inverse of NOC_XY_ADDR.
struct NocAddress {
    uint64_t x = 0;
    uint64_t y = 0;
    uint64_t address = 0;
};

struct NocMulticastRect {
    uint32_t address = 0;
    NocCoordinates start;
    NocCoordinates size;
};

// Decoded command representations built from the kernel's raw `NocCommandFields` union (fabric_edm_packet_header.hpp).
// These are not duplicates of the kernel command structs: `NocCommandFields` is an untagged C union whose members have
// non-aggregate constructors / C arrays, packed 64-bit NOC addresses (split via `NocAddressLayout`), bitfield/index
// encodings (scatter chunks, sparse multicast targets), and raw `bool flush` bytes read safely via `std::bit_cast`.

// One chunk of a scatter write: a write of size_bytes (null on a last write chunk for the rest of the payload), a
// semaphore increment (null on a 4th chunk, which has no chunk_size), or a nop.
struct ScatterWriteChunk {
    NocAddress noc;
    std::optional<uint16_t> size_bytes;
};

struct ScatterSemIncChunk {
    NocAddress noc;
    std::optional<uint16_t> increment;
};

struct ScatterNopChunk {
    NocAddress noc;
};

using ScatterChunk = std::variant<ScatterWriteChunk, ScatterSemIncChunk, ScatterNopChunk>;

struct UnicastCommand {
    NocAddress noc;
};

struct UnicastInlineWriteCommand {
    NocAddress noc;
    uint32_t value = 0;
};

struct UnicastAtomicIncCommand {
    NocAddress noc;
    uint32_t increment = 0;
    bool flush = false;
};

struct FusedUnicastAtomicIncCommand {
    NocAddress noc;
    NocAddress semaphore_noc;
    uint32_t increment = 0;
    bool flush = false;
};

struct ScatterWriteCommand {
    std::vector<ScatterChunk> chunks;
    std::optional<NocScatterWriteChunkEncoding> last_chunk;
};

struct SparseMulticastWriteCommand {
    std::vector<std::vector<NocAddress>> writes;
};

struct MulticastWriteCommand {
    NocMulticastRect rect;
};

struct MulticastAtomicIncCommand {
    NocMulticastRect rect;
    uint32_t increment = 0;
};

using NocCommand = std::variant<
    UnicastCommand,
    UnicastInlineWriteCommand,
    UnicastAtomicIncCommand,
    FusedUnicastAtomicIncCommand,
    ScatterWriteCommand,
    SparseMulticastWriteCommand,
    MulticastWriteCommand,
    MulticastAtomicIncCommand>;

// Planar multicast hop counts from a 2D header's mcast_params (the four directions before Z).
struct McastHops {
    uint16_t east = 0;
    uint16_t west = 0;
    uint16_t north = 0;
    uint16_t south = 0;
};

struct Route1d {
    std::vector<RoutingFieldsConstants::LowLatency::HopAction> actions;
};

struct Route2d {
    std::vector<std::vector<Routing2DCodec::ActionBit>> y;
    std::vector<std::vector<Routing2DCodec::ActionBit>> x;
    FabricNodeId dst{MeshId{0}, 0};
    std::optional<McastHops> mcast;
};

using PacketRoute = std::variant<Route1d, Route2d>;

// A NOC address split into { x, y, address } by the manifest's layout.
NocAddress decode_noc_address(uint64_t noc_address, const manifest::NocAddressLayout& layout);

// What the packet does where it delivers: the NocCommandFields member the router reads for `noc_send_type`, with its
// NOC addresses split by context.rank.facts.arch.noc_address. Null for a send type with no member.
std::optional<NocCommand> decode_noc_command(
    const NocCommandFields& command_fields, NocSendType noc_send_type, const ValueContext& context);

// A 1D route's hop actions in the order the routers read them, up to and including the first that doesn't forward.
// Each router reads the low field of the routing word and shifts it out before forwarding; when that empties the word,
// the next extension word refills it (Routing1D::update_for_next_hop).
std::vector<RoutingFieldsConstants::LowLatency::HopAction> read_1d_hop_actions(
    uint32_t routing_word, std::span<const uint32_t> extension_words);

// A 1D header's hop actions (read_1d_hop_actions), from its routing word and its extension words.
template <uint32_t ExtensionWords>
std::vector<RoutingFieldsConstants::LowLatency::HopAction> read_1d_header_hop_actions(
    const LowLatencyPacketHeaderT<ExtensionWords>& header) {
    std::array<uint32_t, ExtensionWords> extension_words{};
    if constexpr (ExtensionWords > 0) {
        for (uint32_t index = 0; index < ExtensionWords; ++index) {
            extension_words[index] = header.routing_fields.route_buffer[index];
        }
    }
    return read_1d_hop_actions(header.routing_fields.value, extension_words);
}

Route1d decode_1d_route(std::span<const RoutingFieldsConstants::LowLatency::HopAction> actions);

// The two maps of a 2D route buffer: the Y map, one action byte per row of `mesh`, then the X map, one per column, cut
// at the end of the buffer. Both are empty for a mesh that isn't 2D.
struct Route2DMaps {
    std::span<const uint8_t> y;
    std::span<const uint8_t> x;
};
Route2DMaps split_2d_route_maps(std::span<const uint8_t> route_buffer, const manifest::Mesh& mesh);

// A copy of a 2D header's route buffer, for split_2d_route_maps: the header is packed, and its members aren't bound to
// by reference.
template <int RouteBufferSize>
std::array<uint8_t, RouteBufferSize> copy_2d_route_buffer(const HybridMeshPacketHeaderT<RouteBufferSize>& header) {
    std::array<uint8_t, RouteBufferSize> route_buffer{};
    for (size_t index = 0; index < route_buffer.size(); ++index) {
        route_buffer[index] = header.route_buffer[index];
    }
    return route_buffer;
}

// A 2D action byte's set bits, lowest first, each as its Routing2DCodec::ActionBit: the reserved bits too, as values
// that name no enumerator, so nothing in the byte is hidden.
std::vector<Routing2DCodec::ActionBit> split_2d_action_bits(uint8_t action);

// `mcast_params` is indexed by eth_chan_directions (EAST, WEST, NORTH, SOUTH), as the header's is.
Route2d decode_2d_route(const Route2DMaps& maps, FabricNodeId dst_start, const std::array<uint16_t, 4>& mcast_params);

}  // namespace tt::tt_fabric::decode
