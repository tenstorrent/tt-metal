// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A ring buffer slot's path: the hops its packet's route takes, from the receiver that reads it next. The path decodes
// the route as written; it doesn't model the routers. Each hop follows its action, and each router's live mask,
// forwarding disabled and exit check are left for the visualizer to show beside the hop, through the node's router.
//
// A path is a list of nodes, each with its parent: a chain in 1D and for a 2D unicast, a tree for a 2D multicast.
//
//   { chip, router, vc, parent, via, reads, action, delivers, end }
//
//   chip      The chip the node is on. Null on a stop that has no chip.
//   router    The router whose receiver reads the hop, when it's on this rank.
//   vc        That receiver's VC, when decode knows it: the slot's VC at the first node, then the VC the parent's
//             receiver forwards on. Null once a hop has no router.
//   parent    The node this one came from. Null on the first node.
//   via       The direction the parent sent it in.
//   reads     2D: which map the hop's byte came from, "y" (at its chip's row) or "x" (at its column). Null in 1D.
//   action    What the hop reads: a 2D byte as names, or a 1D hop action. Null on a stop.
//   delivers  Whether the action writes to the chip.
//   end       Why the branch ends here (PathEnd), or null when it goes on.
//
// The paths are an analysis of each ring buffer (analyze_header_slots), beside whether each slot was ever written: the
// header interpreters show what a header holds, and the path is where that takes the packet across the routers.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <hostdevcommon/fabric_common.h>
#include <nlohmann/json.hpp>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_header.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::decode {

using json = nlohmann::ordered_json;

// Where a ring buffer's slots are: the rank, the router, and the ring buffer's path below the router's node, such as
// "channels/receivers/vc0/ch0/ring_buffer". The path's channel says who reads a slot's route next.
struct SlotLocation {
    const RankContext& rank;
    const manifest::Router& router;
    manifest::RouterRef router_ref;
    std::string_view path;
};

// Why a branch of a path ends. A stop is a node that reads nothing (its action is null): the visualizer still draws
// the arrow toward it.
enum class PathEnd : uint8_t {
    // The action delivers to the chip and sends the packet nowhere.
    DELIVERED,
    // The action is empty: a 2D byte with no direction or local bit, or a 1D noop.
    NO_ACTION,
    // A stop past the edge of a mesh that doesn't wrap that way. It has no chip.
    OFF_MESH,
    // A stop past a Z link decode can't follow: the chip's Z router isn't on this rank, or has no peer. It has no chip.
    UNKNOWN_CHIP,
    // A 2D stop at a chip and side the path already reached, so the route would repeat.
    LOOPS,
    // A stop past an intermesh link, whose far side rewrites the map as the packet lands. Its chip is the link's peer.
    LEAVES_MESH,
};

// Which map of a 2D route a hop's action byte comes from.
enum class RouteMap : uint8_t { Y, X };

// The action byte a 2D router on `coord` facing `facing` reads, and the map it's from, as the router's codec picks it:
// an intermesh ingress receiver reads Y first (Routing2DCodec::decode_action_y_first); otherwise an E/W-facing router,
// or a Z-facing one on a mesh whose express axis is X, reads X, and any other reads Y first
// (Routing2DCodec::decode_action, with axis Y when the mesh has no express axis). A coordinate past a map reads 0.
struct Action2DRead {
    uint8_t action = 0;
    RouteMap map = RouteMap::Y;
};
Action2DRead read_2d_action(
    const Route2DMaps& maps,
    MeshCoord coord,
    eth_chan_directions facing,
    std::optional<Fabric2DAxis> express_axis,
    bool intermesh_ingress);

// The side a 1D forward leaves `chip` by, arriving with `facing`: straight through, out the side opposite. On a mesh
// that wraps around, a chip with exactly two neighbors has its two routers wired together, so a forward arriving from
// one leaves toward the other (FabricBuilder::get_router_connection_pairs).
eth_chan_directions find_1d_exit_direction(
    const MeshGeometry& geometry, FabricNodeId chip, eth_chan_directions facing);

// A 1D slot's path: a chain, node i reading actions[i], each forward leaving by find_1d_exit_direction. Null when
// slot.path isn't in a channel.
json make_1d_path_json(
    std::span<const RoutingFieldsConstants::LowLatency::HopAction> actions, const SlotLocation& slot);

// A 2D slot's path: breadth first, each direction in a hop's byte, lowest first, a child. Null as in 1D.
json make_2d_path_json(const Route2DMaps& maps, const SlotLocation& slot);

// A header's path, from its route: make_1d_path_json for a 1D header, make_2d_path_json for a 2D one, its maps split
// by the router's mesh.
template <uint32_t ExtensionWords>
json make_header_path_json(const LowLatencyPacketHeaderT<ExtensionWords>& header, const SlotLocation& slot) {
    return make_1d_path_json(read_1d_header_hop_actions(header), slot);
}

template <int RouteBufferSize>
json make_header_path_json(const HybridMeshPacketHeaderT<RouteBufferSize>& header, const SlotLocation& slot) {
    const std::array<uint8_t, RouteBufferSize> route_buffer = copy_2d_route_buffer(header);
    return make_2d_path_json(
        split_2d_route_maps(route_buffer, get_router_mesh(slot.rank.facts, slot.router_ref)), slot);
}

// Whether a packet was ever written to a slot: routers zero every header at startup, so a slot no packet reached is
// all zero.
template <typename Header>
bool is_slot_written(const Header& header) {
    const auto bytes = std::bit_cast<std::array<std::byte, sizeof(Header)>>(header);
    return std::ranges::any_of(bytes, [](std::byte byte) { return byte != std::byte{0}; });
}

// One slot of a ring buffer: whether a packet was ever written to it, and its header's path. The path is null when the
// slot was never written, or isn't in a channel.
struct HeaderSlot {
    bool written = false;
    json path;
};

// Each slot of one ring buffer, in slot order, from its full read.
struct RingBufferHeaderSlots {
    // for_each_router_region's path, such as "channels/senders/vc0/ch1/ring_buffer".
    std::string path;
    std::vector<HeaderSlot> slots;
};

// Each of the router's ring buffers that capture read in full, its slots read as the run's packet header type.
std::vector<RingBufferHeaderSlots> analyze_header_slots(const RouterCapture& capture, const RankContext& rank);

// A ring buffer's analysis: { slots }, each { written, path }.
json make_header_slots_json(const RingBufferHeaderSlots& ring_buffer);

}  // namespace tt::tt_fabric::decode
