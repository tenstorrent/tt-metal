// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A ring buffer slot's path: the hops its packet's route takes, from the receiver that reads it next. The path decodes
// the route as written; it doesn't model the routers. Each hop follows its action, and each router's live mask,
// forwarding disabled and exit check are left for the visualizer to show beside the hop, through the node's router.
//
// A path is a list of nodes, each but the first linked to its parent: a chain in 1D and for a 2D unicast, a tree for a
// 2D multicast. A node is a hop, where a router reads the route, or a stop, where a branch ends before anything reads
// it (Hop and Stop below have the keys).
//
// The paths are an analysis of each ring buffer (analyze_header_slots), beside whether each slot was ever written: the
// header interpreters show what a header holds, and the path is where that takes the packet across the routers. A path
// is plain data, written by visualizer::write_json.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include <hostdevcommon/fabric_common.h>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_header.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"

namespace tt::tt_fabric::decode {

// Where a ring buffer's slots are: the rank, the router, and the ring buffer's channel, which says who reads a slot's
// route next.
struct SlotLocation {
    const RankContext& rank;
    const manifest::Router& router;
    manifest::RouterRef router_ref;
    manifest::RegionPathChannel channel;
};

// Why a branch of a path ends: on a hop, delivered or no_action; on a stop, any other. The visualizer still draws the
// arrow toward a stop.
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

// What a hop reads: a 1D hop action, or a 2D action byte's set bits, lowest first (split_2d_action_bits).
using PathAction = std::variant<RoutingFieldsConstants::LowLatency::HopAction, std::vector<Routing2DCodec::ActionBit>>;

// How a node is reached: the index of the node it came from, and the direction that node sent it in.
struct PathLink {
    uint32_t parent = 0;
    eth_chan_directions via = eth_chan_directions::EAST;
};

// A node where a router reads the route, on its chip. Written { "kind": "hop", ...members }.
struct Hop {
    FabricNodeId chip{MeshId{0}, 0};
    // The router whose receiver reads the hop. Null when the chip is another rank's, which decode has no routers of.
    std::optional<manifest::RouterRef> router;
    // That receiver's VC: the slot's at the first node, then the VC the parent's receiver forwards on. Null once a hop
    // has no router.
    std::optional<uint32_t> vc;
    // Null on the first node.
    std::optional<PathLink> from;
    // 2D: which map the hop's byte came from, "y" (at its chip's row) or "x" (at its column). Null in 1D.
    std::optional<RouteMap> reads;
    // What the hop reads: a 1D hop action by name, or a 2D byte as its set bits by name (Routing2DCodec::ActionBit),
    // a reserved bit as its value.
    PathAction action;
    // Whether the action writes to the chip.
    bool delivers = false;
    // Delivered or no_action when the action sends the packet nowhere, ending the branch; null when it goes on.
    std::optional<PathEnd> end;
};

// A node where a branch ends before anything reads it. Written { "kind": "stop", ...members }.
struct Stop {
    // Null past the edge of a mesh, and past a Z link decode can't follow.
    std::optional<FabricNodeId> chip;
    // Null on the first node: a sender slot whose link leaves the mesh.
    std::optional<PathLink> from;
    PathEnd end = PathEnd::OFF_MESH;
};

using PathNode = std::variant<Hop, Stop>;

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
    ExpressAxis express_axis,
    bool intermesh_ingress);

// The side a 1D forward leaves `chip` by, arriving with `facing`: straight through, out the side opposite. On a mesh
// that wraps around, a chip with exactly two neighbors has its two routers wired together, so a forward arriving from
// one leaves toward the other (FabricBuilder::get_router_connection_pairs).
eth_chan_directions find_1d_exit_direction(const MeshGeometry& geometry, FabricNodeId chip, eth_chan_directions facing);

// A 1D slot's path: a chain, node i reading actions[i], each forward leaving by find_1d_exit_direction.
std::vector<PathNode> trace_1d_path(
    std::span<const RoutingFieldsConstants::LowLatency::HopAction> actions, const SlotLocation& slot);

// A 2D slot's path: breadth first, each direction in a hop's byte, lowest first, a child.
std::vector<PathNode> trace_2d_path(const Route2DMaps& maps, const SlotLocation& slot);

// A header's path, from its route: trace_1d_path for a 1D header, trace_2d_path for a 2D one, its maps split by the
// router's mesh.
template <uint32_t ExtensionWords>
std::vector<PathNode> trace_header_path(
    const LowLatencyPacketHeaderT<ExtensionWords>& header, const SlotLocation& slot) {
    return trace_1d_path(read_1d_header_hop_actions(header), slot);
}

template <int RouteBufferSize>
std::vector<PathNode> trace_header_path(
    const HybridMeshPacketHeaderT<RouteBufferSize>& header, const SlotLocation& slot) {
    const std::array<uint8_t, RouteBufferSize> route_buffer = copy_2d_route_buffer(header);
    return trace_2d_path(split_2d_route_maps(route_buffer, get_router_mesh(slot.rank.facts, slot.router_ref)), slot);
}

// An all-to-all header has no route, so its path is empty.
inline std::vector<PathNode> trace_header_path(const AllToAllPacketHeader& /*header*/, const SlotLocation& /*slot*/) {
    return {};
}

// Whether a packet was ever written to a slot: routers zero every header at startup, so a slot no packet reached is
// all zero.
template <typename Header>
bool is_slot_written(const Header& header) {
    const auto bytes = std::bit_cast<std::array<std::byte, sizeof(Header)>>(header);
    return std::ranges::any_of(bytes, [](std::byte byte) { return byte != std::byte{0}; });
}

// One slot of a ring buffer: whether a packet was ever written to it, and its header's path. The path is null when the
// slot was never written.
struct HeaderSlot {
    bool written = false;
    std::optional<std::vector<PathNode>> path;
};

// A ring buffer's analysis: { slots }, each slot in slot order.
struct HeaderSlotsAnalysis {
    std::vector<HeaderSlot> slots;
};

// Each of the router's ring buffers that capture read in full, keyed by its for_each_router_region path (such as
// "channels/senders/vc0/ch1/ring_buffer"), its slots read as the run's packet header type.
std::map<std::string, HeaderSlotsAnalysis> analyze_header_slots(const RouterCapture& capture, const RankContext& rank);

}  // namespace tt::tt_fabric::decode
