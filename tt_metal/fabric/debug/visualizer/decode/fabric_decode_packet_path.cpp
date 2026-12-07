// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"

#include <bit>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing_table.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_regions.hpp"

namespace tt::tt_fabric::decode {

namespace {

using HopAction = RoutingFieldsConstants::LowLatency::HopAction;

// One node of a path: a hop, which reads the route on its chip, or a stop (end set before it's read).
struct PathNode {
    std::optional<FabricNodeId> chip;
    // The side the packet arrives on: the facing of the router that reads the hop.
    eth_chan_directions facing = eth_chan_directions::EAST;
    // The router that reads the hop, when it's on this rank: where it is, and its manifest entry.
    std::optional<manifest::RouterRef> router_ref;
    const manifest::Router* router = nullptr;
    std::optional<uint32_t> vc;
    std::optional<uint32_t> parent;
    std::optional<eth_chan_directions> via;
    std::optional<RouteMap> reads;
    // Null until the hop is read, and on a stop.
    json action = nullptr;
    bool delivers = false;
    std::optional<PathEnd> end;
};

PathNode make_stop(std::optional<FabricNodeId> chip, PathEnd end) { return PathNode{.chip = chip, .end = end}; }

// A hop on `chip`, arriving with `facing`, read by the router `router_ref` names when it's on this rank.
PathNode make_hop(
    const manifest::ManifestFacts& facts,
    FabricNodeId chip,
    eth_chan_directions facing,
    const std::optional<manifest::RouterRef>& router_ref,
    std::optional<uint32_t> vc) {
    return PathNode{
        .chip = chip,
        .facing = facing,
        .router_ref = router_ref,
        .router = router_ref.has_value() ? manifest::find_router(facts, *router_ref) : nullptr,
        .vc = vc};
}

// The ERISC whose fields give a receiver channel's values: the first that runs it, since validate_manifest checks that
// every ERISC that runs it agrees. Null when none does.
std::optional<uint32_t> find_receiver_erisc(const manifest::ReceiverChannel& receiver) {
    return receiver.serviced_by_eriscs.empty() ? std::nullopt : std::optional(receiver.serviced_by_eriscs.front());
}

// The receiver channel `channel` on VC `vc` of `router`. Null when the router has none there.
const manifest::ReceiverChannel* find_receiver(const manifest::Router& router, uint32_t vc, uint32_t channel) {
    const auto& receivers = router.channels.receivers;
    return vc < receivers.size() && channel < receivers[vc].size() ? &receivers[vc][channel] : nullptr;
}

// Whether a receiver channel's packets arrive from another mesh, so the router reads their map Y first: its
// intermesh_ingress field, fed only on 2D fabric. False when it isn't fed, or no ERISC runs the channel.
bool is_intermesh_ingress(const manifest::ReceiverChannel& receiver) {
    const std::optional<uint32_t> erisc = find_receiver_erisc(receiver);
    return erisc.has_value() && receiver.fields.at(*erisc).intermesh_ingress.value_or(false);
}

// The node a packet sent `direction` from `chip` reaches, received on VC `vc`: a hop onto the chip one coordinate step
// that way, arriving with the opposite facing, read by that chip's router on `routing_plane` when it's on this rank.
// For Z, the far end of the chip's Z link. A stop when there's no such chip, or the link leaves the mesh.
PathNode follow_link(
    const RankContext& rank,
    FabricNodeId chip,
    eth_chan_directions direction,
    routing_plane_id_t routing_plane,
    std::optional<uint32_t> vc) {
    if (direction == eth_chan_directions::Z) {
        const std::optional<manifest::RouterRef> z_ref =
            rank.geometry.find_receiving_router(chip, routing_plane, eth_chan_directions::Z);
        const manifest::Router* z_router = z_ref.has_value() ? manifest::find_router(rank.facts, *z_ref) : nullptr;
        if (z_router == nullptr || !z_router->link.peer.has_value()) {
            return make_stop(std::nullopt, PathEnd::UNKNOWN_CHIP);
        }
        const manifest::RouterRef& peer = *z_router->link.peer;
        if (z_router->link.edge_capability == EdgeCapability::INTERMESH) {
            return make_stop(peer.node, PathEnd::LEAVES_MESH);
        }
        return make_hop(rank.facts, peer.node, eth_chan_directions::Z, peer, vc);
    }
    const std::optional<FabricNodeId> next_chip = rank.geometry.find_next_chip(chip, direction);
    if (!next_chip.has_value()) {
        return make_stop(std::nullopt, PathEnd::OFF_MESH);
    }
    const eth_chan_directions facing = get_opposite_direction(direction);
    return make_hop(
        rank.facts, *next_chip, facing, rank.geometry.find_receiving_router(*next_chip, routing_plane, facing), vc);
}

// The first node, and what reading it needs beyond the node: its receiver channel, and whether that's an intermesh
// ingress receiver.
struct FirstNode {
    PathNode node;
    uint32_t receiver_channel = 0;
    bool intermesh_ingress = false;
};

// Who reads the slot's route next. A receiver slot: its own router, on the slot's VC. A sender slot: the receiver at
// the far end of its router's link, on the same VC; a stop when the link leaves the mesh (its far side rewrites the
// map) or goes nowhere decode can place.
std::optional<FirstNode> find_first_node(const SlotLocation& slot) {
    const std::optional<manifest::RegionPathChannel> channel = manifest::find_region_path_channel(slot.path);
    if (!channel.has_value()) {
        return std::nullopt;
    }
    const manifest::Router& router = slot.router;
    const FabricNodeId chip = slot.router_ref.node;
    const eth_chan_directions facing = find_router_facing(router);
    if (channel->is_receiver) {
        const manifest::ReceiverChannel* receiver = find_receiver(router, channel->vc, channel->channel);
        return FirstNode{
            .node = make_hop(slot.rank.facts, chip, facing, slot.router_ref, channel->vc),
            .receiver_channel = channel->channel,
            .intermesh_ingress = receiver != nullptr && is_intermesh_ingress(*receiver)};
    }
    if (router.link.edge_capability == EdgeCapability::INTERMESH) {
        const std::optional<FabricNodeId> peer_chip =
            router.link.peer.has_value() ? std::optional(router.link.peer->node) : std::nullopt;
        return FirstNode{.node = make_stop(peer_chip, PathEnd::LEAVES_MESH)};
    }
    return FirstNode{.node = follow_link(slot.rank, chip, facing, slot.router_ref.key.routing_plane, channel->vc)};
}

// The VC a hop's receiver forwards on, which its children are received on. Each VC has one receiver channel, so a
// hop's receiver is channel 0 of its VC; the first node's is its slot's. Null when the hop has no router or no VC.
std::optional<uint32_t> find_forwarding_vc(const PathNode& node, uint32_t receiver_channel) {
    if (node.router == nullptr || !node.vc.has_value()) {
        return std::nullopt;
    }
    const manifest::ReceiverChannel* receiver = find_receiver(*node.router, *node.vc, receiver_channel);
    const std::optional<uint32_t> erisc = receiver != nullptr ? find_receiver_erisc(*receiver) : std::nullopt;
    return erisc.has_value() ? receiver->forwards_on_vc.at(*erisc) : std::nullopt;
}

json make_node_json(const PathNode& node) {
    json out;
    out["chip"] = node.chip.has_value() ? json(manifest::chip_path(*node.chip)) : json(nullptr);
    out["router"] = node.router_ref.has_value() ? json(manifest::router_path(*node.router_ref)) : json(nullptr);
    out["vc"] = node.vc.has_value() ? json(*node.vc) : json(nullptr);
    out["parent"] = node.parent.has_value() ? json(*node.parent) : json(nullptr);
    out["via"] = node.via.has_value() ? json(visualizer::lower_enum_name(*node.via)) : json(nullptr);
    out["reads"] = node.reads.has_value() ? json(visualizer::lower_enum_name(*node.reads)) : json(nullptr);
    out["action"] = node.action;
    out["delivers"] = node.delivers;
    out["end"] = node.end.has_value() ? json(visualizer::lower_enum_name(*node.end)) : json(nullptr);
    return out;
}

json make_nodes_json(const std::vector<PathNode>& nodes) {
    json out = json::array();
    for (const PathNode& node : nodes) {
        out.push_back(make_node_json(node));
    }
    return out;
}

}  // namespace

Action2DRead read_2d_action(
    const Route2DMaps& maps,
    MeshCoord coord,
    eth_chan_directions facing,
    std::optional<Fabric2DAxis> express_axis,
    bool intermesh_ingress) {
    const uint8_t y_action = coord.y < maps.y.size() ? maps.y[coord.y] : 0;
    const uint8_t x_action = coord.x < maps.x.size() ? maps.x[coord.x] : 0;
    const bool reads_x_only =
        !intermesh_ingress && (facing == eth_chan_directions::EAST || facing == eth_chan_directions::WEST ||
                               (facing == eth_chan_directions::Z && express_axis == Fabric2DAxis::X));
    if (reads_x_only || y_action == 0) {
        return Action2DRead{.action = x_action, .map = RouteMap::X};
    }
    return Action2DRead{.action = y_action, .map = RouteMap::Y};
}

eth_chan_directions find_1d_exit_direction(
    const MeshGeometry& geometry, FabricNodeId chip, eth_chan_directions facing) {
    const MeshGrid* mesh = geometry.find_mesh(chip.mesh_id);
    const uint8_t neighbors = geometry.find_neighbor_directions(chip);
    const uint8_t facing_bit = facing < eth_chan_directions::COUNT ? Routing2DCodec::action_bit(facing) : 0;
    if (mesh != nullptr && mesh->wraps_around && std::popcount(neighbors) == 2 && (neighbors & facing_bit) != 0) {
        return static_cast<eth_chan_directions>(std::countr_zero(static_cast<uint8_t>(neighbors & ~facing_bit)));
    }
    return get_opposite_direction(facing);
}

json make_1d_path_json(std::span<const HopAction> actions, const SlotLocation& slot) {
    const std::optional<FirstNode> first = find_first_node(slot);
    if (!first.has_value()) {
        return json(nullptr);
    }
    const routing_plane_id_t routing_plane = slot.router_ref.key.routing_plane;
    std::vector<PathNode> nodes{first->node};
    // A chain: each node reads the next action, and a forward adds the next node. The actions end with one that
    // doesn't forward, so the chain ends there at the latest.
    for (size_t index = 0; index < nodes.size() && index < actions.size() && !nodes[index].end.has_value(); ++index) {
        PathNode& node = nodes[index];
        const HopAction action = actions[index];
        node.action = detail::make_1d_hop_action_json(action);
        node.delivers = (action & RoutingFieldsConstants::LowLatency::WRITE_ONLY) != 0;
        if ((action & RoutingFieldsConstants::LowLatency::FORWARD_ONLY) == 0) {
            node.end = node.delivers ? PathEnd::DELIVERED : PathEnd::NO_ACTION;
            break;
        }
        const eth_chan_directions exit = find_1d_exit_direction(slot.rank.geometry, *node.chip, node.facing);
        PathNode next = follow_link(
            slot.rank,
            *node.chip,
            exit,
            routing_plane,
            find_forwarding_vc(node, index == 0 ? first->receiver_channel : 0));
        next.parent = static_cast<uint32_t>(index);
        next.via = exit;
        nodes.push_back(std::move(next));
    }
    return make_nodes_json(nodes);
}

json make_2d_path_json(const Route2DMaps& maps, const SlotLocation& slot) {
    const std::optional<FirstNode> first = find_first_node(slot);
    if (!first.has_value()) {
        return json(nullptr);
    }
    const MeshGeometry& geometry = slot.rank.geometry;
    const routing_plane_id_t routing_plane = slot.router_ref.key.routing_plane;
    std::vector<PathNode> nodes{first->node};
    // Each chip and side a hop reached. Finite, so the walk ends: a hop reaching one again is a loops stop.
    std::set<std::pair<FabricNodeId, eth_chan_directions>> reached;
    if (!first->node.end.has_value()) {
        reached.emplace(*first->node.chip, first->node.facing);
    }
    // Breadth first: nodes are read in the order they're added, so the list is the walk's queue.
    for (size_t index = 0; index < nodes.size(); ++index) {
        if (nodes[index].end.has_value()) {
            continue;
        }
        const FabricNodeId chip = *nodes[index].chip;
        const MeshGrid* mesh = geometry.find_mesh(chip.mesh_id);
        const std::optional<MeshCoord> coord = geometry.find_chip_coord(chip);
        const bool intermesh_ingress = index == 0 && first->intermesh_ingress;
        const Action2DRead read =
            coord.has_value() && mesh != nullptr
                ? read_2d_action(maps, *coord, nodes[index].facing, mesh->express_axis, intermesh_ingress)
                : Action2DRead{};
        const uint8_t directions = read.action & Routing2DCodec::ACTION_ETH_MASK;
        nodes[index].reads = read.map;
        nodes[index].action = make_2d_action_json(read.action);
        nodes[index].delivers = (read.action & Routing2DCodec::ACTION_LOCAL_DELIVER) != 0;
        if (directions == 0) {
            nodes[index].end = nodes[index].delivers ? PathEnd::DELIVERED : PathEnd::NO_ACTION;
            continue;
        }
        const std::optional<uint32_t> forwarding_vc =
            find_forwarding_vc(nodes[index], index == 0 ? first->receiver_channel : 0);
        for (uint32_t bit = 0; bit < eth_chan_directions::COUNT; ++bit) {
            if ((directions & (1u << bit)) == 0) {
                continue;
            }
            const auto direction = static_cast<eth_chan_directions>(bit);
            PathNode child = follow_link(slot.rank, chip, direction, routing_plane, forwarding_vc);
            if (!child.end.has_value() && !reached.emplace(*child.chip, child.facing).second) {
                child = make_stop(child.chip, PathEnd::LOOPS);
            }
            child.parent = static_cast<uint32_t>(index);
            child.via = direction;
            nodes.push_back(std::move(child));
        }
    }
    return make_nodes_json(nodes);
}

std::vector<RingBufferHeaderSlots> analyze_header_slots(const RouterCapture& capture, const RankContext& rank) {
    std::vector<RingBufferHeaderSlots> ring_buffers;
    const manifest::Router& router = capture.get_router();
    manifest::for_each_router_region(router, [&](std::string_view path, const auto& region) {
        if constexpr (manifest::is_ring_buffer_v<std::remove_cvref_t<decltype(region)>>) {
            const SlotLocation slot{.rank = rank, .router = router, .router_ref = capture.get_ref(), .path = path};
            visit_run_packet_header_type(rank.facts.fabric, [&]<typename Header>(std::type_identity<Header>) {
                const RegionValues<Header> values = read_ring_buffer<Header>(capture, region);
                const RegionRead<Header>* read = find_full_read(values);
                if (read == nullptr) {
                    return;
                }
                RingBufferHeaderSlots ring_buffer{.path = std::string(path)};
                for (const Header& header : read->elements) {
                    const bool written = is_slot_written(header);
                    ring_buffer.slots.push_back(
                        {.written = written, .path = written ? make_header_path_json(header, slot) : json(nullptr)});
                }
                ring_buffers.push_back(std::move(ring_buffer));
            });
        }
    });
    return ring_buffers;
}

json make_header_slots_json(const RingBufferHeaderSlots& ring_buffer) {
    json slots = json::array();
    for (const HeaderSlot& slot : ring_buffer.slots) {
        json entry;
        entry["written"] = slot.written;
        entry["path"] = slot.path;
        slots.push_back(std::move(entry));
    }
    json out;
    out["slots"] = std::move(slots);
    return out;
}

}  // namespace tt::tt_fabric::decode
