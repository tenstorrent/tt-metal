// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"

#include <bit>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_regions.hpp"

namespace tt::tt_fabric::decode {

namespace {

using HopAction = RoutingFieldsConstants::LowLatency::HopAction;

// One step of the walk: the node it adds to the path, and what reading the node needs that the path doesn't show.
struct PathStep {
    PathNode node;
    // The side the packet arrives on: the facing of the router that reads the hop.
    eth_chan_directions facing = eth_chan_directions::EAST;
    // The manifest entry of the node's router, when it's on this rank.
    const manifest::Router* router = nullptr;
};

PathStep make_stop(std::optional<FabricNodeId> chip, PathEnd end) {
    return PathStep{.node = Stop{.chip = chip, .end = end}};
}

// A hop on `chip`, arriving with `facing`, read by the router `router_ref` names when it's on this rank.
PathStep make_hop(
    const manifest::ManifestFacts& facts,
    FabricNodeId chip,
    eth_chan_directions facing,
    const std::optional<manifest::RouterRef>& router_ref,
    std::optional<uint32_t> vc) {
    const manifest::Router* router = router_ref.has_value() ? manifest::find_router(facts, *router_ref) : nullptr;
    return PathStep{
        .node =
            Hop{.chip = chip,
                .router = router != nullptr ? router_ref : std::nullopt,
                .vc = router != nullptr ? vc : std::nullopt},
        .facing = facing,
        .router = router};
}

// The ERISC whose fields give a receiver channel's values: the first that runs it, since validate_manifest checks that
// every ERISC that runs it agrees. Null when none does.
std::optional<uint32_t> find_receiver_erisc(const manifest::ReceiverChannel& receiver) {
    return receiver.serviced_by_eriscs.empty() ? std::nullopt : std::optional(receiver.serviced_by_eriscs.front());
}

// The receiver channel `channel` on VC `vc` of `router`. Null when the router has none there.
const manifest::ReceiverChannel* find_receiver(const manifest::Router& router, uint32_t vc, uint32_t channel) {
    return vc < router.vcs.size() && channel < router.vcs[vc].receivers.size() ? &router.vcs[vc].receivers[channel]
                                                                               : nullptr;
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
PathStep follow_link(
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

// Links a step's node, a hop or a stop, to the node it came from.
void link_to_parent(PathStep& step, PathLink link) {
    std::visit([&](auto& node) { node.from = link; }, step.node);
}

// The first step, and what reading it needs beyond the step: its receiver channel, and whether that's an intermesh
// ingress receiver.
struct FirstStep {
    PathStep step;
    uint32_t receiver_channel = 0;
    bool intermesh_ingress = false;
};

// Who reads the slot's route next. A receiver slot: its own router, on the slot's VC. A sender slot: the receiver at
// the far end of its router's link, on the same VC; a stop when the link leaves the mesh (its far side rewrites the
// map) or goes nowhere decode can place.
FirstStep find_first_step(const SlotLocation& slot) {
    const manifest::RegionPathChannel& channel = slot.channel;
    const manifest::Router& router = slot.router;
    const FabricNodeId chip = slot.router_ref.node;
    const eth_chan_directions facing = find_router_facing(router);
    if (channel.is_receiver) {
        const manifest::ReceiverChannel* receiver = find_receiver(router, channel.vc, channel.channel);
        return FirstStep{
            .step = make_hop(slot.rank.facts, chip, facing, slot.router_ref, channel.vc),
            .receiver_channel = channel.channel,
            .intermesh_ingress = receiver != nullptr && is_intermesh_ingress(*receiver)};
    }
    if (router.link.edge_capability == EdgeCapability::INTERMESH) {
        const std::optional<FabricNodeId> peer_chip =
            router.link.peer.has_value() ? std::optional(router.link.peer->node) : std::nullopt;
        return FirstStep{.step = make_stop(peer_chip, PathEnd::LEAVES_MESH)};
    }
    return FirstStep{.step = follow_link(slot.rank, chip, facing, slot.router_ref.key.routing_plane, channel.vc)};
}

// The VC a hop's receiver forwards on, which its children are received on. Each VC has one receiver channel, so a
// hop's receiver is channel 0 of its VC; the first node's is its slot's. Null when the hop has no router or no VC.
std::optional<uint32_t> find_forwarding_vc(const PathStep& step, const Hop& hop, uint32_t receiver_channel) {
    if (step.router == nullptr || !hop.vc.has_value()) {
        return std::nullopt;
    }
    const manifest::ReceiverChannel* receiver = find_receiver(*step.router, *hop.vc, receiver_channel);
    const std::optional<uint32_t> erisc = receiver != nullptr ? find_receiver_erisc(*receiver) : std::nullopt;
    return erisc.has_value() ? receiver->forwards_on_vc.at(*erisc) : std::nullopt;
}

// The path the walk's steps add, in step order.
std::vector<PathNode> collect_path_nodes(std::vector<PathStep>&& steps) {
    std::vector<PathNode> nodes;
    nodes.reserve(steps.size());
    for (PathStep& step : steps) {
        nodes.push_back(std::move(step.node));
    }
    return nodes;
}

}  // namespace

Action2DRead read_2d_action(
    const Route2DMaps& maps,
    MeshCoord coord,
    eth_chan_directions facing,
    ExpressAxis express_axis,
    bool intermesh_ingress) {
    const uint8_t y_action = coord.y < maps.y.size() ? maps.y[coord.y] : 0;
    const uint8_t x_action = coord.x < maps.x.size() ? maps.x[coord.x] : 0;
    const bool reads_x_only =
        !intermesh_ingress && (facing == eth_chan_directions::EAST || facing == eth_chan_directions::WEST ||
                               (facing == eth_chan_directions::Z && express_axis == ExpressAxis::X));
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

std::vector<PathNode> trace_1d_path(std::span<const HopAction> actions, const SlotLocation& slot) {
    const FirstStep first = find_first_step(slot);
    const routing_plane_id_t routing_plane = slot.router_ref.key.routing_plane;
    std::vector<PathStep> steps{first.step};
    // A chain: each hop reads the next action, and a forward adds the next node. The actions end with one that doesn't
    // forward, so the chain ends there at the latest, or earlier at a stop.
    for (size_t index = 0; index < steps.size() && index < actions.size(); ++index) {
        Hop* hop = std::get_if<Hop>(&steps[index].node);
        if (hop == nullptr) {
            break;
        }
        const HopAction action = actions[index];
        hop->action = action;
        hop->delivers = (action & RoutingFieldsConstants::LowLatency::WRITE_ONLY) != 0;
        if ((action & RoutingFieldsConstants::LowLatency::FORWARD_ONLY) == 0) {
            hop->end = hop->delivers ? PathEnd::DELIVERED : PathEnd::NO_ACTION;
            break;
        }
        const eth_chan_directions exit = find_1d_exit_direction(slot.rank.geometry, hop->chip, steps[index].facing);
        PathStep next = follow_link(
            slot.rank,
            hop->chip,
            exit,
            routing_plane,
            find_forwarding_vc(steps[index], *hop, index == 0 ? first.receiver_channel : 0));
        link_to_parent(next, PathLink{.parent = static_cast<uint32_t>(index), .via = exit});
        // `hop` points into `steps`, which this grows: it's not used past here.
        steps.push_back(std::move(next));
    }
    return collect_path_nodes(std::move(steps));
}

std::vector<PathNode> trace_2d_path(const Route2DMaps& maps, const SlotLocation& slot) {
    static_assert(
        enchantum::count<Routing2DCodec::ActionBit> == eth_chan_directions::COUNT + 1,
        "DRIFT CAUGHT IN FABRIC VISUALIZER - DECODE: The walk follows each direction bit of an action byte and reads "
        "its local delivery bit; an ActionBit added to Routing2DCodec needs the walk to handle it");
    static_assert(
        Routing2DCodec::ACTION_ETH_MASK == (1u << eth_chan_directions::COUNT) - 1,
        "DRIFT CAUGHT IN FABRIC VISUALIZER - DECODE: An action byte's low bits are one per eth_chan_directions "
        "direction");
    const FirstStep first = find_first_step(slot);
    const MeshGeometry& geometry = slot.rank.geometry;
    const routing_plane_id_t routing_plane = slot.router_ref.key.routing_plane;
    std::vector<PathStep> steps{first.step};
    // Each chip and side a hop reached. Finite, so the walk ends: a hop reaching one again is a loops stop.
    std::set<std::pair<FabricNodeId, eth_chan_directions>> reached;
    if (const Hop* first_hop = std::get_if<Hop>(&first.step.node)) {
        reached.emplace(first_hop->chip, first.step.facing);
    }
    // Breadth first: steps are read in the order they're added, so the list is the walk's queue.
    for (size_t index = 0; index < steps.size(); ++index) {
        Hop* hop = std::get_if<Hop>(&steps[index].node);
        if (hop == nullptr) {
            continue;
        }
        const FabricNodeId chip = hop->chip;
        const MeshGrid* mesh = geometry.find_mesh(chip.mesh_id);
        const std::optional<MeshCoord> coord = geometry.find_chip_coord(chip);
        const bool intermesh_ingress = index == 0 && first.intermesh_ingress;
        const Action2DRead read =
            coord.has_value() && mesh != nullptr
                ? read_2d_action(maps, *coord, steps[index].facing, mesh->express_axis, intermesh_ingress)
                : Action2DRead{};
        const uint8_t directions = read.action & Routing2DCodec::ACTION_ETH_MASK;
        hop->reads = read.map;
        hop->action = split_2d_action_bits(read.action);
        hop->delivers = (read.action & Routing2DCodec::ACTION_LOCAL_DELIVER) != 0;
        if (directions == 0) {
            hop->end = hop->delivers ? PathEnd::DELIVERED : PathEnd::NO_ACTION;
            continue;
        }
        const std::optional<uint32_t> forwarding_vc =
            find_forwarding_vc(steps[index], *hop, index == 0 ? first.receiver_channel : 0);
        // `hop` points into `steps`, which each child grows: it's not used past here.
        for (uint32_t bit = 0; bit < eth_chan_directions::COUNT; ++bit) {
            if ((directions & (1u << bit)) == 0) {
                continue;
            }
            const auto direction = static_cast<eth_chan_directions>(bit);
            PathStep child = follow_link(slot.rank, chip, direction, routing_plane, forwarding_vc);
            if (const Hop* child_hop = std::get_if<Hop>(&child.node)) {
                const FabricNodeId child_chip = child_hop->chip;
                if (!reached.emplace(child_chip, child.facing).second) {
                    child = make_stop(child_chip, PathEnd::LOOPS);
                }
            }
            link_to_parent(child, PathLink{.parent = static_cast<uint32_t>(index), .via = direction});
            steps.push_back(std::move(child));
        }
    }
    return collect_path_nodes(std::move(steps));
}

std::map<std::string, HeaderSlotsAnalysis> analyze_header_slots(const RouterCapture& capture, const RankContext& rank) {
    std::map<std::string, HeaderSlotsAnalysis> ring_buffers;
    const manifest::Router& router = capture.get_router();
    manifest::for_each_router_region(router, [&](std::string_view path, const auto& region) {
        if constexpr (manifest::is_ring_buffer_v<std::remove_cvref_t<decltype(region)>>) {
            const std::optional<manifest::RegionPathChannel> channel = manifest::find_region_path_channel(path);
            TT_FATAL(
                channel.has_value(),
                "Fabric decode: the ring buffer at {} isn't in a channel, so decode can't tell who reads its slots",
                path);
            const SlotLocation slot{
                .rank = rank, .router = router, .router_ref = capture.get_ref(), .channel = *channel};
            visit_run_packet_header_type(rank.facts.fabric, [&]<typename Header>(std::type_identity<Header>) {
                const RegionValues<Header> values = read_ring_buffer<Header>(capture, region);
                const RegionRead<Header>* read = find_full_read(values);
                if (read == nullptr) {
                    return;
                }
                HeaderSlotsAnalysis analysis;
                for (const Header& header : read->elements) {
                    const bool written = is_slot_written(header);
                    analysis.slots.push_back(
                        {.written = written,
                         .path = written ? std::optional(trace_header_path(header, slot)) : std::nullopt});
                }
                ring_buffers.emplace(std::string(path), std::move(analysis));
            });
        }
    });
    return ring_buffers;
}

}  // namespace tt::tt_fabric::decode
