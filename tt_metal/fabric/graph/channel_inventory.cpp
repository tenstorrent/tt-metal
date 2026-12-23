// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_inventory.hpp"

#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"

#include <algorithm>
#include <set>

#include <enchantum/enchantum.hpp>
#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::graph {

std::string to_string(const RouterKey& key) { return router_id(key.node, key.direction, key.plane); }

std::string to_string(const ChannelKey& key) {
    std::string s = to_string(key.router) + "/vc" + std::to_string(key.vc) + "/";
    switch (key.role) {
        case ChannelRole::Injection: return s + (key.endpoint == InjectionEndpoint::HostRdma ? "host_rdma" : "worker");
        case ChannelRole::Forwarding: return s + "fwd<" + std::string(enchantum::to_string(**key.origin));
        case ChannelRole::SendRelay: return s + "send_relay";
        case ChannelRole::Receiver: return s + "rx";
        case ChannelRole::ReceiveRelay: return s + "receive_relay<" + to_string(*key.feeder);
    }
    return s;
}

ChannelOrder channel_order(const ChannelKey& key) {
    switch (key.role) {
        case ChannelRole::Receiver: return {0, key.vc, 0, 0, key};
        case ChannelRole::ReceiveRelay: return {0, key.vc, 0, 1, key};
        case ChannelRole::Injection: return {1, key.vc, 0, key.endpoint == InjectionEndpoint::HostRdma ? 1 : 0, key};
        case ChannelRole::Forwarding:
            return {
                1, key.vc, 1, static_cast<uint32_t>(builder::routing_direction_to_eth_direction(**key.origin)), key};
        case ChannelRole::SendRelay: return {1, key.vc, 2, 0, key};
    }
    TT_THROW("fabric graph: unknown channel role {}", static_cast<int>(key.role));
}

RouterKey router_key(const LogicalRouter& router) {
    return RouterKey{.node = router.port.node, .direction = router.port.direction, .plane = router.port.plane};
}

namespace {

// The aux router whose VC2 receiver feeds a receive relay over the NoC.
std::optional<RouterKey> receive_relay_feeder(const LogicalGraph& graph, ChannelIndex relay) {
    std::optional<RouterKey> feeder;
    for (const auto& e : graph.edges) {
        if (e.to == relay && e.transport == Transport::Noc) {
            const auto key = router_key(graph.routers.at(graph.channels.at(e.from).router));
            TT_FATAL(
                !feeder.has_value() || *feeder == key,
                "fabric graph: receive relay on {} has more than one feeder",
                graph.routers.at(graph.channels.at(relay).router).id);
            feeder = key;
        }
    }
    return feeder;
}

}  // namespace

ChannelKey channel_key(const LogicalGraph& graph, ChannelIndex channel) {
    const auto& ch = graph.channels.at(channel);
    ChannelKey key{.router = router_key(graph.routers.at(ch.router)), .vc = ch.vc};
    if (ch.kind == ChannelKind::Receiver) {
        if (is_receive_relay(graph, ch)) {
            // its packets are VC2 arrivals: it lands and forwards them like the router's VC2 receiver
            key.vc = 2;
            key.role = ChannelRole::ReceiveRelay;
            key.feeder = receive_relay_feeder(graph, channel);
            TT_FATAL(key.feeder.has_value(), "fabric graph: receive relay on {} has no feeder", key.router.node);
        } else {
            key.role = ChannelRole::Receiver;
        }
    } else if (!ch.from.has_value()) {
        key.role = ChannelRole::Injection;
        key.endpoint = ch.host_rdma ? InjectionEndpoint::HostRdma : InjectionEndpoint::Worker;
    } else if (is_relay_sender(graph, ch)) {
        key.role = ChannelRole::SendRelay;
    } else {
        key.role = ChannelRole::Forwarding;
        key.origin = ch.from;
    }
    return key;
}

const ChannelFacts& ChannelInventory::at(const ChannelKey& key) const {
    const auto it = index.find(key);
    TT_FATAL(it != index.end(), "fabric graph: no channel {}", to_string(key));
    return channels[it->second];
}

ChannelInventory build_inventory(const LogicalGraph& graph, const InventoryOptions& options) {
    std::vector<ChannelFacts> facts(graph.channels.size());
    for (ChannelIndex c = 0; c < graph.channels.size(); ++c) {
        const auto& ch = graph.channels[c];
        const auto& port = graph.routers.at(ch.router).port;
        auto& f = facts[c];
        f.key = channel_key(graph, c);
        f.channel = c;
        f.neighbor_exchange = f.key.vc == 2 && !options.vc2_forwards;
        f.on_ring =
            options.runs_bubble_flow_control && options.runs_bubble_flow_control(graph.routers.at(ch.router), f.key.vc);
        f.owned = !options.owns || options.owns(port.node);
        const bool link_down = port.relay_plane.has_value();  // its router relays everything it sends
        if (f.key.role == ChannelRole::Receiver && link_down) {
            f.needs_storage = false;
            f.no_storage_reason = "link down: nothing reaches it";
        } else if (
            f.key.role == ChannelRole::Receiver && port.capability == EdgeCapability::INTERDOMAIN && f.key.vc != 2) {
            // the peer domain sends every VC into this link's VC2 receiver (router_sender.hpp RemoteReceiverChannel,
            // lower_to_logical's eth edges), so no packet can reach another VC's receiver here
            f.needs_storage = false;
            f.no_storage_reason = "inter-domain link: the peer sends every VC into VC2";
        }
    }
    for (const auto& e : graph.edges) {
        facts.at(e.to).producers.push_back(e.from);
        facts.at(e.from).downstream.push_back(e.to);
    }

    ChannelInventory inv;
    std::sort(facts.begin(), facts.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    for (size_t i = 0; i < facts.size(); ++i) {
        const auto [it, fresh] = inv.index.emplace(facts[i].key, i);
        TT_FATAL(fresh, "fabric graph: two channels share the key {}", to_string(facts[i].key));
    }
    inv.channels = std::move(facts);

    // wire positions: the stream table's receiver channels (receiver_channels_by_vc), from the VCs with a wire receiver
    // anywhere in the graph (a down link's placeholder counts: the map is a fabric-wide fact and must not move when a
    // link goes down)
    std::array<bool, builder_config::MAX_NUM_VCS> has_receiver{};
    for (const auto& f : inv.channels) {
        if (f.key.role == ChannelRole::Receiver) {
            TT_FATAL(f.key.vc < inv.wire.by_vc.size(), "fabric graph: receiver on VC {}", f.key.vc);
            has_receiver[f.key.vc] = true;
        }
    }
    static_assert(std::tuple_size_v<decltype(inv.wire.by_vc)> == builder_config::MAX_NUM_VCS);
    inv.wire.by_vc = receiver_channels_by_vc(has_receiver);
    for (const auto& f : inv.channels) {  // key order
        // the structural graph keeps a receiver nothing can reach (and its wire position), so no storage (a router
        // further down a relay chain keeps its receiver's turns, but nothing arrives to take them)
        TT_FATAL(
            f.needs_storage || f.producers.empty(),
            "fabric graph: {} holds no storage but has producers",
            to_string(f.key));
        if (f.key.role == ChannelRole::ReceiveRelay) {
            inv.queues[f.key.router].push_back(f.key);
        }
    }
    return inv;
}

}  // namespace tt::tt_fabric::graph
