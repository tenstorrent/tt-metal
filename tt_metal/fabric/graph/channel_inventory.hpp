// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The channel inventory: every channel of a logical graph under a stable key, with the facts a per-router
// allocator needs, and each router's receivers at fabric-wide wire positions.
//
// A key names a channel by what it does, never by its position: the router (node, facing, plane), the VC, the role,
// and the endpoint that tells two channels of one role apart (the injection endpoint, a forwarding sender's origin, a
// receive relay's feeder). Keys are local to one graph build, which is one fabric domain.
//
// Receivers are link facts. A sender reaches its peer's receiver of a VC by position, and the peer's packets-received
// register by that position too, so both ends of a link must agree on it. The wire position of a VC is the same on
// every router of the fabric: its rank among the VCs that have a wire receiver anywhere in the graph. A router stores
// only the receivers it has; a receive relay is a local queue fed over the NoC and takes no wire position.

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "fabric_graph_types.hpp"
#include "fabric_wiring_rules.hpp"

namespace tt::tt_fabric::graph {

// A router inside one graph build.
struct RouterKey {
    FabricNodeId node{MeshId{0}, 0};
    PortDirection direction{RoutingDirection::N};
    uint32_t plane = 0;

    auto tie() const { return std::make_tuple(*node.mesh_id, node.chip_id, *direction, plane); }
    bool operator==(const RouterKey& o) const { return tie() == o.tie(); }
    bool operator<(const RouterKey& o) const { return tie() < o.tie(); }
};

enum class ChannelRole : uint8_t {
    Injection,     // a local endpoint (worker, host RDMA) writes into it
    Forwarding,    // a sender fed by this chip's receivers: traffic passing through
    SendRelay,     // a perimeter sender taking what same-side routers relay or split onto it
    Receiver,      // a receiver fed over the link (a wire receiver)
    ReceiveRelay,  // a local queue fed over the NoC by a same-side aux router (inter-domain scenario 4)
};

enum class InjectionEndpoint : uint8_t { Worker, HostRdma };

struct ChannelKey {
    RouterKey router;
    uint32_t vc = 0;  // sparse: a fabric may carry VCs {0, 2}
    ChannelRole role = ChannelRole::Receiver;
    std::optional<InjectionEndpoint> endpoint;  // Injection
    std::optional<PortDirection> origin;        // Forwarding: the port its traffic came in on
    std::optional<RouterKey> feeder;            // ReceiveRelay: the aux router feeding it

    auto tie() const {
        return std::make_tuple(
            router.tie(),
            vc,
            role,
            endpoint.has_value() ? static_cast<int>(*endpoint) : -1,
            origin.has_value() ? static_cast<int>(**origin) : -1,
            feeder.has_value() ? feeder->tie() : RouterKey{}.tie(),
            feeder.has_value());
    }
    bool operator==(const ChannelKey& o) const { return tie() == o.tie(); }
    bool operator<(const ChannelKey& o) const { return tie() < o.tie(); }
};

// The order of a router's channels: receivers by VC (the wire receiver, then receive relays), then each VC's senders:
// the worker, host RDMA, forwarding by origin in the device's direction order, the send relay. A sender's place in its
// VC is its index on the device (channel_placement.hpp).
using ChannelOrder = std::tuple<int, uint32_t, int, uint32_t, ChannelKey>;
ChannelOrder channel_order(const ChannelKey& key);

// "m0.c6.E.p0/vc2/fwd<W", "m0.c6.E.p0/vc0/worker", "m0.c0.N.p0/vc2/receive_relay<m0.c0.N.p2>"
std::string to_string(const RouterKey& key);
std::string to_string(const ChannelKey& key);

struct ChannelFacts {
    ChannelKey key;
    ChannelIndex channel = 0;  // in the logical graph it was built from
    std::vector<ChannelIndex> producers;   // channels with an edge into this one
    std::vector<ChannelIndex> downstream;  // channels this one has an edge into
    bool owned = true;                     // this build owns the channel's router (InventoryOptions::owns)
    // VC2 carries neighbour exchange, one hop with a worker of its own, not traffic routed over a domain
    bool neighbor_exchange = false;
    // Its router runs bubble flow control on its VC: the VC's channels are on a ring, where a sender entering it needs
    // two of the far receiver's slots free
    bool on_ring = false;
    // Whether the channel holds buffer storage, decided by channel discovery (never by allocation policy). A receiver
    // the link's protocol can never reach holds none, but keeps its wire position; the reason names the rule.
    bool needs_storage = true;
    std::string no_storage_reason;
};

// Whether the channel gets buffer slots from this build: it owns the router and the channel holds storage.
inline bool holds_storage(const ChannelFacts& facts) { return facts.owned && facts.needs_storage; }

// The fabric-wide wire position of each VC's receiver (absent: no wire receiver of that VC anywhere).
struct WirePositions {
    std::array<std::optional<uint32_t>, 3> by_vc{};
};

struct ChannelInventory {
    std::vector<ChannelFacts> channels;  // canonical key order
    std::map<ChannelKey, size_t> index;  // key -> position in channels
    std::map<RouterKey, std::vector<ChannelKey>> queues;  // receive relays by router, in key order
    WirePositions wire;

    const ChannelFacts& at(const ChannelKey& key) const;
    bool contains(const ChannelKey& key) const { return index.contains(key); }
};

struct InventoryOptions {
    bool vc2_forwards = false;  // IntermeshVCConfig's
    // The routers this build owns (its host's chips). Another host's routers can appear in this graph as a partial
    // view, without their perimeter, so only the owner's inventory of a router is authoritative. Empty: all are owned.
    std::function<bool(const FabricNodeId&)> owns;
    // Whether a router runs bubble flow control on a VC. Empty: none does.
    std::function<bool(const LogicalRouter&, uint32_t vc)> runs_bubble_flow_control;
};

RouterKey router_key(const LogicalRouter& router);
// The key of one channel of `graph` (fails on a channel the roles do not cover).
ChannelKey channel_key(const LogicalGraph& graph, ChannelIndex channel);

// Fails if two channels share a key.
ChannelInventory build_inventory(const LogicalGraph& graph, const InventoryOptions& options);

}  // namespace tt::tt_fabric::graph
