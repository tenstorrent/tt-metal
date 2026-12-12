// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "graph_fabric_builder.hpp"

#include <algorithm>
#include <set>

#include <enchantum/enchantum.hpp>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"

namespace tt::tt_fabric::graph {

GraphFabricBuilder::GraphFabricBuilder(
    tt::tt_metal::IDevice* device,
    tt::tt_metal::Program& program,
    FabricContext& fabric_context,
    CoreType dispatch_core_type,
    const PhysicalGraph& graph) :
    FabricBuilder(device, program, fabric_context, dispatch_core_type), graph_(graph) {
    for (RouterIndex r = 0; r < graph_.logical.routers.size(); ++r) {
        const auto& port = graph_.logical.routers[r].port;
        if (port.node == local_node_) {
            on_chip_.emplace(graph_.eth_chans[r], r);
            if (port.capability == EdgeCapability::INTERDOMAIN || port.capability == EdgeCapability::INTRADOMAIN) {
                chip_facts_.per_direction_capabilities.at(*port.direction) = port.capability;
            }
        }
    }
}

RouterVcShape GraphFabricBuilder::shape_of(RouterIndex router) const {
    RouterVcShape shape;
    const auto& counts = graph_.sender_counts[router];
    shape.num_vcs = static_cast<uint32_t>(counts.size());
    std::copy(counts.begin(), counts.end(), shape.sender_counts.begin());
    // stock-sized receivers until #65720, as the senders
    for (size_t vc = 0; vc < shape.receiver_counts.size(); ++vc) {
        shape.receiver_counts[vc] = graph_.layouts[router].receivers[vc].empty() ? 0 : 1;
    }
    const auto& g = graph_.logical;
    for (ChannelIndex c : g.channels_of(router, ChannelKind::Sender)) {
        if (g.channels[c].host_rdma) {
            TT_FATAL(
                graph_.index_in_vc[c] + 1 == counts[0],
                "fabric graph: router {}: the host_rdma channel must be VC0's last sender",
                g.routers[router].id);
            shape.host_rdma_channel = graph_.index_in_vc[c];
        }
    }
    finalize_vc_shape_bases(shape);
    return shape;
}

namespace {

// where the router sits on the domain's VC2 grid, and the router on its plane facing each domain direction
Vc2DomainInputs vc2_domain_inputs(const LogicalGraph& g, RouterIndex router, const InterDomainMesh& domain) {
    const auto& port = g.routers[router].port;
    const auto shape = domain.shape();
    const auto chip = domain.domain_chip.at(port.node);
    Vc2DomainInputs vc2{.y = chip / shape[1], .x = chip % shape[1], .rows = shape[0], .cols = shape[1]};
    // its downstreams are on its own plane: a domain direction the chip has elsewhere but not there can't be routed. An
    // aux router (#65598: an inter-domain router on a plane with no domain router on its chip) forwards nothing itself:
    // its VC2 receiver relays everything into its owner's receive relay (#65599). Its VC2 grid inputs take the chip's
    // routers on any plane, which it never uses.
    const bool aux = port.capability == EdgeCapability::INTERDOMAIN &&
                     std::none_of(g.routers.begin(), g.routers.end(), [&](const LogicalRouter& r) {
                         return r.port.node == port.node && r.port.plane == port.plane &&
                                domain.direction(port.node, r.port.peer).has_value();
                     });
    std::set<RoutingDirection> on_chip;
    for (const auto& r : g.routers) {
        if (r.port.node != port.node) {
            continue;
        }
        if (const auto d = domain.direction(port.node, r.port.peer)) {
            on_chip.insert(*d);
            if (r.port.plane != port.plane && !aux) {
                continue;
            }
            const auto local = builder::routing_direction_to_eth_direction(*r.port.direction);
            vc2.routers.at(builder::routing_direction_to_eth_direction(*d)) = local;
            if (&r.port == &port) {
                vc2.facing = builder::routing_direction_to_eth_direction(*d);
            }
        }
    }
    for (const RoutingDirection d : on_chip) {
        TT_FATAL(
            vc2.routers.at(builder::routing_direction_to_eth_direction(d)) != eth_chan_directions::COUNT,
            "fabric graph: VC2 over the domain needs {} on {}'s plane {}, which has no router that way",
            enchantum::to_string(d),
            port.node,
            port.plane);
    }
    return vc2;
}

}  // namespace

// layouts and per-slot sender flags, legacy slots included
RouterGraphInputs GraphFabricBuilder::inputs_of(RouterIndex router) const {
    const auto& g = graph_.logical;
    const auto& counts = graph_.sender_counts[router];
    std::vector<uint32_t> base(counts.size(), 0);
    for (size_t vc = 1; vc < counts.size(); ++vc) {
        base[vc] = base[vc - 1] + counts[vc - 1];
    }
    const size_t num_senders = base.back() + counts.back();
    RouterGraphInputs in{
        .layout = graph_.layouts[router],
        .injection = std::vector<bool>(num_senders, false),
        .serviced = std::vector<bool>(num_senders, false)};
    in.inter_domain = !g.routers[router].peer.has_value();
    in.on_domain_edge = std::any_of(g.routers.begin(), g.routers.end(), [&](const LogicalRouter& r) {
        return r.port.node == g.routers[router].port.node && r.port.capability == EdgeCapability::INTERDOMAIN;
    });
    if (fabric_context_.get_builder_context().get_intermesh_vc_config().vc2_forwards) {
        const auto& domain = fabric_context_.get_inter_domain_mesh();
        in.vc2_domain = vc2_domain_inputs(g, router, domain);
        in.vc2_domain->translates = in.inter_domain && domain.translates();
    }
    if (g.routers[router].port.capability == EdgeCapability::INTRADOMAIN) {
        const RouterIndex peer = *g.routers[router].peer;
        in.link_peer = std::pair{g.routers[peer].port.node, graph_.eth_chans[peer]};
    }
    for (const auto& e : g.edges) {
        const auto& from = g.channels[e.from];
        const auto& to = g.channels[e.to];
        if (e.transport == Transport::Eth && (from.router == router || to.router == router)) {
            auto& acks = in.first_level_ack[from.router == router ? from.vc : to.vc];
            acks = acks.value_or(false) || e.first_level_ack;  // the graph checked that a router's edges agree
        }
    }
    for (ChannelIndex c : g.channels_of(router, ChannelKind::Sender)) {
        const uint32_t i = base[g.channels[c].vc] + graph_.index_in_vc[c];
        in.injection[i] = graph_.enters_ring[c];
        in.serviced[i] = true;
    }
    for (const auto& slot : graph_.legacy_slots) {
        if (slot.router == router) {
            const uint32_t i = base[slot.vc] + slot.index;
            in.injection[i] = slot.enters_ring;
            in.serviced[i] = true;
        }
    }
    // fabric_domains_perf exp 17 (measurement only, never ship): every sender slot with its origin and slots
    if (std::getenv("TT_FDP_LOG_GRAPH") != nullptr) {
        std::string text;
        for (size_t vc = 0; vc < counts.size(); ++vc) {
            std::vector<std::string> origin(counts[vc], "hole");
            for (ChannelIndex c : g.channels_of(router, ChannelKind::Sender)) {
                if (g.channels[c].vc == vc) {
                    origin.at(graph_.index_in_vc[c]) = channel_name(g.channels[c]);
                }
            }
            for (const auto& slot : graph_.legacy_slots) {
                if (slot.router == router && slot.vc == vc) {
                    origin.at(slot.index) = "legacy";
                }
            }
            text += " | vc" + std::to_string(vc) + " tx";
            for (size_t i = 0; i < origin.size(); ++i) {
                const auto& senders = in.layout.senders.at(vc);
                text += " " + origin[i] + ":" + std::to_string(i < senders.size() ? senders[i].num_slots : 0);
            }
            text += " rx";
            for (const auto& rx : in.layout.receivers.at(vc)) {
                text += " " + std::to_string(rx.num_slots);
            }
        }
        log_info(
            tt::LogFabric,
            "FDP graph: {} cap {} chan {} domain_edge {} inter_domain {}{}",
            g.routers[router].id,
            enchantum::to_string(g.routers[router].port.capability),
            static_cast<uint32_t>(graph_.eth_chans[router]),
            in.on_domain_edge,
            in.inter_domain,
            text);
    }
    return in;
}

ComputeMeshRouterBuilder& GraphFabricBuilder::builder_of(RouterIndex router) {
    auto* builder = dynamic_cast<ComputeMeshRouterBuilder*>(routers_.at(graph_.eth_chans[router]).get());
    TT_FATAL(
        builder != nullptr, "fabric graph: router {} is not a compute mesh router", graph_.logical.routers[router].id);
    return *builder;
}

// the graph router bound to this eth channel; discovery must agree with the graph
std::unique_ptr<FabricRouterBuilder> GraphFabricBuilder::make_router(const RouterLocation& location) {
    const auto it = on_chip_.find(location.eth_chan);
    TT_FATAL(
        it != on_chip_.end(),
        "fabric graph: chip {} has a live eth channel {} facing {} but no graph router on it",
        local_node_,
        location.eth_chan,
        enchantum::to_string(location.direction));
    const RouterIndex r = it->second;
    const auto& router = graph_.logical.routers[r];
    TT_FATAL(
        *router.port.direction == location.direction,
        "fabric graph: router {} is on eth channel {}, which discovery has facing {}",
        router.id,
        location.eth_chan,
        enchantum::to_string(location.direction));
    const bool perimeter = router.port.capability == EdgeCapability::INTERDOMAIN;
    TT_FATAL(router.peer.has_value() || perimeter, "fabric graph: router {} has no link peer", router.id);
    TT_FATAL(
        perimeter || router.port.peer == location.remote_node,
        "fabric graph: router {} links to {}, but the live link goes to {}",
        router.id,
        router.port.peer,
        location.remote_node);
    const auto& live_capability = chip_facts_.per_direction_capabilities.at(location.direction);
    TT_FATAL(
        live_capability == router.port.capability,
        "fabric graph: router {} is {}, but discovery classifies its link {}",
        router.id,
        enchantum::to_string(router.port.capability),
        live_capability ? enchantum::to_string(*live_capability) : "unclassified");
    return ComputeMeshRouterBuilder::build(
        fabric_context_,
        dispatch_core_type_,
        device_,
        program_,
        local_node_,
        location,
        chip_facts_,
        nullptr,
        RouterArchetype{.shape = shape_of(r), .turns = {}},
        inputs_of(r));
}

std::vector<RouterLocation> GraphFabricBuilder::perimeter_router_locations() const {
    std::vector<RouterLocation> locations;
    for (const auto& [chan, r] : on_chip_) {
        const auto& port = graph_.logical.routers[r].port;
        if (port.capability == EdgeCapability::INTERDOMAIN || port.capability == EdgeCapability::INTRADOMAIN) {
            const bool perimeter = port.capability == EdgeCapability::INTERDOMAIN;
            locations.push_back(RouterLocation{
                .eth_chan = chan,
                .remote_node = perimeter ? local_node_ : port.peer,
                .direction = *port.direction,
                .is_dispatch_link = false});
        }
    }
    return locations;
}

KernelCreationContext GraphFabricBuilder::kernel_creation_context() const {
    uint32_t mask = 0;
    for (const auto& [chan, r] : on_chip_) {
        mask |= 1u << chan;
    }
    return KernelCreationContext{
        .is_2D_routing = fabric_context_.is_2D_routing_enabled(),
        .master_router_chan = master_router_chan_,
        .num_local_fabric_routers = on_chip_.size(),
        .router_channels_mask = mask,
    };
}

// one connection per graph noc edge, into the slot the graph gave it; then the graph's link pairings
void GraphFabricBuilder::connect_routers() {
    TT_FATAL(
        routers_.size() == on_chip_.size(),
        "fabric graph: chip {} has {} graph routers but {} live eth channels",
        local_node_,
        on_chip_.size(),
        routers_.size());
    const auto& g = graph_.logical;
    std::set<RouterIndex> relaying;  // one relay connection per router, whatever its senders
    for (const auto& e : g.edges) {
        const RouterIndex up = g.channels[e.from].router;
        const RouterIndex down = g.channels[e.to].router;
        if (e.transport != Transport::Noc || g.routers[up].port.node != local_node_) {
            continue;
        }
        if (g.channels[e.from].kind == ChannelKind::Sender) {
            if (relaying.insert(up).second) {
                builder_of(up).connect_inter_domain_relay(
                    builder_of(down), graph_.index_in_vc[e.to], /*split=*/!g.routers[up].port.relay_plane);
            }
            continue;
        }
        if (is_receive_relay(g, g.channels[e.to])) {
            // scenario 4: an aux router's VC2 receiver into a same-side owner's receive relay (validated by the graph)
            builder_of(up).connect_inter_domain_receive_relay(builder_of(down));
            continue;
        }
        if (g.routers[up].port.plane != g.routers[down].port.plane) {
            // a live perimeter router landing on its scatter partner's plane (validated by the graph)
            builder_of(up).connect_inter_domain_scatter(builder_of(down), graph_.index_in_vc[e.to]);
            continue;
        }
        builder_of(up).connect_to_downstream_channel(builder_of(down), g.channels[e.to].vc, graph_.index_in_vc[e.to]);
    }
    for (const auto& link : graph_.links) {
        if (g.routers[link.a].port.node == local_node_) {
            builder_of(link.a).apply_link_settings(
                builder_of(link.b),
                link.noc_vc,
                link.link,
                link.num_links,
                fabric_context_.get_fabric_topology(),
                fabric_context_.is_ubb_galaxy());
        }
    }
}

}  // namespace tt::tt_fabric::graph
