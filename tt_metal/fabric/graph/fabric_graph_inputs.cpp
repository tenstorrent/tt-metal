// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "fabric_graph_inputs.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <tuple>

#include <enchantum/enchantum.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/physical_descriptor_builder.hpp"
#include "tt_metal/fabric/physical_node_id.hpp"
#include "tt_metal/fabric/physical_system_descriptor.hpp"
#include "tt_metal/fabric/topology_mapper.hpp"
#include <tt_stl/assert.hpp>

#include "llrt/tt_cluster.hpp"

namespace tt::tt_fabric::graph {

namespace {

PortDirection port_direction(RoutingDirection direction) {
    TT_FATAL(
        direction != RoutingDirection::C && direction != RoutingDirection::NONE,
        "fabric graph: {} is not a port direction",
        static_cast<int>(direction));
    return PortDirection{direction};
}

std::optional<RoutingDirection> free_direction(
    const FabricNodeId& node, const MeshGraph& mesh_graph, const std::set<RoutingDirection>& taken) {
    std::set<RoutingDirection> edge;
    for (const auto& [port, chip] : mesh_graph.get_mesh_edge_ports_to_chip_id().at(*node.mesh_id)) {
        if (chip == node.chip_id) {
            edge.insert(port.first);
        }
    }
    for (const auto d :
         {RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W, RoutingDirection::Z}) {
        if (edge.contains(d) && !taken.contains(d)) {
            return d;
        }
    }
    return std::nullopt;
}

}  // namespace

std::vector<Port> ports_from_mesh_graph(const MeshGraph& mesh_graph, const std::map<MeshId, ExpressAxis>& express_axis) {
    std::vector<Port> ports;
    const auto& intra = mesh_graph.get_intra_mesh_connectivity();
    const auto& inter = mesh_graph.get_inter_mesh_connectivity();
    for (MeshId mesh : mesh_graph.get_mesh_ids()) {
        const bool express = express_axis.contains(mesh);
        const auto num_chips = static_cast<uint32_t>(intra.at(*mesh).size());
        for (uint32_t chip = 0; chip < num_chips; ++chip) {
            const FabricNodeId node(mesh, chip);
            for (const auto& [neighbour, edge] : intra.at(*mesh).at(chip)) {
                const PortDirection direction = port_direction(edge.port_direction);
                const FabricNodeId peer(mesh, neighbour);
                const auto capability = classify_fabric_edge(node, peer, *direction, express);
                for (uint32_t plane = 0; plane < edge.connected_chip_ids.size(); ++plane) {
                    ports.push_back(
                        Port{.node = node, .direction = direction, .plane = plane, .peer = peer, .capability = capability});
                }
            }
            if (*mesh < inter.size() && chip < inter.at(*mesh).size()) {
                for (const auto& [peer_mesh, edge] : inter.at(*mesh).at(chip)) {
                    for (uint32_t plane = 0; plane < edge.connected_chip_ids.size(); ++plane) {
                        ports.push_back(Port{
                            .node = node,
                            .direction = port_direction(edge.port_direction),
                            .plane = plane,
                            .peer = FabricNodeId(peer_mesh, edge.connected_chip_ids[plane]),
                            .capability = EdgeCapability::INTERMESH});
                    }
                }
            }
        }
    }
    std::sort(ports.begin(), ports.end(), [](const Port& a, const Port& b) {
        return std::tie(a.node, a.direction, a.plane) < std::tie(b.node, b.direction, b.plane);
    });
    for (size_t i = 1; i < ports.size(); ++i) {
        const auto& a = ports[i - 1];
        const auto& b = ports[i];
        TT_FATAL(
            !(a.node == b.node && a.direction == b.direction && a.plane == b.plane),
            "fabric graph: two ports at {}",
            router_id(a.node, a.direction, a.plane));
    }
    return ports;
}

std::vector<Port> with_live_planes(const std::vector<Port>& ports, const ControlPlane& control_plane) {
    std::vector<Port> live;
    for (const auto& p : ports) {
        if (p.plane != 0) {
            continue;
        }
        const auto planes =
            control_plane.get_active_fabric_eth_routing_planes_in_direction(p.node, *p.direction).size();
        for (uint32_t plane = 0; plane < planes; ++plane) {
            Port copy = p;
            copy.plane = plane;
            live.push_back(copy);
        }
    }
    return live;
}

std::vector<UnusedLink> unused_links(
    const ControlPlane& control_plane, const tt::Cluster& cluster, const std::string& fsd_path) {
    using tt::tt_metal::experimental::PhysicalNodeId;
    const auto& psd = control_plane.get_physical_system_descriptor();
    const auto& mapper = control_plane.get_topology_mapper();
    auto node_of = [&](uint64_t asic) -> std::optional<FabricNodeId> {
        const auto id = psd.find_physical_node_id(tt::tt_metal::AsicID{asic});
        return id ? mapper.find_fabric_node_id_from_physical_node_id(*id) : std::nullopt;
    };

    std::optional<tt::tt_metal::PhysicalSystemDescriptor> fsd;
    if (!fsd_path.empty()) {
        fsd.emplace(tt::tt_metal::experimental::tt_fabric::build_physical_descriptor_from_file(fsd_path));
    }

    std::vector<UnusedLink> links;
    for (const auto& [node, chip] : mapper.get_local_logical_mesh_chip_id_to_physical_chip_id_mapping()) {
        for (const auto& l : control_plane.get_unused_eth_links(node)) {
            const auto core = cluster.get_soc_desc(chip).get_eth_core_for_channel(l.chan, CoordSystem::LOGICAL);
            links.push_back(UnusedLink{
                .node = node,
                .chan = l.chan,
                .peer_asic = *l.peer_asic,
                .peer_chan = l.peer_chan,
                .peer_in_domain = node_of(*l.peer_asic).has_value(),
                .trained = cluster.is_ethernet_link_up(chip, core)});
        }

        const auto address = mapper.get_physical_node_id_from_fabric_node_id(node);
        std::map<chan_id_t, uint64_t> live;
        for (const auto& [peer, c] : psd.get_eth_links(psd.get_asic_id(address), /*outside_job=*/true)) {
            live.emplace(c.src_chan, *peer);
        }
        const auto fsd_asic = fsd ? fsd->find_asic_id(address) : std::nullopt;
        if (!fsd_asic) {
            continue;
        }
        for (const auto& peer : fsd->get_asic_neighbors(*fsd_asic)) {
            const auto peer_address = fsd->get_physical_node_id(peer);
            const auto cables = fsd->get_eth_connections(*fsd_asic, peer);
            std::optional<uint64_t> key;
            for (const auto& c : cables) {
                if (auto it = live.find(c.src_chan); it != live.end()) {
                    key = it->second;
                }
            }
            if (!key) {
                const auto peer_id = psd.find_asic_id(peer_address);
                key = peer_id ? **peer_id : std::hash<PhysicalNodeId>{}(peer_address);
            }
            for (const auto& c : cables) {
                if (!live.contains(c.src_chan)) {
                    links.push_back(UnusedLink{
                        .node = node,
                        .chan = c.src_chan,
                        .peer_asic = *key,
                        .peer_chan = static_cast<chan_id_t>(c.dst_chan),
                        .peer_in_domain = mapper.find_fabric_node_id_from_physical_node_id(peer_address).has_value(),
                        .trained = false});
                }
            }
        }
    }
    std::sort(links.begin(), links.end(), [](const UnusedLink& a, const UnusedLink& b) {
        return std::tie(a.node, a.chan) < std::tie(b.node, b.chan);
    });
    return links;
}

std::vector<PerimeterPort> perimeter_ports(
    const std::vector<UnusedLink>& links,
    const std::vector<Port>& ports,
    const MeshGraph& mesh_graph,
    Topology topology) {
    TT_FATAL(
        is_2D_topology(topology),
        "fabric graph: inter-domain needs a 2D fabric, got {}",
        enchantum::to_string(topology));
    std::map<FabricNodeId, std::set<RoutingDirection>> taken;
    for (const auto& p : ports) {
        taken[p.node].insert(*p.direction);
    }
    auto sorted = links;
    std::sort(sorted.begin(), sorted.end(), [](const UnusedLink& a, const UnusedLink& b) {
        return std::tie(a.node, a.chan) < std::tie(b.node, b.chan);
    });

    std::map<std::pair<FabricNodeId, uint64_t>, std::optional<RoutingDirection>> direction_of;
    std::map<std::pair<FabricNodeId, RoutingDirection>, uint32_t> planes;
    std::vector<PerimeterPort> out;
    for (const auto& l : sorted) {
        if (l.peer_in_domain) {
            continue;
        }
        auto [it, fresh] = direction_of.try_emplace({l.node, l.peer_asic});
        if (fresh) {
            it->second = free_direction(l.node, mesh_graph, taken[l.node]);
            if (it->second) {
                taken[l.node].insert(*it->second);
            }
        }
        if (!it->second) {
            log_warning(tt::LogFabric, "fabric graph: no free direction for perimeter link {} chan {}", l.node, l.chan);
            continue;
        }
        if (!l.trained) {
            log_warning(tt::LogFabric, "fabric graph: perimeter link {} chan {} is down", l.node, l.chan);
        }
        out.push_back(PerimeterPort{
            .node = l.node,
            .eth_chan = l.chan,
            .direction = PortDirection{*it->second},
            .plane = planes[{l.node, *it->second}]++,
            .link_trained = l.trained,
            .peer_asic = l.peer_asic,
            .peer_chan = l.peer_chan});
    }
    number_live_planes_first(out);
    return out;
}

void number_live_planes_first(std::vector<PerimeterPort>& perimeter) {
    // per side: live before down, each in channel order
    std::sort(perimeter.begin(), perimeter.end(), [](const PerimeterPort& a, const PerimeterPort& b) {
        return std::make_tuple(a.node, a.direction, !a.link_trained, a.eth_chan) <
               std::make_tuple(b.node, b.direction, !b.link_trained, b.eth_chan);
    });
    std::map<std::pair<FabricNodeId, RoutingDirection>, uint32_t> next_plane;
    for (auto& p : perimeter) {
        p.plane = next_plane[{p.node, *p.direction}]++;
    }
}

std::map<std::tuple<FabricNodeId, RoutingDirection, uint32_t>, uint32_t> relay_planes(
    const std::vector<PerimeterPort>& perimeter) {
    std::map<std::pair<FabricNodeId, RoutingDirection>, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> sides;
    for (const auto& p : perimeter) {
        auto& [live, dead] = sides[{p.node, *p.direction}];
        (p.link_trained ? live : dead).push_back(p.plane);
    }
    std::map<std::tuple<FabricNodeId, RoutingDirection, uint32_t>, uint32_t> relays;
    for (auto& [side, planes] : sides) {
        auto& [live, dead] = planes;
        if (live.empty()) {
            continue;
        }
        std::sort(live.begin(), live.end());
        std::sort(dead.begin(), dead.end());
        // one relay into each router: the first dead planes into the live ones, the rest down the chain
        for (size_t k = 0; k < dead.size(); ++k) {
            relays[{side.first, side.second, dead[k]}] = k < live.size() ? live[k] : dead[k - live.size()];
        }
    }
    return relays;
}

std::vector<Port> ports_from_perimeter(const std::vector<PerimeterPort>& perimeter, const std::vector<Port>& domain_ports) {
    // a down link relays only on a plane its chip routes on: the down links take the planes after the live ones, so one
    // past the chip's planes carries nothing (a chip with no domain port is its whole domain and keeps them all)
    std::map<FabricNodeId, std::set<uint32_t>> chip_planes;
    for (const auto& p : domain_ports) {
        chip_planes[p.node].insert(p.plane);
    }
    std::vector<PerimeterPort> kept;
    std::copy_if(perimeter.begin(), perimeter.end(), std::back_inserter(kept), [&](const PerimeterPort& p) {
        const auto it = chip_planes.find(p.node);
        return p.link_trained || it == chip_planes.end() || it->second.contains(p.plane);
    });
    const auto relays = relay_planes(kept);
    std::vector<Port> ports;
    for (const auto& p : kept) {
        std::optional<uint32_t> relay_plane;
        if (!p.link_trained) {
            const auto it = relays.find({p.node, *p.direction, p.plane});
            if (it == relays.end()) {
                // no live link on this side to relay through, so its plane is a gap
                continue;
            }
            relay_plane = it->second;
        }
        ports.push_back(Port{
            .node = p.node,
            .direction = p.direction,
            .plane = p.plane,
            .peer = p.node,
            .capability = EdgeCapability::INTERDOMAIN,
            .relay_plane = relay_plane});
    }
    return ports;
}

std::vector<ChannelPort> ports_from_domain_links(
    const std::vector<DomainLink>& links, const std::vector<Port>& ports, const MeshGraph& mesh_graph) {
    std::map<FabricNodeId, std::set<RoutingDirection>> taken;
    for (const auto& p : ports) {
        taken[p.node].insert(*p.direction);
    }
    std::map<std::pair<FabricNodeId, FabricNodeId>, RoutingDirection> direction_of;
    std::map<std::pair<FabricNodeId, FabricNodeId>, uint32_t> planes;
    std::vector<ChannelPort> out;
    auto end = [&](const FabricNodeId& node, chan_id_t chan, const FabricNodeId& peer) {
        auto it = direction_of.find({node, peer});
        if (it == direction_of.end()) {
            auto& used = taken[node];
            used.insert(RoutingDirection::Z);
            const auto d = free_direction(node, mesh_graph, used);
            TT_FATAL(d.has_value(), "inter-domain: {} has no free direction for its VC2 link to {}", node, peer);
            used.insert(*d);
            it = direction_of.emplace(std::pair{node, peer}, *d).first;
        }
        out.push_back(ChannelPort{
            .port =
                Port{
                    .node = node,
                    .direction = PortDirection{it->second},
                    .plane = planes[{node, peer}]++,
                    .peer = peer,
                    .capability = EdgeCapability::INTRADOMAIN},
            .eth_chan = chan});
    };
    for (const auto& l : links) {
        end(l.a, l.a_chan, l.b);
        end(l.b, l.b_chan, l.a);
    }
    return out;
}

std::vector<Port> on_vc2_planes(
    const std::vector<Port>& ports, const InterDomainMesh& domain, std::optional<size_t> planes) {
    std::vector<Port> kept;
    std::copy_if(ports.begin(), ports.end(), std::back_inserter(kept), [&](const Port& p) {
        return !planes || p.plane < *planes || !domain.direction(p.node, p.peer);
    });
    return kept;
}

void check_vc2_planes(const std::vector<Port>& ports, const InterDomainMesh& domain, std::optional<size_t> planes) {
    std::map<FabricNodeId, std::map<RoutingDirection, std::set<uint32_t>>> on;
    std::map<std::pair<FabricNodeId, RoutingDirection>, bool> vc2_only;
    for (const auto& p : ports) {
        if (const auto d = domain.direction(p.node, p.peer)) {
            on[p.node][*d].insert(p.plane);
            vc2_only[{p.node, *d}] = p.capability == EdgeCapability::INTRADOMAIN;
        }
    }
    for (const auto& [node, by_direction] : on) {
        if (!planes) {
            const auto& [d0, p0] = *by_direction.begin();
            for (const auto& [d, p] : by_direction) {
                TT_FATAL(
                    p.size() == p0.size(),
                    "inter-domain: {} has {} routing planes toward {} but {} toward {}; VC2 needs the same count in "
                    "every domain direction",
                    node,
                    p0.size(),
                    enchantum::to_string(d0),
                    p.size(),
                    enchantum::to_string(d));
            }
            continue;
        }
        for (const auto& [d, p] : by_direction) {
            TT_FATAL(
                p.size() == *planes && *p.rbegin() + 1 == *planes,
                "inter-domain: {} has {} routing plane(s), highest {}, toward {} ({}), but the control plane routes "
                "the "
                "fabric on {}; VC2 needs every one in each domain direction",
                node,
                p.size(),
                *p.rbegin(),
                enchantum::to_string(d),
                vc2_only.at({node, d}) ? "its VC2-only links" : "its routers",
                *planes);
        }
    }
}

std::map<std::pair<FabricNodeId, RoutingDirection>, RoutingDirection> vc2_directions(
    const std::vector<Port>& ports, const InterDomainMesh& domain) {
    std::map<std::pair<FabricNodeId, RoutingDirection>, RoutingDirection> directions;
    for (const auto& p : ports) {
        if (const auto d = domain.direction(p.node, p.peer)) {
            directions[{p.node, *p.direction}] = *d;
        }
    }
    return directions;
}

}  // namespace tt::tt_fabric::graph
