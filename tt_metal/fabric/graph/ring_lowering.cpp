// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_lowering.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include <fmt/ranges.h>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::graph {

namespace {

struct Hop {
    FabricNodeId from;
    RoutingDirection direction;
};

// Every ring of a mesh, both ways round, as the hops it takes.
std::vector<std::vector<Hop>> rings_of(const MeshGraph& mesh_graph, MeshId mesh, const AxisTopology& axis_topology) {
    std::vector<std::vector<Hop>> rings;
    const auto shape = mesh_graph.get_mesh_shape(mesh);
    for (int axis = 0; axis < 2; ++axis) {
        const auto* topology = axis_topology(mesh, axis);
        TT_FATAL(topology != nullptr, "fabric graph: no layout for axis {} of mesh {}", axis, mesh);
        if (!topology->wraps) {
            continue;
        }
        const auto add = [&](const std::vector<int>& cycle, int line) {
            auto& hops = rings.emplace_back();
            for (size_t i = 0; i < cycle.size(); ++i) {
                const int at = cycle[i];
                const int next = cycle[(i + 1) % cycle.size()];
                const auto coord = axis == 0 ? MeshCoordinate(at, line) : MeshCoordinate(line, at);
                hops.push_back(
                    Hop{.from = FabricNodeId(mesh, mesh_graph.coordinate_to_chip(mesh, coord)),
                        .direction = axis_edge_direction(mesh_graph, mesh, axis, line, at, next).value()});
            }
        };
        for (const auto& cycle : topology->forward_cycle) {
            const std::vector<int> reverse(cycle.rbegin(), cycle.rend());
            for (int line = 0; line < static_cast<int>(shape[1 - axis]); ++line) {
                add(cycle, line);
                add(reverse, line);
            }
        }
    }
    return rings;
}

}  // namespace

void add_rings(LogicalGraph& g, const MeshGraph& mesh_graph, const AxisTopology& axis_topology) {
    std::map<std::tuple<FabricNodeId, RoutingDirection, uint32_t>, RouterIndex> router_at;  // the mesh's own links
    uint32_t planes = 0;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        const auto& p = g.routers[r].port;
        if (p.capability == EdgeCapability::INTRAMESH_CARDINAL || p.capability == EdgeCapability::INTRAMESH_EXPRESS) {
            router_at.emplace(std::tuple{p.node, *p.direction, p.plane}, r);
            planes = std::max(planes, p.plane + 1);
        }
    }

    for (const MeshId mesh : mesh_graph.get_mesh_ids()) {
        for (const auto& hops : rings_of(mesh_graph, mesh, axis_topology)) {
            for (uint32_t plane = 0; plane < planes; ++plane) {
                std::vector<RouterIndex> members;
                std::vector<std::string> missing;
                for (const auto& hop : hops) {
                    const auto it = router_at.find({hop.from, hop.direction, plane});
                    if (it != router_at.end()) {
                        members.push_back(it->second);
                    } else {
                        missing.push_back(router_id(hop.from, PortDirection{hop.direction}, plane));
                    }
                }
                if (!missing.empty()) {
                    // chords can also have more planes than the cardinal links, which is nothing to warn about
                    const bool any_cardinal = std::any_of(members.begin(), members.end(), [&](RouterIndex r) {
                        return g.routers[r].port.capability == EdgeCapability::INTRAMESH_CARDINAL;
                    });
                    if (any_cardinal) {
                        log_warning(
                            tt::LogFabric,
                            "fabric graph: ring open on plane {}, no router {}",
                            plane,
                            fmt::join(missing, ", "));
                    }
                    continue;
                }
                for (const auto& vc : g.vcs) {
                    g.rings.push_back(Ring{
                        .id = fmt::format("ring.{}.vc{}", g.routers[members.front()].id, vc.id),
                        .vc = vc.id,
                        .plane = plane,
                        .members = members});
                }
            }
        }
    }
}

}  // namespace tt::tt_fabric::graph
