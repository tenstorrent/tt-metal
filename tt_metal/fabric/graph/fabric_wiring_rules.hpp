// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt_stl/assert.hpp>

#include "fabric_graph_types.hpp"
#include "tt_metal/fabric/builder/fabric_edge_capability.hpp"
#include "tt_metal/fabric/builder/protected_domain_effect.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"  // IntermeshVCConfig

namespace tt::tt_fabric::graph {

// What a fabric topology instantiates and wires. Lowering asks it about every router and every
// pair of routers on the same chip and plane.
class WiringRules {
public:
    virtual ~WiringRules() = default;
    virtual std::vector<Vc> vcs() const = 0;
    virtual bool carries(const Port& port, uint32_t vc) const = 0;
    virtual bool has_worker(const Port& port, uint32_t vc) const = 0;
    virtual bool has_receiver(const Port&, uint32_t) const { return true; }
    // a VC0 sender for the host_rdma service (TT_METAL_ENABLE_FABRIC_HOST_RDMA), besides the worker
    virtual bool has_host_rdma(const Port&) const { return false; }
    // does the receiver on `ingress` feed the router on `egress`?
    virtual bool wires(const Port& ingress, const Port& egress, uint32_t vc) const = 0;
    // 1D on a wrap-around mesh: a chip with two non-opposite directions turns between them
    virtual bool folds_corners(MeshId mesh) const = 0;
};

// The protected-ring queries of a chip of an express mesh
using RingQueries = std::function<ProtectedRingQueries(const FabricNodeId&)>;

struct WiringOptions {
    Topology topology = Topology::Mesh;
    IntermeshVCConfig vc_config;
    std::map<MeshId, ExpressAxis> express_axis;
    std::set<MeshId> wrap_around_meshes;
    // where VC2 forwards: each port on a domain edge, by its direction in the domain
    std::map<std::pair<FabricNodeId, RoutingDirection>, RoutingDirection> vc2_directions;
    // Only where each router sizes its own channels: leave out the VC0 and VC1 turns no route takes, so no channel is
    // allocated for them. Off, the graph keeps every turn stock wires, which stock-sized routers have channels for.
    bool only_turns_routes_take = false;
    // Needed on express meshes to tell which turns those are. On device: make_protected_ring_queries.
    RingQueries ring_queries;
};

// The stock builder's view of an edge. A cardinal inter-domain or VC2-only router is shaped like a mesh router: its
// producers are the other three cardinals and the worker. On Z an inter-domain router is its own family
// (router_vc_shape: every cardinal sends into it, its landings go over the domain on VC2), not the inter-mesh boundary,
// whose shape is a VC1 fanout it doesn't have; the chip's other routers see Z as its boundary either way (z_role_of).
// A VC2-only link never takes Z (ports_from_domain_links).
inline EdgeCapability stock_capability(EdgeCapability c, RoutingDirection direction) {
    if (c == EdgeCapability::INTERDOMAIN || c == EdgeCapability::INTRADOMAIN) {
        TT_FATAL(
            c == EdgeCapability::INTERDOMAIN || direction != RoutingDirection::Z, "fabric graph: a VC2-only link on Z");
        return direction == RoutingDirection::Z ? EdgeCapability::INTERDOMAIN : EdgeCapability::INTRAMESH_CARDINAL;
    }
    return c;
}

// Same routers, VCs and turns as the stock builder (turn_set_for_router), less the ones the options leave out.
std::unique_ptr<WiringRules> stock_wiring_rules(const std::vector<Port>& ports, const WiringOptions& options);

}  // namespace tt::tt_fabric::graph
