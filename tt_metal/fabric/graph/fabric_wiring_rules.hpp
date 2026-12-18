// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "fabric_graph_types.hpp"
#include "tt_metal/fabric/builder/fabric_edge_capability.hpp"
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

struct WiringOptions {
    Topology topology = Topology::Mesh;
    IntermeshVCConfig vc_config;
    std::map<MeshId, ExpressAxis> express_axis;
    std::set<MeshId> wrap_around_meshes;
    // where VC2 forwards: each port on a domain edge, by its direction in the domain
    std::map<std::pair<FabricNodeId, RoutingDirection>, RoutingDirection> vc2_directions;
};

// The stock builder's view of an edge: an inter-domain one is a cardinal, or on Z the chip's boundary (a cardinal Z is
// an express chord's).
inline EdgeCapability stock_capability(EdgeCapability c, RoutingDirection direction) {
    if (c == EdgeCapability::INTERDOMAIN || c == EdgeCapability::INTRADOMAIN) {
        return direction == RoutingDirection::Z ? EdgeCapability::INTERMESH : EdgeCapability::INTRAMESH_CARDINAL;
    }
    return c;
}

// An inter-domain router on a Z port reuses the stock inter-mesh boundary router (stock_capability above). That router
// needs VC1 for traffic arriving from another mesh, or intermesh_vc_disabled to carry it on VC0 (router_vc_shape). A
// fabric with neither (one mesh per domain) can't build it.
inline bool stock_z_boundary_router_fits(const IntermeshVCConfig& vc_config) {
    return vc_config.requires_vc1 || vc_config.intermesh_vc_disabled;
}

// Same routers, VCs and turns as the stock builder: the turn sets come from turn_set_for_router.
std::unique_ptr<WiringRules> stock_wiring_rules(const std::vector<Port>& ports, const WiringOptions& options);

}  // namespace tt::tt_fabric::graph
