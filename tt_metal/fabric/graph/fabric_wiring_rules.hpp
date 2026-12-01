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
};

inline EdgeCapability stock_capability(EdgeCapability c) {
    return c == EdgeCapability::INTERDOMAIN ? EdgeCapability::INTRAMESH_CARDINAL : c;
}

// Same routers, VCs and turns as the stock builder: the turn sets come from turn_set_for_router.
std::unique_ptr<WiringRules> stock_wiring_rules(const std::vector<Port>& ports, const WiringOptions& options);

// A packet comes in on `ingress` and leaves on `egress`.
struct Transit {
    PortDirection ingress;
    PortDirection egress;
    auto operator<=>(const Transit&) const = default;
};

// The next direction a packet at `at` takes toward `dst`, a chip of the same mesh; nullopt if there is none.
// On device: ControlPlane::get_forwarding_direction.
class RouteOracle {
public:
    virtual ~RouteOracle() = default;
    virtual std::optional<PortDirection> next_hop(const FabricNodeId& at, const FabricNodeId& dst) const = 0;
};

// Per mesh, the transits between cardinals that the route between some two of its chips takes. A mesh with
// express chords is left out: its turn sets already follow its routes.
std::map<MeshId, std::set<Transit>> transits_from_routes(const std::vector<Port>& ports, const RouteOracle& oracle);

// `rules` minus the VC0 turns between two intra-mesh cardinals that no route takes, in the meshes `used` has.
// A turn changes axis: going straight on stays wired, and so does every turn that involves an inter-mesh port.
std::unique_ptr<WiringRules> narrowed_to_routes(
    std::unique_ptr<WiringRules> rules, std::map<MeshId, std::set<Transit>> used);

}  // namespace tt::tt_fabric::graph
