// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "fabric_wiring_rules.hpp"

#include <algorithm>
#include <utility>

#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/router_wiring_rules.hpp"

namespace tt::tt_fabric::graph {

namespace {

bool is_z_boundary(const Port& p) { return is_z_boundary_router(*p.direction, p.capability); }

class StockWiringRules : public WiringRules {
public:
    StockWiringRules(const std::vector<Port>& ports, const WiringOptions& options) :
        options_(options), is_2d_(is_2D_topology(options.topology)) {
        for (const auto& p : ports) {
            chips_[p.node].at(*p.direction) = stock_capability(p.capability);
        }
    }

    std::vector<Vc> vcs() const override {
        std::vector<Vc> vcs{{.id = 0, .name = "vc0"}};
        if (is_2d_ && options_.vc_config.requires_vc1) {
            vcs.push_back({.id = 1, .name = "vc1_intermesh"});
        }
        if (is_2d_ && options_.vc_config.requires_vc2) {
            vcs.push_back({.id = 2, .name = "vc2"});
        }
        return vcs;
    }

    // stock skips the VC2 receiver on the inter-mesh Z router, so it gets no VC2 at all here
    bool carries(const Port& port, uint32_t vc) const override { return vc != 2 || !is_z_boundary(port); }

    bool has_worker(const Port&, uint32_t vc) const override {
        return vc == 0 || (vc == 2 && !options_.vc_config.vc2_forwards);
    }

    // a perimeter router's VC0 only sends, into the peer's VC2
    bool has_receiver(const Port& port, uint32_t vc) const override {
        return vc != 0 || port.capability != EdgeCapability::INTERDOMAIN;
    }

    bool wires(const Port& in, const Port& out, uint32_t vc) const override {
        const bool vc2_forwards = vc == 2 && options_.vc_config.vc2_forwards;
        if (in.direction == out.direction || (vc == 2 && !vc2_forwards) ||
            options_.topology == Topology::NeighborExchange) {
            return false;
        }
        const bool from_perimeter = in.capability == EdgeCapability::INTERDOMAIN;
        const bool to_perimeter = out.capability == EdgeCapability::INTERDOMAIN;
        if (from_perimeter || to_perimeter) {
            return vc != 1 && from_perimeter != to_perimeter && (vc == 0 ? to_perimeter : from_perimeter);
        }
        if (vc2_forwards) {
            vc = 0;
        }
        const auto turns = turn_set_for_router(
            options_.topology, *in.direction, chips_.at(in.node), axis_of(in.node.mesh_id), &options_.vc_config);
        return std::any_of(turns[vc].begin(), turns[vc].end(), [&](const ConnectionTarget& t) {
            return t.target_vc == vc && t.target_direction == *out.direction;
        });
    }

    bool folds_corners(MeshId mesh) const override {
        return !is_2d_ && options_.topology != Topology::NeighborExchange &&
               options_.wrap_around_meshes.contains(mesh);
    }

private:
    ExpressAxis axis_of(MeshId mesh) const {
        const auto it = options_.express_axis.find(mesh);
        return it == options_.express_axis.end() ? ExpressAxis::NONE : it->second;
    }

    WiringOptions options_;
    std::map<FabricNodeId, PerDirectionCapabilities> chips_;
    bool is_2d_ = false;
};

bool is_cardinal(const Port& p) { return p.capability == EdgeCapability::INTRAMESH_CARDINAL; }

class NarrowedRules : public WiringRules {
public:
    NarrowedRules(std::unique_ptr<WiringRules> base, std::map<MeshId, std::set<Transit>> used) :
        base_(std::move(base)), used_(std::move(used)) {}

    std::vector<Vc> vcs() const override { return base_->vcs(); }
    bool carries(const Port& port, uint32_t vc) const override { return base_->carries(port, vc); }
    bool has_worker(const Port& port, uint32_t vc) const override { return base_->has_worker(port, vc); }
    bool has_receiver(const Port& port, uint32_t vc) const override { return base_->has_receiver(port, vc); }
    bool folds_corners(MeshId mesh) const override { return base_->folds_corners(mesh); }

    bool wires(const Port& in, const Port& out, uint32_t vc) const override {
        if (!base_->wires(in, out, vc)) {
            return false;
        }
        const auto used = used_.find(in.node.mesh_id);
        if (vc != 0 || used == used_.end() || !is_cardinal(in) || !is_cardinal(out)) {
            return true;
        }
        const bool turn = *in.direction != *out.direction && *in.direction != get_opposite_direction(*out.direction);
        return !turn || used->second.contains(Transit{.ingress = in.direction, .egress = out.direction});
    }

private:
    std::unique_ptr<WiringRules> base_;
    std::map<MeshId, std::set<Transit>> used_;
};

}  // namespace

std::unique_ptr<WiringRules> stock_wiring_rules(const std::vector<Port>& ports, const WiringOptions& options) {
    return std::make_unique<StockWiringRules>(ports, options);
}

std::map<MeshId, std::set<Transit>> transits_from_routes(const std::vector<Port>& ports, const RouteOracle& oracle) {
    std::map<std::pair<FabricNodeId, PortDirection>, FabricNodeId> link;  // (chip, direction) -> neighbour
    std::map<MeshId, std::set<FabricNodeId>> nodes;
    std::set<MeshId> express;
    for (const auto& p : ports) {
        if (p.capability == EdgeCapability::INTRAMESH_EXPRESS) {
            express.insert(p.node.mesh_id);
        }
        if (!is_cardinal(p)) {
            continue;
        }
        nodes[p.node.mesh_id].insert(p.node);
        if (p.plane == 0) {
            link.emplace(std::pair{p.node, p.direction}, p.peer);
        }
    }

    std::map<MeshId, std::set<Transit>> transits;
    for (const auto& [mesh, members] : nodes) {
        if (express.contains(mesh)) {
            continue;
        }
        auto& used = transits[mesh];
        // routes are per destination: a packet for `dst` leaves `at` the same way wherever it came from
        for (const auto& dst : members) {
            for (const auto& at : members) {
                if (at == dst) {
                    continue;
                }
                const auto leave = oracle.next_hop(at, dst);
                TT_FATAL(leave.has_value(), "fabric graph: no next hop at {} toward {}", at, dst);
                const auto next = link.find({at, *leave});
                TT_FATAL(
                    next != link.end(), "fabric graph: the route to {} leaves {} by a direction with no port", dst, at);
                if (next->second == dst) {
                    continue;
                }
                const auto onward = oracle.next_hop(next->second, dst);
                TT_FATAL(onward.has_value(), "fabric graph: no next hop at {} toward {}", next->second, dst);
                used.insert(Transit{.ingress = PortDirection{get_opposite_direction(**leave)}, .egress = *onward});
            }
        }
    }
    return transits;
}

std::unique_ptr<WiringRules> narrowed_to_routes(
    std::unique_ptr<WiringRules> rules, std::map<MeshId, std::set<Transit>> used) {
    return std::make_unique<NarrowedRules>(std::move(rules), std::move(used));
}

}  // namespace tt::tt_fabric::graph
