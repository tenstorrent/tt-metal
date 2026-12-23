// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "fabric_wiring_rules.hpp"

#include <algorithm>
#include <utility>

#include <hostdevcommon/fabric_common.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"

namespace tt::tt_fabric::graph {

namespace {

bool is_z_intermesh(const Port& p) { return is_z_intermesh_router(*p.direction, p.capability); }

class StockWiringRules : public WiringRules {
public:
    StockWiringRules(const std::vector<Port>& ports, const WiringOptions& options) :
        options_(options), is_2d_(is_2D_topology(options.topology)) {
        for (const auto& p : ports) {
            chips_[p.node].at(*p.direction) = stock_capability(p.capability, *p.direction);
        }
        if (options_.only_turns_routes_take && is_2d_) {
            for (const auto& [node, _] : chips_) {
                if (axis_of(node.mesh_id) != ExpressAxis::NONE) {
                    TT_FATAL(static_cast<bool>(options_.ring_queries), "fabric graph: no ring queries for {}", node);
                    rings_.emplace(node, options_.ring_queries(node));
                }
            }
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
    bool carries(const Port& port, uint32_t vc) const override {
        if (port.capability == EdgeCapability::INTRADOMAIN) {
            return vc == 2;
        }
        if (vc == 2 && options_.vc_config.vc2_forwards) {
            return port.capability == EdgeCapability::INTERDOMAIN || vc2_direction(port).has_value();
        }
        return vc != 2 || !is_z_intermesh(port);
    }

    bool has_worker(const Port&, uint32_t vc) const override {
        return vc == 0 || (vc == 2 && !options_.vc_config.vc2_forwards);
    }

    // every router with a VC0 worker, the perimeter's included: a service on an exit chip sends out of its domain
    bool has_host_rdma(const Port& port) const override {
        return options_.vc_config.requires_host_rdma && carries(port, 0) && has_worker(port, 0);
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
        // out of the domain on VC0 and VC1 (from another mesh), into it on VC2
        if (from_perimeter || to_perimeter) {
            return from_perimeter != to_perimeter && (vc == 2 ? from_perimeter : to_perimeter);
        }
        if (vc2_forwards) {
            // dimension order over the domain: on, or from its Y axis onto its X axis
            const auto from = vc2_direction(in);
            const auto to = vc2_direction(out);
            return from && to && (*to == get_opposite_direction(*from) || (is_y(*from) && !is_y(*to)));
        }
        const auto turns = turn_set_for_router(
            options_.topology, *in.direction, chips_.at(in.node), axis_of(in.node.mesh_id), &options_.vc_config);
        const bool stock = std::any_of(turns[vc].begin(), turns[vc].end(), [&](const ConnectionTarget& t) {
            return t.target_vc == vc && t.target_direction == *out.direction;
        });
        return stock && (!options_.only_turns_routes_take || !is_2d_ || vc > 1 || some_route_takes(in, out));
    }

    bool folds_corners(MeshId mesh) const override {
        return !is_2d_ && options_.topology != Topology::NeighborExchange &&
               options_.wrap_around_meshes.contains(mesh);
    }

private:
    static bool is_y(RoutingDirection d) { return d == RoutingDirection::N || d == RoutingDirection::S; }

    // Whether a VC0 or VC1 route turns here. Inside a mesh routes go along Y, then X, so X never turns back into Y; a
    // packet landing from another mesh starts over, and leaving for one is no such turn. The device may forward more
    // than this on chips with an exit (Routing2DCodec::live_downstreams is one answer per chip): no packet asks it to.
    // On an express mesh, crossing between rings where they end is on no route either.
    bool some_route_takes(const Port& in, const Port& out) const {
        const auto axis = axis_of(in.node.mesh_id);
        if (is_static_dor_forbidden(*in.direction, in.capability, *out.direction, out.capability, axis)) {
            return false;
        }
        const auto rings = rings_.find(in.node);
        return rings == rings_.end() ||
               classify_producer_effect(rings->second, *in.direction, in.capability, *out.direction, out.capability) !=
                   ProtectedDomainEffect::NON_CANONICAL;
    }

    std::optional<RoutingDirection> vc2_direction(const Port& port) const {
        const auto it = options_.vc2_directions.find({port.node, *port.direction});
        return it == options_.vc2_directions.end() ? std::nullopt : std::optional(it->second);
    }

    ExpressAxis axis_of(MeshId mesh) const {
        const auto it = options_.express_axis.find(mesh);
        return it == options_.express_axis.end() ? ExpressAxis::NONE : it->second;
    }

    WiringOptions options_;
    std::map<FabricNodeId, PerDirectionCapabilities> chips_;
    std::map<FabricNodeId, ProtectedRingQueries> rings_;  // express meshes' chips
    bool is_2d_ = false;
};

}  // namespace

std::unique_ptr<WiringRules> stock_wiring_rules(const std::vector<Port>& ports, const WiringOptions& options) {
    return std::make_unique<StockWiringRules>(ports, options);
}

}  // namespace tt::tt_fabric::graph
