// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "logical_graph_lowering.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

#include <enchantum/enchantum.hpp>
#include <fmt/ranges.h>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/router_wiring_rules.hpp"

namespace tt::tt_fabric::graph {

namespace {

using RouterKey = std::tuple<FabricNodeId, PortDirection, uint32_t>;  // (node, direction, plane)

// the port on the far end of a same-mesh link faces back; an express chord is Z at both ends
PortDirection facing_back(PortDirection d) {
    return *d == RoutingDirection::Z ? d : PortDirection{get_opposite_direction(*d)};
}

class Lowering {
public:
    Lowering(const std::vector<Port>& ports, const WiringRules& rules) : ports_(ports), rules_(rules) {}

    LogicalGraph run() {
        g_.vcs = rules_.vcs();
        add_routers();
        link_peers();
        for (const auto& vc : g_.vcs) {
            add_channels(vc.id);
        }
        for (const auto& vc : g_.vcs) {
            add_turns(vc.id);
        }
        fold_1d_corners();
        add_relays();
        add_scatters();
        add_splits();
        add_host_rdma_channels();
        for (const auto& vc : g_.vcs) {
            add_eth_edges(vc.id);
        }
        add_rings();
        return std::move(g_);
    }

private:
    ChannelIndex add_channel(LogicalChannel ch) {
        const auto idx = static_cast<ChannelIndex>(g_.channels.size());
        g_.routers[ch.router].channels.push_back(idx);
        g_.channels.push_back(ch);
        return idx;
    }

    void add_routers() {
        for (const auto& p : ports_) {
            const auto r = static_cast<RouterIndex>(g_.routers.size());
            g_.routers.push_back(LogicalRouter{.id = router_id(p.node, p.direction, p.plane), .port = p});
            by_key_.emplace(RouterKey{p.node, p.direction, p.plane}, r);
            on_chip_plane_[{p.node, p.plane}].push_back(r);
        }
    }

    void link_peers() {
        for (auto& router : g_.routers) {
            const auto& p = router.port;
            if (p.capability == EdgeCapability::INTERDOMAIN) {
                continue;
            }
            std::optional<RouterIndex> match;
            // off the mesh's letters: the router on the peer chip's same plane linked back here
            const bool by_peer =
                p.capability == EdgeCapability::INTERMESH || p.capability == EdgeCapability::INTRADOMAIN;
            if (!by_peer) {
                const auto it = by_key_.find(RouterKey{p.peer, facing_back(p.direction), p.plane});
                if (it != by_key_.end() && g_.routers[it->second].port.peer == p.node) {
                    match = it->second;
                }
            } else {
                for (RouterIndex c : on_chip_plane_[{p.peer, p.plane}]) {
                    const auto& cp = g_.routers[c].port;
                    if (cp.capability == p.capability && cp.peer == p.node) {
                        TT_FATAL(!match, "fabric graph: router {} has more than one link peer", router.id);
                        match = c;
                    }
                }
            }
            TT_FATAL(match.has_value(), "fabric graph: router {} has no peer router at the far end", router.id);
            router.peer = match;
        }
    }

    void add_channels(uint32_t vc) {
        for (RouterIndex r = 0; r < g_.routers.size(); ++r) {
            const auto& port = g_.routers[r].port;
            if (!rules_.carries(port, vc)) {
                continue;
            }
            if (rules_.has_receiver(port, vc)) {
                add_channel(LogicalChannel{.router = r, .vc = vc, .kind = ChannelKind::Receiver});
            }
            if (rules_.has_worker(port, vc)) {
                add_channel(LogicalChannel{.router = r, .vc = vc, .kind = ChannelKind::Sender, .injection = true});
            }
        }
    }

    // after the turns, relays, scatters and splits, once every router's relay and split role is known, so it follows
    // every other VC0 sender and is never relayed. A split owner sends host_rdma traffic through the same split as its
    // worker channel. A router that relays (its link is down) or takes a relay or a split gets none: the host_rdma
    // channel is VC0's last sender (RouterVcShape::host_rdma_channel), a relay sender sits at its own index past the
    // stock VC0 (builder_config::inter_domain_relay_sender_channel), and the two cannot share a router within the
    // sender ceiling. A host_rdma write cannot leave by such a router (ControlPlane::get_host_rdma_connection_info).
    void add_host_rdma_channels() {
        std::vector<std::string> skipped;
        for (RouterIndex r = 0; r < g_.routers.size(); ++r) {
            if (!rules_.has_host_rdma(g_.routers[r].port)) {
                continue;
            }
            const auto senders = g_.channels_of(r, ChannelKind::Sender);
            if (g_.routers[r].port.relay_plane || std::any_of(senders.begin(), senders.end(), [&](ChannelIndex c) {
                    return is_relay_sender(g_, g_.channels[c]);
                })) {
                skipped.push_back(g_.routers[r].id);
                continue;
            }
            const ChannelIndex c = add_channel(LogicalChannel{
                .router = r, .vc = 0, .kind = ChannelKind::Sender, .injection = true, .host_rdma = true});
            // the kernel splits every worker channel off VC2, the host_rdma channel included
            if (const auto split = split_into_.find(r); split != split_into_.end()) {
                g_.edges.push_back(LogicalEdge{.from = c, .to = split->second, .transport = Transport::Noc});
            }
        }
        if (!skipped.empty()) {
            log_debug(
                tt::LogFabric,
                "fabric graph: no host_rdma channel on {} router(s) that relay or take a relay or split: {}",
                skipped.size(),
                fmt::join(skipped, " "));
        }
    }

    // the receiver on `up` feeds a forwarding sender on `down`, one sender per ingress direction
    void add_turn(RouterIndex up, RouterIndex down, uint32_t vc) {
        const PortDirection from = g_.routers[up].port.direction;
        auto [it, inserted] = forwarding_.try_emplace({down, vc, from}, 0);
        if (inserted) {
            it->second = add_channel(LogicalChannel{.router = down, .vc = vc, .kind = ChannelKind::Sender, .from = from});
        }
        g_.edges.push_back(LogicalEdge{.from = *g_.receiver(up, vc), .to = it->second, .transport = Transport::Noc});
    }

    // the stock turn sets
    void add_turns(uint32_t vc) {
        for (RouterIndex down = 0; down < g_.routers.size(); ++down) {
            const auto& d = g_.routers[down].port;
            for (RouterIndex up : on_chip_plane_[{d.node, d.plane}]) {
                const auto& u = g_.routers[up].port;
                if (up != down && rules_.carries(u, vc) && rules_.carries(d, vc) && rules_.wires(u, d, vc)) {
                    add_turn(up, down, vc);
                }
            }
        }
    }

    // 1D on a wrap-around mesh: a corner chip (two non-opposite directions) turns VC0 between them
    void fold_1d_corners() {
        for (const auto& [chip_plane, routers] : on_chip_plane_) {
            if (routers.size() == 2 && is_folded_corner_turn(g_, rules_, routers[0], routers[1], 0)) {
                add_turn(routers[0], routers[1], 0);
                add_turn(routers[1], routers[0], 0);
            }
        }
    }

    // A perimeter router whose link is down sends nothing on it: every sender it has, on any VC, relays over the NoC
    // into one more VC0 sender on its side's router on relay_plane (that router's relay sender). Each router takes at
    // most one relay.
    void add_relays() {
        std::map<RouterIndex, ChannelIndex> relay_to;  // relaying router -> the relay sender it feeds
        for (RouterIndex r = 0; r < g_.routers.size(); ++r) {
            const auto& p = g_.routers[r].port;
            if (!p.relay_plane) {
                continue;
            }
            TT_FATAL(
                p.capability == EdgeCapability::INTERDOMAIN,
                "fabric graph: {} relays off the perimeter",
                g_.routers[r].id);
            const auto it = by_key_.find(RouterKey{p.node, p.direction, *p.relay_plane});
            TT_FATAL(
                it != by_key_.end() && it->second != r,
                "fabric graph: {} relays to plane {}, which has no other router on its side",
                g_.routers[r].id,
                *p.relay_plane);
            const RouterIndex target = it->second;
            auto [slot, fresh] = forwarding_.try_emplace({target, 0, p.direction}, 0);
            TT_FATAL(fresh, "fabric graph: {} takes relays from two routers", g_.routers[target].id);
            slot->second = add_channel(
                LogicalChannel{.router = target, .vc = 0, .kind = ChannelKind::Sender, .from = p.direction});
            relay_to.emplace(r, slot->second);
        }
        for (const auto& [r, relay] : relay_to) {
            for (ChannelIndex c : g_.channels_of(r, ChannelKind::Sender)) {
                g_.edges.push_back(LogicalEdge{.from = c, .to = relay, .transport = Transport::Noc});
            }
        }
    }

    // The receive side of a down link: a live perimeter router lands, on the plane of the router that relays into it
    // (its partner plane), what the domain would have received on that plane, scattered by destination chip. It takes
    // over the partner's VC2 turns into the domain. A router further down a relay chain keeps its own (it receives
    // nothing).
    void add_scatters() {
        for (RouterIndex r = 0; r < g_.routers.size(); ++r) {
            const auto& p = g_.routers[r].port;
            if (!p.relay_plane) {
                continue;
            }
            const RouterIndex target = by_key_.at(RouterKey{p.node, p.direction, *p.relay_plane});
            const auto partner_rx = g_.receiver(r, 2);
            const auto live_rx = g_.receiver(target, 2);
            if (g_.routers[target].port.relay_plane || !partner_rx || !live_rx) {
                continue;
            }
            for (auto& e : g_.edges) {
                if (e.transport == Transport::Noc && e.from == *partner_rx) {
                    e.from = *live_rx;
                }
            }
        }
    }

    // The send side of more live links than the domain has planes: a live perimeter router whose plane has no domain
    // router (an aux router) takes, on its relay sender, what a same-side router owning a plane splits off to it (by
    // destination chip, in the kernel). Owners and aux routers pair in plane order; an aux router already taking a
    // relay takes no split. Only the owner's worker channels split (VC0's, and VC1's with VC1), onto the aux router's
    // relay sender (VC0): splitting forwarded traffic is deferred.
    void add_splits() {
        auto plane_has_domain_router = [&](RouterIndex r) {
            const auto& p = g_.routers[r].port;
            for (RouterIndex o : on_chip_plane_[{p.node, p.plane}]) {
                if (g_.routers[o].port.capability != EdgeCapability::INTERDOMAIN) {
                    return true;
                }
            }
            return false;
        };
        std::map<std::pair<FabricNodeId, PortDirection>, std::pair<std::vector<RouterIndex>, std::vector<RouterIndex>>>
            sides;  // -> (owners, aux), in plane order (routers are added in port order)
        for (RouterIndex r = 0; r < g_.routers.size(); ++r) {
            const auto& p = g_.routers[r].port;
            if (p.capability != EdgeCapability::INTERDOMAIN || p.relay_plane) {
                continue;
            }
            auto& [owners, aux] = sides[{p.node, p.direction}];
            (plane_has_domain_router(r) ? owners : aux).push_back(r);
        }
        for (auto& [side, routers] : sides) {
            auto& [owners, aux] = routers;
            // the design (#65599) pairs each aux router with one owner: at most two links per plane on a side. An aux
            // router with no owner left has no receive relay, and the peer, knowing nothing of this domain's planes,
            // sends on its link anyway: whatever it sends there for another chip could go nowhere, and its sender
            // would stall on credits. Refuse the topology at build instead. A side with no owner at all is on a chip
            // with no domain router (live links take the lowest planes, so any routed plane would have an owner): a
            // domain of that one chip, where every link lands its traffic on the chip and nothing needs relaying.
            TT_FATAL(
                owners.empty() || aux.size() <= owners.size(),
                "fabric graph: {} {} has {} live inter-domain link(s) on no routing plane but only {} owning one: "
                "more than two links per routing plane on an inter-domain side is not supported (#65599)",
                side.first,
                enchantum::to_string(*side.second),
                aux.size(),
                owners.size());
            // an owner taking a down router's relay scatters what it receives onto that plane, through the same VC0
            // downstream register a split's credits come back on: it takes no split (with live links on the lowest
            // planes, such a side has no aux router anyway)
            std::erase_if(owners, [&](RouterIndex o) { return forwarding_.contains({o, 0, side.second}); });
            std::sort(owners.begin(), owners.end(), [&](auto a, auto b) {
                return g_.routers[a].port.plane < g_.routers[b].port.plane;
            });
            std::sort(aux.begin(), aux.end(), [&](auto a, auto b) {
                return g_.routers[a].port.plane < g_.routers[b].port.plane;
            });
            for (size_t k = 0; k < std::min(owners.size(), aux.size()); ++k) {
                // scenario 4 (#65599): the aux router's VC2 receiver hands everything it receives to the owner's
                // receive relay (its otherwise idle VC0 receiver), which lands and forwards it on the owner's plane
                if (const auto aux_rx = g_.receiver(aux[k], 2)) {
                    const ChannelIndex relay_rx =
                        add_channel(LogicalChannel{.router = owners[k], .vc = 0, .kind = ChannelKind::Receiver});
                    g_.edges.push_back(LogicalEdge{.from = *aux_rx, .to = relay_rx, .transport = Transport::Noc});
                }
                auto [slot, fresh] = forwarding_.try_emplace({aux[k], 0, side.second}, 0);
                if (!fresh) {
                    continue;  // takes a relay already
                }
                slot->second = add_channel(
                    LogicalChannel{.router = aux[k], .vc = 0, .kind = ChannelKind::Sender, .from = side.second});
                split_into_.emplace(owners[k], slot->second);
                for (ChannelIndex c : g_.channels_of(owners[k], ChannelKind::Sender)) {
                    // VC0/VC1 traffic leaving the domain, from the worker channels only: the kernel does not split
                    // forwarded traffic (deferred), so only they get split edges (a host_rdma channel, added later,
                    // gets its own in add_host_rdma_channels)
                    if (g_.channels[c].vc != 2 && !g_.channels[c].from.has_value()) {
                        g_.edges.push_back(LogicalEdge{.from = c, .to = slot->second, .transport = Transport::Noc});
                    }
                }
            }
        }
    }

    void add_eth_edges(uint32_t vc) {
        for (RouterIndex r = 0; r < g_.routers.size(); ++r) {
            if (g_.routers[r].port.relay_plane) {
                continue;  // relays instead
            }
            const auto peer = g_.routers[r].peer;
            // a perimeter router's senders reach the peer's VC2 receiver, known at connect: its own stands in
            const bool perimeter = g_.routers[r].port.capability == EdgeCapability::INTERDOMAIN;
            const auto rx = g_.receiver(peer.value_or(r), perimeter ? 2 : vc);
            if (!rx) {
                continue;
            }
            for (ChannelIndex c : g_.routers[r].channels) {
                const auto& ch = g_.channels[c];
                if (ch.kind == ChannelKind::Sender && ch.vc == vc) {
                    g_.edges.push_back(
                        LogicalEdge{.from = c, .to = *rx, .transport = peer ? Transport::Eth : Transport::Dynamic});
                }
            }
        }
    }

    // walk E (or N) routers chip to chip; getting back to the start means it's a ring
    void add_rings() {
        std::set<RouterIndex> seen;
        for (RouterIndex start = 0; start < g_.routers.size(); ++start) {
            const auto& s = g_.routers[start].port;
            const bool walks = *s.direction == RoutingDirection::E || *s.direction == RoutingDirection::N;
            if (s.capability != EdgeCapability::INTRAMESH_CARDINAL || !walks || seen.contains(start)) {
                continue;
            }
            std::vector<RouterIndex> members{start};
            RouterIndex at = start;
            bool closed = false;
            while (members.size() <= g_.routers.size()) {
                const auto& far = g_.routers[*g_.routers[at].peer].port;
                const auto next = by_key_.find(RouterKey{far.node, s.direction, s.plane});
                if (next == by_key_.end() || !g_.routers[next->second].peer ||
                    g_.routers[next->second].port.capability != EdgeCapability::INTRAMESH_CARDINAL) {
                    break;
                }
                if (next->second == start) {
                    closed = true;
                    break;
                }
                members.push_back(next->second);
                at = next->second;
            }
            seen.insert(members.begin(), members.end());
            if (!closed) {
                continue;
            }
            for (const auto& vc : g_.vcs) {
                g_.rings.push_back(Ring{
                    .id = "ring." + g_.routers[start].id + ".vc" + std::to_string(vc.id),
                    .vc = vc.id,
                    .plane = s.plane,
                    .members = members});
            }
        }
    }

    const std::vector<Port>& ports_;
    const WiringRules& rules_;
    LogicalGraph g_;
    std::map<RouterKey, RouterIndex> by_key_;
    std::map<std::pair<FabricNodeId, uint32_t>, std::vector<RouterIndex>> on_chip_plane_;
    std::map<std::tuple<RouterIndex, uint32_t, PortDirection>, ChannelIndex> forwarding_;  // (router, vc, from)
    std::map<RouterIndex, ChannelIndex> split_into_;  // a split owner -> the aux router's relay sender it splits into
};

}  // namespace

bool is_folded_corner_turn(
    const LogicalGraph& g, const WiringRules& rules, RouterIndex up, RouterIndex down, uint32_t vc) {
    const auto& u = g.routers[up].port;
    const auto& d = g.routers[down].port;
    if (vc != 0 || u.node != d.node || u.plane != d.plane || !rules.folds_corners(u.node.mesh_id) ||
        u.direction == facing_back(d.direction)) {
        return false;
    }
    return std::count_if(g.routers.begin(), g.routers.end(), [&](const LogicalRouter& r) {
               return r.port.node == u.node && r.port.plane == u.plane;
           }) == 2;
}

LogicalGraph lower_to_logical(const std::vector<Port>& ports, const WiringRules& rules) {
    return Lowering(ports, rules).run();
}

}  // namespace tt::tt_fabric::graph
