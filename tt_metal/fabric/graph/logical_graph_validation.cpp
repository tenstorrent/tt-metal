// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "logical_graph_validation.hpp"

#include <fmt/format.h>

#include "logical_graph_lowering.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::graph {

namespace {

// a router by its side (chip and direction) and plane
using SidePlane = std::tuple<FabricNodeId, PortDirection, uint32_t>;

std::map<SidePlane, RouterIndex> routers_by_side_plane(const LogicalGraph& g) {
    std::map<SidePlane, RouterIndex> by_side_plane;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        const auto& p = g.routers[r].port;
        by_side_plane.emplace(SidePlane{p.node, p.direction, p.plane}, r);
    }
    return by_side_plane;
}

// The router a relaying router's traffic ends at: each relaying router hands it to its side's router on its relay
// plane. Nothing where the chain leaves the side or loops.
std::optional<RouterIndex> relay_chain_end(
    const LogicalGraph& g, const std::map<SidePlane, RouterIndex>& by_side_plane, RouterIndex r) {
    for (size_t hops = 0; hops <= g.routers.size(); ++hops) {
        const auto& p = g.routers[r].port;
        if (!p.relay_plane) {
            return r;
        }
        const auto it = by_side_plane.find({p.node, p.direction, *p.relay_plane});
        if (it == by_side_plane.end()) {
            return std::nullopt;
        }
        r = it->second;
    }
    return std::nullopt;
}

// Relays: every relay chain ends at a router whose link is up, and each relay sender takes one router's relay.
template <typename Where>
void find_relay_problems(const LogicalGraph& g, const Where& where, std::vector<std::string>& problems) {
    const auto by_side_plane = routers_by_side_plane(g);
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        if (!relay_chain_end(g, by_side_plane, r)) {
            problems.push_back(g.routers[r].id + ": relay chain does not end at a live link");
        }
    }

    std::map<ChannelIndex, std::set<RouterIndex>> relayed_by;  // relay sender -> the routers relaying into it
    for (const auto& e : g.edges) {
        if (e.transport == Transport::Noc && g.channels[e.from].kind == ChannelKind::Sender) {
            relayed_by[e.to].insert(g.channels[e.from].router);
        }
    }
    for (const auto& [relay, routers] : relayed_by) {
        if (routers.size() != 1) {
            problems.push_back(where(relay) + ": relayed into by " + std::to_string(routers.size()) + " routers");
        }
    }
}

// A live perimeter router's scatter partner: the plane of the router on its side that relays straight into it.
std::map<RouterIndex, uint32_t> scatter_partner_planes(const LogicalGraph& g) {
    const auto by_side_plane = routers_by_side_plane(g);
    std::map<RouterIndex, uint32_t> partner_plane;
    for (const auto& router : g.routers) {
        const auto& p = router.port;
        if (!p.relay_plane) {
            continue;
        }
        const auto it = by_side_plane.find({p.node, p.direction, *p.relay_plane});
        if (it != by_side_plane.end() && !g.routers[it->second].port.relay_plane) {
            partner_plane.emplace(it->second, p.plane);
        }
    }
    return partner_plane;
}

}  // namespace

std::vector<std::string> find_problems(
    const LogicalGraph& g, const WiringRules& rules, const ValidationLimits& limits) {
    std::vector<std::string> problems;
    auto where = [&](ChannelIndex c) {
        const auto& ch = g.channels[c];
        return g.routers[ch.router].id + ".vc" + std::to_string(ch.vc) + "." + channel_name(ch);
    };

    std::vector<std::vector<const LogicalEdge*>> link_out(g.channels.size());
    std::vector<bool> noc_fed(g.channels.size(), false);
    std::vector<size_t> relays_out(g.channels.size(), 0);
    for (const auto& e : g.edges) {
        if (e.transport == Transport::Noc) {
            noc_fed[e.to] = true;
            relays_out[e.from] += g.channels[e.from].kind == ChannelKind::Sender;
        } else {
            link_out[e.from].push_back(&e);
        }
    }
    find_relay_problems(g, where, problems);
    // a live perimeter router's VC2 receiver also lands on its scatter partner's plane
    const auto partner_plane = scatter_partner_planes(g);

    std::map<std::pair<RouterIndex, uint32_t>, std::pair<uint32_t, uint32_t>> counts;  // -> (senders, receivers)
    for (ChannelIndex c = 0; c < g.channels.size(); ++c) {
        const auto& ch = g.channels[c];
        const auto& router = g.routers[ch.router];
        auto& [senders, receivers] = counts[{ch.router, ch.vc}];
        if (ch.kind == ChannelKind::Receiver) {
            ++receivers;
            continue;
        }
        ++senders;
        if (!ch.injection && !noc_fed[c]) {
            problems.push_back(where(c) + ": forwarding sender with no inbound noc edge");
        }
        if (router.port.relay_plane) {
            if (!link_out[c].empty()) {
                problems.push_back(where(c) + ": relaying sender with a link edge");
            }
            if (relays_out[c] != 1) {
                problems.push_back(where(c) + ": expected one relay edge, found " + std::to_string(relays_out[c]));
            }
            continue;
        }
        if (relays_out[c] > 1) {
            problems.push_back(where(c) + ": more than one split edge");
        }
        const bool perimeter = router.port.capability == EdgeCapability::INTERDOMAIN;
        const Transport link = perimeter ? Transport::Dynamic : Transport::Eth;
        size_t links = 0;
        for (const auto* e : link_out[c]) {
            if (e->transport != link) {
                problems.push_back(
                    where(c) +
                    (perimeter ? ": perimeter sender with an eth edge" : ": dynamic edge off the perimeter"));
                continue;
            }
            ++links;
            const auto& to = g.channels[e->to];
            const auto far = perimeter ? std::optional<RouterIndex>{ch.router} : router.peer;
            if (to.kind != ChannelKind::Receiver || to.vc != (perimeter ? 2 : ch.vc) || !far || to.router != *far) {
                problems.push_back(where(c) + ": link edge does not reach the far receiver on its VC");
            }
        }
        if (links != 1) {
            problems.push_back(where(c) + ": expected one link edge, found " + std::to_string(links));
        }
    }

    // whether a domain router (not an inter-domain one) routes this plane on this chip
    const auto plane_has_domain_router = [&](const Port& port) {
        return std::any_of(g.routers.begin(), g.routers.end(), [&](const LogicalRouter& r) {
            return r.port.node == port.node && r.port.plane == port.plane &&
                   r.port.capability != EdgeCapability::INTERDOMAIN;
        });
    };
    // receive relay -> the aux receivers feeding it (scenario 4: exactly one)
    std::map<ChannelIndex, size_t> receive_relay_feeds;
    for (ChannelIndex c = 0; c < g.channels.size(); ++c) {
        if (is_receive_relay(g, g.channels[c])) {
            receive_relay_feeds[c] = 0;
        }
    }
    // splits (scenario 3) pair owners and aux routers one to one: owner -> the aux routers it splits into, and back
    std::map<RouterIndex, std::set<RouterIndex>> split_aux_of;
    std::map<RouterIndex, std::set<RouterIndex>> split_owners_of;

    for (const auto& e : g.edges) {
        if (e.transport != Transport::Noc) {
            continue;
        }
        const auto& from = g.channels[e.from];
        const auto& to = g.channels[e.to];
        const auto& up = g.routers[from.router].port;
        const auto& down = g.routers[to.router].port;
        const std::string what = where(e.from) + " -> " + where(e.to);
        if (is_receive_relay(g, to)) {
            // scenario 4: a live aux router's VC2 receiver into the receive relay of a same-side router owning a plane
            const bool from_aux = from.kind == ChannelKind::Receiver && from.vc == 2 &&
                                  up.capability == EdgeCapability::INTERDOMAIN && !up.relay_plane &&
                                  !plane_has_domain_router(up);
            if (!from_aux || down.relay_plane || !plane_has_domain_router(down) || up.node != down.node ||
                up.direction != down.direction || up.plane == down.plane) {
                problems.push_back(
                    what + ": a receive relay takes only a same-side aux router's VC2 receiver, into a router owning "
                           "a plane");
            }
            receive_relay_feeds[e.to]++;
            continue;
        }
        if (from.kind == ChannelKind::Sender && !up.relay_plane) {
            // a split (scenario 3): from a worker channel (VC0/VC1) of a live perimeter router owning a plane into the
            // relay sender of a same-side aux router (a live one whose plane has no domain router). Only worker
            // channels split: the kernel does not split forwarded traffic (deferred).
            const bool aux = down.capability == EdgeCapability::INTERDOMAIN && !down.relay_plane &&
                             !plane_has_domain_router(down);
            const bool owner = up.capability == EdgeCapability::INTERDOMAIN && plane_has_domain_router(up);
            const bool worker = from.vc != 2 && !from.from.has_value();
            if (up.capability != EdgeCapability::INTERDOMAIN) {
                problems.push_back(what + ": noc edge must run receiver -> sender (or be a relay or split)");
            } else if (
                !owner || !worker || !aux || up.node != down.node || up.direction != down.direction ||
                up.plane == down.plane || to.vc != 0 || to.injection || !is_relay_sender(g, to)) {
                problems.push_back(
                    what + ": a split runs only from a VC0/VC1 worker channel of a router owning a plane, into a "
                           "same-side aux router's relay sender");
            }
            if (up.capability == EdgeCapability::INTERDOMAIN) {
                split_aux_of[from.router].insert(to.router);
                split_owners_of[to.router].insert(from.router);
            }
            continue;
        }
        if (from.kind == ChannelKind::Sender && up.relay_plane) {
            // a relay: from a down perimeter router into the relay sender of its side's router on its relay plane
            if (down.capability != EdgeCapability::INTERDOMAIN || up.node != down.node ||
                up.direction != down.direction || down.plane != *up.relay_plane || to.kind != ChannelKind::Sender ||
                to.vc != 0 || to.injection || !is_relay_sender(g, to)) {
                problems.push_back(
                    what + ": relay edge that does not reach its side's relay sender on its relay plane");
            }
            continue;
        }
        if (from.kind != ChannelKind::Receiver || to.kind != ChannelKind::Sender) {
            problems.push_back(what + ": noc edge must run receiver -> sender");
        } else if (to.injection || to.from != up.direction) {
            // a sender slot has one producer: the forwarding sender for where the traffic came in
            problems.push_back(what + ": noc edge must feed the forwarding sender for its ingress direction");
        }
        if (from.router == to.router) {
            problems.push_back(what + ": U-turn into its own router");
        }
        // a live perimeter router's VC2 receiver also lands on its scatter partner's plane
        const auto partner = partner_plane.find(from.router);
        const bool scatters = from.vc == 2 && partner != partner_plane.end() && down.plane == partner->second;
        if (up.node != down.node || (up.plane != down.plane && !scatters)) {
            problems.push_back(what + ": noc edge leaves its chip or routing plane");
        }
        if (from.vc != to.vc) {
            problems.push_back(what + ": noc edge changes VC");
        } else if (!rules.wires(up, down, from.vc) && !is_folded_corner_turn(g, rules, from.router, to.router, from.vc)) {
            problems.push_back(what + ": the wiring rules don't wire this");
        }
    }

    for (const auto& [owner, aux] : split_aux_of) {
        if (aux.size() != 1) {
            problems.push_back(
                g.routers[owner].id + ": a router splits onto one aux router, found " + std::to_string(aux.size()));
        }
    }
    for (const auto& [aux, owners] : split_owners_of) {
        if (owners.size() != 1) {
            problems.push_back(
                g.routers[aux].id + ": an aux router takes one router's split, found " + std::to_string(owners.size()));
        }
    }

    for (const auto& [relay, feeds] : receive_relay_feeds) {
        if (feeds != 1) {
            problems.push_back(
                where(relay) + ": a receive relay takes one aux router, found " + std::to_string(feeds));
        }
        // with live links on the lowest planes, a side never has both a down link on a routed plane and an aux link:
        // a router taking a receive relay neither takes a relay nor scatters
        if (partner_plane.contains(g.channels[relay].router)) {
            problems.push_back(where(relay) + ": a router taking a receive relay also scatters");
        }
    }

    for (const auto& [key, n] : counts) {
        const auto& id = g.routers[key.first].id;
        if (limits.max_sender_channels_per_vc != 0 && n.first > limits.max_sender_channels_per_vc) {
            problems.push_back(
                id + ".vc" + std::to_string(key.second) + ": " + std::to_string(n.first) + " sender channels, limit " +
                std::to_string(limits.max_sender_channels_per_vc));
        }
        if (limits.max_receiver_channels_per_vc != 0 && n.second > limits.max_receiver_channels_per_vc) {
            problems.push_back(
                id + ".vc" + std::to_string(key.second) + ": " + std::to_string(n.second) +
                " receiver channels, limit " + std::to_string(limits.max_receiver_channels_per_vc));
        }
    }
    return problems;
}

void validate(const LogicalGraph& graph, const WiringRules& rules, const ValidationLimits& limits) {
    const auto problems = find_problems(graph, rules, limits);
    if (problems.empty()) {
        return;
    }
    std::string all;
    for (const auto& p : problems) {
        all += "\n  " + p;
    }
    TT_THROW("fabric graph: {} validation problem(s):{}", problems.size(), all);
}

void mark_first_level_acks(LogicalGraph& graph, const RouterVcPredicate& first_level_ack) {
    for (auto& e : graph.edges) {
        const auto& sender = graph.channels[e.from];
        e.first_level_ack =
            e.transport == Transport::Eth && sender.kind == ChannelKind::Sender && first_level_ack(sender.router, sender.vc);
    }
}

std::vector<std::string> first_level_ack_problems(
    const LogicalGraph& graph,
    const std::vector<bool>& enters_ring,
    const RouterVcPredicate& runs_bubble_flow_control,
    const std::function<bool(uint32_t)>& vc_runs_bubble_flow_control) {
    std::set<std::pair<RouterIndex, uint32_t>> ring_members;  // (router, vc), on the VCs that need the bubble
    for (const auto& ring : graph.rings) {
        if (!vc_runs_bubble_flow_control(ring.vc)) {
            continue;  // a cycle in the channels that no route takes around (VC2 over the wraps)
        }
        for (const auto r : ring.members) {
            ring_members.emplace(r, ring.vc);
        }
    }
    std::vector<std::string> problems;
    std::map<std::pair<RouterIndex, uint32_t>, bool> setting;  // (router, vc) -> first-level ACKs
    for (const auto& e : graph.edges) {
        if (e.transport != Transport::Eth) {
            continue;  // ACKs come back over the link a packet crossed
        }
        const auto& from = graph.channels[e.from];
        const auto& to = graph.channels[e.to];
        const auto edge = [&] {
            return fmt::format(
                "{} VC{} {} -> {} VC{}",
                graph.routers[from.router].id,
                from.vc,
                channel_name(from),
                graph.routers[to.router].id,
                to.vc);
        };
        const bool acks = e.first_level_ack;
        if (acks && to.vc != from.vc) {
            problems.push_back(fmt::format("{}: first-level ACKs across VCs", edge()));
        }
        const bool on_ring = ring_members.contains({from.router, from.vc}) || ring_members.contains({to.router, to.vc});
        if (!acks && on_ring) {
            problems.push_back(fmt::format("{}: on a ring without first-level ACKs", edge()));
        }
        const bool bubble_check = enters_ring[e.from] && runs_bubble_flow_control(from.router, from.vc);
        if (!acks && bubble_check && !on_ring) {
            problems.push_back(fmt::format("{}: the sender's bubble check is on without first-level ACKs", edge()));
        }
        for (const auto& [router, vc] : {std::pair{from.router, from.vc}, std::pair{to.router, to.vc}}) {
            const auto [it, first] = setting.try_emplace({router, vc}, acks);
            if (!first && it->second != acks) {
                problems.push_back(fmt::format(
                    "{} VC{}: its links disagree on first-level ACKs ({}), but a router has one setting per VC",
                    graph.routers[router].id,
                    vc,
                    edge()));
            }
        }
    }
    return problems;
}

std::vector<std::string> bubble_flow_control_problems(
    const LogicalGraph& graph, const std::vector<bool>& enters_ring, const VcPredicate& runs_bubble_flow_control) {
    std::vector<std::string> problems;
    for (const auto& e : graph.edges) {
        const auto& from = graph.channels[e.from];
        const auto& to = graph.channels[e.to];
        // A relay (or split) into a perimeter router's relay sender (VC0) may come off any VC: that sender only sends
        // over its link, into the peer domain's VC2 receiver, so nothing it waits on waits back on this domain's VCs.
        const bool into_relay_sender = e.transport == Transport::Noc && from.kind == ChannelKind::Sender &&
                                       graph.routers[to.router].port.capability == EdgeCapability::INTERDOMAIN &&
                                       is_relay_sender(graph, to);
        // A receive relay sits on VC0's receiver slot but carries VC2 arrivals: it lands and forwards them on VC2.
        const bool into_receive_relay = e.transport == Transport::Noc && is_receive_relay(graph, to);
        if (to.vc < from.vc && !into_relay_sender && !into_receive_relay) {
            problems.push_back(fmt::format(
                "{} VC{} {} feeds {}'s VC{}: a lower VC",
                graph.routers[from.router].id,
                from.vc,
                channel_name(from),
                graph.routers[to.router].id,
                to.vc));
        }
    }
    // every sender a ring's router has on its VC enters the ring under the bubble check, continues along the ring (it
    // is fed from the port linked to the router before), or is a turn no route takes
    for (const auto& ring : graph.rings) {
        if (!runs_bubble_flow_control(ring.vc)) {
            continue;
        }
        const size_t n = ring.members.size();
        for (size_t i = 0; i < n; ++i) {
            const RouterIndex member = ring.members[i];
            const RouterIndex before = ring.members[(i + n - 1) % n];
            const auto along = graph.routers[*graph.routers[before].peer].port.direction;
            for (ChannelIndex c : graph.channels_of(member, ChannelKind::Sender)) {
                const auto& ch = graph.channels[c];
                const bool continues_along_ring = ch.from && *ch.from == along;
                if (ch.vc != ring.vc || enters_ring[c] || continues_along_ring || ch.on_no_route) {
                    continue;
                }
                problems.push_back(fmt::format(
                    "{} VC{} {} enters a ring without bubble flow control ({})",
                    graph.routers[member].id,
                    ch.vc,
                    channel_name(ch),
                    ring.id));
            }
        }
    }
    return problems;
}

}  // namespace tt::tt_fabric::graph
