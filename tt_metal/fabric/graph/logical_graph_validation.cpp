// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "logical_graph_validation.hpp"

#include <fmt/format.h>

#include "logical_graph_lowering.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <utility>

#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::graph {

std::vector<std::string> find_problems(
    const LogicalGraph& g, const WiringRules& rules, const ValidationLimits& limits) {
    std::vector<std::string> problems;
    auto where = [&](ChannelIndex c) {
        const auto& ch = g.channels[c];
        return g.routers[ch.router].id + ".vc" + std::to_string(ch.vc) + "." + channel_name(ch);
    };

    std::vector<std::vector<const LogicalEdge*>> link_out(g.channels.size());
    std::vector<bool> noc_fed(g.channels.size(), false);
    for (const auto& e : g.edges) {
        if (e.transport == Transport::Noc) {
            noc_fed[e.to] = true;
        } else {
            link_out[e.from].push_back(&e);
        }
    }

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
        if (!ch.injection && !noc_fed[c]) {
            problems.push_back(where(c) + ": forwarding sender with no inbound noc edge");
        }
    }

    for (const auto& e : g.edges) {
        if (e.transport != Transport::Noc) {
            continue;
        }
        const auto& from = g.channels[e.from];
        const auto& to = g.channels[e.to];
        const auto& up = g.routers[from.router].port;
        const auto& down = g.routers[to.router].port;
        const std::string what = where(e.from) + " -> " + where(e.to);
        if (from.kind != ChannelKind::Receiver || to.kind != ChannelKind::Sender) {
            problems.push_back(what + ": noc edge must run receiver -> sender");
        } else if (to.injection || to.from != up.direction) {
            // a sender slot has one producer: the forwarding sender for where the traffic came in
            problems.push_back(what + ": noc edge must feed the forwarding sender for its ingress direction");
        }
        if (from.router == to.router) {
            problems.push_back(what + ": U-turn into its own router");
        }
        if (up.node != down.node || up.plane != down.plane) {
            problems.push_back(what + ": noc edge leaves its chip or routing plane");
        }
        if (from.vc != to.vc) {
            problems.push_back(what + ": noc edge changes VC");
        } else if (!rules.wires(up, down, from.vc) && !is_folded_corner_turn(g, rules, from.router, to.router, from.vc)) {
            problems.push_back(what + ": the wiring rules don't wire this");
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
    std::set<std::pair<RouterIndex, uint32_t>> ring_members;  // (router, vc)
    for (const auto& ring : graph.rings) {
        for (const auto r : ring.members) {
            ring_members.emplace(r, ring.vc);
        }
    }
    for (const auto& e : graph.edges) {
        const auto& from = graph.channels[e.from];
        const auto& to = graph.channels[e.to];
        if (to.vc < from.vc) {
            problems.push_back(fmt::format(
                "{} VC{} {} feeds {}'s VC{}: a lower VC",
                graph.routers[from.router].id,
                from.vc,
                channel_name(from),
                graph.routers[to.router].id,
                to.vc));
        }
        const bool into_ring = from.kind == ChannelKind::Sender && to.kind == ChannelKind::Receiver &&
                               from.vc == to.vc && runs_bubble_flow_control(from.vc) &&
                               ring_members.contains({to.router, to.vc});
        if (!into_ring || enters_ring[e.from]) {
            continue;
        }
        const auto facing = *graph.routers[from.router].port.direction;
        const bool continues_along_ring = from.from && **from.from == get_opposite_direction(facing);
        if (!continues_along_ring) {
            problems.push_back(fmt::format(
                "{} VC{} {} enters a ring without bubble flow control",
                graph.routers[from.router].id,
                from.vc,
                channel_name(from)));
        }
    }
    return problems;
}

}  // namespace tt::tt_fabric::graph
