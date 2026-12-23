// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_graph_lowering.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/builder/injection_policy.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"

namespace tt::tt_fabric::graph {

std::map<FabricNodeId, PerDirectionCapabilities> chip_capabilities(const LogicalGraph& g) {
    std::map<FabricNodeId, PerDirectionCapabilities> chips;
    for (const auto& r : g.routers) {
        chips[r.port.node].at(*r.port.direction) = stock_capability(r.port.capability, *r.port.direction);
    }
    return chips;
}

RouterVcShape stock_router_shape(const Port& port, const PerDirectionCapabilities& chip, const WiringOptions& options) {
    const auto axis = options.express_axis.find(port.node.mesh_id);
    return router_vc_shape(
        options.topology,
        *port.direction,
        chip,
        axis == options.express_axis.end() ? ExpressAxis::NONE : axis->second,
        &options.vc_config);
}

namespace {

std::optional<ChannelIndex> host_rdma_channel_of(const LogicalGraph& g, RouterIndex r) {
    for (ChannelIndex c : g.channels_of(r, ChannelKind::Sender)) {
        if (g.channels[c].host_rdma) {
            return c;
        }
    }
    return std::nullopt;
}

// the senders a producer direction can name: not the host_rdma channel (RouterVcShape::producer_sender_counts)
std::array<uint32_t, builder_config::MAX_NUM_VCS> producer_counts_of(const ChannelGraph& cg, RouterIndex r) {
    std::array<uint32_t, builder_config::MAX_NUM_VCS> counts{};
    std::copy(cg.sender_counts[r].begin(), cg.sender_counts[r].end(), counts.begin());
    if (host_rdma_channel_of(cg.logical, r)) {
        counts[0] -= 1;
    }
    return counts;
}

}  // namespace

uint32_t stock_channel_index(const LogicalGraph& g, ChannelIndex c, Topology topology) {
    const auto& ch = g.channels[c];
    if (ch.kind == ChannelKind::Receiver) {
        return 0;
    }
    if (ch.injection) {
        return get_worker_connected_sender_channel();
    }
    if (is_relay_sender(g, ch)) {
        TT_FATAL(ch.vc == 0, "fabric graph: relay sender on vc{}", ch.vc);
        return builder_config::inter_domain_relay_sender_channel;
    }
    return builder::get_downstream_sender_channel_for_vc(
        is_2D_topology(topology),
        ch.vc,
        builder::routing_direction_to_eth_direction(**ch.from),
        builder::routing_direction_to_eth_direction(*g.routers[ch.router].port.direction));
}

ChannelGraph lower_to_channels(LogicalGraph logical, Topology topology) {
    ChannelGraph cg;
    uint32_t num_vcs = 0;
    for (const auto& vc : logical.vcs) {
        num_vcs = std::max(num_vcs, vc.id + 1);
    }

    std::set<std::tuple<RouterIndex, uint32_t, ChannelKind, uint32_t>> taken;
    cg.index_in_vc.resize(logical.channels.size());
    cg.enters_ring.assign(logical.channels.size(), false);
    cg.sender_counts.assign(logical.routers.size(), std::vector<uint32_t>(num_vcs, 0));
    for (ChannelIndex c = 0; c < logical.channels.size(); ++c) {
        const auto& ch = logical.channels[c];
        TT_FATAL(ch.vc < num_vcs, "fabric graph: channel on vc{} but only {} VCs", ch.vc, num_vcs);
        if (ch.host_rdma) {
            continue;  // placed after every other sender of its VC, below
        }
        const uint32_t idx = stock_channel_index(logical, c, topology);
        TT_FATAL(
            taken.emplace(ch.router, ch.vc, ch.kind, idx).second,
            "fabric graph: router {} has two {} channels at vc{} index {}",
            logical.routers[ch.router].id,
            ch.kind == ChannelKind::Sender ? "sender" : "receiver",
            ch.vc,
            idx);
        cg.index_in_vc[c] = idx;
        if (ch.kind == ChannelKind::Sender) {
            auto& n = cg.sender_counts[ch.router][ch.vc];
            n = std::max(n, idx + 1);
        }
    }
    // the host_rdma channel follows its VC's other senders; legacy_stock_sender_counts moves it to its stock position
    for (ChannelIndex c = 0; c < logical.channels.size(); ++c) {
        const auto& ch = logical.channels[c];
        if (ch.host_rdma) {
            cg.index_in_vc[c] = cg.sender_counts[ch.router][ch.vc]++;
        }
    }
    for (auto& counts : cg.sender_counts) {
        for (const auto& vc : logical.vcs) {
            counts[vc.id] = std::max(counts[vc.id], 1u);
        }
    }
    cg.chips = chip_capabilities(logical);
    cg.logical = std::move(logical);
    return cg;
}

void legacy_stock_sender_counts(ChannelGraph& cg, const WiringOptions& options) {
    const auto& g = cg.logical;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        const auto& port = g.routers[r].port;
        const auto shape = stock_router_shape(port, cg.chips.at(port.node), options);
        auto& counts = cg.sender_counts[r];
        // the host_rdma channel is VC0's last sender once padded to the stock width: the stock layout's place for it,
        // or past it when the router has a sender the stock layout has no slot for (a VC0 turn from Z, say)
        if (const auto host_rdma = host_rdma_channel_of(g, r)) {
            TT_FATAL(
                shape.host_rdma_channel.has_value(),
                "fabric graph: router {} has a host_rdma channel but its stock shape has none",
                g.routers[r].id);
            cg.index_in_vc[*host_rdma] = std::max(counts[0], shape.sender_counts[0]) - 1;
        }
        std::set<std::pair<uint32_t, uint32_t>> used;  // (vc, index)
        for (ChannelIndex c : g.channels_of(r, ChannelKind::Sender)) {
            used.emplace(g.channels[c].vc, cg.index_in_vc[c]);
        }
        for (uint32_t vc = 0; vc < counts.size(); ++vc) {
            counts[vc] = std::max(counts[vc], shape.sender_counts[vc]);
            // no stock layout to match (a forwarding VC2, an inter-domain router): padding keeps positions, not service
            if ((vc == 2 && options.vc_config.vc2_forwards) || port.capability == EdgeCapability::INTERDOMAIN ||
                port.capability == EdgeCapability::INTRADOMAIN) {
                continue;
            }
            for (uint32_t i = 0; i < counts[vc]; ++i) {
                if (!used.contains({vc, i})) {
                    cg.legacy_slots.push_back(LegacySlot{.router = r, .vc = vc, .index = i});
                }
            }
        }
    }
}

void mark_ring_entries(ChannelGraph& cg, const WiringOptions& options) {
    const auto& g = cg.logical;
    std::map<RouterIndex, std::vector<LegacySlot*>> legacy;
    for (auto& slot : cg.legacy_slots) {
        legacy[slot.router].push_back(&slot);
    }
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        const auto& port = g.routers[r].port;
        const auto& caps = cg.chips.at(port.node);
        const auto facing = builder::routing_direction_to_eth_direction(*port.direction);
        const bool express = options.express_axis.contains(port.node.mesh_id);
        const auto queries = express ? options.ring_queries(port.node) : ProtectedRingQueries{};
        const NonExpressInjectionPolicy non_express_policy(options.topology, facing);
        const ExpressInjectionPolicy express_policy(
            queries, caps, z_role_of(caps), *port.direction, port.capability, options.vc_config.intermesh_vc_disabled);
        const InjectionPolicy& policy = express ? static_cast<const InjectionPolicy&>(express_policy)
                                                : static_cast<const InjectionPolicy&>(non_express_policy);
        // no producer: the worker
        const auto enters_ring = [&](uint32_t vc, std::optional<eth_chan_directions> producer) {
            if (!builder_config::bubble_flow_control_enabled_on_vc(vc, options.topology) || !policy.participates(vc)) {
                return false;
            }
            return producer ? policy.producer_is_injection(vc, *producer) : policy.worker_is_injection(vc);
        };
        for (ChannelIndex c : g.channels_of(r, ChannelKind::Sender)) {
            const auto& ch = g.channels[c];
            // a relay comes off a perimeter router, never a ring
            if (is_relay_sender(g, ch)) {
                continue;
            }
            const auto producer =
                ch.injection ? std::nullopt : std::optional{builder::routing_direction_to_eth_direction(**ch.from)};
            cg.enters_ring[c] = enters_ring(ch.vc, producer);
            cg.logical.channels[c].on_no_route =
                express && producer && express_policy.participates(ch.vc) &&
                express_policy.producer_effect(ch.vc, *producer) == ProtectedDomainEffect::NON_CANONICAL;
        }
        // a legacy slot takes the producer stock names for it
        const builder::RouterProducerSlots stock_slots(facing, producer_counts_of(cg, r));
        for (LegacySlot* slot : legacy[r]) {
            const auto producer = stock_slots.producer_at(slot->vc, slot->index);
            slot->enters_ring = (producer || stock_slots.worker_channel(slot->vc) == slot->index) &&
                                enters_ring(slot->vc, producer);
        }
    }
}

}  // namespace tt::tt_fabric::graph
