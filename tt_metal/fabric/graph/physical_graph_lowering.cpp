// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "physical_graph_lowering.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <unordered_map>
#include <string>
#include <utility>

#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>

#include "tt_metal/fabric/erisc_datamover_builder.hpp"

namespace tt::tt_fabric::graph {

PhysicalGraph lower_to_physical(ChannelGraph graph, const ChannelAllocator& allocate, const IsLocal& is_local) {
    PhysicalGraph pg;
    static_cast<ChannelGraph&>(pg) = std::move(graph);
    const auto& g = pg.logical;
    pg.addresses.resize(g.channels.size());
    pg.layouts.resize(g.routers.size());
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        if (is_local && !is_local(g.routers[r].port.node)) {
            continue;
        }
        std::array<size_t, builder_config::MAX_NUM_VCS> counts{};
        std::copy(pg.sender_counts[r].begin(), pg.sender_counts[r].end(), counts.begin());
        pg.layouts[r] = allocate(counts);
        for (ChannelIndex c : g.routers[r].channels) {
            if (g.channels[c].host_rdma) {
                pg.layouts[r].host_rdma_sender = pg.index_in_vc[c];
            }
        }
        // fabric_domains_perf exp 19 (measurement only, never ship): a perimeter router's VC2 receiver, the last
        // channel placed, grows into the slots the allocator left unassigned; the layout ctor checks the end against
        // L1.
        if (const char* env = std::getenv("TT_FDP_PERIM_VC2_RX");
            env != nullptr && g.routers[r].port.capability == EdgeCapability::INTERDOMAIN &&
            !pg.layouts[r].receivers[2].empty()) {
            auto& rx = pg.layouts[r].receivers[2].front();
            const uint32_t from = rx.num_slots;
            rx.num_slots = static_cast<uint32_t>(std::stoul(env));
            log_info(
                tt::LogFabric, "FDP perimeter VC2 receiver: {} {} -> {} slots", g.routers[r].id, from, rx.num_slots);
        }
        // fabric_domains_perf exps 21 / 84 (measurement only, never ship): TT_FDP_HOST_RDMA_SLOTS=N sets every router's
        // host_rdma channel to N slots. Shrinking keeps every base (the freed slots stay unused); growing moves every
        // buffer placed after the channel up by the added slots, into the slots the allocator left unassigned (the
        // router's allocator, rebuilt from this layout, checks the end against usable L1, and buffer_overlaps checks
        // the result). The channel is no forwarding target (channel_graph_lowering.cpp producer_counts_of), so no
        // peer's downstream depth changes; moved receivers reach peers through the layouts (and the exchange); the
        // service reads the depth from this layout (ControlPlane::get_router_connection_info).
        if (const char* env = std::getenv("TT_FDP_HOST_RDMA_SLOTS"); env != nullptr && *env != '\0') {
            for (ChannelIndex c : g.routers[r].channels) {
                if (!g.channels[c].host_rdma) {
                    continue;
                }
                auto& layout = pg.layouts[r];
                auto& ch = layout.senders[g.channels[c].vc].at(pg.index_in_vc[c]);
                const uint32_t from = ch.num_slots;
                const auto slots = static_cast<uint32_t>(std::stoul(env));
                TT_FATAL(slots >= 1, "TT_FDP_HOST_RDMA_SLOTS={} must be at least 1", slots);
                if (slots > from) {
                    // the slot size from the layout itself: the next buffer starts `from` slots after this one
                    uint32_t next = UINT32_MAX;
                    for (const auto* side : {&layout.senders, &layout.receivers}) {
                        for (const auto& vc : *side) {
                            for (const auto& b : vc) {
                                if (b.base_address > ch.base_address) {
                                    next = std::min(next, b.base_address);
                                }
                            }
                        }
                    }
                    TT_FATAL(
                        next != UINT32_MAX && (next - ch.base_address) % from == 0,
                        "TT_FDP_HOST_RDMA_SLOTS: {} has no buffer after its host_rdma channel to size a slot by",
                        g.routers[r].id);
                    const uint32_t shift = (slots - from) * ((next - ch.base_address) / from);
                    for (auto* side : {&layout.senders, &layout.receivers}) {
                        for (auto& vc : *side) {
                            for (auto& b : vc) {
                                if (b.base_address > ch.base_address) {
                                    b.base_address += shift;
                                }
                            }
                        }
                    }
                }
                ch.num_slots = slots;
                log_info(tt::LogFabric, "FDP host_rdma slots: {} {} -> {} slots", g.routers[r].id, from, slots);
            }
        }
        const RouterChannelLayout& layout = pg.layouts[r];
        for (uint32_t vc = 0; vc < pg.sender_counts[r].size(); ++vc) {
            TT_FATAL(
                layout.senders[vc].size() == pg.sender_counts[r][vc],
                "fabric graph: the allocator gave {} {} vc{} senders, not {}",
                g.routers[r].id,
                layout.senders[vc].size(),
                vc,
                pg.sender_counts[r][vc]);
        }
        for (ChannelIndex c : g.routers[r].channels) {
            const auto& ch = g.channels[c];
            const bool sender = ch.kind == ChannelKind::Sender;
            const auto& built = sender ? layout.senders[ch.vc] : layout.receivers[ch.vc];
            const uint32_t i = sender ? pg.index_in_vc[c] : 0;
            TT_FATAL(
                i < built.size(),
                "fabric graph: the allocator gave {} no vc{} {}",
                g.routers[r].id,
                ch.vc,
                channel_name(ch));
            pg.addresses[c] = ChannelAddress{.base = built[i].base_address, .slots = built[i].num_slots};
        }
    }
    return pg;
}

std::vector<std::string> buffer_overlaps(const PhysicalGraph& graph, size_t slot_bytes) {
    std::vector<std::string> problems;
    for (RouterIndex r = 0; r < graph.layouts.size(); ++r) {
        struct Buffer {
            size_t begin, end;
            std::string name;
        };
        std::vector<Buffer> buffers;
        const auto& layout = graph.layouts[r];
        for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            for (size_t i = 0; i < layout.senders[vc].size(); ++i) {
                const auto& b = layout.senders[vc][i];
                buffers.push_back(
                    {b.base_address, b.base_address + (b.num_slots * slot_bytes), fmt::format("tx {}:{}", vc, i)});
            }
            for (size_t i = 0; i < layout.receivers[vc].size(); ++i) {
                const auto& b = layout.receivers[vc][i];
                buffers.push_back(
                    {b.base_address, b.base_address + (b.num_slots * slot_bytes), fmt::format("rx {}:{}", vc, i)});
            }
        }
        std::sort(buffers.begin(), buffers.end(), [](const Buffer& a, const Buffer& b) { return a.begin < b.begin; });
        for (size_t i = 1; i < buffers.size(); ++i) {
            if (buffers[i].begin < buffers[i - 1].end) {
                problems.push_back(fmt::format(
                    "{}: {} at {:#x} overlaps {} [{:#x}, {:#x})",
                    graph.logical.routers[r].id,
                    buffers[i].name,
                    buffers[i].begin,
                    buffers[i - 1].name,
                    buffers[i - 1].begin,
                    buffers[i - 1].end));
            }
        }
    }
    return problems;
}

std::vector<chan_id_t> bind_eth_channels(const LogicalGraph& g, const LiveEthChannels& live) {
    std::vector<chan_id_t> chans;
    for (const auto& r : g.routers) {
        const auto planes = live(r.port.node, *r.port.direction);
        TT_FATAL(
            r.port.plane < planes.size(),
            "fabric graph: router {} has no live eth channel ({} live that way)",
            r.id,
            planes.size());
        chans.push_back(planes[r.port.plane]);
    }
    return chans;
}

std::map<FabricNodeId, RouterIndex> legacy_handshake_masters(
    const LogicalGraph& g, const std::vector<chan_id_t>& eth_chans) {
    // FabricBuilder::discover_channels, then create_routers: directions in FabricContext::routing_directions
    // order into one hash map, then each direction's channels by plane into another; the master is its first.
    std::map<FabricNodeId, std::map<RoutingDirection, std::vector<RouterIndex>>> chips;
    std::map<FabricNodeId, std::map<chan_id_t, RouterIndex>> perimeter;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        const auto& p = g.routers[r].port;
        if (p.capability == EdgeCapability::INTERDOMAIN) {
            perimeter[p.node].emplace(eth_chans.at(r), r);
            chips[p.node];
            continue;
        }
        auto& planes = chips[p.node][*p.direction];
        planes.resize(std::max<size_t>(planes.size(), p.plane + 1));
        planes[p.plane] = r;
    }
    std::map<FabricNodeId, RouterIndex> masters;
    for (const auto& [node, dirs] : chips) {
        std::unordered_map<RoutingDirection, std::vector<RouterIndex>> by_direction;
        for (const auto d : {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W, RoutingDirection::Z}) {
            if (dirs.contains(d)) {
                by_direction[d] = dirs.at(d);
            }
        }
        std::unordered_map<chan_id_t, RouterIndex> routers;
        for (const auto& [d, planes] : by_direction) {
            for (RouterIndex r : planes) {
                routers.insert({eth_chans.at(r), r});
            }
        }
        for (const auto& [chan, r] : perimeter[node]) {
            routers.insert({chan, r});
        }
        masters[node] = routers.begin()->second;
    }
    return masters;
}

std::vector<LinkPairing> legacy_link_pairings(
    const LogicalGraph& g, Topology topology, const std::set<MeshId>& wrap_around_meshes) {
    using enum RoutingDirection;
    if (topology == Topology::NeighborExchange) {
        return {};
    }
    // per chip, each direction's routers by plane
    std::map<FabricNodeId, std::map<RoutingDirection, std::vector<std::optional<RouterIndex>>>> chips;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        const auto& p = g.routers[r].port;
        auto& planes = chips[p.node][*p.direction];
        planes.resize(std::max<size_t>(planes.size(), p.plane + 1));
        planes[p.plane] = r;
    }

    std::vector<LinkPairing> links;
    for (const auto& [node, dirs] : chips) {
        const auto pair = [&](RoutingDirection d1, RoutingDirection d2) {
            if (!dirs.contains(d1) || !dirs.contains(d2)) {
                return;
            }
            const auto& a = dirs.at(d1);
            const auto& b = dirs.at(d2);
            const auto num_links = static_cast<uint32_t>(std::min(a.size(), b.size()));
            for (uint32_t link = 0; link < num_links; ++link) {
                if (!a[link] || !b[link]) {
                    continue;  // dead perimeter plane (#65596)
                }
                links.push_back(LinkPairing{
                    .a = *a[link],
                    .b = *b[link],
                    .link = link,
                    .num_links = num_links,
                    .noc_vc = static_cast<uint32_t>(
                        FabricEriscDatamoverConfig::DEFAULT_NOC_VC +
                        (link % FabricEriscDatamoverConfig::NUM_EDM_NOC_VCS))});
            }
        };
        // same pairs, in the same order, as FabricBuilder::get_router_connection_pairs
        if (is_2D_topology(topology)) {
            for (const auto& [d1, d2] : {std::pair{N, S}, {E, W}, {N, E}, {N, W}, {S, E}, {S, W}, {Z, N}, {Z, S}, {Z, E}, {Z, W}}) {
                pair(d1, d2);
            }
        } else if (wrap_around_meshes.contains(node.mesh_id) && dirs.size() == 2) {
            pair(dirs.begin()->first, std::next(dirs.begin())->first);
        } else {
            pair(N, S);
            pair(E, W);
        }
    }
    return links;
}

}  // namespace tt::tt_fabric::graph
