// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_trimming.hpp"

#include <algorithm>
#include <limits>
#include <set>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/fabric_context.hpp"  // is_2D_topology

namespace tt::tt_fabric::graph {

namespace {

std::string sender_name(const LogicalChannel& channel, bool is_2d) {
    if (!channel.from) {
        return fmt::format("vc{}/{}", channel.vc, channel_name(channel));
    }
    // a 1D router has one forwarding sender; a stock-sized one can't tell where its traffic comes in
    return is_2d ? fmt::format("vc{}/fwd<{}", channel.vc, enchantum::to_string(**channel.from))
                 : fmt::format("vc{}/fwd", channel.vc);
}

CapturedRouter captured_router(
    const LogicalGraph& g, RouterIndex r, const RouterVcShape& stock, const WiringOptions& options) {
    CapturedRouter out{.router = g.routers[r].id};
    std::set<uint32_t> ids;
    for (ChannelIndex c : g.channels_of(r, ChannelKind::Sender)) {
        const auto& channel = g.channels[c];
        TT_FATAL(
            !channel.host_rdma || stock.host_rdma_channel.has_value(),
            "fabric graph: {} has a host RDMA channel but its stock shape has none",
            out.router);
        const uint32_t id = channel.host_rdma
                                ? *stock.host_rdma_channel
                                : stock.flat_sender_id(channel.vc, stock_channel_index(g, c, options.topology));
        const auto name = sender_name(channel, is_2D_topology(options.topology));
        TT_FATAL(ids.insert(id).second, "fabric graph: {} {} shares stock channel {}", out.router, name, id);
        out.senders.push_back({.name = name, .id = id});
    }
    return out;
}

bool is_used(const ChannelTrimmingOverrides& row, uint32_t id) { return row.is_sender_channel_used(id); }

// The profile's row is this router's, sender by sender
void check_row(const ChannelTrimmingOverrides& row, const CapturedRouter& captured, const CapturedRouter& built) {
    TT_FATAL(
        captured.router == built.router,
        "Channel trimming profile: the row of router {} was captured on router {}. Recapture it on this fabric.",
        built.router,
        captured.router);
    std::set<std::string> names;
    for (const auto& sender : built.senders) {
        names.insert(sender.name);
        const auto it = std::find_if(
            captured.senders.begin(), captured.senders.end(), [&](const auto& s) { return s.name == sender.name; });
        TT_FATAL(
            it != captured.senders.end() && it->id == sender.id,
            "Channel trimming profile: router {} has channel {} (id {}), which the profile {}. Recapture it on this "
            "fabric.",
            built.router,
            sender.name,
            sender.id,
            it == captured.senders.end() ? std::string("doesn't list") : fmt::format("has as id {}", it->id));
    }
    // a sender this build left out because no route takes its turn: fine unused, a different routing otherwise
    for (const auto& sender : captured.senders) {
        TT_FATAL(
            names.contains(sender.name) || !is_used(row, sender.id),
            "Channel trimming profile: router {} used channel {}, which no route of this fabric takes. Recapture it on "
            "this fabric.",
            built.router,
            sender.name);
    }
}

}  // namespace

CapturedRouter captured_router(const LogicalGraph& g, RouterIndex r, const WiringOptions& options) {
    const auto& port = g.routers.at(r).port;
    return captured_router(g, r, stock_router_shape(port, chip_capabilities(g).at(port.node), options), options);
}

std::map<RouterIndex, ChannelTrimmingOverrides> trimming_rows(
    const LogicalGraph& g, const TrimmingProfile& profile, const RowKeyOf& key_of, const WiringOptions& options) {
    const auto chips = chip_capabilities(g);
    std::map<RouterIndex, ChannelTrimmingOverrides> rows;
    size_t matched = 0;
    for (RouterIndex r = 0; r < g.routers.size(); ++r) {
        const auto key = key_of(r);
        if (!key) {
            continue;
        }
        const auto stock = stock_router_shape(g.routers[r].port, chips.at(g.routers[r].port.node), options);
        std::optional<ChannelTrimmingOverrides> row;
        if (profile.rows && profile.rows->contains(*key)) {
            ++matched;
            row = profile.rows->at(*key);
            const auto captured = profile.routers.find(*key);
            TT_FATAL(
                captured != profile.routers.end(),
                "Channel trimming profile: the row of router {} doesn't name its router and senders, so it can't be "
                "checked against this fabric. Recapture it.",
                g.routers[r].id);
            check_row(*row, captured->second, captured_router(g, r, stock, options));
        }
        if (profile.overrides.has_any_override()) {
            std::array<std::size_t, builder_config::MAX_NUM_VCS> senders{};
            std::array<std::size_t, builder_config::MAX_NUM_VCS> receivers{};
            std::copy(stock.sender_counts.begin(), stock.sender_counts.end(), senders.begin());
            std::copy(stock.receiver_counts.begin(), stock.receiver_counts.end(), receivers.begin());
            if (!row) {
                row = every_channel_used(senders, receivers);
            }
            apply_global_overrides_to_entry(*row, profile.overrides, senders, receivers);
        }
        if (row) {
            rows.emplace(r, *row);
        }
    }
    TT_FATAL(
        !profile.rows || matched == profile.rows->size(),
        "Channel trimming profile: {} of its {} routers are not on this host's fabric. Recapture it on this fabric.",
        profile.rows->size() - matched,
        profile.rows->size());
    return rows;
}

std::vector<std::string> trim(
    LogicalGraph& g, const std::map<RouterIndex, ChannelTrimmingOverrides>& rows, const WiringOptions& options) {
    const auto chips = chip_capabilities(g);
    std::vector<bool> gone(g.channels.size(), false);
    std::vector<std::string> names;
    for (const auto& [r, row] : rows) {
        const auto& port = g.routers[r].port;
        const auto router = captured_router(g, r, stock_router_shape(port, chips.at(port.node), options), options);
        const auto senders = g.channels_of(r, ChannelKind::Sender);
        for (size_t i = 0; i < senders.size(); ++i) {
            const auto& channel = g.channels[senders[i]];
            if (channel.from && channel.vc <= 1 && !is_relay_sender(g, channel) &&
                !is_used(row, router.senders[i].id)) {
                gone[senders[i]] = true;
                names.push_back(router.router + "/" + router.senders[i].name);
            }
        }
    }
    if (names.empty()) {
        return names;
    }

    for (const auto& e : g.edges) {
        if (gone[e.to]) {
            const auto& sender = g.channels[e.to];
            g.routers[g.channels[e.from].router].trimmed_turns.push_back(
                {.vc = sender.vc, .to = g.routers[sender.router].port.direction});
        }
    }
    std::erase_if(g.edges, [&](const LogicalEdge& e) { return gone[e.from] || gone[e.to]; });
    std::vector<ChannelIndex> moved_to(g.channels.size(), 0);
    std::vector<LogicalChannel> kept;
    for (ChannelIndex c = 0; c < g.channels.size(); ++c) {
        moved_to[c] = static_cast<ChannelIndex>(kept.size());
        if (!gone[c]) {
            kept.push_back(g.channels[c]);
        }
    }
    g.channels = std::move(kept);
    for (auto& router : g.routers) {
        std::erase_if(router.channels, [&](ChannelIndex c) { return gone[c]; });
        for (auto& c : router.channels) {
            c = moved_to[c];
        }
    }
    for (auto& e : g.edges) {
        e.from = moved_to[e.from];
        e.to = moved_to[e.to];
    }
    return names;
}

ChannelTrimmingOverrides in_own_channels(
    const ChannelTrimmingOverrides& row, const CapturedRouter& router, const std::vector<uint32_t>& forwarding_vcs) {
    ChannelTrimmingOverrides own = row;
    own.sender_channel_used_bitfield_by_vc = 0;
    own.sender_channel_min_packet_size_seen_bytes_by_vc.fill(std::numeric_limits<uint16_t>::max());
    own.sender_channel_max_packet_size_seen_bytes_by_vc.fill(0);
    for (const auto& s : router.senders) {
        if (is_used(row, s.id)) {
            own.sender_channel_used_bitfield_by_vc |= static_cast<uint16_t>(1u << s.channel);
        }
        own.sender_channel_min_packet_size_seen_bytes_by_vc.at(s.channel) =
            row.sender_channel_min_packet_size_seen_bytes_by_vc.at(s.id);
        own.sender_channel_max_packet_size_seen_bytes_by_vc.at(s.channel) =
            row.sender_channel_max_packet_size_seen_bytes_by_vc.at(s.id);
    }
    for (const uint32_t vc : forwarding_vcs) {
        if (!own.is_receiver_channel_data_forwarded(vc)) {  // a VC's receiver channel is its number on VC0 and VC1
            own.receiver_channel_data_forwarded_bitfield_by_vc |= static_cast<uint16_t>(1u << vc);
            own.sender_channel_forwarded_to_bitfield_by_vc.at(vc) = std::numeric_limits<uint16_t>::max();
        }
    }
    return own;
}

}  // namespace tt::tt_fabric::graph
