// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_uncredited_at_peer.hpp"

#include <algorithm>
#include <utility>
#include <variant>

#include <fmt/format.h>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::decode {

namespace {

using json = nlohmann::ordered_json;

// A free_slots register's full read: where it is below its router's node, the count the router reads, and when.
struct FreeSlotsRead {
    std::string path;
    uint32_t count = 0;
    uint64_t t_ns = 0;
};

// The full read of the free_slots register on the first ERISC of `fields_by_erisc` that has one. `owner_path` is the
// channel's or edge's path. Null when none does.
template <typename Fields>
std::optional<FreeSlotsRead> find_free_slots_read(
    const RouterCapture& capture, const manifest::ByErisc<Fields>& fields_by_erisc, std::string_view owner_path) {
    for (size_t erisc = 0; erisc < fields_by_erisc.size(); ++erisc) {
        const std::optional<manifest::StreamReg<uint32_t>>& free_slots = fields_by_erisc[erisc].free_slots;
        if (!free_slots.has_value()) {
            continue;
        }
        const RegionValues<uint32_t> values = read_region(capture, *free_slots);
        if (const RegionRead<uint32_t>* read = find_full_read(values)) {
            return FreeSlotsRead{
                .path = manifest::format_fields_member_region_path(owner_path, erisc, "free_slots"),
                .count = read->elements.at(0),
                .t_ns = read->t_ns};
        }
    }
    return std::nullopt;
}

// The producer's edge on `vc` that lands on `channel`, not through the tensix mux. Null when it has none.
const manifest::DownstreamEdge* find_edge_into_channel(
    const manifest::Router& producer, const manifest::SenderChannelRef& channel) {
    if (channel.vc >= producer.intra_chip_downstream_edges.size()) {
        return nullptr;
    }
    const auto& edges = producer.intra_chip_downstream_edges[channel.vc];
    const auto edge = std::ranges::find_if(edges, [&](const manifest::DownstreamEdge& candidate) {
        return !candidate.through_tensix_mux && candidate.downstream_channel == channel;
    });
    return edge == edges.end() ? nullptr : &*edge;
}

// The finding for a negative uncredited_at_peer.
Finding make_negative_finding(const SenderChannelUncredited& entry, std::string_view consumer_path) {
    const UncreditedAtPeer& value = *entry.uncredited_at_peer;
    const std::string channel_path = fmt::format(
        "{}/{}",
        consumer_path,
        manifest::format_channel_region_path(
            {.is_receiver = false, .vc = entry.channel.vc, .channel = entry.channel.channel}));
    return Finding{
        .code = FindingCode::UNCREDITED_AT_PEER_NEGATIVE,
        .paths = {channel_path, value.producer_edge},
        .message = fmt::format(
            "{} uncredited at the producer, less {} unsent, is {}: the two registers were read {} ns apart while the "
            "routers moved",
            value.producer_uncredited,
            value.unsent,
            value.value,
            value.read_apart_ns)};
}

}  // namespace

std::optional<UncreditedAtPeer> find_uncredited_at_peer(
    const RouterCapture& consumer, uint32_t vc, uint32_t channel, const RouterCapture& producer) {
    const manifest::SenderChannelRef channel_ref{.router = consumer.get_ref(), .vc = vc, .channel = channel};
    const manifest::SenderChannel& sender = consumer.get_router().channels.senders.at(vc).at(channel);
    const manifest::DownstreamEdge* edge = find_edge_into_channel(producer.get_router(), channel_ref);
    if (!sender.ring_buffer.has_value() || edge == nullptr) {
        return std::nullopt;
    }
    const uint32_t depth = sender.ring_buffer->num_elements;
    const std::optional<FreeSlotsRead> edge_read = find_free_slots_read(
        producer, edge->fields, manifest::format_edge_region_path({.vc = vc, .number = edge->number.value}));
    const std::optional<FreeSlotsRead> channel_read = find_free_slots_read(
        consumer,
        sender.fields,
        manifest::format_channel_region_path({.is_receiver = false, .vc = vc, .channel = channel}));
    if (!edge_read.has_value() || !channel_read.has_value()) {
        return std::nullopt;
    }
    const std::optional<uint32_t> producer_uncredited = find_slots_not_counted(edge_read->count, depth);
    const std::optional<uint32_t> unsent = find_slots_not_counted(channel_read->count, depth);
    if (!producer_uncredited.has_value() || !unsent.has_value()) {
        return std::nullopt;
    }
    return UncreditedAtPeer{
        .value = static_cast<int32_t>(*producer_uncredited) - static_cast<int32_t>(*unsent),
        .producer_edge = fmt::format("{}/{}", producer.get_path(), edge_read->path),
        .producer_uncredited = *producer_uncredited,
        .unsent = *unsent,
        .read_apart_ns = edge_read->t_ns > channel_read->t_ns ? edge_read->t_ns - channel_read->t_ns
                                                              : channel_read->t_ns - edge_read->t_ns,
    };
}

std::vector<SenderChannelUncredited> analyze_uncredited_at_peer(
    const RankCapture& rank_capture, std::vector<Finding>& findings) {
    std::vector<SenderChannelUncredited> out;
    for (const RouterCapture& consumer : rank_capture.routers) {
        const auto& senders = consumer.get_router().channels.senders;
        for (uint32_t vc = 0; vc < senders.size(); ++vc) {
            for (uint32_t channel = 0; channel < senders[vc].size(); ++channel) {
                SenderChannelUncredited& entry = out.emplace_back(SenderChannelUncredited{
                    .channel = {.router = consumer.get_ref(), .vc = vc, .channel = channel}});
                const std::optional<manifest::SenderChannelProducer>& producer = senders[vc][channel].producer;
                const auto* sibling = producer.has_value() ? std::get_if<manifest::SiblingRouter>(&*producer) : nullptr;
                const RouterCapture* producer_capture =
                    sibling != nullptr ? rank_capture.find_router(sibling->router) : nullptr;
                if (producer_capture == nullptr) {
                    continue;
                }
                entry.uncredited_at_peer = find_uncredited_at_peer(consumer, vc, channel, *producer_capture);
                if (entry.uncredited_at_peer.has_value() && entry.uncredited_at_peer->value < 0) {
                    findings.push_back(make_negative_finding(entry, consumer.get_path()));
                }
            }
        }
    }
    return out;
}

json make_uncredited_at_peer_json(const std::optional<UncreditedAtPeer>& uncredited_at_peer) {
    if (!uncredited_at_peer.has_value()) {
        return json(nullptr);
    }
    json out;
    out["value"] = uncredited_at_peer->value;
    out["producer_edge"] = uncredited_at_peer->producer_edge;
    out["producer_uncredited"] = uncredited_at_peer->producer_uncredited;
    out["unsent"] = uncredited_at_peer->unsent;
    out["read_apart_ns"] = uncredited_at_peer->read_apart_ns;
    return out;
}

}  // namespace tt::tt_fabric::decode
