// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>

#include <enchantum/enchantum.hpp>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::decode {

namespace {

using json = nlohmann::ordered_json;

// The slots of a channel, from its ring buffer. Null when it has none.
std::optional<uint32_t> find_channel_depth(const std::optional<manifest::RingBuffer>& ring_buffer) {
    return ring_buffer.has_value() ? std::optional(ring_buffer->num_elements) : std::nullopt;
}

// The slots of the sibling sender channel `edge` lands on. Null for an edge landing on the tensix mux, or a sibling or
// channel the manifest doesn't have.
std::optional<uint32_t> find_landing_channel_depth(
    const manifest::ManifestFacts& facts, const manifest::DownstreamEdge& edge) {
    if (edge.through_tensix_mux) {
        return std::nullopt;
    }
    const manifest::SenderChannelRef& landing = edge.downstream_channel;
    const manifest::Router* sibling = manifest::find_router(facts, landing.router);
    if (sibling == nullptr || landing.vc >= sibling->channels.senders.size() ||
        landing.channel >= sibling->channels.senders[landing.vc].size()) {
        return std::nullopt;
    }
    return find_channel_depth(sibling->channels.senders[landing.vc][landing.channel].ring_buffer);
}

// The credit mode of VC `vc` on ERISC `erisc` of `router`, from the first_level_ack field of the router's sender
// channels on that VC. Null when the router has no sender channel there.
std::optional<CreditMode> find_credit_mode(const manifest::Router& router, size_t vc, size_t erisc) {
    if (vc >= router.channels.senders.size()) {
        return std::nullopt;
    }
    for (const manifest::SenderChannel& sender : router.channels.senders[vc]) {
        if (erisc < sender.fields.size()) {
            return describe_credit_mode(sender.fields[erisc].first_level_ack);
        }
    }
    return std::nullopt;
}

}  // namespace

CreditMode describe_credit_mode(bool first_level_ack) {
    return first_level_ack ? CreditMode::FIRST_LEVEL_ACK : CreditMode::COMPLETION;
}

StreamRegisterFacts describe_stream_register_facts(
    const manifest::ManifestFacts& facts, const manifest::Router& router, std::string_view path) {
    if (const std::optional<manifest::RegionPathChannel> channel = manifest::find_region_path_channel(path)) {
        if (!channel->is_receiver) {
            return StreamRegisterFacts{
                .depth = find_channel_depth(router.channels.senders.at(channel->vc).at(channel->channel).ring_buffer)};
        }
        const manifest::ReceiverChannel& receiver = router.channels.receivers.at(channel->vc).at(channel->channel);
        const std::optional<uint32_t> erisc = manifest::find_region_path_erisc(path);
        return StreamRegisterFacts{
            .depth = find_channel_depth(receiver.ring_buffer),
            .credit_mode = erisc.has_value() ? find_credit_mode(router, channel->vc, *erisc) : std::nullopt};
    }
    if (const std::optional<manifest::RegionPathEdge> where = manifest::find_region_path_edge(path)) {
        const auto& edges = router.intra_chip_downstream_edges.at(where->vc);
        const auto edge = std::ranges::find_if(
            edges, [&](const manifest::DownstreamEdge& candidate) { return candidate.number.value == where->number; });
        TT_FATAL(edge != edges.end(), "Fabric decode: the router has no edge at {}", path);
        return StreamRegisterFacts{.depth = find_landing_channel_depth(facts, *edge)};
    }
    return StreamRegisterFacts{};
}

int32_t sign_extend_stream_count(uint32_t count) {
    constexpr int width = std::bit_width(stream_count_mask);
    const uint32_t value = count & stream_count_mask;
    const uint32_t sign_bit = uint32_t{1} << (width - 1);
    return (value & sign_bit) != 0 ? static_cast<int32_t>(value) - static_cast<int32_t>(stream_count_mask + 1)
                                   : static_cast<int32_t>(value);
}

bool is_stream_count_in_range(uint32_t count, std::optional<uint32_t> depth) {
    return !depth.has_value() || count <= *depth;
}

std::optional<uint32_t> find_slots_not_counted(uint32_t count, std::optional<uint32_t> depth) {
    if (!depth.has_value() || count > *depth) {
        return std::nullopt;
    }
    return *depth - count;
}

EriscSyncState read_erisc_sync(uint32_t value) {
    if (value == static_cast<uint32_t>(EriscSyncStep::IDLE)) {
        return {.step = EriscSyncStep::IDLE};
    }
    for (const EriscSyncPhase phase : enchantum::values<EriscSyncPhase>) {
        for (const EriscSyncStep step : {EriscSyncStep::START, EriscSyncStep::ANSWER}) {
            if (value == make_erisc_sync_value(step, phase)) {
                return {.phase = phase, .step = step};
            }
        }
    }
    return {};
}

json make_stream_count_json(uint32_t count, StreamRole role, const StreamRegisterFacts& register_facts) {
    const std::optional<uint32_t> depth = register_facts.depth;
    const bool in_range = is_stream_count_in_range(count, depth);
    json out;
    out["count"] = count;
    if (!in_range) {
        out["signed"] = sign_extend_stream_count(count);
    }
    out["depth"] = depth.has_value() ? json(*depth) : json(nullptr);
    const auto optional_json = [](std::optional<uint32_t> value) {
        return value.has_value() ? json(*value) : json(nullptr);
    };
    switch (role) {
        case StreamRole::SENDER_FREE_SLOTS:
        case StreamRole::VC2_SENDER_FREE_SLOTS:
            out["unsent"] = optional_json(find_slots_not_counted(count, depth));
            break;
        case StreamRole::DOWNSTREAM_FREE_SLOTS:
            out["uncredited"] = optional_json(find_slots_not_counted(count, depth));
            break;
        case StreamRole::RECEIVER_PKTS_SENT:
            out["credit_mode"] = register_facts.credit_mode.has_value()
                                     ? json(visualizer::lower_enum_name(*register_facts.credit_mode))
                                     : json(nullptr);
            break;
        case StreamRole::SENDER_PKTS_ACKED:
        case StreamRole::SENDER_PKTS_COMPLETED:
        case StreamRole::VC2_RECEIVER_FREE_SLOTS:
        case StreamRole::TENSIX_RELAY_FREE_SLOTS: break;
    }
    return out;
}

json make_erisc_sync_json(uint32_t value) {
    const EriscSyncState state = read_erisc_sync(value);
    json out;
    out["value"] = value;
    out["phase"] = state.phase.has_value() ? visualizer::write_json(*state.phase) : json(nullptr);
    const std::optional<std::string> step_name =
        state.step.has_value() ? find_enum_name(*state.step) : std::optional<std::string>();
    out["step"] = step_name.has_value() ? json(*step_name) : json(nullptr);
    return out;
}

}  // namespace tt::tt_fabric::decode
