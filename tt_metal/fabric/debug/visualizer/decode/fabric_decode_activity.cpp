// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_activity.hpp"

#include <algorithm>
#include <array>
#include <type_traits>
#include <variant>

#include <enchantum/enchantum.hpp>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router_analysis.hpp"

namespace tt::tt_fabric::decode {

namespace {

// Whether any two values differ. Null with fewer than two.
std::optional<bool> find_whether_moved(const std::vector<uint64_t>& values) {
    if (values.size() < 2) {
        return std::nullopt;
    }
    return std::ranges::any_of(values, [&](uint64_t value) { return value != values.front(); });
}

LoopHeartbeat read_loop_heartbeat(const RegionValues<uint32_t>& values, const manifest::HeartbeatProtocol& protocol) {
    LoopHeartbeat heartbeat{
        .path = make_arch_area_path(visualizer::get_member_name<&manifest::ArchAreas::heartbeat>())};
    const RegionReads<uint32_t>* reads = std::get_if<RegionReads<uint32_t>>(&values);
    if (reads == nullptr) {
        return heartbeat;
    }
    std::vector<uint64_t> counts;
    for (const RegionRead<uint32_t>& read : *reads) {
        const uint32_t word = read.elements.front();
        const bool written_by_router = is_router_heartbeat(word, protocol);
        const std::optional<uint32_t> count =
            written_by_router ? std::optional(get_heartbeat_count(word, protocol)) : std::nullopt;
        heartbeat.reads.push_back(LoopHeartbeatRead{
            .round = read.round,
            .t_ns = read.t_ns,
            .word = word,
            .written_by_router = written_by_router,
            .count = count});
        if (count.has_value()) {
            counts.push_back(*count);
        }
    }
    heartbeat.moved = find_whether_moved(counts);
    return heartbeat;
}

// The heartbeat `side` of entry `erisc` in a FabricTelemetry.
uint64_t read_telemetry_heartbeat(const FabricTelemetry& telemetry, uint32_t erisc, HeartbeatSide side) {
    const EriscDynamicEntry& entry = telemetry.dynamic_info.erisc[erisc];
    return side == HeartbeatSide::TX ? entry.tx_heartbeat.full : entry.rx_heartbeat.full;
}

// The statistic `side`'s heartbeat is.
DynamicStatistics get_heartbeat_statistic(HeartbeatSide side) {
    return side == HeartbeatSide::TX ? DynamicStatistics::HEARTBEAT_TX : DynamicStatistics::HEARTBEAT_RX;
}

// Whether `erisc` runs `side`'s step. Each ERISC moves only the heartbeat of a side it runs: in a router split over two
// ERISCs, one runs the senders and the other the receivers. An ERISC runs a side when it services a channel there.
bool runs_heartbeat_side(const manifest::Router& router, uint32_t erisc, HeartbeatSide side) {
    const auto services = [&](const auto& channels_by_vc) {
        return std::ranges::any_of(channels_by_vc, [&](const auto& channels) {
            return std::ranges::any_of(channels, [&](const auto& channel) {
                return std::ranges::find(channel.serviced_by_eriscs, erisc) != channel.serviced_by_eriscs.end();
            });
        });
    };
    return side == HeartbeatSide::TX ? services(router.channels.senders) : services(router.channels.receivers);
}

// Each side of each of the router's ERISCs, from the telemetry area's reads.
std::vector<TelemetryHeartbeat> read_telemetry_heartbeats(
    const RegionValues<FabricTelemetry>& values, const manifest::Router& router, const manifest::Arch& arch) {
    const RegionReads<FabricTelemetry>* reads = std::get_if<RegionReads<FabricTelemetry>>(&values);
    // A read of another layout can't be read by this build's members.
    const auto is_this_layout = [&](const RegionRead<FabricTelemetry>& read) {
        return read.elements.front().static_info.version == arch.fabric_telemetry_version;
    };
    const bool layout_known = reads != nullptr && std::ranges::all_of(*reads, is_this_layout);
    constexpr uint32_t k_num_telemetry_eriscs = std::extent_v<decltype(DynamicInfo::erisc)>;
    const uint32_t num_eriscs = std::min<uint32_t>(router.eriscs.size(), k_num_telemetry_eriscs);

    std::vector<TelemetryHeartbeat> heartbeats;
    for (uint32_t erisc = 0; erisc < num_eriscs; ++erisc) {
        for (const HeartbeatSide side : enchantum::values<HeartbeatSide>) {
            TelemetryHeartbeat heartbeat{.erisc = erisc, .side = side};
            heartbeat.written = layout_known && runs_heartbeat_side(router, erisc, side) &&
                                writes_telemetry_statistic(router, erisc, get_heartbeat_statistic(side));
            if (heartbeat.written) {
                std::vector<uint64_t> heartbeat_values;
                for (const RegionRead<FabricTelemetry>& read : *reads) {
                    const uint64_t value = read_telemetry_heartbeat(read.elements.front(), erisc, side);
                    heartbeat.reads.push_back(
                        TelemetryHeartbeatRead{.round = read.round, .t_ns = read.t_ns, .value = value});
                    heartbeat_values.push_back(value);
                }
                heartbeat.moved = find_whether_moved(heartbeat_values);
            }
            heartbeats.push_back(std::move(heartbeat));
        }
    }
    return heartbeats;
}

// The verdict, from the loop heartbeat and the telemetry heartbeats the router writes.
void decide_verdict(RouterActivityVerdict& activity) {
    const LoopHeartbeat& loop = activity.loop_heartbeat;
    const auto num_router_reads = std::ranges::count_if(
        loop.reads, [](const LoopHeartbeatRead& read) { return read.written_by_router; });
    if (num_router_reads == 0 && loop.reads.size() >= 2) {
        // Read often enough, but never the router's: base firmware's, or nothing's.
        activity.verdict = RouterActivity::NOT_LOOPING;
        return;
    }
    if (!loop.moved.has_value()) {
        activity.verdict = RouterActivity::UNKNOWN;
        return;
    }
    if (!*loop.moved) {
        activity.verdict = RouterActivity::NOT_LOOPING;
        return;
    }
    // The loop runs: the telemetry heartbeats the router writes say whether it makes progress.
    bool any_written = false;
    bool all_written_moved = true;
    for (const TelemetryHeartbeat& heartbeat : activity.telemetry_heartbeats) {
        if (!heartbeat.written) {
            continue;
        }
        any_written = true;
        if (!heartbeat.moved.has_value()) {
            all_written_moved = false;
        } else if (!*heartbeat.moved) {
            activity.stopped.push_back(StoppedHeartbeat{.erisc = heartbeat.erisc, .side = heartbeat.side});
        }
    }
    if (!activity.stopped.empty()) {
        activity.verdict = RouterActivity::STUCK;
    } else if (any_written && all_written_moved) {
        activity.verdict = RouterActivity::RUNNING;
    } else {
        activity.verdict = RouterActivity::LOOPING;
    }
}

}  // namespace

bool is_router_heartbeat(uint32_t word, const manifest::HeartbeatProtocol& protocol) {
    return (word & protocol.magic_mask) == protocol.magic;
}

uint32_t get_heartbeat_count(uint32_t word, const manifest::HeartbeatProtocol& protocol) {
    return word & ~protocol.magic_mask;
}

RouterActivityVerdict judge_router_activity(const RouterCapture& capture, const manifest::Arch& arch) {
    RouterActivityVerdict activity;
    activity.loop_heartbeat =
        read_loop_heartbeat(read_region(capture, arch.l1_areas.heartbeat), arch.heartbeat_protocol);
    activity.telemetry_heartbeats = read_telemetry_heartbeats(
        read_region(capture, arch.l1_areas.fabric_telemetry), capture.get_router(), arch);
    decide_verdict(activity);
    return activity;
}

}  // namespace tt::tt_fabric::decode
