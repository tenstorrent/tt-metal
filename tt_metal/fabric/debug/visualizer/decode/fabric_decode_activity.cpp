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

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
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
    LoopHeartbeat heartbeat{.path = make_arch_area_path("heartbeat")};
    const RegionReads<uint32_t>* reads = std::get_if<RegionReads<uint32_t>>(&values);
    if (reads == nullptr) {
        return heartbeat;
    }
    std::vector<uint64_t> counts;
    for (const RegionRead<uint32_t>& read : *reads) {
        const uint32_t word = read.elements.front();
        heartbeat.reads.push_back(HeartbeatRead{.round = read.round, .t_ns = read.t_ns, .value = word});
        if (is_router_heartbeat(word, protocol)) {
            counts.push_back(get_heartbeat_count(word, protocol));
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
            heartbeat.written =
                layout_known && writes_telemetry_statistic(router, erisc, get_heartbeat_statistic(side));
            if (heartbeat.written) {
                std::vector<uint64_t> heartbeat_values;
                for (const RegionRead<FabricTelemetry>& read : *reads) {
                    const uint64_t value = read_telemetry_heartbeat(read.elements.front(), erisc, side);
                    heartbeat.reads.push_back(HeartbeatRead{.round = read.round, .t_ns = read.t_ns, .value = value});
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
void decide_verdict(RouterActivityVerdict& activity, const manifest::HeartbeatProtocol& protocol) {
    const LoopHeartbeat& loop = activity.loop_heartbeat;
    const auto num_router_reads = std::ranges::count_if(
        loop.reads, [&](const HeartbeatRead& read) { return is_router_heartbeat(read.value, protocol); });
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
            activity.stopped.emplace_back(heartbeat.erisc, heartbeat.side);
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

json make_round_json(const std::optional<uint32_t>& round) { return round.has_value() ? json(*round) : json(nullptr); }

json make_loop_heartbeat_json(const LoopHeartbeat& heartbeat, const manifest::HeartbeatProtocol& protocol) {
    json out;
    out["path"] = heartbeat.path;
    json reads = json::array();
    for (const HeartbeatRead& read : heartbeat.reads) {
        const auto word = static_cast<uint32_t>(read.value);
        json read_json;
        read_json["round"] = make_round_json(read.round);
        read_json["t_ns"] = read.t_ns;
        read_json["word"] = word;
        read_json["routers"] = is_router_heartbeat(word, protocol);
        if (is_router_heartbeat(word, protocol)) {
            read_json["count"] = get_heartbeat_count(word, protocol);
        }
        reads.push_back(std::move(read_json));
    }
    out["reads"] = std::move(reads);
    out["moved"] = heartbeat.moved.has_value() ? json(*heartbeat.moved) : json(nullptr);
    return out;
}

json make_telemetry_heartbeat_json(const TelemetryHeartbeat& heartbeat) {
    json out;
    out["erisc"] = heartbeat.erisc;
    out["side"] = visualizer::lower_enum_name(heartbeat.side);
    out["written"] = heartbeat.written;
    if (!heartbeat.written) {
        return out;
    }
    json reads = json::array();
    for (const HeartbeatRead& read : heartbeat.reads) {
        json read_json;
        read_json["round"] = make_round_json(read.round);
        read_json["t_ns"] = read.t_ns;
        read_json["value"] = read.value;
        reads.push_back(std::move(read_json));
    }
    out["reads"] = std::move(reads);
    out["moved"] = heartbeat.moved.has_value() ? json(*heartbeat.moved) : json(nullptr);
    return out;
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
    decide_verdict(activity, arch.heartbeat_protocol);
    return activity;
}

json make_activity_json(const RouterActivityVerdict& activity, const manifest::HeartbeatProtocol& protocol) {
    json out;
    out["loop_heartbeat"] = make_loop_heartbeat_json(activity.loop_heartbeat, protocol);
    json telemetry = json::array();
    for (const TelemetryHeartbeat& heartbeat : activity.telemetry_heartbeats) {
        telemetry.push_back(make_telemetry_heartbeat_json(heartbeat));
    }
    out["telemetry_heartbeats"] = std::move(telemetry);
    out["verdict"] = visualizer::lower_enum_name(activity.verdict);
    json stopped = json::array();
    for (const auto& [erisc, side] : activity.stopped) {
        stopped.push_back({{"erisc", erisc}, {"side", visualizer::lower_enum_name(side)}});
    }
    out["stopped"] = std::move(stopped);
    return out;
}

}  // namespace tt::tt_fabric::decode
