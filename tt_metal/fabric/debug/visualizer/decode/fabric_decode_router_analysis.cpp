// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router_analysis.hpp"

#include <algorithm>
#include <type_traits>

#include <hostdevcommon/fabric_common.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"

namespace tt::tt_fabric::decode {

namespace {

// The direction of a downstream edge: the kernel's EDGE_<n> is the sibling's compact index among the router's other
// directions, plus one (Routing2DCodec::compact_index_on).
eth_chan_directions find_edge_direction(eth_chan_directions facing, const manifest::DownstreamEdge& edge) {
    for (uint32_t value = 0; value < eth_chan_directions::COUNT; ++value) {
        const auto direction = static_cast<eth_chan_directions>(value);
        if (direction != facing && edge.number == Routing2DCodec::compact_index_on(facing, direction) + 1) {
            return direction;
        }
    }
    TT_THROW(
        "Fabric decode: downstream edge {} names no direction of a router facing {}",
        edge.number,
        static_cast<int>(facing));
}

// The directions whose bits are set in `bits`, in eth_chan_directions order.
std::vector<eth_chan_directions> list_directions(uint8_t bits) {
    std::vector<eth_chan_directions> directions;
    for (uint32_t value = 0; value < eth_chan_directions::COUNT; ++value) {
        if ((bits & (1u << value)) != 0) {
            directions.push_back(static_cast<eth_chan_directions>(value));
        }
    }
    return directions;
}

// Which sides of telemetry::round_end<SENDER, RECEIVER> ERISC `erisc` runs (fabric_erisc_router.cpp run_loop):
// one ERISC runs single_erisc::run (both sides, whatever trimming left); on two ERISCs each runs the role whose
// channels it services, or run_idle (neither side) when trimming left it none.
struct EriscTelemetryRoles {
    bool sender = false;
    bool receiver = false;
};

EriscTelemetryRoles find_erisc_telemetry_roles(const manifest::Router& router, uint32_t erisc) {
    if (router.fields.size() == 1) {
        return {.sender = true, .receiver = true};
    }
    const auto services = [erisc](const auto& channel) {
        return std::ranges::find(channel.serviced_by_eriscs, erisc) != channel.serviced_by_eriscs.end();
    };
    EriscTelemetryRoles roles;
    for (const manifest::RouterVc& vc : router.vcs) {
        roles.sender = roles.sender || std::ranges::any_of(vc.senders, services);
        roles.receiver = roles.receiver || std::ranges::any_of(vc.receivers, services);
    }
    return roles;
}

bool is_statistic_written_by_roles(DynamicStatistics statistic, EriscTelemetryRoles roles) {
    switch (statistic) {
        case DynamicStatistics::HEARTBEAT_TX: return roles.sender;
        case DynamicStatistics::HEARTBEAT_RX: return roles.receiver;
        case DynamicStatistics::ROUTER_STATE:
        case DynamicStatistics::BANDWIDTH: return roles.sender || roles.receiver;
        case DynamicStatistics::NONE: return false;
    }
    return false;
}

}  // namespace

std::optional<std::vector<VcDirections>> find_router_directions(const manifest::Router& router) {
    const eth_chan_directions facing = find_router_facing(router);
    std::vector<VcDirections> directions;
    for (uint32_t vc = 0; vc < router.vcs.size(); ++vc) {
        if (!router.vcs[vc].live_downstreams.has_value()) {
            continue;
        }
        // One bit per eth_chan_directions, as Routing2DCodec's action bits are.
        uint8_t live = 0;
        for (const eth_chan_directions direction : *router.vcs[vc].live_downstreams) {
            live |= static_cast<uint8_t>(1u << direction);
        }
        uint8_t connected = 0;
        for (const manifest::DownstreamEdge& edge : router.vcs[vc].intra_chip_downstream_edges) {
            connected |= static_cast<uint8_t>(1u << find_edge_direction(facing, edge));
        }
        directions.push_back(VcDirections{
            .vc = vc,
            .connected = list_directions(connected),
            .live = list_directions(live),
            .connected_not_live = list_directions(static_cast<uint8_t>(connected & ~live)),
            .live_not_connected = list_directions(static_cast<uint8_t>(live & ~connected))});
    }
    if (directions.empty()) {
        return std::nullopt;
    }
    return directions;
}

bool is_handshake_complete(const erisc::datamover::handshake::handshake_info_t& info) {
    return info.local_value == erisc::datamover::handshake::MAGIC_HANDSHAKE_VALUE;
}

std::vector<EriscHandshake> analyze_handshakes(const RouterCapture& capture) {
    std::vector<EriscHandshake> handshakes;
    const std::vector<manifest::RouterFields>& fields_by_erisc = capture.get_router().fields;
    for (uint32_t erisc = 0; erisc < fields_by_erisc.size(); ++erisc) {
        const std::optional<manifest::L1At<erisc::datamover::handshake::handshake_info_t>>& region =
            fields_by_erisc[erisc].handshake;
        if (!region.has_value()) {
            continue;
        }
        const auto values = read_region(capture, *region);
        if (const auto* read = find_full_read(values)) {
            handshakes.push_back(
                {.erisc = erisc, .analysis = {.complete = is_handshake_complete(read->elements.at(0))}});
        }
    }
    return handshakes;
}

std::vector<EriscCodeProfilingTimers> find_enabled_code_profiling_timers(const manifest::Router& router) {
    std::vector<EriscCodeProfilingTimers> timers_by_erisc;
    for (uint32_t erisc = 0; erisc < router.fields.size(); ++erisc) {
        const manifest::RouterFields& fields = router.fields[erisc];
        if (!fields.code_profiling.has_value()) {
            continue;
        }
        EriscCodeProfilingTimers timers{.erisc = erisc};
        for (uint32_t bit = 0; bit < fields.code_profiling->num_elements; ++bit) {
            const bool is_enabled =
                bit < sizeof(uint32_t) * 8 && (fields.code_profiling_timers & (uint32_t{1} << bit)) != 0;
            timers.analysis.enabled.push_back(is_enabled);
        }
        timers_by_erisc.push_back(std::move(timers));
    }
    return timers_by_erisc;
}

bool writes_telemetry_statistic(const manifest::Router& router, uint32_t erisc, DynamicStatistics statistic) {
    if (erisc >= router.fields.size()) {
        return false;
    }
    const manifest::RouterFields& fields = router.fields[erisc];
    return is_telemetry_statistic_written(
               fields.telemetry_enabled, static_cast<uint8_t>(fields.telemetry_stats_mask), statistic) &&
           is_statistic_written_by_roles(statistic, find_erisc_telemetry_roles(router, erisc));
}

TelemetryStatistics find_written_telemetry_statistics(const manifest::Router& router) {
    TelemetryStatistics statistics;
    for (uint32_t erisc = 0; erisc < std::extent_v<decltype(DynamicInfo::erisc)>; ++erisc) {
        statistics.bandwidth |= writes_telemetry_statistic(router, erisc, DynamicStatistics::BANDWIDTH);
        statistics.erisc.push_back(
            {.router_state = writes_telemetry_statistic(router, erisc, DynamicStatistics::ROUTER_STATE),
             .tx_heartbeat = writes_telemetry_statistic(router, erisc, DynamicStatistics::HEARTBEAT_TX),
             .rx_heartbeat = writes_telemetry_statistic(router, erisc, DynamicStatistics::HEARTBEAT_RX)});
    }
    return statistics;
}

}  // namespace tt::tt_fabric::decode
