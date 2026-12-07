// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router_analysis.hpp"

#include <algorithm>
#include <type_traits>

#include <hostdevcommon/fabric_common.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"

namespace tt::tt_fabric::decode {

namespace {

// The direction of a downstream edge: the kernel's EDGE_<n> is the sibling's compact index among the router's other
// directions, plus one (Routing2DCodec::compact_index_on).
eth_chan_directions find_edge_direction(eth_chan_directions facing, const manifest::DownstreamEdge& edge) {
    for (uint32_t value = 0; value < eth_chan_directions::COUNT; ++value) {
        const auto direction = static_cast<eth_chan_directions>(value);
        if (direction != facing && edge.number.value == Routing2DCodec::compact_index_on(facing, direction) + 1) {
            return direction;
        }
    }
    TT_THROW(
        "Fabric decode: downstream edge {} names no direction of a router facing {}",
        edge.number.value,
        static_cast<int>(facing));
}

// The names of the directions whose bits are set in `bits`, in eth_chan_directions order.
json make_direction_names_json(uint8_t bits) {
    json names = json::array();
    for (uint32_t value = 0; value < eth_chan_directions::COUNT; ++value) {
        if ((bits & (1u << value)) != 0) {
            names.push_back(visualizer::lower_enum_name(static_cast<eth_chan_directions>(value)));
        }
    }
    return names;
}

}  // namespace

json make_capture_json(const CaptureCoverage& coverage) {
    json out;
    out["status"] = visualizer::lower_enum_name(coverage.status);
    if (coverage.reason.has_value()) {
        out["reason"] = {
            {"code", visualizer::lower_enum_name(coverage.reason->code)}, {"message", coverage.reason->message}};
    } else {
        out["reason"] = nullptr;
    }
    out["regions"] = {
        {"decoded", coverage.num_decoded}, {"inactive", coverage.num_inactive}, {"unread", coverage.num_unread}};
    return out;
}

std::optional<std::vector<VcDirections>> find_router_directions(const manifest::Router& router) {
    if (!router.live_downstreams.has_value()) {
        return std::nullopt;
    }
    const eth_chan_directions facing = find_router_facing(router);
    std::vector<VcDirections> directions;
    for (uint32_t vc = 0; vc < manifest::k_num_vcs_with_downstream_array; ++vc) {
        VcDirections vc_directions{.vc = vc};
        for (const eth_chan_directions direction :
             router.live_downstreams->get(static_cast<manifest::DownstreamArrayVc>(vc))) {
            vc_directions.live |= static_cast<uint8_t>(1u << direction);
        }
        if (vc < router.intra_chip_downstream_edges.size()) {
            for (const manifest::DownstreamEdge& edge : router.intra_chip_downstream_edges[vc]) {
                vc_directions.connected |= static_cast<uint8_t>(1u << find_edge_direction(facing, edge));
            }
        }
        directions.push_back(vc_directions);
    }
    return directions;
}

json make_directions_json(const std::optional<std::vector<VcDirections>>& directions) {
    if (!directions.has_value()) {
        return json(nullptr);
    }
    json out = json::array();
    for (const VcDirections& vc : *directions) {
        json vc_json;
        vc_json["vc"] = vc.vc;
        vc_json["connected"] = make_direction_names_json(vc.connected);
        vc_json["live"] = make_direction_names_json(vc.live);
        vc_json["connected_not_live"] = make_direction_names_json(static_cast<uint8_t>(vc.connected & ~vc.live));
        vc_json["live_not_connected"] = make_direction_names_json(static_cast<uint8_t>(vc.live & ~vc.connected));
        out.push_back(std::move(vc_json));
    }
    return out;
}

bool is_handshake_complete(const erisc::datamover::handshake::handshake_info_t& info) {
    return info.local_value == erisc::datamover::handshake::MAGIC_HANDSHAKE_VALUE;
}

std::vector<EriscHandshake> analyze_handshakes(const RouterCapture& capture) {
    std::vector<EriscHandshake> handshakes;
    const manifest::ByErisc<manifest::RouterFields>& fields_by_erisc = capture.get_router().fields;
    for (uint32_t erisc = 0; erisc < fields_by_erisc.size(); ++erisc) {
        const std::optional<manifest::L1At<erisc::datamover::handshake::handshake_info_t>>& region =
            fields_by_erisc[erisc].handshake;
        if (!region.has_value()) {
            continue;
        }
        const auto values = read_region(capture, *region);
        if (const auto* read = find_full_read(values)) {
            handshakes.push_back({.erisc = erisc, .complete = is_handshake_complete(read->elements.at(0))});
        }
    }
    return handshakes;
}

json make_handshake_json(const EriscHandshake& handshake) {
    json out;
    out["complete"] = handshake.complete;
    return out;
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
            timers.enabled.push_back(is_enabled);
        }
        timers_by_erisc.push_back(std::move(timers));
    }
    return timers_by_erisc;
}

json make_code_profiling_timers_json(const EriscCodeProfilingTimers& timers) {
    json out;
    out["enabled"] = timers.enabled;
    return out;
}

bool writes_telemetry_statistic(const manifest::Router& router, uint32_t erisc, DynamicStatistics statistic) {
    if (erisc >= router.fields.size()) {
        return false;
    }
    const manifest::RouterFields& fields = router.fields[erisc];
    return is_telemetry_statistic_written(
        fields.telemetry_enabled, static_cast<uint8_t>(fields.telemetry_stats_mask), statistic);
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

json make_telemetry_statistics_json(const TelemetryStatistics& statistics) {
    json eriscs = json::array();
    for (const EriscTelemetryStatistics& erisc : statistics.erisc) {
        json entry;
        entry["router_state"] = erisc.router_state;
        entry["tx_heartbeat"] = erisc.tx_heartbeat;
        entry["rx_heartbeat"] = erisc.rx_heartbeat;
        eriscs.push_back(std::move(entry));
    }
    json written;
    written["bandwidth"] = statistics.bandwidth;
    written["erisc"] = std::move(eriscs);
    json out;
    out["written"] = std::move(written);
    return out;
}

}  // namespace tt::tt_fabric::decode
