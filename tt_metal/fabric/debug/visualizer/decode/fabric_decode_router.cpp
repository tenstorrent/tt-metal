// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router.hpp"

#include <iterator>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include <fmt/format.h>
#include <tt_stl/concepts.hpp>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_region_json.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_regions.hpp"

namespace tt::tt_fabric::decode {

namespace {

// What one router's walk builds up beside its regions' `decoded`: the coverage counts and the regions' findings.
struct RouterWalk {
    const RouterCapture& capture;
    const RankContext& rank;
    // The router's mesh, found once for all its values' contexts.
    const manifest::Mesh& mesh;
    DecodedRouter& decoded;
    std::vector<Finding>& region_findings;
};

// Counts the region's values in the router's coverage: read, inactive, or unread.
template <typename T>
void count_region(const RegionValues<T>& values, CaptureCoverage& coverage) {
    if (std::holds_alternative<RegionReads<T>>(values)) {
        ++coverage.regions.decoded;
    } else if (std::holds_alternative<InactiveRegion>(values)) {
        ++coverage.regions.inactive;
    } else {
        ++coverage.regions.unread;
    }
}

// The findings a region's values can have: why it's unread, or a value no enumerator names.
template <typename T>
void add_region_findings(const RegionValues<T>& values, const std::string& region_path, std::vector<Finding>& findings) {
    std::optional<Finding> finding;
    if (const Unread* unread = std::get_if<Unread>(&values)) {
        finding = find_region_unread_finding(region_path, *unread);
    } else if (const auto* reads = std::get_if<RegionReads<T>>(&values)) {
        finding = find_unknown_enumerator_finding(region_path, *reads);
    }
    if (finding.has_value()) {
        findings.push_back(std::move(*finding));
    }
}

// A count register's check: a count above its channel's depth is a finding.
void check_stream_count(
    const RegionValues<uint32_t>& values,
    const StreamRegisterFacts& register_facts,
    const std::string& region_path,
    std::vector<Finding>& findings) {
    const auto* reads = std::get_if<RegionReads<uint32_t>>(&values);
    if (reads == nullptr) {
        return;
    }
    if (std::optional<Finding> finding = find_stream_count_finding(region_path, *reads, register_facts.depth)) {
        findings.push_back(std::move(*finding));
    }
}

// Reads one region at `path` (below the router's node) as its type, and decodes it: its `decoded`, its count in the
// coverage, and its findings. Returns its `decoded`.
template <typename Region>
json decode_region(std::string_view path, const Region& region, RouterWalk& walk) {
    const ValueContext context{.rank = walk.rank, .mesh = walk.mesh, .path = path};
    const std::string region_path = fmt::format("{}/{}", walk.decoded.path, path);
    const auto decode_values = [&](const auto& values) {
        count_region(values, walk.decoded.analysis.capture);
        add_region_findings(values, region_path, walk.region_findings);
    };
    if constexpr (manifest::is_stream_reg_v<Region>) {
        const auto values = read_region(walk.capture, region);
        decode_values(values);
        const StreamRegisterFacts register_facts =
            describe_stream_register_facts(walk.rank.facts, *walk.decoded.router, path);
        if constexpr (std::is_same_v<Region, manifest::StreamReg<uint32_t>>) {
            if (std::holds_alternative<StreamRole>(region.role)) {
                check_stream_count(values, register_facts, region_path, walk.region_findings);
            }
        }
        return make_decoded_region_json(values, region, register_facts, context);
    } else if constexpr (manifest::is_l1_at_v<Region>) {
        const auto values = read_region(walk.capture, region);
        decode_values(values);
        return make_decoded_region_json(values, region, context);
    } else if constexpr (manifest::is_ring_buffer_v<Region>) {
        json decoded;
        visit_run_packet_header_type(walk.rank.facts.fabric, [&]<typename Header>(std::type_identity<Header>) {
            const RegionValues<Header> values = read_ring_buffer<Header>(walk.capture, region);
            decode_values(values);
            decoded = make_decoded_region_json(values, region, context);
        });
        return decoded;
    } else {
        // A new kind of region in the model fails here until decode reads it.
        static_assert(ttsl::concepts::always_false_v<Region>, "decode_region reads L1At, StreamReg and RingBuffer only");
    }
}

}  // namespace

DecodedRouter decode_router(const RouterCapture& capture, const RankContext& rank) {
    const manifest::ManifestFacts& facts = rank.facts;
    const manifest::Router& router = capture.get_router();
    DecodedRouter decoded{.ref = capture.get_ref(), .path = capture.get_path(), .router = &router};
    decoded.analysis.capture.status = capture.get_read_status();
    decoded.analysis.capture.reason = capture.get_unread_reason();
    std::vector<Finding> region_findings;
    RouterWalk walk{
        .capture = capture,
        .rank = rank,
        .mesh = get_router_mesh(facts, capture.get_ref()),
        .decoded = decoded,
        .region_findings = region_findings};

    manifest::for_each_router_region(router, [&](std::string_view path, const auto& region) {
        json region_decoded = decode_region(path, region, walk);
        decoded.regions.push_back(
            DecodedRegion{.path = std::string(path), .value = {.decoded = std::move(region_decoded)}});
    });
    manifest::for_each_arch_area(facts.arch, [&](std::string_view name, const auto& area) {
        json area_decoded = decode_region(make_arch_area_path(name), area, walk);
        decoded.arch_areas.push_back(
            DecodedArchArea{.name = std::string(name), .value = {.decoded = std::move(area_decoded)}});
    });

    if (decoded.analysis.capture.status != RouterReadStatus::NOT_READ) {
        decoded.analysis.activity = judge_router_activity(capture, facts.arch);
    }
    decoded.analysis.directions = find_router_directions(router);
    for (const auto& channels : router.channels.senders) {
        decoded.sender_channel_analyses.emplace_back(channels.size());
    }
    decoded.handshakes = analyze_handshakes(capture);
    decoded.code_profiling_timers = find_enabled_code_profiling_timers(router);
    decoded.telemetry = {.written = find_written_telemetry_statistics(router)};
    decoded.header_slots = analyze_header_slots(capture, rank);

    decoded.findings = find_capture_findings(capture);
    std::ranges::move(region_findings, std::back_inserter(decoded.findings));
    std::ranges::move(
        find_direction_findings(decoded.path, decoded.analysis.directions), std::back_inserter(decoded.findings));
    return decoded;
}

}  // namespace tt::tt_fabric::decode
