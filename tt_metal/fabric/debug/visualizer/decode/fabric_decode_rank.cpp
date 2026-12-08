// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_rank.hpp"

#include <algorithm>
#include <fstream>
#include <ios>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_utils.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing_table.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::decode {

namespace {

// The BLAKE3 of the file at `path`'s bytes.
std::string hash_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    TT_FATAL(in.is_open(), "Fabric decode: can't open {} to hash it", path.string());
    const std::vector<char> chars{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::vector<std::byte> bytes(chars.size());
    std::ranges::transform(chars, bytes.begin(), [](char c) { return static_cast<std::byte>(c); });
    return capture::compute_blake3_hex(bytes);
}

DecodeProvenance make_provenance(const DecodeRequest& request, const DecodeInputs& inputs, DecodeIdentity identity) {
    const capture::CaptureRecord& record = inputs.capture.get_record();
    return DecodeProvenance{
        .manifest_file = inputs.manifest.path.filename().string(),
        .manifest_blake3 = inputs.manifest.blake3,
        .capture_record_file = request.capture_record_path.filename().string(),
        .capture_record_blake3 = hash_file(request.capture_record_path),
        .bin_file = record.bin_file,
        .bin_size_bytes = record.bin_size_bytes,
        .bin_blake3 = record.bin_blake3,
        .capture_id = record.capture_id,
        .capture_git_sha = record.capture_git_sha,
        .cluster_id = record.cluster_id,
        .capture_started_at = record.started_at,
        .capture_finished_at = record.finished_at,
        .round_options = record.round_options,
        .discovery_skipped_cores = record.discovery_skipped_cores,
        .decode = std::move(identity),
    };
}

// Every value of an enum the decoded file writes, by lower_enum_name, for analysis.vocabulary.
template <typename E>
json make_vocabulary_list_json() {
    json names = json::array();
    for (const E value : enchantum::values<E>) {
        names.push_back(visualizer::lower_enum_name(value));
    }
    return names;
}

json make_inputs_json(const DecodeProvenance& provenance) {
    json out;
    out["manifest"] = {{"file", provenance.manifest_file}, {"blake3", provenance.manifest_blake3}};
    out["capture_record"] = {{"file", provenance.capture_record_file}, {"blake3", provenance.capture_record_blake3}};
    out["bin"] = {
        {"file", provenance.bin_file}, {"size_bytes", provenance.bin_size_bytes}, {"blake3", provenance.bin_blake3}};
    return out;
}

json make_capture_provenance_json(const DecodeProvenance& provenance) {
    json out;
    out["capture_id"] = provenance.capture_id;
    out["git_sha"] = provenance.capture_git_sha;
    out["cluster_id"] = provenance.cluster_id.has_value() ? json(*provenance.cluster_id) : json(nullptr);
    out["started_at"] = provenance.capture_started_at;
    out["finished_at"] = provenance.capture_finished_at;
    out["rounds"] = {
        {"num_rounds", provenance.round_options.num_rounds},
        {"interval_ms", static_cast<uint64_t>(provenance.round_options.interval.count())}};
    json skipped = json::array();
    for (const capture::DiscoverySkippedCore& core : provenance.discovery_skipped_cores) {
        skipped.push_back(
            {{"asic_id", manifest::make_asic_id_text(core.asic_id)},
             {"core", {{"x", core.core.x}, {"y", core.core.y}}},
             {"reason", core.reason}});
    }
    out["discovery_skipped_cores"] = std::move(skipped);
    return out;
}

json make_decode_identity_json(const DecodeIdentity& identity) {
    json out;
    out["git_sha"] = identity.git_sha;
    out["git_dirty"] = identity.git_dirty;
    out["version"] = identity.version;
    out["build_type"] = identity.build_type;
    out["decoded_at"] = identity.decoded_at;
    return out;
}

// How much of the rank decode has values for.
json make_coverage_json(const DecodedRank& rank) {
    const auto count_status = [&](RouterReadStatus status) {
        return std::ranges::count_if(
            rank.routers, [&](const DecodedRouter& router) { return router.capture.status == status; });
    };
    size_t num_regions = 0;
    size_t num_regions_unread = 0;
    for (const DecodedRouter& router : rank.routers) {
        num_regions += router.capture.num_decoded + router.capture.num_inactive + router.capture.num_unread;
        num_regions_unread += router.capture.num_unread;
    }
    json out;
    out["num_routers"] = rank.routers.size();
    out["num_routers_complete"] = count_status(RouterReadStatus::COMPLETE);
    out["num_routers_partial"] = count_status(RouterReadStatus::PARTIAL);
    out["num_routers_not_read"] = count_status(RouterReadStatus::NOT_READ);
    out["num_regions"] = num_regions;
    out["num_regions_unread"] = num_regions_unread;
    return out;
}

// Puts `analysis`, a conclusion about one region, on the region's node at `region_path` below the router's `node`.
void place_region_analysis(const DecodedRouter& router, std::string_view region_path, json analysis, json& node) {
    const json::json_pointer region_pointer("/" + std::string(region_path));
    TT_FATAL(
        node.contains(region_pointer) && node[region_pointer].is_object(),
        "Fabric decode: {} has no region node at {} for its analysis",
        router.path,
        region_path);
    node[region_pointer]["analysis"] = std::move(analysis);
}

// Puts the router's `decoded` values, its l1_areas and its analysis on its node. Its analysis.routing_table is from
// the rank's `routing`.
void place_router(
    const DecodedRouter& router,
    const RoutingAnalysis& routing,
    const manifest::HeartbeatProtocol& protocol,
    const json& arch_areas,
    json& manifest_json) {
    const json::json_pointer router_pointer(manifest::router_node_pointer(router.ref));
    TT_FATAL(
        manifest_json.contains(router_pointer), "Fabric decode: the manifest's JSON has no node for {}", router.path);
    json& node = manifest_json[router_pointer];
    for (const DecodedRegion& region : router.regions) {
        const json::json_pointer region_pointer("/" + region.path);
        TT_FATAL(
            node.contains(region_pointer) && node[region_pointer].is_object(),
            "Fabric decode: {} has no region node at {}, though for_each_router_region walks it",
            router.path,
            region.path);
        node[region_pointer]["decoded"] = region.decoded;
    }
    // Each region's own analysis: what decode concludes about its value.
    for (const EriscHandshake& handshake : router.handshakes) {
        place_region_analysis(
            router,
            manifest::format_fields_member_region_path("", handshake.erisc, "handshake"),
            make_handshake_json(handshake),
            node);
    }
    for (const EriscCodeProfilingTimers& timers : router.code_profiling_timers) {
        place_region_analysis(
            router,
            manifest::format_fields_member_region_path("", timers.erisc, "code_profiling"),
            make_code_profiling_timers_json(timers),
            node);
    }
    for (const RingBufferHeaderSlots& ring_buffer : router.header_slots) {
        place_region_analysis(router, ring_buffer.path, make_header_slots_json(ring_buffer), node);
    }
    // Every router core has its own copy of the arch areas: its l1_areas node has the arch block's keys for each,
    // and its own decoded.
    json l1_areas = json::object();
    for (const DecodedArchArea& area : router.arch_areas) {
        json area_json = arch_areas.at(area.name);
        area_json["decoded"] = area.decoded;
        l1_areas[area.name] = std::move(area_json);
    }
    node["l1_areas"] = std::move(l1_areas);
    place_region_analysis(
        router,
        make_arch_area_path("fabric_telemetry"),
        make_telemetry_statistics_json(router.telemetry_statistics),
        node);
    json analysis;
    analysis["capture"] = make_capture_json(router.capture);
    analysis["activity"] = router.activity.has_value() ? make_activity_json(*router.activity, protocol) : json(nullptr);
    analysis["directions"] = make_directions_json(router.directions);
    const auto copy = routing.copy_by_router.find(router.path);
    analysis["routing_table"] =
        make_router_routing_table_json(copy != routing.copy_by_router.end() ? std::optional(copy->second) : std::nullopt);
    node["analysis"] = std::move(analysis);
}

// Puts each sender channel's uncredited_at_peer on its channel's node, as its analysis.uncredited_at_peer.
void place_uncredited_at_peer(std::span<const SenderChannelUncredited> channels, json& manifest_json) {
    for (const SenderChannelUncredited& entry : channels) {
        const json::json_pointer channel_pointer(fmt::format(
            "{}/{}",
            manifest::router_node_pointer(entry.channel.router),
            manifest::format_channel_region_path(
                {.is_receiver = false, .vc = entry.channel.vc, .channel = entry.channel.channel})));
        TT_FATAL(
            manifest_json.contains(channel_pointer),
            "Fabric decode: the manifest's JSON has no sender channel node at {}",
            channel_pointer.to_string());
        manifest_json[channel_pointer]["analysis"]["uncredited_at_peer"] =
            visualizer::write_json(entry.uncredited_at_peer);
    }
}

json make_analysis_json(const DecodedRank& rank) {
    json vocabulary;
    vocabulary["finding_code"] = make_vocabulary_list_json<FindingCode>();
    vocabulary["finding_severity"] = make_vocabulary_list_json<FindingSeverity>();
    vocabulary["finding_origin"] = make_vocabulary_list_json<FindingOrigin>();
    vocabulary["router_activity"] = make_vocabulary_list_json<RouterActivity>();
    vocabulary["read_status"] = make_vocabulary_list_json<RouterReadStatus>();
    vocabulary["unread_code"] = make_vocabulary_list_json<UnreadCode>();
    vocabulary["direction_table_entry"] = make_direction_table_entry_vocabulary_json();
    vocabulary["axis_code_2d"] = make_2d_axis_code_vocabulary_json();
    vocabulary["hop_action_1d"] = make_1d_hop_action_vocabulary_json();
    vocabulary["action_2d"] = make_2d_action_vocabulary_json();
    vocabulary["path_end"] = make_vocabulary_list_json<PathEnd>();
    vocabulary["credit_mode"] = make_vocabulary_list_json<CreditMode>();
    json findings = json::array();
    for (const Finding& finding : rank.findings) {
        findings.push_back(make_finding_json(finding));
    }
    json out;
    out["vocabulary"] = std::move(vocabulary);
    out["findings"] = std::move(findings);
    return out;
}

}  // namespace

bool DecodedRank::is_complete() const {
    const bool all_routers_complete = std::ranges::all_of(routers, [](const DecodedRouter& router) {
        return router.capture.status == RouterReadStatus::COMPLETE && router.capture.num_unread == 0;
    });
    const bool no_errors = std::ranges::none_of(
        findings, [](const Finding& finding) { return get_finding_severity(finding.code) == FindingSeverity::ERROR; });
    return all_routers_complete && no_errors;
}

DecodedRank decode_rank(const DecodeRequest& request, const DecodeInputs& inputs, DecodeIdentity identity) {
    DecodedRank rank{.provenance = make_provenance(request, inputs, std::move(identity))};
    const RankCapture rank_capture = index_rank_capture(inputs);
    rank.findings = find_pairing_findings(rank_capture);
    rank.routers.reserve(rank_capture.routers.size());
    const MeshGeometry geometry(inputs.manifest.facts);
    const RankContext rank_context{.facts = inputs.manifest.facts, .geometry = geometry};
    for (const RouterCapture& capture : rank_capture.routers) {
        DecodedRouter& router = rank.routers.emplace_back(decode_router(capture, rank_context));
        std::ranges::move(router.findings, std::back_inserter(rank.findings));
        router.findings.clear();
    }
    rank.routing = analyze_routing_tables(rank_capture, inputs.manifest.facts, rank.findings);
    rank.uncredited_at_peer = analyze_uncredited_at_peer(rank_capture, rank.findings);
    return rank;
}

json make_decoded_json(const DecodedRank& rank, const manifest::ManifestFacts& facts) {
    json manifest_json = make_manifest_json(facts, FieldsLayout::PER_ROUTER);
    const json arch_areas = manifest_json.at("arch").at("l1_areas");
    const MeshGeometry geometry(facts);
    const RankContext rank_context{.facts = facts, .geometry = geometry};
    for (const DecodedRouter& router : rank.routers) {
        place_router(router, rank.routing, facts.arch.heartbeat_protocol, arch_areas, manifest_json);
    }
    place_uncredited_at_peer(rank.uncredited_at_peer, manifest_json);
    for (const ChipRouting& routing : rank.routing.chips) {
        const json::json_pointer chip_pointer(manifest::chip_node_pointer(routing.chip));
        TT_FATAL(
            manifest_json.contains(chip_pointer),
            "Fabric decode: the manifest's JSON has no node for {}",
            manifest::chip_path(routing.chip));
        manifest_json[chip_pointer]["analysis"]["routing"] = make_chip_routing_json(routing, rank_context);
    }

    json out;
    out["decoded_version"] = visualizer::k_decoded_version;
    out["file_kind"] = std::string(visualizer::k_decoded_file_kind);
    out["manifest_version"] = manifest_json.at("manifest_version");
    out["inputs"] = make_inputs_json(rank.provenance);
    out["capture"] = make_capture_provenance_json(rank.provenance);
    out["decode"] = make_decode_identity_json(rank.provenance.decode);
    out["coverage"] = make_coverage_json(rank);
    // The manifest within, as its writer wrote it, but for its own version and kind, which are above.
    for (const auto& [key, value] : manifest_json.items()) {
        if (key != "manifest_version" && key != "file_kind") {
            out[key] = std::move(value);
        }
    }
    out["analysis"] = make_analysis_json(rank);
    return out;
}

void write_decoded_file(const std::filesystem::path& path, const json& decoded, bool replace) {
    TT_FATAL(
        replace || !std::filesystem::exists(path),
        "Fabric decode: {} already exists; pass --replace to replace it",
        path.string());
    const std::filesystem::path temporary_path = visualizer::make_temporary_path(path);
    try {
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path());
        }
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(temporary_path);
        out << decoded.dump(2) << '\n';
        out.close();
        const std::error_code error = visualizer::move_into_place(temporary_path, path, replace);
        TT_FATAL(
            !error, "Fabric decode: can't move {} to {}: {}", temporary_path.string(), path.string(), error.message());
    } catch (...) {
        std::error_code error;
        std::filesystem::remove(temporary_path, error);
        throw;
    }
}

}  // namespace tt::tt_fabric::decode
