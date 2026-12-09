// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_rank.hpp"

#include <algorithm>
#include <fstream>
#include <ios>
#include <iterator>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_utils.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing_table.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"

namespace tt::tt_fabric::decode {

namespace {

// The BLAKE3 of the file at `path`'s bytes.
// The file at `path`, by its name, with its size and the BLAKE3 of its bytes.
visualizer::FileDigest describe_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    TT_FATAL(in.is_open(), "Fabric decode: can't open {} to hash it", path.string());
    const std::vector<char> chars{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::vector<std::byte> bytes(chars.size());
    std::ranges::transform(chars, bytes.begin(), [](char c) { return static_cast<std::byte>(c); });
    return visualizer::FileDigest{
        .file = path.filename().string(), .size_bytes = bytes.size(), .blake3 = capture::compute_blake3_hex(bytes)};
}

DecodeProvenance make_provenance(const DecodeRequest& request, const DecodeInputs& inputs, DecodeIdentity identity) {
    const capture::CaptureRecord& record = inputs.capture.get_record();
    return DecodeProvenance{
        .inputs =
            DecodeInputFiles{
                // The manifest's hash is of the bytes decode parsed, which read_manifest_file hashed as it read them.
                .manifest =
                    visualizer::FileDigest{
                        .file = inputs.manifest.path.filename().string(),
                        .size_bytes = std::filesystem::file_size(inputs.manifest.path),
                        .blake3 = inputs.manifest.blake3},
                .capture_record = describe_file(request.capture_record_path),
                .bin = record.bin,
            },
        .capture = record.capture,
        .decode = std::move(identity),
    };
}

// Puts `additions`' members on `node`, each under its member's name: what decode adds to a manifest node.
template <typename Additions>
void place_node_additions(const Additions& additions, json& node) {
    // Held, since items() refers into it.
    json members = visualizer::write_json(additions);
    for (auto& member : members.items()) {
        node[member.key()] = std::move(member.value());
    }
}

// The node at `path` below the router's `node`, such as a region's or a channel's.
json& find_router_child_node(const DecodedRouter& router, std::string_view path, json& node) {
    const json::json_pointer pointer("/" + std::string(path));
    TT_FATAL(
        node.contains(pointer) && node[pointer].is_object(), "Fabric decode: {} has no node at {}", router.path, path);
    return node[pointer];
}

// Puts `analysis`, what decode concludes about the node at `path` below the router's `node`, on that node.
template <typename Analysis>
void place_node_analysis(const DecodedRouter& router, std::string_view path, const Analysis& analysis, json& node) {
    place_node_additions(NodeAnalysis<Analysis>{.analysis = analysis}, find_router_child_node(router, path, node));
}

// Puts the router's region values, its l1_areas, its analysis and its regions' and channels' analyses on its node.
void place_router(const DecodedRouter& router, const json& arch_areas, json& manifest_json) {
    const json::json_pointer router_pointer(manifest::router_node_pointer(router.ref));
    TT_FATAL(
        manifest_json.contains(router_pointer), "Fabric decode: the manifest's JSON has no node for {}", router.path);
    json& node = manifest_json[router_pointer];
    for (const DecodedRegion& region : router.regions) {
        place_node_additions(region.value, find_router_child_node(router, region.path, node));
    }
    // Every router core has its own copy of the arch areas: its l1_areas node has the arch block's keys for each,
    // and its own value.
    RouterNodeAdditions additions{.l1_areas = json::object(), .analysis = router.analysis};
    for (const DecodedArchArea& area : router.arch_areas) {
        json area_json = arch_areas.at(area.name);
        place_node_additions(area.value, area_json);
        additions.l1_areas[area.name] = std::move(area_json);
    }
    place_node_additions(additions, node);
    // Each region's own analysis: what decode concludes about its value.
    for (const EriscHandshake& handshake : router.handshakes) {
        place_node_analysis(
            router,
            manifest::format_fields_member_region_path(
                "", handshake.erisc, visualizer::get_member_name<&manifest::RouterFields::handshake>()),
            handshake.analysis,
            node);
    }
    for (const EriscCodeProfilingTimers& timers : router.code_profiling_timers) {
        place_node_analysis(
            router,
            manifest::format_fields_member_region_path(
                "", timers.erisc, visualizer::get_member_name<&manifest::RouterFields::code_profiling>()),
            timers.analysis,
            node);
    }
    for (const RingBufferHeaderSlots& ring_buffer : router.header_slots) {
        place_node_analysis(router, ring_buffer.path, ring_buffer.analysis, node);
    }
    place_node_analysis(
        router,
        make_arch_area_path(visualizer::get_member_name<&manifest::ArchAreas::fabric_telemetry>()),
        router.telemetry,
        node);
    for (uint32_t vc = 0; vc < router.sender_channel_analyses.size(); ++vc) {
        for (uint32_t channel = 0; channel < router.sender_channel_analyses[vc].size(); ++channel) {
            place_node_analysis(
                router,
                manifest::format_channel_region_path({.is_receiver = false, .vc = vc, .channel = channel}),
                router.sender_channel_analyses[vc][channel],
                node);
        }
    }
}

}  // namespace

RankCoverage count_rank_coverage(std::span<const DecodedRouter> routers) {
    RankCoverage coverage{.num_routers = routers.size()};
    for (const DecodedRouter& router : routers) {
        switch (router.analysis.capture.status) {
            case RouterReadStatus::COMPLETE: ++coverage.num_routers_complete; break;
            case RouterReadStatus::PARTIAL: ++coverage.num_routers_partial; break;
            case RouterReadStatus::NOT_READ: ++coverage.num_routers_not_read; break;
        }
        const RegionCounts& regions = router.analysis.capture.regions;
        coverage.num_regions += regions.decoded + regions.inactive + regions.unread;
        coverage.num_regions_unread += regions.unread;
    }
    return coverage;
}

bool DecodedRank::is_complete() const {
    const RankCoverage coverage = count_rank_coverage(routers);
    const bool all_routers_complete =
        coverage.num_routers_complete == coverage.num_routers && coverage.num_regions_unread == 0;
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
    std::map<std::string, DecodedRouter*, std::less<>> routers_by_path;
    for (DecodedRouter& router : rank.routers) {
        routers_by_path.emplace(router.path, &router);
    }
    rank.routing = analyze_routing_tables(rank_capture, inputs.manifest.facts, rank.findings);
    for (const auto& [path, copy] : rank.routing.copy_by_router) {
        routers_by_path.at(path)->analysis.routing_table = RouterRoutingTable{.copy = copy};
    }
    for (const SenderChannelUncredited& entry : analyze_uncredited_at_peer(rank_capture, rank.findings)) {
        DecodedRouter& router = *routers_by_path.at(manifest::router_path(entry.channel.router));
        router.sender_channel_analyses.at(entry.channel.vc).at(entry.channel.channel).uncredited_at_peer =
            entry.uncredited_at_peer;
    }
    return rank;
}

json make_decoded_json(const DecodedRank& rank, const manifest::ManifestFacts& facts) {
    json manifest_json = make_manifest_json(facts, FieldsLayout::PER_ROUTER);
    const json arch_areas = manifest_json.at(visualizer::get_member_name<&manifest::ManifestFacts::arch>())
                                .at(visualizer::get_member_name<&manifest::Arch::l1_areas>());
    const MeshGeometry geometry(facts);
    const RankContext rank_context{.facts = facts, .geometry = geometry};
    for (const DecodedRouter& router : rank.routers) {
        place_router(router, arch_areas, manifest_json);
    }
    for (const ChipRouting& routing : rank.routing.chips) {
        const json::json_pointer chip_pointer(manifest::chip_node_pointer(routing.chip));
        TT_FATAL(
            manifest_json.contains(chip_pointer),
            "Fabric decode: the manifest's JSON has no node for {}",
            manifest::chip_path(routing.chip));
        place_node_additions(
            NodeAnalysis<ChipAnalysis>{.analysis = make_chip_analysis(routing, rank_context)},
            manifest_json[chip_pointer]);
    }

    json out = visualizer::write_json(DecodedFileHeader{
        .inputs = rank.provenance.inputs,
        .capture = rank.provenance.capture,
        .decode = rank.provenance.decode,
        .coverage = count_rank_coverage(rank.routers)});
    // The manifest within, as its writer wrote it, but for its own header, whose version is in the decoded file's.
    const json manifest_header = visualizer::write_json(manifest::ManifestHeader{});
    for (const auto& [key, value] : manifest_json.items()) {
        if (!manifest_header.contains(key)) {
            out[key] = std::move(value);
        }
    }
    place_node_additions(NodeAnalysis<RankAnalysis>{.analysis = {.findings = rank.findings}}, out);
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
