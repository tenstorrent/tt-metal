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
#include <system_error>
#include <type_traits>
#include <utility>

#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_utils.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_uncredited_at_peer.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"

namespace tt::tt_fabric::decode {

namespace {

// The file at `path`, by its name, with its size and the BLAKE3 of its bytes.
visualizer::FileDigest describe_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    TT_FATAL(in.is_open(), "Fabric decode: can't open {} to hash it", path.string());
    const std::vector<char> chars{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    return visualizer::FileDigest{
        .file = path.filename().string(),
        .size_bytes = chars.size(),
        .blake3 = capture::compute_blake3_hex(std::as_bytes(std::span(chars)))};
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

}  // namespace

RankCoverage count_rank_coverage(std::span<const DecodedRouter> routers) {
    RankCoverage coverage{.num_routers = routers.size()};
    for (const DecodedRouter& router : routers) {
        switch (router.data.analysis.capture.status) {
            case RouterReadStatus::COMPLETE: ++coverage.num_routers_complete; break;
            case RouterReadStatus::PARTIAL: ++coverage.num_routers_partial; break;
            case RouterReadStatus::NOT_READ: ++coverage.num_routers_not_read; break;
        }
        const RegionCounts& regions = router.data.analysis.capture.regions;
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
    const RoutingAnalysis routing = analyze_routing_tables(rank_capture, inputs.manifest.facts, rank.findings);
    for (const auto& [path, copy] : routing.copy_by_router) {
        routers_by_path.at(path)->data.analysis.routing_table = RouterRoutingTable{.copy = copy};
    }
    for (const ChipRouting& chip_routing : routing.chips) {
        rank.chips.emplace(manifest::chip_path(chip_routing.chip), make_chip_analysis(chip_routing, rank_context));
    }
    for (const SenderChannelUncredited& entry : analyze_uncredited_at_peer(rank_capture, rank.findings)) {
        DecodedRouter& router = *routers_by_path.at(manifest::router_path(entry.channel.router));
        router.data.sender_channel_analyses.at(entry.channel.vc).at(entry.channel.channel).uncredited_at_peer =
            entry.uncredited_at_peer;
    }
    return rank;
}

FieldCategories make_field_categories() {
    FieldCategories out;
    manifest::for_each_source_table([&]<typename Fields>(std::type_identity<Fields>) {
        auto& members = out.get(manifest::SourceTable<Fields>::owner);
        for (const manifest::MemberSource& source : manifest::SourceTable<Fields>::sources) {
            members.emplace(std::string(source.member.value), source.category.value);
        }
    });
    return out;
}

DecodedFile make_decoded_file(const DecodedRank& rank, const manifest::ManifestFacts& facts) {
    DecodedRankData decoded{
        .findings = rank.findings,
        .chips = rank.chips,
    };
    for (const DecodedRouter& router : rank.routers) {
        decoded.routers.emplace(router.path, router.data);
    }
    return DecodedFile{
        .header =
            DecodedFileHeader{
                .inputs = rank.provenance.inputs,
                .capture = rank.provenance.capture,
                .decode = rank.provenance.decode,
                .coverage = count_rank_coverage(rank.routers),
            },
        .field_categories = make_field_categories(),
        .manifest = facts,
        .decoded = std::move(decoded),
    };
}

json make_decoded_json(const DecodedRank& rank, const manifest::ManifestFacts& facts) {
    return visualizer::write_json(make_decoded_file(rank, facts));
}

std::string emit_decoded_ts() { return visualizer::emit_ts<DecodedFile>("DecodedFile"); }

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
