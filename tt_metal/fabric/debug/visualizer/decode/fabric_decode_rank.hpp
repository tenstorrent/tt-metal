// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One rank decoded: every router's regions read, interpreted and analysed, each chip's routing table analysis, the
// rank's findings, and where it all came from. make_decoded_file assembles the single DecodedFile struct tree that
// visualizer::write_json serializes and visualizer::emit_ts<DecodedFile> describes.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_record.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_findings.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_inputs.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_fields.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::decode {

// The build decode ran from, and when. The tool fills it, as capture's tool gives capture its commit, so the core
// links no build identity.
struct DecodeIdentity {
    std::string git_sha;
    bool git_dirty = false;
    std::string version;
    std::string build_type;
    // When decode ran, in UTC, as ISO 8601.
    std::string decoded_at;
};

// The files decode read: the manifest and the capture record, and the capture's .bin as its record gives it.
struct DecodeInputFiles {
    visualizer::FileDigest manifest;
    visualizer::FileDigest capture_record;
    visualizer::FileDigest bin;
};

// Where the decoded file's values came from: the inputs with their hashes, the capture, and decode itself.
struct DecodeProvenance {
    DecodeInputFiles inputs;
    capture::CaptureMetadata capture;
    DecodeIdentity decode;
};

// How much of the rank decode has values for: its routers by how much of each capture read, and its regions.
struct RankCoverage {
    size_t num_routers = 0;
    size_t num_routers_complete = 0;
    size_t num_routers_partial = 0;
    size_t num_routers_not_read = 0;
    size_t num_regions = 0;
    size_t num_regions_unread = 0;
};

// Counts the routers' read statuses and their regions.
RankCoverage count_rank_coverage(std::span<const DecodedRouter> routers);

struct DecodedRank {
    DecodeProvenance provenance;
    // In the manifest's order.
    std::vector<DecodedRouter> routers;
    // Each chip's decoded routing analysis, keyed by chip path (e.g. "M0/C7").
    std::map<std::string, ChipAnalysis> chips;
    // The pairing's findings, then each router's, then the rank analyses'.
    std::vector<Finding> findings;

    // Whether every router was read in full, every region decoded, and nothing found that's an error: the tool's
    // exit status 0.
    bool is_complete() const;
};

// Decodes one rank from its inputs: pairs each router with its record entry, reads its regions into their types,
// decodes each into its DecodedRegion, and works out chip/router analyses and findings. `request` gives the inputs'
// file names for the provenance. Reads no file but the capture record, to hash it.
DecodedRank decode_rank(const DecodeRequest& request, const DecodeInputs& inputs, DecodeIdentity identity);

// The decoded file's header: its version and kind, the version of the manifest within, provenance, and rank coverage.
struct DecodedFileHeader {
    uint32_t decoded_version = visualizer::k_decoded_version;
    std::string file_kind = std::string(visualizer::k_decoded_file_kind);
    uint32_t manifest_version = manifest::ManifestHeader{}.manifest_version;
    DecodeInputFiles inputs;
    capture::CaptureMetadata capture;
    DecodeIdentity decode;
    RankCoverage coverage;
};
static_assert(
    visualizer::get_member_name<&DecodedFileHeader::manifest_version>() ==
        visualizer::get_member_name<&manifest::ManifestHeader::manifest_version>(),
    "The decoded file gives the manifest's version under the manifest's own key");

// Every fields member's category, keyed by FieldsOwner then member name.
using FieldCategories = visualizer::ByEnum<manifest::FieldsOwner, std::map<std::string, manifest::FieldCategory>>;

FieldCategories make_field_categories();

// Everything decode produces for one rank, embedded alongside the untouched ManifestFacts in DecodedFile.
struct DecodedRankData {
    std::vector<Finding> findings;
    // Keyed by chip path, e.g. "M0/C7".
    std::map<std::string, ChipAnalysis> chips;
    // Keyed by router path, e.g. "M0/C7/E0".
    std::map<std::string, DecodedRouterData> routers;
};

// The complete decoded file struct: serialized directly via visualizer::write_json and described via
// visualizer::emit_ts<DecodedFile>("DecodedFile").
struct DecodedFile {
    DecodedFileHeader header;
    FieldCategories field_categories;
    manifest::ManifestFacts manifest;
    DecodedRankData decoded;
};

DecodedFile make_decoded_file(const DecodedRank& rank, const manifest::ManifestFacts& facts);

json make_decoded_json(const DecodedRank& rank, const manifest::ManifestFacts& facts);

// Emits TypeScript declarations for DecodedFile and every type reachable from it.
std::string emit_decoded_ts();

// Writes `decoded` to `path`, through a temporary file beside it. Without `replace`, fails if `path` already exists.
void write_decoded_file(const std::filesystem::path& path, const json& decoded, bool replace);

}  // namespace tt::tt_fabric::decode
