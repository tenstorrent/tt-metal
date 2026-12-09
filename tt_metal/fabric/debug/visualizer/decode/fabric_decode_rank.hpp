// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One rank decoded: every router's regions read, interpreted and analysed, the rank's findings, and where it all came
// from. make_decoded_json turns it into the decoded file: the rank's manifest, written by the manifest's own writer
// with its fields per router, with each region's `decoded` and each router's `analysis` placed on its node.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <hostdevcommon/fabric_common.h>

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_record.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_activity.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_findings.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_inputs.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing_table.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_uncredited_at_peer.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"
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

// Where the decoded file's values came from: the inputs with their hashes, the capture, and decode itself. Each member
// is the decoded file's top-level block of its name.
struct DecodeProvenance {
    DecodeInputFiles inputs;
    capture::CaptureMetadata capture;
    DecodeIdentity decode;
};

// How much of the rank decode has values for: its routers by how much of each capture read, and its regions. The
// decoded file's top-level `coverage`.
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
    // The rank analyses, each a function of the facts and the rank's capture (decode_rank runs them after the
    // routers, and puts what each says about one router or channel in that router's analyses). Each chip's routing
    // table copies, and which copy holds each router's table.
    RoutingAnalysis routing;
    // The pairing's findings, then each router's, then the rank analyses'.
    std::vector<Finding> findings;

    // Whether every router was read in full, every region decoded, and nothing found that's an error: the tool's
    // exit status 0.
    bool is_complete() const;
};

// Decodes one rank from its inputs: pairs each router with its record entry, reads its regions into their types,
// interprets each into its `decoded`, and works out its analysis and findings. `request` gives the inputs' file
// names for the provenance. Reads no file but the capture record, to hash it.
DecodedRank decode_rank(const DecodeRequest& request, const DecodeInputs& inputs, DecodeIdentity identity);

// The decoded file's first keys, each under its member's name: its version and kind, the version of the manifest
// within, where its values came from, and how much of the rank decode has values for.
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

// Every name an enum's values are written with (lower_enum_name), in the enum's order: one list of the decoded file's
// vocabulary. It holds nothing; its Serializer, below, writes the list.
template <typename E>
struct EnumNames {};

// The decoded file's analysis.vocabulary: each list of names a value in the file can have, under the list's name.
struct Vocabulary {
    EnumNames<FindingCode> finding_code;
    EnumNames<FindingSeverity> finding_severity;
    EnumNames<FindingOrigin> finding_origin;
    EnumNames<RouterActivity> router_activity;
    EnumNames<RouterReadStatus> read_status;
    EnumNames<UnreadCode> unread_code;
    // The routing table interpreter's names, which aren't one enum's each (fabric_decode_routing_table.hpp).
    json direction_table_entry = make_direction_table_entry_vocabulary_json();
    json axis_code_2d = make_2d_axis_code_vocabulary_json();
    json hop_action_1d = make_1d_hop_action_vocabulary_json();
    EnumNames<Routing2DCodec::ActionBit> action_2d;
    EnumNames<PathEnd> path_end;
    EnumNames<CreditMode> credit_mode;
};

// The decoded file's top-level analysis: the vocabulary, then the rank's findings.
struct RankAnalysis {
    Vocabulary vocabulary;
    std::vector<Finding> findings;
};

// The decoded file's JSON: the DecodedFileHeader, then the manifest as make_manifest_json writes it with
// FieldsLayout::PER_ROUTER, less its ManifestHeader, with each region's `decoded` at its path below its router's node
// and each router's l1_areas and analysis, then the RankAnalysis as `analysis`.
json make_decoded_json(const DecodedRank& rank, const manifest::ManifestFacts& facts);

// Writes `decoded` to `path`, through a temporary file beside it. Without `replace`, fails if `path` already exists.
void write_decoded_file(const std::filesystem::path& path, const json& decoded, bool replace);

}  // namespace tt::tt_fabric::decode

namespace tt::tt_fabric::visualizer {

// Writes an EnumNames<E> as the list of E's names. Write only.
template <typename E>
struct Serializer<decode::EnumNames<E>> {
    static SerializedJson to_json(const decode::EnumNames<E>& /*names*/) {
        SerializedJson out = SerializedJson::array();
        for (const E value : enchantum::values<E>) {
            out.push_back(lower_enum_name(value));
        }
        return out;
    }
};

}  // namespace tt::tt_fabric::visualizer
