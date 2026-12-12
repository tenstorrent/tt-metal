// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_record.hpp"

#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"

namespace tt::tt_fabric::capture {

namespace {

// How the record's read errors name it.
constexpr std::string_view k_record_document_name = "Fabric capture record";

}  // namespace

nlohmann::ordered_json make_capture_record_json(const CaptureRecord& record) {
    nlohmann::ordered_json out;
    out["capture_version"] = visualizer::k_capture_version;
    out["file_kind"] = std::string(visualizer::k_capture_file_kind);
    // The record's own members follow, each as the serializer writes it. Held, since items() refers into it.
    nlohmann::ordered_json members = visualizer::write_json(record);
    for (const auto& member : members.items()) {
        out[member.key()] = std::move(member.value());
    }
    return out;
}

CaptureRecord parse_capture_record(const nlohmann::ordered_json& document) {
    visualizer::require_exact_key(document, "capture_version", visualizer::k_capture_version, k_record_document_name);
    visualizer::require_exact_key(
        document, "file_kind", std::string(visualizer::k_capture_file_kind), k_record_document_name);
    return visualizer::read_struct_members<CaptureRecord>(
        document, {"capture_version", "file_kind"}, k_record_document_name);
}

}  // namespace tt::tt_fabric::capture
