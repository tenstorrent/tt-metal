// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>

#include <nlohmann/json_fwd.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"

namespace tt::llrt {
class RunTimeOptions;
}  // namespace tt::llrt

namespace tt::tt_fabric {

class ControlPlane;

namespace manifest {

struct ManifestFacts;

// The manifest's first keys, each under its member's name: its version, then which kind of file it is. A file that
// holds the manifest, such as the decoded file, leaves these out and writes its own.
struct ManifestHeader {
    uint32_t manifest_version = visualizer::k_manifest_version;
    std::string file_kind = std::string(visualizer::k_manifest_file_kind);
};

}  // namespace manifest

// The manifest's JSON for `facts`: the envelope (ManifestHeader and field_categories), then the facts as the
// serializer writes them, with every fields block inline.
nlohmann::ordered_json make_manifest_json(const manifest::ManifestFacts& facts);

// The facts `manifest_json` was made from. Returns make_manifest_json's inverse, so
// make_manifest_json(parse_manifest_json(json)) == json. It's strict, and fails, naming the key by its JSON
// pointer, on any key it doesn't read and any key it reads that's missing. It also fails on another file_kind or
// manifest_version, on a manifest another build wrote, since the types it names are that build's, and on a type name
// this build doesn't register.
manifest::ManifestFacts parse_manifest_json(const nlohmann::ordered_json& manifest_json);

// Writes this rank's fabric manifest, which includes facts about the fabric that are fixed for the run, into this run's
// folder: <logs_dir>/generated/fabric_debug/runs/<run_id>/. Rank 0 makes the run id and broadcasts it, so every rank of
// the fabric must call this. This requires the fabric routers to be compiled.
void write_fabric_manifest(const ControlPlane& control_plane, const tt::llrt::RunTimeOptions& rtoptions);

}  // namespace tt::tt_fabric
