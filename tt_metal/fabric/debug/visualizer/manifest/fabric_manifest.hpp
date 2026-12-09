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

// How make_manifest_json writes each fields block.
enum class FieldsLayout : uint8_t {
    // Each unique block once, in the top-level field_sets, with its id (such as "F0") where the block was. Useful for
    // when blocks repeat across routers, so we can use one copy as the reference.
    SHARED,
    // Each block in full where it is, with no field_sets. Needed for the decoded file as its structure uses the
    // manifest and adds on decoded values. The shared layouts don't work then because each field entry holds its own
    // decoded value.
    PER_ROUTER,
};

// The manifest's JSON for `facts`: the envelope (the ManifestHeader, vocabulary, field_categories and field_sets), then
// the facts as the walker writes them. It reads nothing but `facts`, the model and the source tables: the vocabulary
// comes from the model's label types, field_categories from the source tables, and field_sets from the facts' fields
// blocks.
nlohmann::ordered_json make_manifest_json(
    const manifest::ManifestFacts& facts, FieldsLayout fields_layout = FieldsLayout::SHARED);

// The facts `manifest_json` was made from. Returns make_manifest_json's inverse, so
// make_manifest_json(parse_manifest_json(json), layout) == json. It's strict, and fails, naming the key by its JSON
// pointer, on any key it doesn't read and any key it reads that's missing. It also fails on another file_kind or
// manifest_version, on a manifest another build wrote, since the types it names are that build's, and on a type name
// this build doesn't register.
manifest::ManifestFacts parse_manifest_json(const nlohmann::ordered_json& manifest_json);

// Writes this rank's fabric manifest, which includes facts about the fabric that are fixed for the run, into this run's
// folder: <logs_dir>/generated/fabric_debug/runs/<run_id>/. Rank 0 makes the run id and broadcasts it, so every rank of
// the fabric must call this. This requires the fabric routers to be compiled.
void write_fabric_manifest(const ControlPlane& control_plane, const tt::llrt::RunTimeOptions& rtoptions);

}  // namespace tt::tt_fabric
