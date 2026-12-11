// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// What make_manifest_json and parse_manifest_json add to the walker, which writes and reads the facts whole
// (test_serialize.cpp tests its rules): the envelope's file kind, version and field categories, and running the
// validators on what was read. Each failing test names a kind of manifest the reader refuses, and what the failure
// names.

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <string>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"

#include "../support/manifest_test_facts.hpp"

namespace tt::tt_fabric::manifest {
namespace {

using json = nlohmann::ordered_json;

TEST(ManifestReader, FailsOnAnotherFileKindOrVersion) {
    json capture = make_manifest_json(make_facts());
    capture["file_kind"] = "fabric_capture";
    expect_parse_fails_with(capture, R"(Fabric manifest: /file_kind is "fabric_capture", not "fabric_manifest")");

    json newer = make_manifest_json(make_facts());
    newer["manifest_version"] = visualizer::k_manifest_version + 1;
    expect_parse_fails_with(newer, "Fabric manifest: /manifest_version is ");
}

// field_categories has every member of each fields block, with its source table entry's category, and the reader
// refuses one that isn't what this build writes.
TEST(ManifestReader, WritesAndChecksFieldCategories) {
    const json manifest = make_manifest_json(make_facts());
    const json& router_categories = manifest.at("field_categories").at("router");
    EXPECT_EQ(router_categories.at("edm_status"), "lifecycle");
    EXPECT_EQ(router_categories.at("my_direction"), "kernel_params");
    std::vector<std::string> block_members;
    for (const auto& item : router_e0(manifest).at("fields").at(0).items()) {
        block_members.push_back(item.key());
    }
    std::vector<std::string> categorized_members;
    for (const auto& item : router_categories.items()) {
        categorized_members.push_back(item.key());
    }
    EXPECT_EQ(categorized_members, block_members);

    const json& vc_categories = manifest.at("field_categories").at("vc");
    EXPECT_EQ(vc_categories.at("first_level_ack"), "flow_control");
    EXPECT_EQ(vc_categories.at("opens_downstream_connections"), "lifecycle");
    EXPECT_EQ(vc_categories.at("downstream_edm_size"), "kernel_params");

    json recategorized = manifest;
    recategorized.at("field_categories").at("router").at("edm_status") = "diagnostics";
    expect_parse_fails_with(recategorized, "Fabric manifest: /field_categories is ");
}

// The reader rejects a manifest written by another build.
TEST(ManifestReader, FailsOnAnotherBuildsIdentity) {
    json manifest = make_manifest_json(make_facts());
    manifest.at("run").at("build").at("git_sha") = "0000000";
    expect_parse_fails_with(manifest, "Fabric manifest: /run/build does not match this build");
}

// The reader runs the validators on what it read, so a manifest that breaks one of its rules fails to read: here, a
// range fabric init clears that starts no region of a router.
TEST(ManifestReader, FailsOnAManifestThatBreaksItsRules) {
    json manifest = make_manifest_json(make_facts());
    manifest.at("fabric").at("host_clears").at(0).at("address") = 0x500;
    expect_parse_fails_with(
        manifest, "Fabric manifest: /fabric/host_clears/0 starts at 0x500, where M0/C0/E0 has no region");
}

}  // namespace
}  // namespace tt::tt_fabric::manifest
