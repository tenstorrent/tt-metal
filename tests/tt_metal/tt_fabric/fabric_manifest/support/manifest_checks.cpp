// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "manifest_checks.hpp"

#include <gtest/gtest.h>
#include <fmt/format.h>

#include <algorithm>
#include <cstddef>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_validate.hpp"

namespace tt::tt_fabric::manifest {
namespace {

using json = nlohmann::ordered_json;

void expect_same_manifest(const json& expected, const json& actual) {
    EXPECT_TRUE(actual == expected) << describe_manifest_diff(expected, actual);
}

// Reading what the fixture wrote and writing it again gives back the same JSON, and the facts read round trip.
void check_round_trip(const ManifestUnderTest& manifest) {
    expect_same_manifest(manifest.written, make_manifest_json(manifest.facts, FieldsLayout::SHARED));
    expect_round_trips(manifest.facts);
}

constexpr ManifestCheck k_device_free_checks[] = {
    {"RoundTrip", check_round_trip},
    {"Valid", [](const ManifestUnderTest& manifest) { expect_valid(manifest.facts); }},
};

}  // namespace

std::string describe_manifest_diff(const json& expected, const json& actual) {
    constexpr size_t k_max_operations = 20;
    const json patch = json::diff(expected, actual);
    std::string out = fmt::format("{} differences", patch.size());
    for (size_t index = 0; index < std::min(patch.size(), k_max_operations); ++index) {
        std::string operation = patch[index].dump();
        if (operation.size() > 300) {
            operation.resize(300);
            operation += "...";
        }
        out += "\n  " + operation;
    }
    return out;
}

void expect_valid(const ManifestFacts& facts) {
    for (const ManifestViolation& violation : validate_manifest(facts)) {
        ADD_FAILURE() << violation.path << ": " << violation.message;
    }
}

void expect_round_trips(const ManifestFacts& facts) {
    for (const FieldsLayout layout : {FieldsLayout::SHARED, FieldsLayout::PER_ROUTER}) {
        SCOPED_TRACE(lower_enum_name(layout));
        const json written = make_manifest_json(facts, layout);
        expect_same_manifest(written, make_manifest_json(parse_manifest_json(written), layout));
    }
    // Either layout reads into the same facts.
    expect_same_manifest(
        make_manifest_json(facts, FieldsLayout::PER_ROUTER),
        make_manifest_json(parse_manifest_json(make_manifest_json(facts)), FieldsLayout::PER_ROUTER));
}

std::span<const ManifestCheck> device_free_manifest_checks() { return k_device_free_checks; }

}  // namespace tt::tt_fabric::manifest
