// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Checks that need no device. The unit tests run them on hand-built facts, and every device fixture runs them on the
// manifest it wrote.

#pragma once

#include <span>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::manifest {

// A written manifest, and the facts reading it gave back.
struct ManifestUnderTest {
    nlohmann::ordered_json written;  // In the SHARED layout.
    ManifestFacts facts;             // parse_manifest_json(written)
};

// One check: the name of its test, and the function that runs it.
struct ManifestCheck {
    std::string_view name;
    void (*run)(const ManifestUnderTest&);
};

// The first operations of the patch from `expected` to `actual`, each naming the pointer that differs.
std::string describe_manifest_diff(const nlohmann::ordered_json& expected, const nlohmann::ordered_json& actual);

// `facts` break none of the rules validate_manifest checks.
void expect_valid(const ManifestFacts& facts);

// Writing `facts`, reading them back and writing again gives the same JSON, in each fields layout, and either layout
// reads into the same facts. What's written for the facts matches describe_type<ManifestFacts>().
void expect_round_trips(const ManifestFacts& facts);

// Every region for_each_router_region and for_each_arch_area give, in `facts`:
// - is at its path in the PER_ROUTER JSON, with its address and type;
// - comes typed, as the model holds it: an L1At<T> or StreamReg<T> whose type is T's name, or for a ring buffer a
//   RingBuffer;
// - has a path whose parts (find_region_path_channel, find_region_path_edge, find_region_path_erisc) name the channel,
//   edge and ERISC fields the region is a member of in the model.
void expect_region_paths_hold(const ManifestFacts& facts);

// The device-free checks, for a fixture to run on what it wrote.
std::span<const ManifestCheck> device_free_manifest_checks();

}  // namespace tt::tt_fabric::manifest
