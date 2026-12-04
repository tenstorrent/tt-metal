// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The visualizer's device fixtures: each brings up fabric with manifest generation on, reads the manifest that
// bring-up wrote once for the suite, and runs one check per test. The checks come from each visualizer component
// (test_visualizer_fixtures.cpp joins them), so fabric comes up once per config however many components check it.
//
// The fixtures are plain BaseFabricFixtures. run_fabric_visualizer_tests.sh runs them on mock clusters through
// TT_METAL_MOCK_CLUSTER_DESC_PATH; without it they run on the hardware the process finds.

#pragma once

#include <gtest/gtest.h>
#include <hostdevcommon/fabric_common.h>
#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include <filesystem>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "fabric_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

#include "../manifest/support/manifest_checks.hpp"

namespace tt::tt_fabric::visualizer_tests {

using fabric_router_tests::BaseFabricFixture;

inline const ControlPlane& control_plane() { return tt::tt_metal::MetalContext::instance().get_control_plane(); }

// The active channel ControlPlane keys as `key` on `node`, e.g. the plane-0 east channel for E0.
std::optional<chan_id_t> channel_for_key(FabricNodeId node, const manifest::RouterKey& key);

// One router on a local chip, and the channel ControlPlane gives its key.
struct RouterEntry {
    std::string path;  // e.g. "M0/C7/E0"
    FabricNodeId node;
    chan_id_t eth_chan;
    const manifest::Router* router;
};

// What a fixture brought up and wrote, and what the checks read.
struct FixtureManifest : manifest::ManifestUnderTest {
    std::filesystem::path path;
    FabricConfig fabric_config;
    // When the suite started bringing up fabric. A manifest written before it is a stale one.
    std::filesystem::file_time_type suite_start;
    // Every router on the manifest's local chips. Each entry points into `facts`.
    std::vector<RouterEntry> routers;
};

// One check a fixture runs: the name of its test, <Component>_<Check> such as Manifest_RouterLink, and the function
// that runs it.
struct FixtureCheck {
    std::string name;
    std::function<void(const FixtureManifest&)> run;
};

// Names the check in gtest's output, rather than its bytes.
inline void PrintTo(const FixtureCheck& check, std::ostream* os) { *os << check.name; }

// Reads this rank's manifest from the newest run folder, the one the suite's fabric init just wrote, into `manifest`,
// and indexes its routers. Fails the running test when there's no such manifest or it doesn't read.
void load_fixture_manifest(
    FabricConfig fabric_config,
    std::filesystem::file_time_type suite_start,
    std::optional<FixtureManifest>& manifest);

// Brings up fabric with manifest generation on, then reads this rank's manifest once for the suite, and runs one check
// per test.
template <FabricConfig kFabricConfig, FabricTensixConfig kTensixConfig = FabricTensixConfig::DISABLED>
class VisualizerFixture : public BaseFabricFixture, public testing::WithParamInterface<FixtureCheck> {
protected:
    static void SetUpTestSuite() {
        auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
        generate_manifest_before_ = rtoptions.get_generate_fabric_manifest();
        rtoptions.set_generate_fabric_manifest(true);
        suite_start_ = std::filesystem::file_time_type::clock::now();
        manifest_.reset();
        DoSetUpTestSuite(kFabricConfig, std::nullopt, kTensixConfig);
    }

    static void TearDownTestSuite() {
        DoTearDownTestSuite();
        manifest_.reset();
        tt::tt_metal::MetalContext::instance().rtoptions().set_generate_fabric_manifest(generate_manifest_before_);
    }

    void SetUp() override {
        BaseFabricFixture::SetUp();
        if (IsSkipped() || manifest_.has_value()) {
            return;
        }
        load_fixture_manifest(kFabricConfig, suite_start_, manifest_);
    }

    // Used for restoring the generate_manifest runtime arg value to its initial value after the suite.
    inline static bool generate_manifest_before_ = false;
    inline static std::filesystem::file_time_type suite_start_;
    // Read by the suite's first test, and shared by the rest.
    inline static std::optional<FixtureManifest> manifest_;
};

}  // namespace tt::tt_fabric::visualizer_tests
