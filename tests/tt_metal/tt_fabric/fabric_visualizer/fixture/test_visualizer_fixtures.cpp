// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The visualizer fixture suites, one per fabric config. Each runs every component's checks, one test each, named by the
// check: e.g. Visualizer2DFixture.Checks/Manifest_RouterLink. A component adds its checks to every_fixture_check.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "visualizer_fixture.hpp"

#include "../capture/device/capture_live_checks.hpp"
#include "../manifest/device/manifest_live_checks.hpp"

namespace tt::tt_fabric::visualizer_tests {
namespace {

// Every check each fixture runs, component by component.
std::vector<FixtureCheck> every_fixture_check() {
    std::vector<FixtureCheck> checks = manifest_fixture_checks();
    const std::vector<FixtureCheck> capture_checks = capture_fixture_checks();
    checks.insert(checks.end(), capture_checks.begin(), capture_checks.end());
    return checks;
}

}  // namespace

// A fixture that runs every check, one test each, named by the check.
#define VISUALIZER_FIXTURE(Name, ...)                                                                 \
    using Name = VisualizerFixture<__VA_ARGS__>;                                                      \
    TEST_P(Name, Checks) { GetParam().run(*manifest_); }                                              \
    INSTANTIATE_TEST_SUITE_P(, Name, testing::ValuesIn(every_fixture_check()), [](const auto& info) { \
        return info.param.name;                                                                       \
    })

VISUALIZER_FIXTURE(Visualizer1DFixture, FabricConfig::FABRIC_1D);
VISUALIZER_FIXTURE(Visualizer2DFixture, FabricConfig::FABRIC_2D);
VISUALIZER_FIXTURE(VisualizerTorusXFixture, FabricConfig::FABRIC_2D_TORUS_X);
VISUALIZER_FIXTURE(VisualizerTorusYFixture, FabricConfig::FABRIC_2D_TORUS_Y);
VISUALIZER_FIXTURE(VisualizerTorusXYFixture, FabricConfig::FABRIC_2D_TORUS_XY);
VISUALIZER_FIXTURE(VisualizerMuxFixture, FabricConfig::FABRIC_2D, FabricTensixConfig::MUX);

}  // namespace tt::tt_fabric::visualizer_tests
