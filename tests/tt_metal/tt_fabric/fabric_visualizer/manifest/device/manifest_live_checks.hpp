// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "../../fixture/visualizer_fixture.hpp"

namespace tt::tt_fabric::visualizer_tests {

// The manifest's checks for every visualizer fixture, each named Manifest_<Check>: the device-free checks
// (manifest::device_free_manifest_checks), then the live checks, which compare the manifest with the live fabric.
std::vector<FixtureCheck> manifest_fixture_checks();

}  // namespace tt::tt_fabric::visualizer_tests
