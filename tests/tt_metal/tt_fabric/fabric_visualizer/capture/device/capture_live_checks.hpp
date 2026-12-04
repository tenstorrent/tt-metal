// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "../../fixture/visualizer_fixture.hpp"

namespace tt::tt_fabric::visualizer_tests {

// Capture's checks for every visualizer fixture, each named Capture_<Check>: capture's plan for the fixture's manifest
// matches the live fabric, and capturing the rank end to end writes files that load back with every read's bytes.
std::vector<FixtureCheck> capture_fixture_checks();

}  // namespace tt::tt_fabric::visualizer_tests
