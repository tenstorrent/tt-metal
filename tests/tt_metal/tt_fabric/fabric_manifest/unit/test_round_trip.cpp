// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The format test: the writer and the reader agree on every part of the hand-built facts. The manifest fixtures run the
// same check on what their fabric wrote.

#include <gtest/gtest.h>

#include "../support/manifest_checks.hpp"
#include "../support/manifest_test_facts.hpp"

namespace tt::tt_fabric::manifest {
namespace {

TEST(ManifestRoundTrip, MinimalFacts) { expect_round_trips(make_facts()); }

TEST(ManifestRoundTrip, EveryPart) { expect_round_trips(make_facts_with_every_part()); }

}  // namespace
}  // namespace tt::tt_fabric::manifest
