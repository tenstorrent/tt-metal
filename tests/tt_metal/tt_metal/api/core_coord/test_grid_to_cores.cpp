// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tuple>

#include <gtest/gtest.h>

#include <tt-metalium/vocabulary/core_coord.hpp>

namespace basic_tests::CoreRange {

// The bounds checks are TT_FATAL, so they also run in release builds.

TEST(GridToCores, CPU_TooManyCoresThrows) {
    EXPECT_EQ(tt::tt_metal::grid_to_cores(6, 2, 3).size(), 6u);
    EXPECT_ANY_THROW(std::ignore = tt::tt_metal::grid_to_cores(7, 2, 3));
}

TEST(GridToCores, CPU_WithNoopBoundingBoxOutsideGridThrows) {
    EXPECT_EQ(tt::tt_metal::grid_to_cores_with_noop(1, 2, 2, 3, true).size(), 6u);
    EXPECT_ANY_THROW(std::ignore = tt::tt_metal::grid_to_cores_with_noop(2, 0, 2, 3, true));
    EXPECT_ANY_THROW(std::ignore = tt::tt_metal::grid_to_cores_with_noop(0, 3, 2, 3, true));
}

}  // namespace basic_tests::CoreRange
