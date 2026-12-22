// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstddef>

#include "tt_metal/impl/allocator/trace_region.hpp"
#include "tt_metal/impl/trace/trace_buffer.hpp"

using tt::tt_metal::kMaxTraceBufPageSize;
using tt::tt_metal::trace_region_size_per_bank;

TEST(TraceRegion, CPU_SizePerBankRoundsUpToWholeTracePages) {
    constexpr size_t NUM_BANKS = 4;
    // No budget reserves nothing.
    EXPECT_EQ(trace_region_size_per_bank(0, NUM_BANKS), 0u);
    // Any budget reserves at least one page per bank.
    EXPECT_EQ(trace_region_size_per_bank(1, NUM_BANKS), kMaxTraceBufPageSize);
    // A whole page per bank splits evenly.
    EXPECT_EQ(trace_region_size_per_bank(NUM_BANKS * kMaxTraceBufPageSize, NUM_BANKS), kMaxTraceBufPageSize);
    // One byte more leaves some bank with part of a second page, so every bank reserves two.
    EXPECT_EQ(trace_region_size_per_bank(NUM_BANKS * kMaxTraceBufPageSize + 1, NUM_BANKS), 2 * kMaxTraceBufPageSize);
}
