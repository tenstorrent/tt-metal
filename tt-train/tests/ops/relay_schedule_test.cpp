// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "metal/ops/relay_sdpa_bw/device/relay_layout.hpp"
#include "metal/ops/relay_sdpa_bw/device/relay_schedule.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ios>
#include <set>
#include <utility>
#include <vector>

namespace {

using ttml::metal::ops::relay_sdpa_bw::kNoCore;
using ttml::metal::ops::relay_sdpa_bw::kNoTimestep;
using ttml::metal::ops::relay_sdpa_bw::RelaySchedule;
using ttml::metal::ops::relay_sdpa_bw::RelayScheduleMode;

constexpr uint32_t kMaxCores = 140U;

TEST(RelayScheduleTest, NeighborRoutingChoosesShorterDirectedPath) {
    using ttml::metal::ops::relay_sdpa_bw::relay_neighbor_noc;
    // A non-square torus distinguishes x and y when a folded ring crosses a row turn.
    constexpr int32_t width = 17, height = 12;
    for (int32_t dx = 1 - width; dx < width; ++dx) {
        for (int32_t dy = 1 - height; dy < height; ++dy) {
            const int32_t forward = (width + dx) % width + (height + dy) % height;
            const int32_t reverse = (width - dx) % width + (height - dy) % height;
            EXPECT_EQ(relay_neighbor_noc(dx, dy, width, height), forward <= reverse ? 0U : 1U)
                << "dx=" << dx << ", dy=" << dy;
        }
    }
}

TEST(RelayScheduleTest, CausalVisitsEveryPairOnceWithSwitchesAndNeighbors) {
    for (uint32_t C = 2U; C <= kMaxCores; ++C) {
        const RelaySchedule s(C, RelayScheduleMode::Causal);
        std::vector<uint32_t> visits(s.M() * s.M(), 0U);
        std::vector<uint32_t> changes(C + 1U, 0U), revisits(C + 1U, 0U);
        for (uint32_t c = 1U; c <= C; ++c) {
            const uint32_t k = s.snake_index_of(c);
            ASSERT_EQ(s.snake_core_at(k), c);
            ASSERT_EQ(s.prev_neighbor(c), k > 0U ? s.snake_core_at(k - 1U) : kNoCore);
            ASSERT_EQ(s.next_neighbor(c), k + 1U < C ? s.snake_core_at(k + 1U) : kNoCore);
            ASSERT_EQ(s.pair(c, s.last_step()).j, s.pair(c, 0U).j);
        }
        for (uint32_t t = 0U; t <= s.T(); ++t) {
            std::set<uint32_t> rows;
            for (uint32_t c = 1U; c <= C; ++c) {
                const auto [i, j] = s.pair(c, t);
                ASSERT_TRUE(j >= 1U && j <= i && i <= s.T());
                ASSERT_EQ(s.owner(j), c);
                ASSERT_EQ(s.column_at(i, t), j);
                rows.insert(i);
                ++visits[i * s.M() + j];
                changes[c] += s.changes_column(c, t) ? 1U : 0U;
                revisits[c] += s.revisits_column(c, t) ? 1U : 0U;
                const uint32_t prev = s.prev_consumer(i, t);
                ASSERT_EQ(s.producer(c, t), prev == kNoCore ? c : prev);
                if (s.is_later_streak_start(i, t)) {
                    const uint32_t tp = s.prev_active(i, t);
                    ASSERT_TRUE(tp != kNoTimestep && tp + 1U < t && s.is_active(i, tp) && !s.is_active(i, t - 1U));
                    ASSERT_EQ(s.endpoint_threshold(i, t), tp + 1U);
                    ASSERT_TRUE(s.spill_endpoint(i, t) == 1U || s.spill_endpoint(i, t) == 2U);
                }
                if (const uint32_t next = s.next_consumer(i, t); next != kNoCore && next != c) {
                    ASSERT_EQ(
                        std::abs(static_cast<int>(s.snake_index_of(next)) - static_cast<int>(s.snake_index_of(c))), 1);
                    ASSERT_TRUE(next == s.prev_neighbor(c) || next == s.next_neighbor(c));
                } else if (next == kNoCore && s.has_later_active(i, t)) {
                    ASSERT_LE(c, 2U);
                }
            }
            ASSERT_EQ(rows.size(), C);
        }
        for (uint32_t c = 1U; c <= C; ++c) {
            EXPECT_EQ(changes[c], 2U);
            EXPECT_EQ(revisits[c], 1U);
        }
        for (uint32_t i = 1U; i <= s.T(); ++i) {
            for (uint32_t j = 1U; j <= i; ++j) {
                ASSERT_EQ(visits[i * s.M() + j], 1U);
            }
        }
    }
}

TEST(RelayScheduleTest, FullVisitsEveryPairOnceOnFoldedRing) {
    for (uint32_t C = 3U; C <= kMaxCores; ++C) {
        const RelaySchedule s(C, RelayScheduleMode::Full);
        ASSERT_EQ(s.T(), C);
        ASSERT_EQ(s.last_step(), C - 1U);
        std::vector<uint32_t> visits((C + 1U) * (C + 1U), 0U);
        for (uint32_t c = 1U; c <= C; ++c) {
            const uint32_t k = s.snake_index_of(c);
            ASSERT_LT(k, C);
            ASSERT_EQ(s.snake_core_at(k), c);
            ASSERT_EQ(s.prev_neighbor(c), c == 1U ? C : c - 1U);
            ASSERT_EQ(s.next_neighbor(c), c == C ? 1U : c + 1U);
            const uint32_t next_k = s.snake_index_of(s.next_neighbor(c));
            const int distance = std::abs(static_cast<int>(next_k) - static_cast<int>(k));
            ASSERT_TRUE(distance == 1 || distance == 2);
        }
        for (uint32_t t = 0U; t <= s.last_step(); ++t) {
            std::set<uint32_t> rows;
            for (uint32_t c = 1U; c <= C; ++c) {
                const auto [i, j] = s.pair(c, t);
                ASSERT_TRUE(j == c && i >= 1U && i <= C && !s.is_later_streak_start(i, t));
                ASSERT_EQ(s.column_at(i, t), j);
                ASSERT_FALSE(s.is_masked_diagonal({i, j}));
                ASSERT_EQ(s.producer(c, t), t == 0U ? c : s.prev_neighbor(c));
                ASSERT_EQ(s.next_consumer(i, t), t == s.last_step() ? kNoCore : s.next_neighbor(c));
                rows.insert(i);
                ++visits[i * (C + 1U) + j];
            }
            ASSERT_EQ(rows.size(), C);
        }
        for (uint32_t i = 1U; i <= C; ++i) {
            for (uint32_t j = 1U; j <= C; ++j) {
                ASSERT_EQ(visits[i * (C + 1U) + j], 1U);
            }
        }
    }
}

TEST(RelayScheduleTest, SerpentineLayoutAndPartialRowRegionAreExact) {
    namespace device = ttml::metal::ops::relay_sdpa_bw::device;
    // Exercise 1D, rectangular, odd-width, and multi-row serpentine plans across Blackhole-like grids.
    const std::vector<device::RelayPlan> plans = {
        {.block_tiles = 1U, .cores = 3U, .head_dim_tiles = 2U, .group_width = 3U, .group_height = 1U, .groups_across = 4U, .capacity = 40U},
        {.block_tiles = 1U, .cores = 6U, .head_dim_tiles = 2U, .group_width = 3U, .group_height = 2U, .groups_across = 4U, .capacity = 20U},
        {.block_tiles = 4U, .cores = 8U, .head_dim_tiles = 4U, .group_width = 4U, .group_height = 2U, .groups_across = 3U, .capacity = 15U},
        {.block_tiles = 4U, .cores = 16U, .head_dim_tiles = 4U, .group_width = 4U, .group_height = 4U, .groups_across = 3U, .capacity = 6U},
    };
    for (const auto& plan : plans) {
        const RelaySchedule sched(plan.cores);
        // Check a partial-row group count (groups_across + 1) when it fits so the region is L-shaped (non-rectangular).
        const uint32_t active_groups = std::min(plan.capacity, plan.groups_across + 1U);
        const auto region = device::relay_plan_region(plan, active_groups);
        EXPECT_EQ(region.num_cores(), static_cast<size_t>(active_groups) * plan.cores);

        std::set<std::pair<size_t, size_t>> seen_all;
        for (uint32_t g = 0U; g < active_groups; ++g) {
            const auto range = device::relay_group_range(plan, g);
            ASSERT_EQ(range.size(), static_cast<size_t>(plan.cores));
            std::set<std::pair<size_t, size_t>> seen_in_group;
            for (uint32_t k = 0U; k < plan.cores; ++k) {
                const uint32_t c = sched.snake_core_at(k);
                const auto coord = device::relay_core_of(plan, g, c);
                ASSERT_TRUE(range.contains(coord));
                ASSERT_TRUE(region.contains(coord));
                ASSERT_TRUE(seen_in_group.insert({coord.x, coord.y}).second);
                ASSERT_TRUE(seen_all.insert({coord.x, coord.y}).second);
                if (k > 0U) {
                    const auto prev = device::relay_core_of(plan, g, sched.snake_core_at(k - 1U));
                    const int dx = std::abs(static_cast<int>(coord.x) - static_cast<int>(prev.x));
                    const int dy = std::abs(static_cast<int>(coord.y) - static_cast<int>(prev.y));
                    ASSERT_EQ(dx + dy, 1);
                }
            }
            ASSERT_EQ(seen_in_group.size(), static_cast<size_t>(plan.cores));
        }
        // On a partial second row, the skipped group slot next to it must not be in the region.
        if (active_groups < plan.capacity && active_groups % plan.groups_across != 0U) {
            const auto gap_origin = device::relay_group_range(plan, active_groups).start_coord;
            EXPECT_FALSE(region.contains(gap_origin));
        }
    }
}

TEST(RelayScheduleTest, FullRingIsOneHopOnEvenRectanglesAndFoldedOtherwise) {
    namespace device = ttml::metal::ops::relay_sdpa_bw::device;
    const std::vector<std::pair<uint32_t, uint32_t>> shapes = {
        {4U, 2U}, {4U, 8U}, {11U, 10U}, {12U, 10U}, {2U, 5U}, {3U, 3U}, {6U, 1U}, {1U, 4U}};
    for (const auto& [w, h] : shapes) {
        const uint32_t C = w * h;
        const device::RelayPlan plan{
            .block_tiles = 4U,
            .cores = C,
            .head_dim_tiles = 4U,
            .group_width = w,
            .group_height = h,
            .groups_across = 2U,
            .capacity = 2U,
            .mask_type = ttml::metal::AttentionMaskType::None};
        const RelaySchedule sched(C, RelayScheduleMode::Full);
        const int max_hop = w >= 2U && h >= 2U && C % 2U == 0U ? 1 : 2;
        for (uint32_t g = 0U; g < plan.capacity; ++g) {
            const auto range = device::relay_group_range(plan, g);
            std::set<std::pair<size_t, size_t>> seen;
            for (uint32_t c = 1U; c <= C; ++c) {
                const auto coord = device::relay_core_of(plan, g, c);
                const auto next = device::relay_core_of(plan, g, sched.next_neighbor(c));
                ASSERT_TRUE(range.contains(coord));
                ASSERT_TRUE(seen.insert({coord.x, coord.y}).second);
                const int hop = std::abs(static_cast<int>(coord.x) - static_cast<int>(next.x)) +
                                std::abs(static_cast<int>(coord.y) - static_cast<int>(next.y));
                ASSERT_GE(hop, 1) << w << "x" << h << " core " << c;
                ASSERT_LE(hop, max_hop) << w << "x" << h << " core " << c;
            }
        }
    }
}

TEST(RelayScheduleTest, SplitStatisticCoversSpecialsBorrowsAndPrecision) {
    using ttml::metal::ops::relay_sdpa_bw::split_statistic;
    const auto bf16_to_double = [](uint16_t h) {
        return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(h) << 16));
    };

    // ±0, subnormals (e = 0), and tiny normals (e = 1..7) pass through to hi with lo = 0.
    for (uint32_t bits :
         {0x00000000U, 0x80000000U, 0x00000001U, 0x807FFFFFU, 0x00800000U, 0x03FFFFFFU, 0x83ABCDEFU}) {
        uint16_t hi = 1U, lo = 1U;
        split_statistic(bits, hi, lo);
        EXPECT_EQ(hi, static_cast<uint16_t>(bits >> 16));
        EXPECT_EQ(lo, 0U);
    }

    // ±inf preserved; quiet, signaling, and low-16-bit-payload NaNs map to canonical qNaN 0x7FC0.
    for (uint32_t inf_bits : {0x7F800000U, 0xFF800000U}) {
        uint16_t hi = 0U, lo = 1U;
        split_statistic(inf_bits, hi, lo);
        EXPECT_EQ(hi, static_cast<uint16_t>(inf_bits >> 16));
        EXPECT_EQ(lo, 0U);
    }
    for (uint32_t nan_bits : {0x7FC00000U, 0xFFC00000U, 0x7F800001U, 0xFF800001U, 0x7FBFFFFFU}) {
        uint16_t hi = 0U, lo = 1U;
        split_statistic(nan_bits, hi, lo);
        EXPECT_EQ(hi, uint16_t{0x7FC0U});
        EXPECT_EQ(lo, 0U);
    }

    // Normal range 8 <= e <= 254: test m_hi == 0 borrow, m_hi != 0 borrow, and lo rounding carry across bit 23.
    constexpr std::array<uint32_t, 8> kMantissas = {
        0x000000U, 0x000001U, 0x00FFFFU, 0x010000U, 0x01FFFFU, 0x408123U, 0x7F0000U, 0x7FFFFFU};
    for (uint32_t e : {8U, 9U, 100U, 127U, 130U, 200U, 254U}) {
        for (uint32_t sign : {0U, 0x80000000U}) {
            for (uint32_t mant : kMantissas) {
                const uint32_t bits = sign | (e << 23) | mant;
                uint16_t hi = 0U, lo = 0U;
                split_statistic(bits, hi, lo);
                const double x = static_cast<double>(std::bit_cast<float>(bits));
                const double reconstructed = bf16_to_double(hi) + bf16_to_double(lo);
                ASSERT_TRUE(std::isfinite(reconstructed));
                EXPECT_LE(std::abs(reconstructed - x), std::ldexp(std::abs(x), -15)) << "bits=" << std::hex << bits;
            }
        }
    }
}

}  // namespace
