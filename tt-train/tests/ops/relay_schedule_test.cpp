// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "metal/ops/relay_sdpa_bw/device/relay_schedule.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <set>
#include <vector>

namespace {

using ttml::metal::ops::relay_sdpa_bw::kNoCore;
using ttml::metal::ops::relay_sdpa_bw::kNoTimestep;
using ttml::metal::ops::relay_sdpa_bw::RelaySchedule;

constexpr uint32_t kMaxCores = 140U;

TEST(RelayScheduleTest, CausalVisitsEveryPairOnceWithSwitchesAndNeighbors) {
    for (uint32_t C = 2U; C <= kMaxCores; ++C) {
        const RelaySchedule s(C);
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

}  // namespace
