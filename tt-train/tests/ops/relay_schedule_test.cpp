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
using ttml::metal::ops::relay_sdpa_bw::LinearPipelineSchedule;
using ttml::metal::ops::relay_sdpa_bw::relay_causal_diag_row_tiles;
using ttml::metal::ops::relay_sdpa_bw::relay_dram_bytes;
using ttml::metal::ops::relay_sdpa_bw::RelayHeadPlan;
using ttml::metal::ops::relay_sdpa_bw::RelayPassKind;
using ttml::metal::ops::relay_sdpa_bw::RelaySchedule;
using ttml::metal::ops::relay_sdpa_bw::RelayScheduleMode;

constexpr uint32_t kMaxCores = 140U;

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
            const uint32_t sw = s.first_column_switch(c);
            ASSERT_TRUE(sw >= 1U && sw <= s.last_step());
            ASSERT_NE(s.pair(c, sw).j, s.pair(c, 0U).j);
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
                    ASSERT_EQ(std::abs(static_cast<int>(s.snake_index_of(next)) - static_cast<int>(s.snake_index_of(c))), 1);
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
        std::vector<uint32_t> visits((C + 1U) * (C + 1U), 0U);
        for (uint32_t c = 1U; c <= C; ++c) {
            ASSERT_EQ(s.first_column_switch(c), s.last_step() + 1U);
            ASSERT_EQ(s.next_neighbor(s.prev_neighbor(c)), c);
            ASSERT_EQ(s.prev_neighbor(s.next_neighbor(c)), c);
        }
        for (uint32_t t = 0U; t <= s.last_step(); ++t) {
            std::set<uint32_t> rows;
            for (uint32_t c = 1U; c <= C; ++c) {
                const auto [i, j] = s.pair(c, t);
                ASSERT_TRUE(j == c && i >= 1U && i <= C && !s.is_later_streak_start(i, t));
                ASSERT_EQ(s.producer(c, t), t == 0U ? c : s.prev_neighbor(c));
                rows.insert(i);
                ++visits[i * (C + 1U) + j];
                if (const uint32_t next = s.next_consumer(i, t); next != kNoCore) {
                    ASSERT_EQ(next, s.next_neighbor(c));
                    const int d = std::abs(static_cast<int>(s.snake_index_of(next)) - static_cast<int>(s.snake_index_of(c)));
                    ASSERT_TRUE(d == 1 || d == 2);
                }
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

TEST(RelayScheduleTest, MultiPassHeadPlanVisitsEveryValidPairOnce) {
    for (const auto mode : {RelayScheduleMode::Causal, RelayScheduleMode::Full}) {
        const bool full = mode == RelayScheduleMode::Full;
        for (const uint32_t C : {2U, 3U, 4U, 6U, 8U}) {
            for (uint32_t N = 2U; N <= 3U * C + 3U; ++N) {
                if (full && N <= C && C < 3U) {
                    continue;
                }
                const RelayHeadPlan plan(C, N, mode);
                if (!plan.multi_pass()) {
                    continue;
                }
                std::vector<uint32_t> visits(N * N, 0U);
                for (uint32_t pi = 0U; pi < plan.num_passes(); ++pi) {
                    const auto pass = plan.pass(pi);
                    if (pass.kind == RelayPassKind::LinearFull) {
                        for (uint32_t sub = 0U; sub < pass.num_sub_strips; ++sub) {
                            const uint32_t rows = RelayHeadPlan::sub_strip_rows(pass, sub);
                            const uint32_t row_base = RelayHeadPlan::sub_strip_row_base(pass, sub);
                            const LinearPipelineSchedule ls(pass.sub_cores, rows);
                            for (uint32_t t = 0U; t <= ls.last_step(); ++t) {
                                for (uint32_t p = 1U; p <= pass.sub_cores; ++p) {
                                    const uint32_t gi = row_base + ls.row_at(p, t) - 1U;
                                    const uint32_t gj = plan.linear_column(pass, sub * pass.sub_cores + (p - 1U)) - 1U;
                                    if (gi < N && gj < N) {
                                        ASSERT_TRUE(full || gj <= gi);
                                        ++visits[gi * N + gj];
                                    }
                                }
                            }
                        }
                    } else if (pass.kind == RelayPassKind::SingleBlockDiag) {
                        ASSERT_LT(pass.row_base, N);
                        ASSERT_LT(pass.col_base, N);
                        ++visits[pass.row_base * N + pass.col_base];
                    } else {
                        const RelaySchedule ds(pass.active_cores, RelayScheduleMode::Causal);
                        for (uint32_t t = 0U; t <= ds.last_step(); ++t) {
                            for (uint32_t c = 1U; c <= pass.active_cores; ++c) {
                                const auto [i, j] = ds.pair(c, t);
                                const uint32_t gi = pass.row_base + i - 1U;
                                const uint32_t gj = pass.col_base + j - 1U;
                                if (gi < N && gj < N && gj <= gi) {
                                    ++visits[gi * N + gj];
                                }
                            }
                        }
                    }
                }
                for (uint32_t gi = 0U; gi < N; ++gi) {
                    for (uint32_t gj = 0U; gj < N; ++gj) {
                        const uint32_t expected = (full || gj <= gi) ? 1U : 0U;
                        ASSERT_EQ(visits[gi * N + gj], expected)
                            << "full=" << full << " C=" << C << " N=" << N << " gi=" << gi << " gj=" << gj;
                    }
                }
            }
        }
    }
}

TEST(RelayScheduleTest, DramBytesExactAndRooflineSensitive) {
    // Verify O(C) causal diagonal row-tile accounting matches full RelaySchedule simulation for C = 2..16.
    for (uint32_t C = 2U; C <= 16U; ++C) {
        const RelaySchedule sched(C, RelayScheduleMode::Causal);
        uint64_t bf_loads = 0U;
        uint64_t bf_dq_reads = 0U;
        for (uint32_t i = 1U; i <= 2U * C; ++i) {
            uint32_t streaks = 0U;
            bool prev = false;
            for (uint32_t t = 0U; t <= sched.last_step(); ++t) {
                const bool act = sched.is_active(i, t);
                if (act && !prev) {
                    ++streaks;
                }
                prev = act;
            }
            bf_loads += streaks;
            bf_dq_reads += streaks - 1U;
        }
        const auto fast = relay_causal_diag_row_tiles(C, 0U, 2U * C, /*row_seeded=*/false, 1U, 2U * C);
        EXPECT_EQ(fast.loads, bf_loads) << "C = " << C;
        EXPECT_EQ(fast.dq_reads, bf_dq_reads) << "C = " << C;
        EXPECT_EQ(fast.dq_writes, bf_loads) << "C = " << C;
    }

    // Single-pass full (B=2, H=8, Hk=2, S=1024, d=128, copies=2 -> 8 KV units): exact row + KV bytes.
    // Row: 16 * 32 * (24576 + 16384) = 20,971,520 B; KV: 8 * 32 * (16384 + 32768) = 12,582,912 B.
    const uint64_t full_sp = relay_dram_bytes(
        /*cores=*/8U,
        /*seq_tiles=*/32U,
        /*head_dim_tiles=*/4U,
        /*block_tiles=*/4U,
        /*query_heads=*/16U,
        /*kv_units=*/8U,
        RelayScheduleMode::Full,
        /*dual_column=*/false);
    EXPECT_EQ(full_sp, 20971520ULL + 12582912ULL);

    // Dual-column L1 residency strictly cuts single-pass causal DRAM bytes vs single-column fallback.
    const uint64_t causal_dual =
        relay_dram_bytes(4U, 32U, 4U, 4U, 128U, 96U, RelayScheduleMode::Causal, /*dual_column=*/true);
    const uint64_t causal_single =
        relay_dram_bytes(4U, 32U, 4U, 4U, 128U, 96U, RelayScheduleMode::Causal, /*dual_column=*/false);
    EXPECT_LT(causal_dual, causal_single);

    // Narrow multi-pass causal (4k, C=3) moves far more DRAM bytes than single-pass (C=13).
    const uint64_t mp_narrow =
        relay_dram_bytes(3U, 128U, 4U, 5U, 32U, 24U, RelayScheduleMode::Causal, /*dual_column=*/false);
    const uint64_t sp_wide =
        relay_dram_bytes(13U, 128U, 4U, 5U, 32U, 24U, RelayScheduleMode::Causal, /*dual_column=*/false);
    EXPECT_GT(mp_narrow, 2U * sp_wide);
}

}  // namespace
