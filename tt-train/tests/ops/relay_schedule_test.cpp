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
using ttml::metal::ops::relay_sdpa_bw::LinearPipelineSchedule;
using ttml::metal::ops::relay_sdpa_bw::relay_causal_diag_row_tiles;
using ttml::metal::ops::relay_sdpa_bw::relay_dram_bytes;
using ttml::metal::ops::relay_sdpa_bw::RelayHeadPlan;
using ttml::metal::ops::relay_sdpa_bw::RelayPassKind;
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
            const uint32_t sw = s.first_column_switch(c);
            ASSERT_TRUE(sw >= 1U && sw <= s.last_step());
            for (uint32_t t = 0U; t < sw; ++t) {
                ASSERT_EQ(s.pair(c, t).j, s.pair(c, 0U).j);
            }
            ASSERT_EQ(s.pair(c, sw).j, s.M() - s.pair(c, 0U).j);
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
        ASSERT_EQ(s.T(), C);
        ASSERT_EQ(s.last_step(), C - 1U);
        std::vector<uint32_t> visits((C + 1U) * (C + 1U), 0U);
        for (uint32_t c = 1U; c <= C; ++c) {
            ASSERT_EQ(s.first_column_switch(c), s.last_step() + 1U);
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
    // Exercise single-row, row-wrapping, and multi-row serpentine plans across Blackhole-like grids.
    const std::vector<device::RelayPlan> plans = {
        {.block_tiles = 1U, .cores = 3U, .head_dim_tiles = 2U, .seq_blocks = 6U, .grid_width = 12U, .capacity = 40U},
        {.block_tiles = 1U, .cores = 6U, .head_dim_tiles = 2U, .seq_blocks = 12U, .grid_width = 12U, .capacity = 20U},
        {.block_tiles = 4U, .cores = 8U, .head_dim_tiles = 4U, .seq_blocks = 16U, .grid_width = 12U, .capacity = 15U},
        {.block_tiles = 4U, .cores = 16U, .head_dim_tiles = 4U, .seq_blocks = 32U, .grid_width = 12U, .capacity = 7U},
    };
    for (const auto& plan : plans) {
        const RelaySchedule sched(plan.cores);
        // Pick an active group count that lands mid-row past the first row so the region is non-rectangular.
        const uint32_t active_groups = std::min(plan.capacity, plan.grid_width / plan.cores + 1U);
        const auto region = device::relay_plan_region(plan, active_groups);
        EXPECT_EQ(region.num_cores(), static_cast<size_t>(active_groups) * plan.cores);

        std::set<std::pair<size_t, size_t>> seen_all;
        for (uint32_t g = 0U; g < active_groups; ++g) {
            const auto ranges = device::relay_group_ranges(plan, g);
            ASSERT_LE(ranges.size(), ttml::metal::ops::relay_sdpa_bw::kGroupRects);
            const tt::tt_metal::CoreRangeSet group_set(ranges);
            ASSERT_EQ(group_set.num_cores(), static_cast<size_t>(plan.cores));
            std::set<std::pair<size_t, size_t>> seen_in_group;
            for (uint32_t k = 0U; k < plan.cores; ++k) {
                const uint32_t c = sched.snake_core_at(k);
                const auto coord = device::relay_core_of(plan, g, c);
                ASSERT_TRUE(group_set.contains(coord));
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
        // The first cell of the next (unscheduled) group must not be in the region.
        if (active_groups < plan.capacity) {
            EXPECT_FALSE(region.contains(device::relay_path_cell(plan, active_groups, 0U)));
        }
    }
}

TEST(RelayScheduleTest, FullRingFollowsFoldedSerpentinePath) {
    namespace device = ttml::metal::ops::relay_sdpa_bw::device;
    const std::vector<std::pair<uint32_t, uint32_t>> shapes = {
        {4U, 2U}, {4U, 8U}, {11U, 10U}, {12U, 10U}, {2U, 5U}, {3U, 3U}, {6U, 1U}, {1U, 4U}};
    for (const auto& [w, h] : shapes) {
        const uint32_t C = w * h;
        const device::RelayPlan plan{
            .block_tiles = 4U,
            .cores = C,
            .head_dim_tiles = 4U,
            .seq_blocks = C,
            .grid_origin = {0U, 0U},
            .grid_width = w,
            .capacity = 2U,
            .mask_type = ttml::metal::AttentionMaskType::None};
        const RelaySchedule sched(C, RelayScheduleMode::Full);
        for (uint32_t g = 0U; g < plan.capacity; ++g) {
            for (uint32_t k = 0U; k < C; ++k) {
                const auto coord = device::relay_core_of(plan, g, sched.snake_core_at(k));
                const uint32_t cell = g * C + k;
                const uint32_t row = cell / w;
                const uint32_t along = cell % w;
                EXPECT_EQ(coord.x, plan.grid_origin.x + (row % 2U == 0U ? along : w - 1U - along));
                EXPECT_EQ(coord.y, plan.grid_origin.y + row);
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

    // 29 live tile rows in eight blocks: neither the padded tail nor subsequent GQA heads transfer extra KV.
    const auto rows = relay_causal_diag_row_tiles(4U, 0U, 8U, false, 4U, 29U);
    const uint64_t row_bytes = 128ULL * (rows.loads * 24576ULL + (rows.dq_reads + rows.dq_writes) * 16384ULL);
    const uint64_t resident_kv_bytes = 96ULL * 29U * 4U * (2U * 2048U + 2U * 4096U);
    const uint64_t causal_dual =
        relay_dram_bytes(4U, 29U, 4U, 4U, 128U, 96U, RelayScheduleMode::Causal, /*dual_column=*/true);
    const uint64_t causal_single =
        relay_dram_bytes(4U, 29U, 4U, 4U, 128U, 96U, RelayScheduleMode::Causal, /*dual_column=*/false);
    EXPECT_EQ(causal_dual, row_bytes + resident_kv_bytes);
    EXPECT_LT(causal_dual, causal_single);

    // Narrow multi-pass causal (4k, C=3) moves far more DRAM bytes than single-pass (C=13).
    const uint64_t mp_narrow =
        relay_dram_bytes(3U, 128U, 4U, 5U, 32U, 24U, RelayScheduleMode::Causal, /*dual_column=*/false);
    const uint64_t sp_wide =
        relay_dram_bytes(13U, 128U, 4U, 5U, 32U, 24U, RelayScheduleMode::Causal, /*dual_column=*/false);
    EXPECT_GT(mp_narrow, 2U * sp_wide);
}

}  // namespace
