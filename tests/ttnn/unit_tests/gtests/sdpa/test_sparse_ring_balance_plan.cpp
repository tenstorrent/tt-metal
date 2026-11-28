// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-side checks of the SparseRingSDPA head-group planner (sparse_ring_balance_plan.hpp): each group's first core
// plans its group from the page the balance core fills, so the page layout and the plan's limits are pinned here
// without a device.

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "ttnn/operations/transformer/sdpa/device/kernels/sparse_ring_balance_plan.hpp"

namespace {

using namespace sparse_balance;

struct Shape {
    uint32_t units, cores, q_blocks, passes, cap;
};

// 10 s and 15 s clips on a 110-core grid, a head ending on a core boundary, fewer units than cores.
const Shape kShapes[] = {{2100, 110, 150, 2, 24}, {3150, 110, 225, 3, 36}, {96, 8, 24, 1, 14}, {6, 8, 3, 1, 1}};

enum class Costs { Even, Ramp, Random };

struct Planned {
    std::vector<std::vector<uint32_t>> tables;  // per core: its entries
    uint32_t static_max = 0;                    // over the groups: the busiest core of the static split
    uint32_t planned_max = 0;
};

void plan(const Shape& s, Costs kind, uint32_t slack, Planned& out) {
    const StaticSplit split{s.units, s.cores, s.q_blocks};
    std::mt19937 rng(7);
    std::vector<uint32_t> costs(s.units);
    std::vector<bool> imported(s.units);
    for (uint32_t f = 0; f < s.units; ++f) {
        // Ramp: neighbouring units cost alike, as neighbouring Q rows under a real mask.
        costs[f] = kind == Costs::Even   ? 100
                   : kind == Costs::Ramp ? kUnitCost + (f % s.q_blocks) * (kMaxUnitCost - kUnitCost) / s.q_blocks
                                         : kUnitCost + rng() % (kMaxUnitCost - kUnitCost + 1);
        imported[f] = rng() % 4 == 0;
    }
    const uint32_t bins = split.max_bins();
    std::vector<uint32_t> load(bins), key(bins), bits((s.q_blocks + kTableWords + 31) / 32);
    std::vector<uint16_t> cost(s.q_blocks), unit(s.q_blocks), next(s.q_blocks), first(bins);
    std::vector<uint8_t> bin(s.q_blocks), lo(bins), hi(bins), count(bins);
    const HeadWork w{
        cost.data(),
        unit.data(),
        next.data(),
        bin.data(),
        first.data(),
        load.data(),
        key.data(),
        lo.data(),
        hi.data(),
        count.data()};

    out.tables.resize(s.cores);
    std::vector<uint32_t> seen(s.units, 0);
    const uint32_t kGuard = 0xDEADBEEFu;
    for (uint32_t i = 0; i < s.cores; ++i) {
        if (!split.leads_group(i)) {
            continue;
        }
        const uint32_t end = split.group_end(i);
        const uint32_t span = split.start(end - 1) + split.count(end - 1) - split.start(i);
        EXPECT_LE(span, group_words(split));
        std::vector<uint32_t> page(kTableWords + group_words(split) + 1, kGuard);
        uint32_t static_max = 0;
        for (uint32_t c = i; c < end; ++c) {
            uint32_t core_load = 0;
            for (uint32_t f = split.start(c); f < split.start(c) + split.count(c); ++f) {
                page[kTableWords + f - split.start(i)] = costs[f] | (imported[f] ? kImported : 0u);
                core_load += costs[f];
            }
            static_max = std::max(static_max, core_load);
        }
        EXPECT_EQ(plan_group_tables(split, i, s.passes, s.cap, slack, page.data(), w, bits.data()), end - i);
        EXPECT_EQ(page.back(), kGuard);

        uint32_t planned_max = 0;
        const uint32_t* table = page.data();
        for (uint32_t c = i; c < end; ++c) {
            const uint32_t n = table[0];
            EXPECT_LE(n, s.cap);
            EXPECT_GE(n, std::min(s.passes, split.count(c)));
            uint32_t core_load = 0;
            for (uint32_t k = 1; k <= n; ++k) {
                const uint32_t f = unit_of(table[k]);
                ASSERT_LT(f, s.units);
                EXPECT_EQ(is_imported(table[k]), imported[f]);
                EXPECT_TRUE(k == 1 || unit_of(table[k - 1]) < f) << "ascending";
                // The head's units stay in the group; a later head's units stay on the last core.
                const bool movable = f / s.q_blocks == split.first_head(i);
                EXPECT_TRUE(movable ? f >= split.start(i) : c == end - 1 && split.core_of(f) == c);
                ++seen[f];
                core_load += costs[f];
                out.tables[c].push_back(table[k]);
            }
            planned_max = std::max(planned_max, core_load);
            table = c == i ? page.data() + kTableWords : table + n + 1;
        }
        EXPECT_LE(planned_max, static_max);
        out.static_max = std::max(out.static_max, static_max);
        out.planned_max = std::max(out.planned_max, planned_max);
    }
    for (uint32_t f = 0; f < s.units; ++f) {
        EXPECT_EQ(seen[f], 1u) << "unit " << f;
    }
}

}  // namespace

TEST(SparseRingBalancePlan, EveryUnitOnceWithinLimits) {
    for (const Shape& s : kShapes) {
        for (const Costs kind : {Costs::Even, Costs::Ramp, Costs::Random}) {
            for (const uint32_t slack : {0u, 5u}) {
                SCOPED_TRACE(
                    testing::Message() << s.units << " units, costs " << static_cast<int>(kind) << ", slack " << slack);
                Planned p;
                plan(s, kind, slack, p);
            }
        }
    }
}

TEST(SparseRingBalancePlan, EvenCostsKeepTheStaticSplit) {
    for (const Shape& s : kShapes) {
        const StaticSplit split{s.units, s.cores, s.q_blocks};
        Planned p;
        plan(s, Costs::Even, 5, p);
        for (uint32_t c = 0; c < s.cores; ++c) {
            ASSERT_EQ(p.tables[c].size(), split.count(c));
            for (uint32_t k = 0; k < split.count(c); ++k) {
                EXPECT_EQ(unit_of(p.tables[c][k]), split.start(c) + k);
            }
        }
    }
}

TEST(SparseRingBalancePlan, UnevenCostsAreLevelled) {
    // A ramp over the head puts the heavy units on the group's last cores: the plan cuts the busiest core.
    Planned p;
    plan(kShapes[0], Costs::Ramp, 5, p);
    EXPECT_LT(p.planned_max * 3, p.static_max * 2);
}

TEST(SparseRingBalancePlan, ScratchFitsItsBudget) {
    static_assert(sizeof(GroupScratch<150, 9>) <= group_scratch_bytes(150, 9));
    static_assert(sizeof(GroupScratch<225, 9>) <= group_scratch_bytes(225, 9));
    static_assert(group_scratch_bytes(225, 9) <= kMaxGroupScratchBytes);
}
