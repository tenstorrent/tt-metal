// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host-only: solve_plan is a pure function of PlanInputs, so these run without a device.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/memory/tensor/tensor_types.hpp>

#include "ttnn/operations/normalization/groupnorm/device/groupnorm_planner.hpp"

namespace {

namespace planner = ttnn::operations::normalization::group_norm::planner;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::DataType;
using ttnn::operations::normalization::group_norm::PlanNotImplemented;

constexpr uint64_t KiB = 1024;
constexpr uint64_t MiB = 1024 * KiB;

// formats_of for an input of `in_dtype` with a bf16 ROW_MAJOR gamma / beta.
planner::Formats formats(DataType in_dtype) {
    const bool f32 = in_dtype == DataType::FLOAT32;
    planner::Formats f;
    f.in_dtype = in_dtype;
    f.aff_dtype = DataType::BFLOAT16;
    f.aff_tile = false;
    f.in_bfp8 = in_dtype == DataType::BFLOAT8_B;
    f.in_tile = tt::tt_metal::tile_size(in_dtype);
    if (f32) {
        f.in_elem = 4;
    } else {
        f.in_elem = f.in_bfp8 ? 0 : 2;
    }
    f.amap_dtype = DataType::BFLOAT16;
    f.amap_tile = planner::BF16_TILE_BYTES;
    f.aff_elem = 2;
    f.pilot_tile_stage = groupnorm_kernel_args::tile_stage_bytes(f.in_bfp8);
    f.aff_tile_stage = groupnorm_kernel_args::tile_stage_bytes(false);
    return f;
}

// SDXL's first VAE decoder group_norm: (1, 1, 64 * 64, 320), 32 groups, DRAM interleaved TILE, with weight and bias.
planner::PlanInputs interleaved(uint64_t l1_budget, DataType in_dtype = DataType::BFLOAT16) {
    planner::PlanInputs in;
    in.N = 1;
    in.HW = 64 * 64;
    in.C = 320;
    in.G = 32;
    in.has_gamma = true;
    in.has_beta = true;
    in.fmt = formats(in_dtype);
    in.grid_x = 8;
    in.grid_y = 8;
    in.l1_budget = l1_budget;
    return in;
}

// An L1 sharded input on an 8x8 grid: `bw` x `bh` cores from (0, 0), each holding a shard_h x shard_w shard.
planner::PlanInputs sharded(
    uint32_t N,
    uint32_t HW,
    uint32_t C,
    uint32_t G,
    bool height,
    uint32_t shard_h,
    uint32_t shard_w,
    uint32_t bw,
    uint32_t bh,
    uint64_t l1_budget) {
    planner::PlanInputs in;
    in.N = N;
    in.HW = HW;
    in.C = C;
    in.G = G;
    in.has_gamma = true;
    in.has_beta = true;
    in.fmt = formats(DataType::BFLOAT16);
    in.grid_x = 8;
    in.grid_y = 8;
    in.l1_budget = l1_budget;
    in.sharded = true;
    in.height_sharded = height;
    in.shard_in_l1 = true;
    in.shard_h = shard_h;
    in.shard_w = shard_w;
    in.shard_bw = bw;
    in.shard_bh = bh;
    in.shard_num_cores = bw * bh;
    return in;
}

struct Shape {
    std::string name;
    planner::PlanInputs in;
};

// One case per layout or geometry branch the planner solves differently; each plans at 1.5 MiB.
std::vector<Shape> shapes() {
    std::vector<Shape> out;
    out.push_back({"tile_interleaved", interleaved(0)});
    {
        planner::PlanInputs in = interleaved(0);
        in.N = 2;  // U = N * gx, so two images take the U >= P split sooner
        out.push_back({"tile_interleaved_n2", in});
    }
    {
        planner::PlanInputs in = interleaved(0);
        in.is_rm = true;
        out.push_back({"rm_interleaved", in});
    }
    out.push_back({"tile_interleaved_f32", interleaved(0, DataType::FLOAT32)});
    {
        // A wide slice (G = 2: one 55-tile span), the shape that needs the single-chunk input stream.
        planner::PlanInputs in = interleaved(0);
        in.C = 1760;
        in.G = 2;
        out.push_back({"tile_interleaved_wide", in});
    }
    // 4096 rows over 32 cores, 128 rows (4 tile rows) each, all 320 channels.
    out.push_back({"tile_height_sharded", sharded(1, 4096, 320, 32, true, 128, 320, 8, 4, 0)});
    // 256 channels over 8 shard columns of 32, 4096 rows over 8 shard rows of 512.
    out.push_back({"tile_block_sharded", sharded(1, 4096, 256, 32, false, 512, 32, 8, 8, 0)});
    {
        planner::PlanInputs in = sharded(1, 4096, 320, 32, true, 128, 320, 8, 4, 0);
        in.is_rm = true;
        out.push_back({"rm_height_sharded", in});
    }
    // Two 1024-row images over 16 cores of 128 rows: each core holds one image segment.
    out.push_back({"tile_height_sharded_n2", sharded(2, 1024, 320, 32, true, 128, 320, 8, 2, 0)});
    // bfloat8_b input: the pilot's 3-row tile stage (with the exponent section) and 1088 B input / output tiles.
    out.push_back({"tile_interleaved_bfp8", interleaved(0, DataType::BFLOAT8_B)});
    // H*W % 32 != 0: three 1000-row images padded to 1024 rows over 8 cores of 384 rows, so images end mid-shard and
    // each image's last tile row is flagged OP_PAD_END on the core that ends it (pad_hr = 8).
    out.push_back({"tile_height_sharded_padded", sharded(3, 1000, 64, 8, true, 384, 64, 8, 1, 0)});
    {
        // COL_MAJOR block grid, 4 wide and 8 tall: the 8 shard columns run down y and the 4 shard rows along x. Read
        // row major, the same grid holds 4 shard columns, half the channels, and is refused.
        planner::PlanInputs in = sharded(1, 4096, 256, 32, false, 1024, 32, 4, 8, 0);
        in.col_major = true;
        out.push_back({"tile_block_sharded_col_major", in});
    }
    {
        // COL_MAJOR height grid, 4 wide and 8 tall: consecutive shards run down a column.
        planner::PlanInputs in = sharded(1, 4096, 320, 32, true, 128, 320, 4, 8, 0);
        in.col_major = true;
        out.push_back({"tile_height_sharded_col_major", in});
    }
    // 48-channel groups over 32-channel shard columns (shard_w % Cg != 0): groups straddle shard columns, so a
    // statistic unit spans the whole shard row (split_cols false, cl_cols = gx = 6).
    out.push_back({"tile_block_sharded_groups_span_columns", sharded(1, 4096, 192, 4, false, 512, 32, 6, 8, 0)});
    // 4000 rows over 32 shards of 128: the last shard holds 32 rows.
    out.push_back({"tile_height_sharded_partial", sharded(1, 4000, 320, 32, true, 128, 320, 8, 4, 0)});
    {
        // Two 96-row images over 3 shards of 80 rows: the last shard holds 32 rows, and the middle one stages the
        // tile rows that the image boundary and its 80-row end split.
        planner::PlanInputs in = sharded(2, 96, 64, 8, true, 80, 64, 3, 1, 0);
        in.is_rm = true;
        out.push_back({"rm_height_sharded_partial", in});
    }
    return out;
}

planner::PlanInputs with_budget(planner::PlanInputs in, uint64_t budget) {
    in.l1_budget = budget;
    return in;
}

// The smallest budget that plans, by bisection between a refused `lo` and a planned `hi`. Feasibility is monotone in
// the budget: every footprint test is `footprint <= budget`.
uint64_t min_feasible_budget(const planner::PlanInputs& in, uint64_t lo, uint64_t hi) {
    EXPECT_FALSE(planner::try_solve_plan(with_budget(in, lo)).has_value());
    EXPECT_TRUE(planner::try_solve_plan(with_budget(in, hi)).has_value());
    while (hi - lo > 1) {
        const uint64_t mid = lo + ((hi - lo) / 2);
        if (planner::try_solve_plan(with_budget(in, mid)).has_value()) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

// Invariants every plan and its work list hold: the footprint fits, every row of every statistic unit is owned by
// exactly one core, and used_cores is exactly the set of cores with work.
void check_plan(const planner::PlanInputs& in, const planner::Plan& plan) {
    EXPECT_LE(plan.footprint, plan.l1_budget);
    EXPECT_LE(plan.l1_budget, in.l1_budget);
    EXPECT_LE(plan.K_alloc, plan.B_max);
    EXPECT_EQ(plan.stream, plan.K_alloc < plan.B_max);
    EXPECT_LE(plan.G_core, planner::MAX_GROUP_LANES);
    EXPECT_EQ(plan.Cg, in.C / in.G);
    EXPECT_EQ(plan.pad_hr, (plan.sharded && !plan.is_rm) ? in.HW % 32 : 0u);

    const std::vector<planner::CoreWork> work = planner::distribute_work(plan, in);
    ASSERT_FALSE(work.empty());
    std::set<std::pair<size_t, size_t>> cores;
    for (const auto& w : work) {
        EXPECT_TRUE(cores.insert({w.core.x, w.core.y}).second) << "core " << w.core.str() << " listed twice";
        EXPECT_LT(w.unit_start, plan.U);
    }
    std::set<std::pair<size_t, size_t>> used;
    const tt::tt_metal::CoreRangeSet used_set = planner::used_cores(plan, in, work.size());
    for (const auto& range : used_set.ranges()) {
        for (const CoreCoord& c : range) {
            used.insert({c.x, c.y});
        }
    }
    EXPECT_EQ(cores, used);

    if (!plan.sharded) {
        // Interleaved: count every (unit, tile row) the cores claim.
        std::vector<std::vector<uint32_t>> claimed(plan.U, std::vector<uint32_t>(plan.Ht, 0));
        for (const auto& w : work) {
            EXPECT_GE(w.num_blocks, 1u);
            for (uint32_t u = w.unit_start; u < w.unit_start + w.num_blocks; ++u) {
                ASSERT_LT(u, plan.U);
                for (uint32_t r = w.row_start; r < w.row_start + w.rows_core; ++r) {
                    ASSERT_LT(r, plan.Ht);
                    ++claimed[u][r];
                }
            }
            EXPECT_LE(w.rows_core, plan.rows_core_max);
        }
        for (uint32_t u = 0; u < plan.U; ++u) {
            for (uint32_t r = 0; r < plan.Ht; ++r) {
                EXPECT_EQ(claimed[u][r], 1u) << "unit " << u << " tile row " << r;
            }
        }
    } else {
        // Sharded: the shard grid, one core per shard, listed shard row by shard row (gx cores each). Shard row y
        // holds rows [y * shard_h, y * shard_h + vrows) of the N images' shard rows (a TILE image keeps its pad rows,
        // ceil(HW / 32) * 32), so vrows is shard_h except on a partial last shard row. Each core's ops cover exactly
        // its vrows: whole tile rows of `tr` sticks (32 on TILE), plus on ROW_MAJOR the staged sticks of the tile rows
        // a segment fills only partly. TILE: each shard column's segments cover every image's tile rows once.
        namespace args = groupnorm_kernel_args;
        constexpr uint32_t TILE_DIM = 32;
        EXPECT_EQ(work.size(), static_cast<size_t>(in.shard_bw) * in.shard_bh);
        const uint64_t rows_per_image = plan.is_rm ? in.HW : ((in.HW + TILE_DIM - 1) / TILE_DIM) * TILE_DIM;
        const uint64_t NHW = in.N * rows_per_image;
        const uint64_t tr = plan.is_rm ? TILE_DIM * (std::lcm(in.shard_w, TILE_DIM) / in.shard_w) : TILE_DIM;
        std::map<uint32_t, uint32_t> rows_per_column;
        std::map<uint32_t, uint32_t> pad_ends_per_column;
        for (size_t i = 0; i < work.size(); ++i) {
            const auto& w = work[i];
            const uint64_t y = i / plan.gx;
            SCOPED_TRACE(y);
            ASSERT_LT(y * in.shard_h, NHW) << "shard row without rows";
            const uint64_t vrows = std::min<uint64_t>(in.shard_h, NHW - (y * in.shard_h));
            uint64_t whole_rows = 0;
            pad_ends_per_column.try_emplace(w.xs, 0);
            for (const uint32_t op : w.ops) {
                rows_per_column[w.xs] += op & args::OP_ROWS;
                if ((op & (args::OP_STAGED | args::OP_SKIP)) == 0) {
                    whole_rows += op & args::OP_ROWS;
                }
                if ((op & args::OP_PAD_END) != 0) {
                    ++pad_ends_per_column[w.xs];
                }
            }
            uint64_t staged_sticks = 0;
            for (const auto& st : w.staged) {
                staged_sticks += st[2];
            }
            EXPECT_EQ((whole_rows * tr) + staged_sticks, vrows);
            EXPECT_LE(w.rows_core, plan.rows_core_max);
            if (!plan.is_rm) {
                EXPECT_EQ(w.ops.size(), w.n_seg);  // one op word per image segment
                EXPECT_TRUE(w.staged.empty());
                EXPECT_EQ(w.rows_core, whole_rows);
            }
            // The core's first group lane and the lanes of its statistic unit.
            EXPECT_LT(w.l0, w.g_unit);
            EXPECT_LE(w.g_unit, plan.G_core);
            EXPECT_LE(w.n_seg, plan.NSEG);
            EXPECT_LE(w.n_img, plan.NU);
        }
        if (!plan.is_rm) {
            EXPECT_EQ(rows_per_column.size(), plan.gx);
            for (const auto& [xs, rows] : rows_per_column) {
                EXPECT_EQ(rows, plan.N * plan.Ht) << "shard column at channel " << xs;
            }
        }
        // Each image's last, partly padded tile row is flagged once per shard column.
        for (const auto& [xs, pad_ends] : pad_ends_per_column) {
            EXPECT_EQ(pad_ends, plan.pad_hr != 0 ? plan.N : 0u) << "shard column at channel " << xs;
        }
    }
}

TEST(GroupNormPlanner, EveryShapePlansAndHoldsItsInvariants) {
    for (const auto& s : shapes()) {
        SCOPED_TRACE(s.name);
        const planner::PlanInputs in = with_budget(s.in, 1536 * KiB);
        const auto plan = planner::try_solve_plan(in);
        ASSERT_TRUE(plan.has_value());
        EXPECT_EQ(plan->sharded, in.sharded);
        EXPECT_EQ(plan->is_rm, in.is_rm);
        check_plan(in, *plan);
    }
}

// Below the smallest feasible budget the shape is refused, at it the plan fits exactly the budget's bytes or fewer,
// and every budget above it (sampled) plans too, each holding the invariants.
TEST(GroupNormPlanner, RefusalStartsJustBelowTheSmallestFeasibleBudget) {
    for (const auto& s : shapes()) {
        SCOPED_TRACE(s.name);
        const uint64_t min_budget = min_feasible_budget(s.in, 0, 1536 * KiB);
        SCOPED_TRACE(min_budget);
        EXPECT_THROW(planner::solve_plan(with_budget(s.in, min_budget - 1)), PlanNotImplemented);
        for (uint64_t budget = min_budget; budget <= 1536 * KiB; budget += 8 * KiB + 1) {
            SCOPED_TRACE(budget);
            const planner::PlanInputs in = with_budget(s.in, budget);
            const auto plan = planner::try_solve_plan(in);
            ASSERT_TRUE(plan.has_value());
            check_plan(in, *plan);
        }
    }
}

// Ample L1 keeps the whole input resident; the smallest budget that plans streams it.
TEST(GroupNormPlanner, TightL1StreamsTheInput) {
    for (const auto& name : {"tile_interleaved", "rm_interleaved", "tile_interleaved_f32"}) {
        SCOPED_TRACE(name);
        planner::PlanInputs base;
        for (const auto& s : shapes()) {
            if (s.name == name) {
                base = s.in;
            }
        }
        const planner::Plan ample = planner::solve_plan(with_budget(base, 64 * MiB));
        EXPECT_FALSE(ample.stream);
        EXPECT_EQ(ample.K_alloc, ample.B_max);
        const planner::Plan tight = planner::solve_plan(with_budget(base, min_feasible_budget(base, 0, 64 * MiB)));
        EXPECT_TRUE(tight.stream);
        EXPECT_LT(tight.K_alloc, tight.B_max);
    }
}

TEST(GroupNormPlanner, AmpleL1KeepsTheFirstChoices) {
    const planner::Plan plan = planner::solve_plan(interleaved(64 * MiB));
    EXPECT_FALSE(plan.stream);
    EXPECT_EQ(plan.K_alloc, plan.B_max);
    EXPECT_EQ(plan.gather_rows, 2u);
    EXPECT_EQ(plan.in_depth, planner::D_IN);
    EXPECT_TRUE(plan.exact_moments);
    EXPECT_FALSE(plan.sfpu_shift);
    EXPECT_FALSE(plan.map_aliased);
}

TEST(GroupNormPlanner, Float32TakesTheSfpuShiftWhenItFits) {
    EXPECT_TRUE(planner::solve_plan(interleaved(64 * MiB, DataType::FLOAT32)).sfpu_shift);
}

// Where a plan sits on the fallback ladder solve_plan walks: (group map aliased, FPU shift for a Float32 input,
// single-chunk input stream, one gathered row). The tuple order must match solve_uncached's loop nesting (aliases,
// shifts, depths, gather choices, outermost first) for the lexicographic comparison to be the order it tries them.
std::tuple<int, int, int, int> ladder(const planner::PlanInputs& in, const planner::Plan& p) {
    const bool fpu = in.fmt.in_dtype == DataType::FLOAT32 && !p.sfpu_shift;
    return {p.map_aliased ? 1 : 0, fpu ? 1 : 0, p.in_depth == planner::D_IN_MIN ? 1 : 0, p.gather_rows == 1 ? 1 : 0};
}

// Each fallback is taken only once every choice before it stops fitting: walking the budget down from ample L1 to the
// smallest that plans, the ladder position never moves back.
TEST(GroupNormPlanner, FallbacksAreTakenInOrderAsL1Shrinks) {
    for (const auto& s : shapes()) {
        SCOPED_TRACE(s.name);
        const uint64_t min_budget = min_feasible_budget(s.in, 0, 64 * MiB);
        std::tuple<int, int, int, int> prev{0, 0, 0, 0};
        std::tuple<int, int, int, int> reached{0, 0, 0, 0};
        for (uint64_t budget = std::max(4 * MiB, min_budget);; budget -= std::min(budget - min_budget, 1 * KiB)) {
            SCOPED_TRACE(budget);
            const auto pos = ladder(s.in, planner::solve_plan(with_budget(s.in, budget)));
            EXPECT_GE(pos, prev);
            prev = pos;
            reached = {
                std::max(std::get<0>(reached), std::get<0>(pos)),
                std::max(std::get<1>(reached), std::get<1>(pos)),
                std::max(std::get<2>(reached), std::get<2>(pos)),
                std::max(std::get<3>(reached), std::get<3>(pos))};
            if (budget == min_budget) {
                break;
            }
        }
        if (s.name == "tile_interleaved") {
            EXPECT_EQ(std::get<2>(reached), 1) << "never fell back to the single-chunk input stream";
            EXPECT_EQ(std::get<3>(reached), 1) << "never fell back to one gathered row";
        }
        if (s.name == "tile_interleaved_f32") {
            EXPECT_EQ(std::get<1>(reached), 1) << "never fell back to the FPU shift";
        }
        if (s.name == "tile_height_sharded") {
            EXPECT_EQ(std::get<0>(reached), 1) << "never aliased the group map";
        }
    }
}

// A candidate with fewer chunks per core than the stream depth needs less L1 resident than streaming: the first
// choice (two gathered rows) must be kept at a budget only the resident plan fits.
TEST(GroupNormPlanner, ResidentFitKeepsTheFirstChoice) {
    planner::PlanInputs in = interleaved(70016);
    in.HW = 1024;
    in.C = 32;
    in.G = 1;
    in.has_gamma = false;
    in.has_beta = false;
    in.grid_y = 4;
    const planner::Plan plan = planner::solve_plan(in);
    EXPECT_EQ(plan.gather_rows, 2u);
    EXPECT_FALSE(plan.stream);
    check_plan(in, plan);
}

// An L1 interleaved output takes its per-bank bytes off the budget.
TEST(GroupNormPlanner, L1OutputReservesItsBankBytes) {
    planner::PlanInputs in = interleaved(1 * MiB);
    in.HW = 32;
    in.C = 2048;
    in.out_l1 = true;
    in.l1_num_banks = 64;
    in.l1_alignment = 16;
    // 64 tiles over 64 banks: one 2 KiB tile per bank.
    EXPECT_EQ(planner::solve_plan(in).l1_budget, (1 * MiB) - 2048);
}

// An output larger than the free window below the lowest live buffer cannot be allocated inside it, so the window
// stays the CBs' budget.
TEST(GroupNormPlanner, L1OutputLargerThanTheWindowLeavesTheBudget) {
    planner::PlanInputs in = interleaved(256 * KiB);
    in.HW = 65536;
    in.out_l1 = true;
    in.l1_num_banks = 64;  // 2048 x 10 tiles over 64 banks: 640 KiB per bank
    in.l1_alignment = 16;
    const planner::Plan plan = planner::solve_plan(in);
    EXPECT_EQ(plan.l1_budget, 256 * KiB);
    EXPECT_LE(plan.footprint, plan.l1_budget);
}

// The interleaved output of a ROW_MAJOR input is TILE, so it is reserved as tiles, not sticks. 32 sticks of 32 bf16
// would take 64 B on one bank; the one 2 KiB tile they pad to takes 2 KiB.
TEST(GroupNormPlanner, L1OutputOfARowMajorInputIsReservedAsTiles) {
    planner::PlanInputs in = interleaved(1 * MiB);
    in.HW = 32;
    in.C = 32;
    in.G = 1;
    in.is_rm = true;
    in.has_gamma = false;
    in.has_beta = false;
    in.out_l1 = true;
    in.l1_num_banks = 64;
    in.l1_alignment = 16;
    const planner::Plan plan = planner::solve_plan(in);
    EXPECT_EQ(plan.l1_budget, (1 * MiB) - 2048);
    check_plan(in, plan);
    // Ragged in both dims: 40 x 40 pads to 2 x 2 tiles, one per bank.
    in.HW = 40;
    in.C = 40;
    in.G = 5;
    EXPECT_EQ(planner::solve_plan(in).l1_budget, (1 * MiB) - 2048);
    // More tiles than banks: 64 x 4 tiles over 64 banks, 4 per bank.
    in.HW = 2048;
    in.C = 128;
    in.G = 4;
    EXPECT_EQ(planner::solve_plan(in).l1_budget, (1 * MiB) - (4 * 2048));
}

// Each core of the shard grid takes one shard, so a grid with fewer cores than shards is refused, not half planned.
TEST(GroupNormPlanner, MoreShardsThanCoresIsRefused) {
    // 32 height shards of 128 rows on 16 cores.
    EXPECT_THROW(planner::solve_plan(sharded(1, 4096, 320, 32, true, 128, 320, 8, 2, 1 * MiB)), PlanNotImplemented);
    // 256 channels as shard columns of 16 on 8 cores: half the channels.
    EXPECT_THROW(planner::solve_plan(sharded(1, 4096, 256, 32, false, 512, 16, 8, 8, 1 * MiB)), PlanNotImplemented);
}

// bfloat8_b is TILE interleaved only, and a sharded plan sizes its output shard from element bytes bfloat8_b does not
// have: a sharded bfloat8_b input is a broken input (fatal), not an L1 refusal, on a geometry that plans in bf16.
TEST(GroupNormPlanner, ShardedBfloat8bIsFatal) {
    const std::array<planner::PlanInputs, 2> geometries{
        sharded(1, 4096, 320, 32, true, 128, 320, 8, 4, 1536 * KiB),
        sharded(1, 4096, 256, 32, false, 512, 32, 8, 8, 1536 * KiB),
    };
    for (planner::PlanInputs in : geometries) {
        SCOPED_TRACE(in.height_sharded ? "height-sharded" : "block-sharded");
        EXPECT_TRUE(planner::try_solve_plan(in).has_value());
        in.fmt = formats(DataType::BFLOAT8_B);
        EXPECT_ANY_THROW(planner::solve_plan(in));
        EXPECT_ANY_THROW(planner::try_solve_plan(in)) << "a sharded bfloat8_b input must not read as an L1 refusal";
    }
}

// A streamed ROW_MAJOR shard tries smaller chunk heights before refusing: 8192-row shards stream at 64 KiB with a
// chunk below the 32-row target.
TEST(GroupNormPlanner, ShardedRowMajorStreamsWithASmallerChunk) {
    planner::PlanInputs in = sharded(1, 65536, 32, 1, true, 8192, 32, 8, 1, 64 * KiB);
    in.is_rm = true;
    in.in_place = true;
    in.has_gamma = false;
    in.has_beta = false;
    const planner::Plan plan = planner::solve_plan(in);
    EXPECT_TRUE(plan.stream);
    EXPECT_LT(plan.h, 32u);
    EXPECT_LE(plan.footprint, plan.l1_budget);
    check_plan(in, plan);
}

// Two 80-row ROW_MAJOR images in one 160-row shard: image 0 ends and image 1 starts inside tile row 2, so that row is
// staged twice (shard sticks 64..79 at position 0, 80..95 at position 16) and skipped once in the ring.
TEST(GroupNormPlanner, RaggedRowMajorShardStagesTheSplitTileRow) {
    namespace args = groupnorm_kernel_args;
    planner::PlanInputs in = sharded(2, 80, 32, 1, true, 160, 32, 1, 1, 1 * MiB);
    in.is_rm = true;
    in.has_gamma = false;
    in.has_beta = false;
    const planner::Plan plan = planner::solve_plan(in);
    EXPECT_EQ(plan.ring_pages, 6u);
    EXPECT_EQ(plan.stage_pages, 3u);
    check_plan(in, plan);
    const auto work = planner::distribute_work(plan, in);
    ASSERT_EQ(work.size(), 1u);
    const std::vector<uint32_t> ops{
        2u,
        1u | args::OP_STAGED | args::OP_SEG_END,
        1u | args::OP_STAGED,
        args::OP_SKIP,
        2u | args::OP_SEG_END,
    };
    EXPECT_EQ(work[0].ops, ops);
    const std::vector<std::array<uint32_t, 3>> staged{{64, 0, 16}, {80, 16, 16}};
    EXPECT_EQ(work[0].staged, staged);
    // Credits: the 4 full tile rows and the skipped one.
    EXPECT_EQ(work[0].rm_credit_pages, 5u);
    EXPECT_EQ(work[0].n_seg, 2u);
    // The ragged pieces stay resident, so one byte below their footprint (beside the 10 KiB output shard) refuses.
    const uint64_t out_shard = 160 * 32 * 2;
    EXPECT_NO_THROW(planner::solve_plan(with_budget(in, plan.footprint + out_shard)));
    EXPECT_THROW(planner::solve_plan(with_budget(in, plan.footprint + out_shard - 1)), PlanNotImplemented);
}

// The one image fills whole tile rows of a shard one row taller, so only the shard height rules streaming out: below
// the resident footprint the plan is refused, while the 1024-row shard streams.
TEST(GroupNormPlanner, ShardOfFractionalTileRowsIsNotStreamed) {
    auto rm_shard = [](uint32_t shard_h) {
        planner::PlanInputs in = sharded(1, 1024, 128, 8, true, shard_h, 128, 1, 1, 2 * MiB);
        in.is_rm = true;
        in.in_place = true;
        return in;
    };
    const planner::PlanInputs whole = rm_shard(1024);
    const planner::Plan resident = planner::solve_plan(whole);
    ASSERT_TRUE(resident.ops_path);
    EXPECT_FALSE(planner::solve_plan(with_budget(whole, resident.footprint / 2)).ops_path);

    const planner::PlanInputs ragged = rm_shard(1025);
    const planner::Plan ragged_resident = planner::solve_plan(ragged);
    ASSERT_TRUE(ragged_resident.ops_path);
    EXPECT_THROW(planner::solve_plan(with_budget(ragged, ragged_resident.footprint / 2)), PlanNotImplemented);
}

TEST(GroupNormPlanner, NoL1IsRefused) {
    EXPECT_THROW(planner::solve_plan(interleaved(0)), PlanNotImplemented);
    EXPECT_FALSE(planner::try_solve_plan(interleaved(0)).has_value());
}

TEST(GroupNormPlanner, BrokenInputsAreFatalNotRefused) {
    planner::PlanInputs zero_groups = interleaved(1 * MiB);
    zero_groups.G = 0;
    EXPECT_ANY_THROW(planner::solve_plan(zero_groups));
    planner::PlanInputs uneven = interleaved(1 * MiB);
    uneven.G = 30;  // 320 % 30 != 0
    EXPECT_ANY_THROW(planner::solve_plan(uneven));
    planner::PlanInputs no_grid = interleaved(1 * MiB);
    no_grid.grid_x = 0;
    EXPECT_ANY_THROW(planner::solve_plan(no_grid));
    planner::PlanInputs no_tile = interleaved(1 * MiB);
    no_tile.fmt.in_tile = 0;
    EXPECT_ANY_THROW(planner::solve_plan(no_tile));
    for (const auto& broken : {zero_groups, uneven}) {
        EXPECT_ANY_THROW(planner::try_solve_plan(broken)) << "a broken input must not read as an L1 refusal";
    }
    planner::PlanInputs sharded_uneven = sharded(1, 4096, 320, 30, true, 128, 320, 8, 4, 1 * MiB);
    EXPECT_ANY_THROW(planner::sharded_lanes_exceed(sharded_uneven));
}

// solve_plan's memo holds 64 plans and does not keep refusals, so solving 64 other inputs that plan evicts the first
// and the second solve recomputes it.
TEST(GroupNormPlanner, ARecomputedPlanEqualsTheMemoizedOne) {
    for (const auto& s : shapes()) {
        SCOPED_TRACE(s.name);
        const planner::PlanInputs in = with_budget(s.in, 1536 * KiB);
        const planner::Plan first = planner::solve_plan(in);
        for (uint64_t i = 1; i <= 64; ++i) {
            ASSERT_TRUE(planner::try_solve_plan(with_budget(s.in, (1536 * KiB) + i)).has_value());
        }
        EXPECT_TRUE(planner::solve_plan(in) == first);
    }
}

planner::Plan plan_with(uint64_t l1_budget, uint64_t footprint) {
    planner::Plan plan;
    plan.l1_budget = l1_budget;
    plan.footprint = footprint;
    return plan;
}

// The budget a trace capture plans with (planner::stable_budget). The store is keyed on the call signature and the
// device, so each test starts from an empty one.
class GroupNormStableBudget : public ::testing::Test {
protected:
    void SetUp() override { planner::reset_budget_store(); }
    void TearDown() override { planner::reset_budget_store(); }

    static void warm(uint64_t budget, uint64_t need, uint64_t device_id = 0) {
        planner::record_budget(interleaved(budget), device_id, plan_with(budget, need), false);
    }

    static planner::StableBudget in_capture(uint64_t live, uint64_t device_id = 0, uint32_t rank = 0) {
        return planner::stable_budget(interleaved(live), true, device_id, rank);
    }

    // The refusal text when no warmed budget can serve the capture, else empty.
    static std::string error_of(uint64_t live, uint32_t rank = 0) {
        const planner::StableBudget got = in_capture(live, 0, rank);
        return got.exhausted ? got.refusal : std::string();
    }
};

TEST_F(GroupNormStableBudget, OutsideCaptureIsTheLiveBudget) {
    warm(1000, 900);
    for (const uint64_t live : {0ull, 500ull, 900ull, 1000ull, 5000ull}) {
        const planner::StableBudget got = planner::stable_budget(interleaved(live), false, 0);
        EXPECT_EQ(got.budget, live);
        EXPECT_FALSE(got.warmed);
    }
}

// With nothing recorded the store has no budget to hold steady, so it hands back the live budget as exhausted: the
// caller must find that budget's program in the program cache, or refuse, rather than compile inside the capture.
TEST_F(GroupNormStableBudget, UnwarmedSignatureIsTheLiveBudgetExhausted) {
    EXPECT_EQ(in_capture(1).budget, 1u);
    const planner::StableBudget got = in_capture(12345);
    EXPECT_EQ(got.budget, 12345u);
    EXPECT_FALSE(got.warmed);
    EXPECT_TRUE(got.exhausted);
    EXPECT_NE(got.refusal.find("no warm-up of this call was recorded"), std::string::npos) << got.refusal;
}

TEST_F(GroupNormStableBudget, FitReturnsTheWarmedBudget) {
    warm(1000, 900);
    EXPECT_EQ(in_capture(1000).budget, 1000u);
    EXPECT_EQ(in_capture(950).budget, 1000u);
    EXPECT_EQ(in_capture(900).budget, 1000u);  // exactly the need still fits
    EXPECT_TRUE(in_capture(900).warmed);
}

TEST_F(GroupNormStableBudget, MoreFreeL1ReturnsTheWarmedBudgetNotADeeperPlan) {
    warm(1000, 900);
    EXPECT_EQ(in_capture(1001).budget, 1000u);
    EXPECT_EQ(in_capture(1u << 30).budget, 1000u);
}

TEST_F(GroupNormStableBudget, BelowTheNeedIsFatal) {
    warm(1000, 900);
    const std::string error = error_of(899);
    EXPECT_NE(error.find("free L1 in trace capture (899 B) is below the warmed plan's need (900 B)"), std::string::npos)
        << error;
    EXPECT_NE(error.find("warm up under the L1 occupancy the capture will see"), std::string::npos) << error;
}

TEST_F(GroupNormStableBudget, TwoWarmedPlansReturnTheLargestThatFits) {
    warm(1000, 900);
    warm(600, 500);
    EXPECT_EQ(in_capture(5000).budget, 1000u);
    EXPECT_EQ(in_capture(900).budget, 1000u);
    EXPECT_EQ(in_capture(899).budget, 600u);
    EXPECT_EQ(in_capture(500).budget, 600u);
    // Below the smaller need, the message names the smaller one.
    EXPECT_NE(error_of(499).find("(500 B)"), std::string::npos);
}

TEST_F(GroupNormStableBudget, RankWalksTheFittingBudgetsLargestFirst) {
    warm(1000, 900);
    warm(600, 500);
    EXPECT_EQ(in_capture(5000, 0, 0).budget, 1000u);
    EXPECT_EQ(in_capture(5000, 0, 1).budget, 600u);
    // Only 600 fits 899, so there is no second choice.
    EXPECT_EQ(in_capture(899, 0, 0).budget, 600u);
}

TEST_F(GroupNormStableBudget, NoStaleReuseOnceEveryFittingProgramIsGone) {
    // The caller found no fitting rank's program in the program cache (it was cleared): asking past the last rank
    // reports a refusal instead of handing back a budget whose program would have to compile inside the capture.
    warm(1000, 900);
    warm(600, 500);
    const std::string error = error_of(5000, /*rank=*/2);
    EXPECT_NE(
        error.find("free L1 in trace capture (5000 B) has no warmed plan whose program is in the program cache"),
        std::string::npos)
        << error;
}

TEST_F(GroupNormStableBudget, ExhaustedHandsBackTheLiveBudgetForTheCallerToTry) {
    // A refusal is not thrown: the caller plans against the live budget and refuses only if that program is not
    // cached either, so a capture that works without the store keeps working.
    warm(1000, 900);
    const planner::StableBudget below = in_capture(899);
    EXPECT_TRUE(below.exhausted);
    EXPECT_FALSE(below.warmed);
    EXPECT_EQ(below.budget, 899u);
    EXPECT_FALSE(below.refusal.empty());

    const planner::StableBudget past = in_capture(5000, 0, /*rank=*/1);
    EXPECT_TRUE(past.exhausted);
    EXPECT_FALSE(past.warmed);
    EXPECT_EQ(past.budget, 5000u);

    EXPECT_FALSE(in_capture(5000, 0, 0).exhausted);
}

TEST_F(GroupNormStableBudget, SameBudgetKeepsTheSmallerNeed) {
    // Variants that share a budget: the costlier one must not hide the one that fits, in either warm-up order.
    warm(1000, 700);
    warm(1000, 900);
    EXPECT_EQ(in_capture(800).budget, 1000u);
    EXPECT_TRUE(in_capture(800).warmed);
    EXPECT_NE(error_of(699).find("(700 B)"), std::string::npos);

    warm(600, 500);
    warm(600, 400);
    EXPECT_EQ(in_capture(450).budget, 600u);
}

TEST_F(GroupNormStableBudget, CaptureNeverRecords) {
    // Nothing warmed: a capture's own plan teaches the store nothing, so a later capture still gets the live budget.
    planner::record_budget(interleaved(1000), 0, plan_with(1000, 900), true);
    EXPECT_EQ(in_capture(10).budget, 10u);
    EXPECT_FALSE(in_capture(10).warmed);

    // Warmed at 1000: a capture at 600 must not make 600 a warmed budget.
    warm(1000, 900);
    planner::record_budget(interleaved(600), 0, plan_with(600, 500), true);
    EXPECT_NE(error_of(600).find("(900 B)"), std::string::npos);
}

TEST_F(GroupNormStableBudget, SignatureAndDeviceKeyTheStore) {
    warm(1000, 900);
    EXPECT_EQ(in_capture(100, /*device_id=*/1).budget, 100u);

    planner::PlanInputs other = interleaved(100);
    other.G = 16;
    EXPECT_EQ(planner::stable_budget(other, true, 0).budget, 100u);

    planner::PlanInputs same_signature = interleaved(950);  // the budget is not part of the signature
    EXPECT_EQ(planner::stable_budget(same_signature, true, 0).budget, 1000u);
}

TEST_F(GroupNormStableBudget, OutputPlacementDoesNotSplitTheSignature) {
    // A capture whose L1 output reroutes to DRAM still finds what the DRAM-output program recorded.
    planner::PlanInputs warmed = interleaved(1000);
    warmed.out_l1 = false;
    planner::record_budget(warmed, 0, plan_with(1000, 900), false);
    planner::PlanInputs requested = interleaved(1200);
    requested.out_l1 = true;
    requested.l1_num_banks = 64;
    requested.l1_alignment = 16;
    EXPECT_EQ(planner::stable_budget(requested, true, 0).budget, 1000u);
}

TEST_F(GroupNormStableBudget, KeepsTheEightMostRecentWarmBudgets) {
    for (uint64_t i = 0; i < 9; ++i) {
        warm(1000 + i, 900 + i);
    }
    // 1000 (need 900) was the oldest of nine and is gone, so 900 free fits none of what is left.
    EXPECT_NE(error_of(900).find("(901 B)"), std::string::npos);
    EXPECT_EQ(in_capture(901).budget, 1001u);
}

TEST_F(GroupNormStableBudget, RecompilingABudgetMakesItTheMostRecent) {
    for (uint64_t i = 0; i < 8; ++i) {
        warm(1000 + i, 900 + i);
    }
    warm(1000, 900);
    warm(1008, 908);
    // The ninth budget evicts 1001, the least recently compiled one.
    EXPECT_EQ(in_capture(900).budget, 1000u);
    EXPECT_EQ(in_capture(901).budget, 1000u);
}

TEST_F(GroupNormStableBudget, KeepsTheSixtyFourMostRecentlyCompiledSignatures) {
    auto signature = [](uint32_t i) {
        planner::PlanInputs in = interleaved(1000);
        in.N = 1 + i;
        return in;
    };
    for (uint32_t i = 0; i < 65; ++i) {
        planner::record_budget(signature(i), 0, plan_with(1000, 900), false);
    }
    // The first of 65 signatures was evicted; the second and the last are still held.
    EXPECT_TRUE(planner::stable_budget(signature(0), true, 0).exhausted);
    EXPECT_TRUE(planner::stable_budget(signature(1), true, 0).warmed);
    EXPECT_TRUE(planner::stable_budget(signature(64), true, 0).warmed);
    // Recording again moves a signature to the front, so the next eviction takes the oldest other one.
    planner::record_budget(signature(1), 0, plan_with(1000, 900), false);
    planner::record_budget(signature(65), 0, plan_with(1000, 900), false);
    EXPECT_TRUE(planner::stable_budget(signature(1), true, 0).warmed);
    EXPECT_TRUE(planner::stable_budget(signature(2), true, 0).exhausted);
}

// A caller's output_tensor is already inside the measured budget, so the solve does not take its bytes off again.
TEST(GroupNormPlanner, AnAllocatedOutputIsNotTakenOffTheBudget) {
    planner::PlanInputs in = interleaved(1 * MiB);
    in.HW = 32;
    in.C = 2048;
    in.out_l1 = true;
    in.l1_num_banks = 64;
    in.l1_alignment = 16;
    EXPECT_EQ(planner::solve_plan(in).l1_budget, (1 * MiB) - 2048);
    in.output_allocated = true;
    EXPECT_EQ(planner::solve_plan(in).l1_budget, 1 * MiB);

    planner::PlanInputs sh = sharded(1, 4096, 320, 32, true, 128, 320, 8, 4, 1 * MiB);
    const uint64_t with_output = planner::solve_plan(sh).l1_budget;
    sh.output_allocated = true;
    // One 128 x 320 bf16 shard per core is no longer reserved.
    EXPECT_EQ(planner::solve_plan(sh).l1_budget, with_output + (128 * 320 * 2));
}

TEST(GroupNormPlanner, PlanNeedIncludesTheOutputTheSolveTookOffTheBudget) {
    EXPECT_EQ(planner::plan_need(1000, plan_with(800, 500)), 700u);
    EXPECT_EQ(planner::plan_need(1000, plan_with(1000, 500)), 500u);
}

TEST(GroupNormPlanner, SolvedPlanNeedFitsItsBudget) {
    planner::PlanInputs in = interleaved(1536 * KiB);
    in.out_l1 = true;
    in.l1_num_banks = 64;
    in.l1_alignment = 16;
    const auto plan = planner::try_solve_plan(in);
    ASSERT_TRUE(plan.has_value());
    const uint64_t need = planner::plan_need(in.l1_budget, *plan);
    EXPECT_LE(need, in.l1_budget);
    EXPECT_GE(need, plan->footprint);
}

TEST(GroupNormPlanner, StatsExportAddsTwoInputTilesToFootprint) {
    for (const auto& [dtype, tile_bytes] : std::array<std::pair<DataType, uint32_t>, 2>{
             {{DataType::BFLOAT16, planner::BF16_TILE_BYTES}, {DataType::FLOAT32, planner::F32_TILE_BYTES}}}) {
        planner::PlanInputs base = interleaved(1 * MiB);
        base.fmt.in_dtype = dtype;
        base.fmt.in_tile = tile_bytes;
        base.fmt.in_elem = dtype == DataType::FLOAT32 ? 4 : 2;
        planner::PlanInputs with_stats = base;
        with_stats.stats = true;

        const planner::Plan p_base = planner::solve_plan(base);
        const planner::Plan p_stats = planner::solve_plan(with_stats);
        EXPECT_FALSE(p_base.stats);
        EXPECT_TRUE(p_stats.stats);
        EXPECT_EQ(p_stats.footprint, p_base.footprint + (2u * p_stats.NU * tile_bytes));

        // Exactly at the stats footprint fits; one byte short either falls back to a smaller plan or refuses.
        EXPECT_NO_THROW(planner::solve_plan(with_budget(with_stats, p_stats.footprint)));
        const auto tighter = planner::try_solve_plan(with_budget(with_stats, p_stats.footprint - 1));
        if (tighter.has_value()) {
            EXPECT_LT(tighter->footprint, p_stats.footprint);
        }
    }
}

TEST(GroupNormPlanner, ShardedWithStatsIsFatal) {
    planner::PlanInputs sh = sharded(1, 4096, 320, 32, true, 128, 320, 8, 4, 1 * MiB);
    sh.stats = true;
    EXPECT_ANY_THROW(planner::solve_plan(sh));
}

TEST_F(GroupNormStableBudget, StatsSplitsTheSignature) {
    planner::PlanInputs no_stats = interleaved(1000);
    planner::record_budget(no_stats, 0, plan_with(1000, 900), false);
    planner::PlanInputs with_stats = interleaved(1000);
    with_stats.stats = true;
    EXPECT_TRUE(planner::stable_budget(with_stats, true, 0).exhausted);
    planner::record_budget(with_stats, 0, plan_with(1000, 950), false);
    EXPECT_EQ(planner::stable_budget(with_stats, true, 0).budget, 1000u);
    EXPECT_TRUE(planner::stable_budget(with_stats, true, 0).warmed);
}

}  // namespace
