// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host-only: solve_plan is a pure function of PlanInputs, so these run without a device.

#include <gtest/gtest.h>

#include <cstdint>

#include "ttnn/operations/normalization/groupnorm/device/groupnorm_planner.hpp"

namespace {

namespace planner = ttnn::operations::normalization::group_norm::planner;
using tt::tt_metal::DataType;
using ttnn::operations::normalization::group_norm::PlanNotImplemented;

planner::Formats formats(DataType in_dtype) {
    const bool f32 = in_dtype == DataType::FLOAT32;
    planner::Formats f;
    f.in_dtype = in_dtype;
    f.aff_dtype = DataType::BFLOAT16;
    f.aff_tile = false;
    f.in_tile = f32 ? planner::F32_TILE_BYTES : planner::BF16_TILE_BYTES;
    f.in_elem = f32 ? 4 : 2;
    f.amap_dtype = DataType::BFLOAT16;
    f.amap_tile = planner::BF16_TILE_BYTES;
    f.aff_elem = 2;
    f.pilot_tile_stage = groupnorm_kernel_args::tile_stage_bytes(false);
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

constexpr uint64_t KiB = 1024;
constexpr uint64_t MiB = 1024 * KiB;

TEST(GroupNormPlanner, InterleavedPlansFitTheirBudget) {
    int solved = 0;
    for (const uint64_t budget : {128 * KiB, 256 * KiB, 512 * KiB, 1 * MiB, 1536 * KiB}) {
        const auto plan = planner::try_solve_plan(interleaved(budget));
        if (!plan.has_value()) {
            continue;
        }
        ++solved;
        SCOPED_TRACE(budget);
        EXPECT_LE(plan->footprint, plan->l1_budget);
        EXPECT_LE(plan->K_alloc, plan->B_max);
        EXPECT_EQ(plan->stream, plan->K_alloc < plan->B_max);
        EXPECT_LE(plan->G_core, planner::MAX_GROUP_LANES);
        EXPECT_EQ(plan->Cg, 320u / 32u);
    }
    EXPECT_GT(solved, 0);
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

TEST(GroupNormPlanner, NoL1IsRefused) {
    EXPECT_THROW(planner::solve_plan(interleaved(0)), PlanNotImplemented);
    EXPECT_FALSE(planner::try_solve_plan(interleaved(0)).has_value());
}

TEST(GroupNormPlanner, EqualInputsGiveTheSamePlan) {
    const planner::Plan a = planner::solve_plan(interleaved(1 * MiB));
    const planner::Plan b = planner::solve_plan(interleaved(1 * MiB));
    EXPECT_EQ(a.gx, b.gx);
    EXPECT_EQ(a.h, b.h);
    EXPECT_EQ(a.K_alloc, b.K_alloc);
    EXPECT_EQ(a.footprint, b.footprint);
}

}  // namespace
