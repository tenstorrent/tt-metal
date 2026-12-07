// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host-only: solve_plan is a pure function of PlanInputs, so these run without a device.

#include <gtest/gtest.h>

#include <cstdint>
#include <exception>
#include <string>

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

TEST_F(GroupNormStableBudget, UnwarmedSignatureIsTheLiveBudget) {
    EXPECT_EQ(in_capture(1).budget, 1u);
    EXPECT_EQ(in_capture(12345).budget, 12345u);
    EXPECT_FALSE(in_capture(12345).warmed);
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

TEST_F(GroupNormStableBudget, SameBudgetKeepsTheLargerNeed) {
    warm(1000, 900);
    warm(1000, 700);
    EXPECT_NE(error_of(800).find("(900 B)"), std::string::npos);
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

TEST(GroupNormPlanner, PlanNeedIncludesTheOutputTheSolveTookOffTheBudget) {
    EXPECT_EQ(planner::plan_need(1000, plan_with(800, 500)), 700u);
    EXPECT_EQ(planner::plan_need(1000, plan_with(1000, 500)), 500u);
}

TEST(GroupNormPlanner, SolvedPlanNeedFitsItsBudget) {
    planner::PlanInputs in = interleaved(1536 * KiB);
    in.out_l1 = true;
    in.l1_num_banks = 64;
    const auto plan = planner::try_solve_plan(in);
    ASSERT_TRUE(plan.has_value());
    const uint64_t need = planner::plan_need(in.l1_budget, *plan);
    EXPECT_LE(need, in.l1_budget);
    EXPECT_GE(need, plan->footprint);
}

}  // namespace
