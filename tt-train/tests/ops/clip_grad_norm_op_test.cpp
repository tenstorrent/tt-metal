// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <enchantum/enchantum.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/generators/xbuilder.hpp>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/operations.hpp"
#include "test_utils/device_tensors.hpp"
#include "test_utils/grad_norm.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"

using namespace ttml;

namespace {

using Shape = std::vector<uint32_t>;
using test_utils::first_value;
using test_utils::kNormRtol;

class ClipGradNormOpTest : public test_utils::DeviceSuiteTest {};

std::vector<ttnn::Tensor> make_mixed_grads(ttnn::DataType dtype, uint32_t seed) {
    std::vector<ttnn::Tensor> grads;
    grads.reserve(test_utils::kMixedGradShapes.size());
    for (uint32_t i = 0; i < test_utils::kMixedGradShapes.size(); ++i) {
        grads.push_back(test_utils::make_padded_grad(test_utils::kMixedGradShapes[i], dtype, seed + i));
    }
    return grads;
}

struct PowSumCase {
    std::string name;
    ttnn::DataType dtype;
    float p;
};

class GradPowSumTest : public ClipGradNormOpTest, public ::testing::WithParamInterface<PowSumCase> {};

TEST_P(GradPowSumTest, MatchesFp64) {
    const auto& [name, dtype, p] = GetParam();
    const auto grads = make_mixed_grads(dtype, 100U);
    const double expected = test_utils::pow_sum_fp64(test_utils::host_values(grads), p);

    const double actual = first_value(metal::grad_pow_sum(grads, p));

    EXPECT_NEAR(actual, expected, kNormRtol * expected);
}

// The kernel variants per data format: |x| for p = 1 and the SFPU power for any p other than 1 and 2. Every
// clip_grads test also checks the x^2 path (p = 2).
INSTANTIATE_TEST_SUITE_P(
    ClipGradNormOp,
    GradPowSumTest,
    ::testing::Values(
        PowSumCase{"bf16_p1", ttnn::DataType::BFLOAT16, 1.0F},
        PowSumCase{"bf16_p3", ttnn::DataType::BFLOAT16, 3.0F},
        PowSumCase{"fp32_p1", ttnn::DataType::FLOAT32, 1.0F},
        PowSumCase{"fp32_p3", ttnn::DataType::FLOAT32, 3.0F}),
    [](const ::testing::TestParamInfo<PowSumCase>& info) { return info.param.name; });

// A non-finite element must make the sum non-finite, so that clipping can refuse it. The SFPU power alone reads inf
// and NaN as 2^128, which for p < 1 is a finite value.
TEST_F(ClipGradNormOpTest, NonfiniteGradientGivesNonfiniteSum) {
    for (const auto dtype : {ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32}) {
        for (const float p : {2.0F, 0.5F}) {
            for (const float bad : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
                auto values = test_utils::make_uniform_xarray<float>(Shape{1U, 1U, 64U, 64U}, -1.0F, 1.0F, 7U);
                values(0, 0, 40, 50) = bad;
                const std::vector<ttnn::Tensor> grads = {
                    test_utils::make_padded_grad({1U, 1U, 32U, 32U}, dtype, 1U), test_utils::to_device(values, dtype)};

                EXPECT_FALSE(std::isfinite(first_value(metal::grad_pow_sum(grads, p))))
                    << fmt::format("dtype {}, p {}, element {}", enchantum::to_string(dtype), p, bad);
            }
        }
    }
}

// At p < 1 the SFPU power takes |x|^p of every element, so exact zeros and the tile padding, which the reader zeroes
// before the power, must each add 0.
TEST_F(ClipGradNormOpTest, ZerosAndPaddingAddNothingBelowPOne) {
    for (const auto dtype : {ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32}) {
        auto values = test_utils::make_uniform_xarray<float>(Shape{1U, 1U, 17U, 56U}, -1.0F, 1.0F, 11U);
        for (size_t i = 0; i < values.size(); i += 2U) {
            values.flat(i) = 0.0F;
        }
        const xt::xarray<float> zeros = xt::zeros<float>({1U, 3U, 5U, 7U});
        const auto half_zero =
            ttnn::fill_implicit_tile_padding(test_utils::to_device(values, dtype), test_utils::kPaddingPoison);
        const auto all_zero =
            ttnn::fill_implicit_tile_padding(test_utils::to_device(zeros, dtype), test_utils::kPaddingPoison);
        for (const float p : {0.5F, 0.25F}) {
            const std::vector<ttnn::Tensor> grads = {half_zero, all_zero};
            const double expected = test_utils::pow_sum_fp64(test_utils::host_values(grads), p);

            EXPECT_NEAR(first_value(metal::grad_pow_sum(grads, p)), expected, kNormRtol * expected)
                << fmt::format("dtype {}, p {}", enchantum::to_string(dtype), p);
            EXPECT_EQ(first_value(metal::grad_pow_sum({all_zero}, p)), 0.0F)
                << fmt::format("dtype {}, p {}", enchantum::to_string(dtype), p);
        }
    }
}

// Gradients without tiles add nothing, and a list of only those sums to 0: core 0 still runs and writes the sum.
TEST_F(ClipGradNormOpTest, GradientsWithoutTilesAddNothing) {
    const xt::xarray<float> no_rows = xt::zeros<float>({1U, 1U, 0U, 32U});
    const auto empty = test_utils::to_device(no_rows, ttnn::DataType::BFLOAT16);
    const std::vector<ttnn::Tensor> grads = {
        test_utils::make_padded_grad({1U, 1U, 20U, 80U}, ttnn::DataType::BFLOAT16, 5U),
        empty,
        test_utils::make_padded_grad({1U, 1U, 17U, 56U}, ttnn::DataType::BFLOAT16, 6U)};
    const double expected = test_utils::pow_sum_fp64(test_utils::host_values({grads[0], grads[2]}), 2.0);

    EXPECT_NEAR(first_value(metal::grad_pow_sum(grads, 2.0F)), expected, kNormRtol * expected);
    EXPECT_EQ(first_value(metal::grad_pow_sum({empty, empty}, 2.0F)), 0.0F);
}

// The op's own checks, which run before any kernel is built.
TEST_F(ClipGradNormOpTest, GradPowSumRejectsInvalidInputs) {
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    const auto bf16 = test_utils::make_padded_grad({1U, 1U, 32U, 32U}, ttnn::DataType::BFLOAT16, 1U);
    const auto fp32 = test_utils::make_padded_grad({1U, 1U, 32U, 32U}, ttnn::DataType::FLOAT32, 2U);
    const auto expect_throw = [](const std::vector<ttnn::Tensor>& grads, float p, const std::string& message) {
        EXPECT_THAT([&] { metal::grad_pow_sum(grads, p); }, ThrowsMessage<std::runtime_error>(HasSubstr(message)))
            << message;
    };

    expect_throw({}, 2.0F, "GradPowSum: no gradients");
    expect_throw({bf16, fp32}, 2.0F, "all gradients must share one dtype");
    const auto uint32 = core::from_xtensor<uint32_t, ttnn::DataType::UINT32>(
        xt::xarray<uint32_t>(xt::ones<uint32_t>({1U, 1U, 32U, 32U})), &autograd::ctx().get_device());
    expect_throw({uint32}, 2.0F, "unsupported dtype");
    const tt::tt_metal::TensorSpec l1_spec(
        ttnn::Shape({1U, 1U, 32U, 32U}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::L1_MEMORY_CONFIG));
    const auto l1 =
        ttnn::Tensor::from_vector(std::vector<float>(32U * 32U, 1.0F), l1_spec, &autograd::ctx().get_device());
    expect_throw({bf16, l1}, 2.0F, "all gradients must share one memory config");
    expect_throw(
        {test_utils::filled_on_device_in_tiles({1U, 1U, 32U, 32U}, 1.0F, {16U, 32U})},
        2.0F,
        "gradient tiles must be 32x32, got 16x32");
    for (const float p :
         {0.0F, -1.0F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        expect_throw({bf16}, p, "p must be finite and positive");
    }
}

// The clip_grads checks, which run before any kernel is built.
TEST_F(ClipGradNormOpTest, ClipGradsRejectsInvalidInputs) {
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    auto* device = &autograd::ctx().get_device();
    const auto grads =
        std::vector<ttnn::Tensor>{test_utils::make_padded_grad({1U, 1U, 32U, 32U}, ttnn::DataType::BFLOAT16, 1U)};
    const auto sum = metal::grad_pow_sum(grads, 2.0F);
    const auto expect_throw = [&](const std::vector<ttnn::Tensor>& pow_sums, float p, const std::string& message) {
        EXPECT_THAT(
            [&] { metal::clip_grads(grads, pow_sums, 1.0F, p); }, ThrowsMessage<std::runtime_error>(HasSubstr(message)))
            << message;
    };

    expect_throw({}, 2.0F, "ClipGrads: no partial sums");
    expect_throw(
        {core::from_xtensor<float, ttnn::DataType::FLOAT32>(
            xt::xarray<float>(xt::ones<float>({2U, 1U, 1U, 2U})), device)},
        2.0F,
        "partial sums must be [k, 1, 1, 1]");
    expect_throw(
        {core::from_xtensor(xt::xarray<float>(xt::ones<float>({1U, 1U, 1U, 1U})), device)},
        2.0F,
        "partial sum has unsupported dtype");
    const tt::tt_metal::TensorSpec small_tiles_spec(
        ttnn::Shape({1U, 1U, 1U, 1U}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::FLOAT32,
            tt::tt_metal::PageConfig(ttnn::Layout::TILE, tt::tt_metal::Tile({16U, 32U})),
            ttnn::DRAM_MEMORY_CONFIG));
    expect_throw(
        {ttnn::Tensor::from_vector(std::vector<float>{1.0F}, small_tiles_spec, device)},
        2.0F,
        "partial sum tiles must be 32x32, got 16x32");
    expect_throw({sum}, 0.0F, "p must be finite and positive");

    // max_norm is not in the program cache key, so its check must hold on a cache hit too: a valid call first.
    metal::clip_grads(grads, {sum}, 1.0F, 2.0F);
    for (const float max_norm :
         {-1.0F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        EXPECT_THAT(
            [&] { metal::clip_grads(grads, {sum}, max_norm, 2.0F); },
            ThrowsMessage<std::runtime_error>(HasSubstr("max_norm must be finite and non-negative")))
            << "max_norm " << max_norm;
    }
}

// A non-finite total must give a non-finite norm for every p, so that clip_grad_norm can refuse it: the SFPU power
// reads inf and NaN as 2^128, whose cube root is finite.
TEST_F(ClipGradNormOpTest, NonfiniteSumGivesNonfiniteNorm) {
    auto* device = &autograd::ctx().get_device();
    for (const float bad : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        xt::xarray<float> sums = {0.5F, bad, 0.25F};
        sums.reshape({3U, 1U, 1U, 1U});
        const auto pow_sums = core::from_xtensor<float, ttnn::DataType::FLOAT32>(sums, device);

        EXPECT_FALSE(std::isfinite(first_value(metal::clip_grads({}, {pow_sums}, 1.0F, 3.0F))))
            << "partial sum " << bad;
    }
}

// fp32 gradients are scaled by one coefficient, in fp32. The bf16 path is in the cache test below.
TEST_F(ClipGradNormOpTest, ClipGradsScalesFp32Gradients) {
    auto grads = make_mixed_grads(ttnn::DataType::FLOAT32, 200U);
    const auto before = test_utils::host_values(grads);
    const double expected_norm = std::sqrt(test_utils::pow_sum_fp64(before, 2.0));
    const auto max_norm = static_cast<float>(0.5 * expected_norm);

    const float norm = first_value(metal::clip_grads(grads, {metal::grad_pow_sum(grads, 2.0F)}, max_norm, 2.0F));

    EXPECT_NEAR(norm, expected_norm, kNormRtol * expected_norm);
    test_utils::expect_scaled_by_one_coefficient(
        before, test_utils::host_values(grads), max_norm, norm, ttnn::DataType::FLOAT32);
}

// With max_norm above the norm the coefficient clamps to exactly 1, and the gradients keep their bits.
TEST_F(ClipGradNormOpTest, NothingToClipLeavesGradientsUntouched) {
    auto grads = make_mixed_grads(ttnn::DataType::BFLOAT16, 250U);
    const auto before = test_utils::host_values(grads);
    const double expected_norm = std::sqrt(test_utils::pow_sum_fp64(before, 2.0));

    const float norm = first_value(
        metal::clip_grads(grads, {metal::grad_pow_sum(grads, 2.0F)}, static_cast<float>(2.0 * expected_norm), 2.0F));

    EXPECT_NEAR(norm, expected_norm, kNormRtol * expected_norm);
    for (size_t i = 0; i < grads.size(); ++i) {
        test_utils::expect_unchanged(grads[i], before[i], fmt::format("gradient {}", i));
    }
}

// More partial sums than one tile holds (64), in two tensors whose tile padding holds a large value: only element 0 of
// each tile may count.
TEST_F(ClipGradNormOpTest, PartialSumsOverSeveralTiles) {
    auto* device = &autograd::ctx().get_device();
    std::vector<ttnn::Tensor> pow_sums;
    double total = 0.0;
    for (const uint32_t count : {100U, 30U}) {
        const auto values = test_utils::make_uniform_xarray<float>(Shape{count, 1U, 1U, 1U}, 0.0F, 1.0F, count);
        total += test_utils::pow_sum_fp64(values, 1.0);
        pow_sums.push_back(ttnn::fill_implicit_tile_padding(
            core::from_xtensor<float, ttnn::DataType::FLOAT32>(values, device), test_utils::kPaddingPoison));
    }

    EXPECT_NEAR(
        first_value(metal::clip_grads({}, pow_sums, 1.0F, 2.0F)), std::sqrt(total), kNormRtol * std::sqrt(total));
    EXPECT_NEAR(first_value(metal::clip_grads({}, pow_sums, 1.0F, 1.0F)), total, kNormRtol * total);
}

class ClipGradNormOpCacheTest : public test_utils::ProgramCacheSuiteTest {};

// The tensors of one launch of both ops, kept alive so that later launches get other buffers.
struct Launch {
    std::vector<ttnn::Tensor> grads;
    ttnn::Tensor pow_sum;
    ttnn::Tensor norm;
};

// Clips fresh bf16 gradients at max_norm = max_norm_ratio * their norm, and checks the norm against fp64 and the
// gradients against it. The norm-only launch that error_if_nonfinite runs first must give the same norm, bit for bit.
Launch clip_and_check(
    float max_norm_ratio, float p, uint32_t seed, test_utils::CacheExpectation expectation, const std::string& label) {
    auto grads = make_mixed_grads(ttnn::DataType::BFLOAT16, seed);
    const auto before = test_utils::host_values(grads);
    const double expected_norm = std::pow(test_utils::pow_sum_fp64(before, p), 1.0 / p);
    const auto max_norm = static_cast<float>(max_norm_ratio * expected_norm);
    const auto entries = autograd::ctx().get_device().num_program_cache_entries();

    auto pow_sum = metal::grad_pow_sum(grads, p);
    const auto norm_only = metal::clip_grads({}, {pow_sum}, max_norm, p);
    auto norm = metal::clip_grads(grads, {pow_sum}, max_norm, p);

    test_utils::expect_cache(entries, expectation, label);
    const float norm_value = first_value(norm);
    EXPECT_NEAR(norm_value, expected_norm, kNormRtol * expected_norm) << label;
    EXPECT_TRUE(test_utils::same_bits(first_value(norm_only), norm_value)) << label << ": norm-only launch";
    test_utils::expect_scaled_by_one_coefficient(
        before, test_utils::host_values(grads), max_norm, norm_value, ttnn::DataType::BFLOAT16);
    return Launch{.grads = std::move(grads), .pow_sum = std::move(pow_sum), .norm = std::move(norm)};
}

// A cached program re-applies max_norm, which is left out of its key, and every buffer address; p picks the kernels'
// code and is in the key. The first launch's tensors stay alive, so the second one's get other buffers: a hit that
// kept an address of the first would read or write the first launch's tensors.
TEST_F(ClipGradNormOpCacheTest, ProgramCacheKeysPButNotMaxNorm) {
    const auto first = clip_and_check(0.5F, 2.0F, 200U, test_utils::CacheExpectation::Miss, "first launch");
    const auto first_grads = test_utils::host_values(first.grads);
    const auto first_pow_sum = core::to_xtensor(first.pow_sum);
    const auto first_norm = core::to_xtensor(first.norm);

    const auto second =
        clip_and_check(0.25F, 2.0F, 300U, test_utils::CacheExpectation::Hit, "second launch, another max_norm");

    test_utils::expect_new_buffers(first.grads, second.grads, "gradients");
    test_utils::expect_new_buffer(first.pow_sum, second.pow_sum, "partial sums");
    test_utils::expect_new_buffer(first.norm, second.norm, "norm");
    for (size_t i = 0; i < first.grads.size(); ++i) {
        test_utils::expect_unchanged(first.grads[i], first_grads[i], fmt::format("first launch's gradient {}", i));
    }
    test_utils::expect_unchanged(first.pow_sum, first_pow_sum, "first launch's partial sums");
    test_utils::expect_unchanged(first.norm, first_norm, "first launch's norm");

    clip_and_check(0.5F, 3.0F, 400U, test_utils::CacheExpectation::Miss, "launch at p = 3");
}

}  // namespace
