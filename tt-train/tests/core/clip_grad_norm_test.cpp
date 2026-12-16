// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "core/clip_grad_norm.hpp"

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <xtensor/containers/xarray.hpp>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "core/distributed/distributed.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/ops/clip_grad_norm/device/clip_grad_norm_layout.hpp"
#include "test_utils/device_tensors.hpp"
#include "test_utils/grad_norm.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"

using namespace ttml;

namespace {

using Shape = std::vector<uint32_t>;
using test_utils::kNormRtol;
using test_utils::make_param;
using test_utils::norm_value;

class ClipGradNormTest : public test_utils::DeviceSuiteTest {};

}  // namespace

// clip_grad_norm refuses a mesh with devices on another host. A test host has no such mesh, so the check runs on the
// boxes MeshDeviceView::get_local_mesh_coord_range gives for a [2, 4] mesh: all of it, or the half one of two hosts
// holds.
TEST(ClipGradNormHostsTest, AHostHoldingPartOfTheMeshSpansSeveral) {
    using tt::tt_metal::distributed::MeshCoordinate;
    using tt::tt_metal::distributed::MeshCoordinateRange;
    const tt::tt_metal::distributed::MeshShape shape(2, 4);

    EXPECT_FALSE(core::distributed::spans_several_hosts(shape, MeshCoordinateRange(shape)));
    EXPECT_TRUE(
        core::distributed::spans_several_hosts(shape, MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(1, 1))));
}

// bf16 and fp32 gradients in one call share one norm and one coefficient, and each keeps its dtype: fp32 gradients
// are clipped in fp32, not as their bf16 cast. The norm is that of the values the device holds.
TEST_F(ClipGradNormTest, MixedBf16AndFp32Gradients) {
    const auto dtype_of = [](size_t i) { return i % 2U == 0U ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16; };
    serialization::NamedParameters parameters;
    std::vector<ttnn::Tensor> grads;
    for (size_t i = 0; i < 4U; ++i) {
        const auto values = test_utils::make_uniform_xarray<float>(
            Shape{1U, 1U, 64U, 96U}, -1.0F, 1.0F, 40U + static_cast<uint32_t>(i));
        grads.push_back(test_utils::to_device(values, dtype_of(i)));
        parameters[std::to_string(i)] = make_param(grads.back());
    }
    const auto before = test_utils::host_values(grads);
    const double expected_norm = std::sqrt(test_utils::pow_sum_fp64(before, 2.0));
    const auto max_norm = static_cast<float>(0.5 * expected_norm);

    const float norm = norm_value(core::clip_grad_norm(parameters, max_norm, 2.0F));

    EXPECT_NEAR(norm, expected_norm, kNormRtol * expected_norm);
    for (const auto dtype : {ttnn::DataType::FLOAT32, ttnn::DataType::BFLOAT16}) {
        std::vector<xt::xarray<float>> dtype_before;
        std::vector<xt::xarray<float>> dtype_after;
        for (size_t i = 0; i < grads.size(); ++i) {
            if (dtype_of(i) != dtype) {
                continue;
            }
            const auto& grad = parameters.at(std::to_string(i))->get_grad();
            ASSERT_EQ(grad.dtype(), dtype) << "gradient " << i;
            dtype_before.push_back(before[i]);
            dtype_after.push_back(core::to_xtensor(grad));
        }
        test_utils::expect_scaled_by_one_coefficient(dtype_before, dtype_after, max_norm, norm, dtype);
    }
}

// error_if_nonfinite throws before anything is scaled. At p = 3 that needs clip_grads to catch the non-finite total
// itself: the SFPU power reads inf as 2^128, whose cube root is finite.
TEST_F(ClipGradNormTest, NonfiniteGradientThrows) {
    auto values = test_utils::make_uniform_xarray<float>(Shape{1U, 1U, 32U, 64U}, -1.0F, 1.0F, 70U);
    values(0, 0, 5, 7) = std::numeric_limits<float>::infinity();
    const auto finite = test_utils::to_device(
        test_utils::make_uniform_xarray<float>(Shape{1U, 1U, 32U, 64U}, -1.0F, 1.0F, 71U), ttnn::DataType::BFLOAT16);
    serialization::NamedParameters parameters;
    parameters["inf"] = make_param(test_utils::to_device(values, ttnn::DataType::BFLOAT16));
    parameters["finite"] = make_param(finite);
    const auto finite_before = core::to_xtensor(finite);

    EXPECT_THROW(core::clip_grad_norm(parameters, 1.0F, 3.0F), std::runtime_error);
    test_utils::expect_unchanged(finite, finite_before, "the finite gradient");
}

// Two parameters can share one gradient buffer: the backward of a + b hands the same gradient to both. Like torch,
// the norm counts it once per parameter, but it is scaled only once.
TEST_F(ClipGradNormTest, SharedGradientBufferIsScaledOnce) {
    const auto shared = test_utils::to_device(
        test_utils::make_uniform_xarray<float>(Shape{1U, 1U, 32U, 64U}, -1.0F, 1.0F, 80U), ttnn::DataType::BFLOAT16);
    const auto own = test_utils::to_device(
        test_utils::make_uniform_xarray<float>(Shape{1U, 1U, 64U, 32U}, -1.0F, 1.0F, 81U), ttnn::DataType::BFLOAT16);
    serialization::NamedParameters parameters;
    parameters["a"] = make_param(shared);
    parameters["b"] = make_param(shared);
    parameters["c"] = make_param(own);
    ASSERT_EQ(parameters.at("a")->get_grad().buffer()->address(), parameters.at("b")->get_grad().buffer()->address());
    const auto before = test_utils::host_values({shared, own});
    const double expected_norm =
        std::sqrt(2.0 * test_utils::pow_sum_fp64(before[0], 2.0) + test_utils::pow_sum_fp64(before[1], 2.0));
    const auto max_norm = static_cast<float>(0.5 * expected_norm);

    const float norm = norm_value(core::clip_grad_norm(parameters, max_norm, 2.0F));

    EXPECT_NEAR(norm, expected_norm, kNormRtol * expected_norm);
    test_utils::expect_scaled_by_one_coefficient(
        before, test_utils::host_values({shared, own}), max_norm, norm, ttnn::DataType::BFLOAT16);
}

// Hundreds of gradients, as in a model, in the padded and batched shapes of kMixedGradShapes with poisoned padding.
// Each core gets several blocks of tiles from several gradients, so blocks cross from one gradient to the next.
TEST_F(ClipGradNormTest, ManyGradients) {
    const auto& shapes = test_utils::kMixedGradShapes;
    serialization::NamedParameters parameters;
    std::vector<ttnn::Tensor> grads;
    for (uint32_t i = 0; i < 300U; ++i) {
        grads.push_back(test_utils::make_padded_grad(shapes[i % shapes.size()], ttnn::DataType::BFLOAT16, 100U + i));
        parameters[fmt::format("grad{:03}", i)] = make_param(grads.back());
    }
    const auto before = test_utils::host_values(grads);
    const double expected_norm = std::sqrt(test_utils::pow_sum_fp64(before, 2.0));
    const auto max_norm = static_cast<float>(0.5 * expected_norm);

    const float norm = norm_value(core::clip_grad_norm(parameters, max_norm, 2.0F, /*error_if_nonfinite=*/false));

    EXPECT_NEAR(norm, expected_norm, kNormRtol * expected_norm);
    test_utils::expect_scaled_by_one_coefficient(
        before, test_utils::host_values(grads), max_norm, norm, ttnn::DataType::BFLOAT16);
}

// One large random bf16 gradient that gives every core two chunks of grad_pow_sum, the second with one tile, and three
// cores one tile more, so the split has two core groups. Its gradient is clipped and checked bit for bit.
TEST_F(ClipGradNormTest, LargeGradientTwoChunksPerCore) {
    constexpr uint32_t kChunkTiles = metal::ops::clip_grad_norm::kChunkTiles;
    const uint32_t num_tiles = test_utils::num_worker_cores() * (kChunkTiles + 1U) + 3U;
    const auto values = test_utils::round_to_bf16(
        test_utils::make_uniform_xarray<float>(Shape{1U, 1U, 32U * num_tiles, 32U}, -1.0F, 1.0F, 42U));
    const double expected_norm = std::sqrt(test_utils::pow_sum_fp64(values, 2.0));
    const auto grad = test_utils::to_device(values, ttnn::DataType::BFLOAT16);
    serialization::NamedParameters parameters;
    parameters["large"] = make_param(grad);
    const auto max_norm = static_cast<float>(0.5 * expected_norm);

    const float norm = norm_value(core::clip_grad_norm(parameters, max_norm, 2.0F, /*error_if_nonfinite=*/false));

    EXPECT_NEAR(norm, expected_norm, kNormRtol * expected_norm);
    test_utils::expect_scaled_by_one_coefficient(
        {values}, {core::to_xtensor(grad)}, max_norm, norm, ttnn::DataType::BFLOAT16);
}

// The LM head shard of Llama 3 8B under TP4, 128,256 tiles, all of one value. With constant data every lane of the
// packer rounds the same way, so one running sum per lane over a core's ~1,000 tiles would miss the 1e-6 bound by
// several times; only the chunks of kChunkTiles keep the sum within it. max_norm is above the norm.
TEST_F(ClipGradNormTest, NIGHTLY_LargeConstantGradientNorm) {
    constexpr uint32_t kTiles = 128256U;
    constexpr float kValue = 0.69921875F;  // bf16(0.7), so the upload is exact
    const Shape shape{1U, 1U, 32U * kTiles, 32U};
    serialization::NamedParameters parameters;
    parameters["large"] = make_param(core::full(ttnn::Shape(shape), kValue, &autograd::ctx().get_device()));
    const double expected_norm = kValue * std::sqrt(static_cast<double>(kTiles) * 1024.0);

    const float norm = norm_value(
        core::clip_grad_norm(parameters, static_cast<float>(2.0 * expected_norm), 2.0F, /*error_if_nonfinite=*/false));

    EXPECT_NEAR(norm, expected_norm, kNormRtol * expected_norm);
}
