// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/linear_op.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/compute_kernel_config.hpp"
#include "core/tt_tensor_utils.hpp"
#include "init/tensor_initializers.hpp"
#include "test_utils/random_data.hpp"
#include "utils/memory_utils.hpp"

class LinearOpTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ttml::autograd::ctx().open_device();
    }

    static void TearDownTestSuite() {
        ttml::autograd::ctx().close_device();
    }

    void TearDown() override {
        ttml::autograd::ctx().reset_graph();
    }
};

void compare_tensors(const ttnn::Tensor& t1, const ttnn::Tensor& t2, float eps) {
    ASSERT_EQ(t1.logical_shape(), t2.logical_shape());
    auto t1_vec = ttml::core::to_vector(t1);
    auto t2_vec = ttml::core::to_vector(t2);
    ASSERT_EQ(t1_vec.size(), t2_vec.size());
    auto it = std::mismatch(
        t1_vec.begin(), t1_vec.end(), t2_vec.begin(), [eps](float a, float b) { return std::abs(a - b) <= eps; });
    if (it.first != t1_vec.end()) {
        EXPECT_NEAR(*it.first, *it.second, eps);
    }
    EXPECT_TRUE(it.first == t1_vec.end());
}

bool compare_tensors_for_broken(const ttnn::Tensor& t1, const ttnn::Tensor& t2, float eps) {
    if (t1.logical_shape() != t2.logical_shape()) {
        return false;
    }
    auto t1_vec = ttml::core::to_vector(t1);
    auto t2_vec = ttml::core::to_vector(t2);
    return std::equal(
        t1_vec.begin(), t1_vec.end(), t2_vec.begin(), [eps](float a, float b) { return std::abs(a - b) <= eps; });
}

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(LinearOpTest, DISABLED_TTNNBackwardGoodShape) {
    auto tensor = ttml::autograd::create_tensor();
    ttml::init::uniform_init(tensor, ttnn::Shape({64, 1, 256, 64}), ttml::init::UniformRange{-0.1F, 0.1F});
    tensor->set_requires_grad(true);

    auto weight = ttml::autograd::create_tensor();
    ttml::init::uniform_init(weight, ttnn::Shape({1, 1, 64, 64}), ttml::init::UniformRange{-0.1F, 0.1F});
    weight->set_requires_grad(true);

    auto bias = ttml::autograd::create_tensor();
    ttml::init::uniform_init(bias, ttnn::Shape({1, 1, 1, 64}), ttml::init::UniformRange{-0.1F, 0.1F});
    bias->set_requires_grad(true);

    auto out = ttml::autograd::create_tensor();
    ttml::init::uniform_init(out, ttnn::Shape({64, 1, 256, 64}), ttml::init::UniformRange{-0.1F, 0.1F});
    out->set_grad(out->get_value());
    out->set_requires_grad(true);

    ttml::ops::ttnn_linear_backward(tensor, weight, bias, out);
    auto ttnn_tensor_grad = tensor->get_grad();
    auto ttnn_weight_grad = weight->get_grad();
    auto ttnn_bias_grad = bias->get_grad();
    tensor->set_grad(ttnn::Tensor());
    weight->set_grad(ttnn::Tensor());
    bias->set_grad(ttnn::Tensor());

    ttml::ops::moreh_linear_backward(tensor, weight, bias, out);
    auto moreh_tensor_grad = tensor->get_grad();
    auto moreh_weight_grad = weight->get_grad();
    auto moreh_bias_grad = bias->get_grad();

    const float eps = 3125e-5F;
    compare_tensors(ttnn_tensor_grad, moreh_tensor_grad, eps);
    compare_tensors(ttnn_weight_grad, moreh_weight_grad, eps);
    compare_tensors(ttnn_bias_grad, moreh_bias_grad, eps);
}
void test_linear(uint32_t batch, uint32_t emb_dim) {
    std::cout << "dim: " << emb_dim << std::endl;
    auto tensor = ttml::autograd::create_tensor();
    ttml::init::uniform_init(tensor, ttnn::Shape({batch, 1, 1024, 768}), ttml::init::UniformRange{-0.1F, 0.1F});

    auto weight = ttml::autograd::create_tensor();
    ttml::init::uniform_init(weight, ttnn::Shape({1, 1, emb_dim, 768}), ttml::init::UniformRange{-0.1F, 0.1F});

    auto bias = ttml::autograd::create_tensor();
    ttml::init::uniform_init(bias, ttnn::Shape({1, 1, 1, emb_dim}), ttml::init::UniformRange{-0.1F, 0.1F});

    ttml::ops::linear_op(tensor, weight, bias);
}
TEST_F(LinearOpTest, TTNNLargeLinearOpWithBias) {
    uint32_t dim = 4096;
    uint32_t batch = 32;  // it works with batch = 1, please try to check from 4 to 64
    EXPECT_NO_FATAL_FAILURE(test_linear(batch, 4 * dim));
}

TEST_F(LinearOpTest, LinearBackwardSkipsUnneededGradients) {
    auto* device = &ttml::autograd::ctx().get_device();
    using Shape4 = std::array<std::size_t, 4>;
    const auto x_val = ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 64U, 128U}, -1.0F, 1.0F, 1U), device);
    const auto w_val = ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(Shape4{1U, 1U, 96U, 128U}, -1.0F, 1.0F, 2U), device);
    const auto b_val = ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(Shape4{1U, 1U, 1U, 96U}, -1.0F, 1.0F, 3U), device);
    const auto upstream = ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 64U, 96U}, -1.0F, 1.0F, 4U), device);

    // Warm backward programs so one-time kernel-binary DRAM allocations do not inflate the reference measurement.
    {
        auto x_warm = ttml::autograd::create_tensor(x_val, /*requires_grad=*/true);
        auto w_warm = ttml::autograd::create_tensor(w_val, /*requires_grad=*/true);
        auto b_warm = ttml::autograd::create_tensor(b_val, /*requires_grad=*/true);
        auto out_warm = ttml::ops::linear_op(x_warm, w_warm, b_warm);
        out_warm->set_grad(upstream);
        out_warm->backward();
        ttml::autograd::ctx().reset_graph();
    }

    // Reference: all three operands require gradients; also capture DRAM allocations to verify skipped paths allocate
    // less.
    auto x_ref = ttml::autograd::create_tensor(x_val, /*requires_grad=*/true);
    auto w_ref = ttml::autograd::create_tensor(w_val, /*requires_grad=*/true);
    auto b_ref = ttml::autograd::create_tensor(b_val, /*requires_grad=*/true);
    auto out_ref = ttml::ops::linear_op(x_ref, w_ref, b_ref);
    out_ref->set_grad(upstream);
    ttml::utils::MemoryUsageTracker::clear();
    int64_t full_allocs = 0;
    {
        const auto guard = ttml::utils::MemoryUsageTracker::begin_capture();
        out_ref->backward();
        ttml::utils::MemoryUsageTracker::end_capture("linear_full");
        full_allocs = ttml::utils::MemoryUsageTracker::get_dram_usage("linear_full").total_allocations;
    }
    const auto dx_ref = x_ref->get_grad();
    const auto dw_ref = w_ref->get_grad();
    const auto db_ref = b_ref->get_grad();
    ttml::autograd::ctx().reset_graph();
    ASSERT_GT(full_allocs, 0);

    struct Mask {
        bool x_grad;
        bool w_grad;
        bool b_grad;
        bool has_bias;
    };
    const std::vector<Mask> masks = {
        {false, true, true, true},    // frozen data input
        {true, false, false, true},   // frozen weight and bias (e.g. frozen LM head)
        {false, false, true, true},   // bias only
        {true, true, false, true},    // frozen bias
        {true, false, false, false},  // no bias, frozen weight
    };
    for (const auto& m : masks) {
        auto x = ttml::autograd::create_tensor(x_val, m.x_grad);
        auto w = ttml::autograd::create_tensor(w_val, m.w_grad);
        auto b = m.has_bias ? ttml::autograd::create_tensor(b_val, m.b_grad) : nullptr;
        auto out = ttml::ops::linear_op(x, w, b);
        out->set_grad(upstream);

        ttml::utils::MemoryUsageTracker::clear();
        int64_t allocs = 0;
        {
            const auto guard = ttml::utils::MemoryUsageTracker::begin_capture();
            out->backward();
            ttml::utils::MemoryUsageTracker::end_capture("linear_masked");
            allocs = ttml::utils::MemoryUsageTracker::get_dram_usage("linear_masked").total_allocations;
        }
        EXPECT_LT(allocs, full_allocs);

        EXPECT_EQ(x->is_grad_initialized(), m.x_grad);
        EXPECT_EQ(w->is_grad_initialized(), m.w_grad);
        if (b != nullptr) {
            EXPECT_EQ(b->is_grad_initialized(), m.b_grad);
        }
        if (m.x_grad) {
            compare_tensors(x->get_grad(), dx_ref, 0.0F);
        }
        if (m.w_grad) {
            compare_tensors(w->get_grad(), dw_ref, 0.0F);
        }
        if (b != nullptr && m.b_grad) {
            compare_tensors(b->get_grad(), db_ref, 0.0F);
        }
        ttml::autograd::ctx().reset_graph();
    }

    // Direct call with no operand requiring a gradient must allocate nothing.
    auto x_none = ttml::autograd::create_tensor(x_val, /*requires_grad=*/false);
    auto w_none = ttml::autograd::create_tensor(w_val, /*requires_grad=*/false);
    auto b_none = ttml::autograd::create_tensor(b_val, /*requires_grad=*/false);
    auto out_none = ttml::autograd::create_tensor(upstream, /*requires_grad=*/false);
    out_none->set_grad(upstream);
    ttml::utils::MemoryUsageTracker::clear();
    {
        const auto guard = ttml::utils::MemoryUsageTracker::begin_capture();
        ttml::ops::ttnn_linear_backward(x_none, w_none, b_none, out_none);
        ttml::utils::MemoryUsageTracker::end_capture("linear_none");
        EXPECT_EQ(ttml::utils::MemoryUsageTracker::get_dram_usage("linear_none").total_allocations, 0);
    }
    EXPECT_FALSE(x_none->is_grad_initialized());
    EXPECT_FALSE(w_none->is_grad_initialized());
    EXPECT_FALSE(b_none->is_grad_initialized());
}

TEST_F(LinearOpTest, MorehLinearBackwardSkipsUnneededGradients) {
    auto* device = &ttml::autograd::ctx().get_device();
    using Shape4 = std::array<std::size_t, 4>;
    const auto x_val = ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(Shape4{1U, 1U, 64U, 64U}, -1.0F, 1.0F, 11U), device);
    const auto w_val = ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(Shape4{1U, 1U, 64U, 64U}, -1.0F, 1.0F, 12U), device);
    const auto b_val = ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(Shape4{1U, 1U, 1U, 64U}, -1.0F, 1.0F, 13U), device);
    const auto upstream = ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(Shape4{1U, 1U, 64U, 64U}, -1.0F, 1.0F, 14U), device);

    auto make_out = [&]() {
        auto o = ttml::autograd::create_tensor(upstream, /*requires_grad=*/true);
        o->set_grad(upstream);
        return o;
    };

    auto x_ref = ttml::autograd::create_tensor(x_val, /*requires_grad=*/true);
    auto w_ref = ttml::autograd::create_tensor(w_val, /*requires_grad=*/true);
    auto b_ref = ttml::autograd::create_tensor(b_val, /*requires_grad=*/true);
    ttml::ops::moreh_linear_backward(x_ref, w_ref, b_ref, make_out());
    const auto dx_ref = x_ref->get_grad();
    const auto dw_ref = w_ref->get_grad();
    const auto db_ref = b_ref->get_grad();

    struct Mask {
        bool x_grad;
        bool w_grad;
        bool b_grad;
    };
    for (const auto& m : std::vector<Mask>{{false, true, true}, {true, false, false}, {false, false, false}}) {
        auto x = ttml::autograd::create_tensor(x_val, m.x_grad);
        auto w = ttml::autograd::create_tensor(w_val, m.w_grad);
        auto b = ttml::autograd::create_tensor(b_val, m.b_grad);
        ttml::ops::moreh_linear_backward(x, w, b, make_out());

        EXPECT_EQ(x->is_grad_initialized(), m.x_grad);
        EXPECT_EQ(w->is_grad_initialized(), m.w_grad);
        EXPECT_EQ(b->is_grad_initialized(), m.b_grad);
        if (m.x_grad) {
            compare_tensors(x->get_grad(), dx_ref, 0.0F);
        }
        if (m.w_grad) {
            compare_tensors(w->get_grad(), dw_ref, 0.0F);
        }
        if (m.b_grad) {
            compare_tensors(b->get_grad(), db_ref, 0.0F);
        }
    }
}

// Currently raises SEGFAULT

// TEST_F(LinearOpTest, TTNNBackwardBadShape_BROKEN) {
//     auto* device = &ttml::autograd::ctx().get_device();
//     auto tensor = ttml::autograd::create_tensor();
//     ttml::init::uniform_init(tensor, ttnn::Shape({128, 1, 1,
//     128}), ttml::init::UniformRange{-0.1F, 0.1F});

//     auto weight = ttml::autograd::create_tensor();
//     ttml::init::uniform_init(weight, ttnn::Shape({1, 1, 256,
//     128}), ttml::init::UniformRange{-0.1F, 0.1F});

//     auto bias = ttml::autograd::create_tensor();
//     ttml::init::uniform_init(bias, ttnn::Shape({1, 1, 1, 256}),
//     ttml::init::UniformRange{-0.1F, 0.1F});

//     auto out = ttml::autograd::create_tensor();
//     ttml::init::uniform_init(out, ttnn::Shape({128, 1, 1, 256}),
//     ttml::init::UniformRange{-0.1F, 0.1F}); out->set_grad(out->get_value());

//     ttml::ops::ttnn_linear_backward(tensor, weight, bias, out);
//     auto ttnn_tensor_grad = tensor->get_grad();
//     auto ttnn_weight_grad = weight->get_grad();
//     auto ttnn_bias_grad = bias->get_grad();
//     tensor->set_grad(ttnn::Tensor());
//     weight->set_grad(ttnn::Tensor());
//     bias->set_grad(ttnn::Tensor());

//     ttml::ops::moreh_linear_backward(tensor, weight, bias, out);
//     auto moreh_tensor_grad = tensor->get_grad();
//     auto moreh_weight_grad = weight->get_grad();
//     auto moreh_bias_grad = bias->get_grad();

//     const float eps = 2e-2F;
//     bool success = compare_tensors_for_broken(ttnn_tensor_grad,
//     moreh_tensor_grad, eps) &&
//                    compare_tensors_for_broken(ttnn_weight_grad,
//                    moreh_weight_grad, eps) &&
//                    compare_tensors_for_broken(ttnn_bias_grad,
//                    moreh_bias_grad, eps);
//     EXPECT_FALSE(success);
// }
