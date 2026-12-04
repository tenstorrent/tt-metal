// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn_fixed/matmuls.hpp"

#include <gtest/gtest.h>

#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <xtensor-blas/xlinalg.hpp>

#include "autograd/auto_context.hpp"
#include "core/device.hpp"
#include "core/tt_tensor_utils.hpp"
#include "ops/matmul_op.hpp"
#include "utils/memory_utils.hpp"

class MatmulsTest : public ::testing::Test {
public:
    static void SetUpTestSuite() {
        ttml::autograd::ctx().open_device();
    }

    static void TearDownTestSuite() {
        ttml::autograd::ctx().close_device();
    }
};

namespace {

[[maybe_unused]] xt::xarray<float> matmul(
    const xt::xarray<float>& a, const xt::xarray<float>& b, bool transpose_a, bool transpose_b) {
    // Conditionally transpose the inputs
    auto A = transpose_a ? xt::transpose(a) : a;
    auto B = transpose_b ? xt::transpose(b) : b;
    // Perform matrix multiplication using xtensor-blas dot
    return xt::linalg::dot(A, B);
}

// Backward pass for matrix multiplication.
// Given out_grad = dL/dy, compute gradients with respect to a and b.
[[maybe_unused]] std::pair<xt::xarray<float>, xt::xarray<float>> matmul_backward(
    const xt::xarray<float>& a,
    const xt::xarray<float>& b,
    const xt::xarray<float>& out_grad,
    bool transpose_a,
    bool transpose_b) {
    xt::xarray<float> grad_a, grad_b;

    if (!transpose_a && !transpose_b) {
        // y = a * b
        // dL/da = out_grad * b^T, dL/db = a^T * out_grad
        grad_a = xt::linalg::dot(out_grad, xt::transpose(b));
        grad_b = xt::linalg::dot(xt::transpose(a), out_grad);
    } else if (!transpose_a && transpose_b) {
        // y = a * b^T
        // dL/da = out_grad * b, dL/db = (out_grad)^T * a
        grad_a = xt::linalg::dot(out_grad, b);
        grad_b = xt::linalg::dot(xt::transpose(out_grad), a);
    } else if (transpose_a && !transpose_b) {
        // y = a^T * b
        // dL/da = b * (out_grad)^T, dL/db = a * out_grad
        grad_a = xt::linalg::dot(b, xt::transpose(out_grad));
        grad_b = xt::linalg::dot(a, out_grad);
    } else {  // transpose_a && transpose_b
        // y = a^T * b^T
        // dL/da = (b^T) * (out_grad)^T, dL/db = (out_grad)^T * (a^T)
        grad_a = xt::linalg::dot(xt::transpose(b), xt::transpose(out_grad));
        grad_b = xt::linalg::dot(xt::transpose(out_grad), xt::transpose(a));
    }

    return std::make_pair(grad_a, grad_b);
}

}  // namespace

namespace ttml::ttnn_fixed::tests {

TEST_F(MatmulsTest, MatMulNoTranspose) {
    // Create simple matrices.
    xt::xarray<float> a = {{1, 2}, {3, 4}};
    xt::xarray<float> b = {{5, 6}, {7, 8}};

    // Convert to ttnn tensors.
    auto t_a = core::from_xtensor(a, &autograd::ctx().get_device());
    auto t_b = core::from_xtensor(b, &autograd::ctx().get_device());

    // Compute the result using the ttnn op.
    auto t_y = ttnn_fixed::matmul(t_a, t_b, false, false);
    xt::xarray<float> y = core::to_xtensor(t_y);

    // Compute the expected result using xtensor goldens.
    xt::xarray<float> expected = xt::linalg::dot(a, b);
    EXPECT_TRUE(xt::allclose(y, expected));
}

TEST_F(MatmulsTest, MatMulTransposeA) {
    xt::xarray<float> a = {{1, 2}, {3, 4}};
    xt::xarray<float> b = {{5, 6}, {7, 8}};

    auto t_a = core::from_xtensor(a, &autograd::ctx().get_device());
    auto t_b = core::from_xtensor(b, &autograd::ctx().get_device());

    // Use transpose_a = true.
    auto t_y = ttnn_fixed::matmul(t_a, t_b, true, false);
    xt::xarray<float> y = core::to_xtensor(t_y);

    // Expected: (a^T) * b.
    xt::xarray<float> expected = xt::linalg::dot(xt::transpose(a), b);
    EXPECT_TRUE(xt::allclose(y, expected));
}

TEST_F(MatmulsTest, MatMulTransposeB) {
    xt::xarray<float> a = {{1, 2}, {3, 4}};
    xt::xarray<float> b = {{5, 6}, {7, 8}};

    auto t_a = core::from_xtensor(a, &autograd::ctx().get_device());
    auto t_b = core::from_xtensor(b, &autograd::ctx().get_device());

    // Use transpose_b = true.
    auto t_y = ttnn_fixed::matmul(t_a, t_b, false, true);
    xt::xarray<float> y = core::to_xtensor(t_y);

    // Expected: a * (b^T).
    xt::xarray<float> expected = xt::linalg::dot(a, xt::transpose(b));
    EXPECT_TRUE(xt::allclose(y, expected));
}

TEST_F(MatmulsTest, MatMulTransposeBoth) {
    xt::xarray<float> a = {{1, 2}, {3, 4}};
    xt::xarray<float> b = {{5, 6}, {7, 8}};

    auto t_a = core::from_xtensor(a, &autograd::ctx().get_device());
    auto t_b = core::from_xtensor(b, &autograd::ctx().get_device());

    // Use both transpositions.
    auto t_y = ttnn_fixed::matmul(t_a, t_b, true, true);
    xt::xarray<float> y = core::to_xtensor(t_y);

    // Expected: (a^T) * (b^T).
    xt::xarray<float> expected = xt::linalg::dot(xt::transpose(a), xt::transpose(b));
    EXPECT_TRUE(xt::allclose(y, expected));
}

TEST_F(MatmulsTest, MatMulBackwardNoTranspose) {
    // Create matrices and an output gradient.
    xt::xarray<float> a = {{1, 2}, {3, 4}};
    xt::xarray<float> b = {{5, 6}, {7, 8}};
    xt::xarray<float> out_grad = {{1, 1}, {1, 1}};

    // Convert to ttnn tensors.
    auto t_a = core::from_xtensor(a, &autograd::ctx().get_device());
    auto t_b = core::from_xtensor(b, &autograd::ctx().get_device());
    auto t_out_grad = core::from_xtensor(out_grad, &autograd::ctx().get_device());

    // Compute the backward pass.
    auto grads = matmul_backward(t_a, t_b, t_out_grad, false, false);
    xt::xarray<float> grad_a = core::to_xtensor(grads.first);
    xt::xarray<float> grad_b = core::to_xtensor(grads.second);

    // Expected gradients:
    // grad_a = out_grad * (b^T) and grad_b = (a^T) * out_grad.
    xt::xarray<float> expected_grad_a = xt::linalg::dot(out_grad, xt::transpose(b));
    xt::xarray<float> expected_grad_b = xt::linalg::dot(xt::transpose(a), out_grad);

    EXPECT_TRUE(xt::allclose(grad_a, expected_grad_a));
    EXPECT_TRUE(xt::allclose(grad_b, expected_grad_b));
}

TEST_F(MatmulsTest, MatMulBackwardTransposeA) {
    // Test backward with transpose_a = true.
    xt::xarray<float> a = {{1, 2}, {3, 4}};
    xt::xarray<float> b = {{5, 6}, {7, 8}};
    xt::xarray<float> out_grad = {{1, 1}, {1, 1}};

    auto t_a = core::from_xtensor(a, &autograd::ctx().get_device());
    auto t_b = core::from_xtensor(b, &autograd::ctx().get_device());
    auto t_out_grad = core::from_xtensor(out_grad, &autograd::ctx().get_device());

    auto grads = matmul_backward(t_a, t_b, t_out_grad, true, false);
    xt::xarray<float> grad_a = core::to_xtensor(grads.first);
    xt::xarray<float> grad_b = core::to_xtensor(grads.second);

    // For y = (a^T) * b:
    // Expected gradients:
    // grad_a = b * (out_grad)^T, and grad_b = a * out_grad.
    xt::xarray<float> expected_grad_a = xt::linalg::dot(b, xt::transpose(out_grad));
    xt::xarray<float> expected_grad_b = xt::linalg::dot(a, out_grad);

    EXPECT_TRUE(xt::allclose(grad_a, expected_grad_a));
    EXPECT_TRUE(xt::allclose(grad_b, expected_grad_b));
}

TEST_F(MatmulsTest, MatMulBackwardTransposeB) {
    // Test backward with transpose_b = true.
    xt::xarray<float> a = {{1, 2}, {3, 4}};
    xt::xarray<float> b = {{5, 6}, {7, 8}};
    xt::xarray<float> out_grad = {{1, 1}, {1, 1}};

    auto t_a = core::from_xtensor(a, &autograd::ctx().get_device());
    auto t_b = core::from_xtensor(b, &autograd::ctx().get_device());
    auto t_out_grad = core::from_xtensor(out_grad, &autograd::ctx().get_device());

    auto grads = matmul_backward(t_a, t_b, t_out_grad, false, true);
    xt::xarray<float> grad_a = core::to_xtensor(grads.first);
    xt::xarray<float> grad_b = core::to_xtensor(grads.second);

    // For y = a * (b^T):
    // Expected gradients:
    // grad_a = out_grad * b, and grad_b = (out_grad)^T * a.
    xt::xarray<float> expected_grad_a = xt::linalg::dot(out_grad, b);
    xt::xarray<float> expected_grad_b = xt::linalg::dot(xt::transpose(out_grad), a);

    EXPECT_TRUE(xt::allclose(grad_a, expected_grad_a));
    EXPECT_TRUE(xt::allclose(grad_b, expected_grad_b));
}

TEST_F(MatmulsTest, MatMulBackwardTransposeBoth) {
    // Test backward with both transpose flags true.
    xt::xarray<float> a = {{1, 2}, {3, 4}};
    xt::xarray<float> b = {{5, 6}, {7, 8}};
    xt::xarray<float> out_grad = {{1, 1}, {1, 1}};

    auto t_a = core::from_xtensor(a, &autograd::ctx().get_device());
    auto t_b = core::from_xtensor(b, &autograd::ctx().get_device());
    auto t_out_grad = core::from_xtensor(out_grad, &autograd::ctx().get_device());

    auto grads = matmul_backward(t_a, t_b, t_out_grad, true, true);
    xt::xarray<float> grad_a = core::to_xtensor(grads.first);
    xt::xarray<float> grad_b = core::to_xtensor(grads.second);

    // For y = (a^T) * (b^T):
    // Expected gradients:
    // grad_a = (b^T) * (out_grad)^T, and grad_b = (out_grad)^T * (a^T).
    xt::xarray<float> expected_grad_a = xt::linalg::dot(xt::transpose(b), xt::transpose(out_grad));
    xt::xarray<float> expected_grad_b = xt::linalg::dot(xt::transpose(out_grad), xt::transpose(a));

    EXPECT_TRUE(xt::allclose(grad_a, expected_grad_a));
    EXPECT_TRUE(xt::allclose(grad_b, expected_grad_b));
}

TEST_F(MatmulsTest, MatMulBackwardSkipsUnneededGradients) {
    xt::xarray<float> a = {{1, 2}, {3, 4}};
    xt::xarray<float> b = {{5, 6}, {7, 8}};
    xt::xarray<float> out_grad = {{1, 1}, {1, 1}};

    auto* device = &autograd::ctx().get_device();
    auto t_a = core::from_xtensor(a, device);
    auto t_b = core::from_xtensor(b, device);
    auto t_out_grad = core::from_xtensor(out_grad, device);

    for (const bool transpose_a : {false, true}) {
        for (const bool transpose_b : {false, true}) {
            const auto [expected_grad_a, expected_grad_b] = ::matmul_backward(a, b, out_grad, transpose_a, transpose_b);

            const auto [a_only_grad_a, a_only_grad_b] =
                matmul_backward(t_a, t_b, t_out_grad, transpose_a, transpose_b, true, false);
            EXPECT_TRUE(core::is_tensor_initialized(a_only_grad_a));
            EXPECT_FALSE(core::is_tensor_initialized(a_only_grad_b));
            EXPECT_TRUE(xt::allclose(core::to_xtensor(a_only_grad_a), expected_grad_a));

            const auto [b_only_grad_a, b_only_grad_b] =
                matmul_backward(t_a, t_b, t_out_grad, transpose_a, transpose_b, false, true);
            EXPECT_FALSE(core::is_tensor_initialized(b_only_grad_a));
            EXPECT_TRUE(core::is_tensor_initialized(b_only_grad_b));
            EXPECT_TRUE(xt::allclose(core::to_xtensor(b_only_grad_b), expected_grad_b));

            const auto [none_grad_a, none_grad_b] =
                matmul_backward(t_a, t_b, t_out_grad, transpose_a, transpose_b, false, false);
            EXPECT_FALSE(core::is_tensor_initialized(none_grad_a));
            EXPECT_FALSE(core::is_tensor_initialized(none_grad_b));
        }
    }
}

TEST_F(MatmulsTest, MatMulOpSkipsUnneededGradients) {
    xt::xarray<float> a_host = {{1, 2}, {3, 4}};
    xt::xarray<float> b_host = {{5, 6}, {7, 8}};
    xt::xarray<float> out_grad_host = {{1, 1}, {1, 1}};

    auto* device = &autograd::ctx().get_device();
    const auto t_a = core::from_xtensor(a_host, device);
    const auto t_b = core::from_xtensor(b_host, device);
    const auto t_out_grad = core::from_xtensor(out_grad_host, device);
    const auto [expected_grad_a, expected_grad_b] = ::matmul_backward(a_host, b_host, out_grad_host, false, true);

    auto measure_allocs = [&](bool a_grad, bool b_grad) {
        auto a = autograd::create_tensor(t_a, a_grad);
        auto b = autograd::create_tensor(t_b, b_grad);
        auto out = ops::matmul_op(a, b, /*transpose_a=*/false, /*transpose_b=*/true);
        out->set_grad(t_out_grad);
        utils::MemoryUsageTracker::clear();
        int64_t allocs = 0;
        {
            const auto guard = utils::MemoryUsageTracker::begin_capture();
            out->backward();
            utils::MemoryUsageTracker::end_capture("matmul_bw");
            allocs = utils::MemoryUsageTracker::get_dram_usage("matmul_bw").total_allocations;
        }
        EXPECT_EQ(a->is_grad_initialized(), a_grad);
        EXPECT_EQ(b->is_grad_initialized(), b_grad);
        if (a_grad) {
            EXPECT_TRUE(xt::allclose(core::to_xtensor(a->get_grad()), expected_grad_a));
        }
        if (b_grad) {
            EXPECT_TRUE(xt::allclose(core::to_xtensor(b->get_grad()), expected_grad_b));
        }
        autograd::ctx().reset_graph();
        return allocs;
    };

    // Warm backward programs so one-time kernel-binary allocations do not skew full_allocs.
    (void)measure_allocs(true, true);
    const int64_t full_allocs = measure_allocs(true, true);
    ASSERT_GT(full_allocs, 0);
    EXPECT_LT(measure_allocs(true, false), full_allocs);
    EXPECT_LT(measure_allocs(false, true), full_allocs);
}
}  // namespace ttml::ttnn_fixed::tests
