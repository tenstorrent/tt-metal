// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/swiglu_op.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>

#include "autograd/auto_context.hpp"
#include "core/random.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/ops/swiglu_elemwise_bw/swiglu_elemwise_bw.hpp"
#include "test_utils/glu_reference.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "test_utils/relative_l2.hpp"

class SwiGLUForwardTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ttml::autograd::ctx().open_device();
    }

    static void TearDownTestSuite() {
        ttml::autograd::ctx().close_device();
    }
};

class SwiGLUBackwardTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ttml::autograd::ctx().open_device();
    }

    static void TearDownTestSuite() {
        ttml::autograd::ctx().close_device();
    }
};

// ============================================================================
// Section 1: Shared reference helpers
// ============================================================================
// Contains xtensor reference implementations and reusable comparison helpers
// for SwiGLU forward and backward validation.
// ============================================================================

namespace {

// swigluoai with M3.1's constants (GluActivation's defaults).
const ttml::metal::GluActivation kSwigluOai{.kind = ttml::metal::GluActivationKind::SwigluOai};

// Sets an environment variable for one scope and restores its earlier value on the way out, also when a test throws.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : m_name(name) {
        if (const char* previous = std::getenv(name); previous != nullptr) {
            m_previous = previous;
        }
        setenv(name, value, /*overwrite=*/1);
    }
    ~ScopedEnv() {
        if (m_previous.has_value()) {
            setenv(m_name, m_previous->c_str(), /*overwrite=*/1);
        } else {
            unsetenv(m_name);
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* m_name;
    std::optional<std::string> m_previous;
};

// act(linear1, gate) element by element, from test_utils::glu_reference in float64. In ops::swiglu's names, linear1 =
// x @ w1^T goes through the activation and gate = x @ w3^T is the other branch.
xt::xarray<float> glu_h(
    const xt::xarray<float>& linear1, const xt::xarray<float>& gate, const ttml::metal::GluActivation& activation) {
    xt::xarray<float> h = xt::empty_like(linear1);
    for (size_t i = 0; i < linear1.size(); ++i) {
        h.flat(i) = static_cast<float>(ttml::test_utils::glu_reference(activation, linear1.flat(i), gate.flat(i)).h);
    }
    return h;
}

/**
 * Reference implementation of SwiGLU forward pass using xtensor
 * SwiGLU(x, w1, w2, w3) = act(x @ w1, x @ w3) @ w2, act = SiLU gating
 *
 * @param x  Input tensor [B, N, S, C]
 * @param w1 Weight tensor [1, 1, C, H]
 * @param w2 Weight tensor [1, 1, H, C]
 * @param w3 Weight tensor [1, 1, C, H]
 * @return   SwiGLU activation result [B, N, S, C]
 */
xt::xarray<float> swiglu_forward_reference(
    const xt::xarray<float>& x,
    const xt::xarray<float>& w1,
    const xt::xarray<float>& w2,
    const xt::xarray<float>& w3) {
    // Strip the first two singleton dimensions from weight tensors:
    auto w1_mat = xt::squeeze(w1, {0, 1});  // [C, H]
    auto w2_mat = xt::squeeze(w2, {0, 1});  // [H, C]
    auto w3_mat = xt::squeeze(w3, {0, 1});  // [C, H]

    // x @ w1: -> [B, N, S, H]
    auto xw1 = xt::xarray<float>(xt::linalg::tensordot(x, w1_mat, {3}, {0}));
    // x @ w3: -> [B, N, S, H]
    auto xw3 = xt::xarray<float>(xt::linalg::tensordot(x, w3_mat, {3}, {0}));

    // Gate: [B, N, S, H]
    auto gated = glu_h(xw1, xw3, ttml::metal::GluActivation{});

    // gated @ w2: -> [B, N, S, C]
    return xt::linalg::tensordot(gated, w2_mat, {3}, {0});
}

void CompareKernelVsReference(
    const xt::xarray<float>& input_data,
    const xt::xarray<float>& w1_data,
    const xt::xarray<float>& w2_data,
    const xt::xarray<float>& w3_data) {
    using namespace ttml;

    // Create input tensors for kernel implementation
    auto input_kernel = autograd::create_tensor(core::from_xtensor(input_data, &autograd::ctx().get_device()));
    // Canonical swiglu uses LinearLayer convention:
    // w1,w3 [H,D], w2 [D,H]. Convert from [1,1,D,H] / [1,1,H,D] test fixtures.
    auto w1_linear = xt::xarray<float>(xt::transpose(xt::squeeze(w1_data, {0, 1})));  // [H, D]
    auto w2_linear = xt::xarray<float>(xt::transpose(xt::squeeze(w2_data, {0, 1})));  // [D, H]
    auto w3_linear = xt::xarray<float>(xt::transpose(xt::squeeze(w3_data, {0, 1})));  // [H, D]
    auto w1_kernel = autograd::create_tensor(core::from_xtensor(w1_linear, &autograd::ctx().get_device()));
    auto w2_kernel = autograd::create_tensor(core::from_xtensor(w2_linear, &autograd::ctx().get_device()));
    auto w3_kernel = autograd::create_tensor(core::from_xtensor(w3_linear, &autograd::ctx().get_device()));

    // Forward pass - kernel implementation
    auto result_kernel = ops::swiglu(input_kernel, w1_kernel, w2_kernel, w3_kernel);
    result_kernel->get_value();
    auto result_kernel_xtensor = core::to_xtensor(result_kernel->get_value());

    // Forward pass - reference implementation
    auto result_reference = swiglu_forward_reference(input_data, w1_data, w2_data, w3_data);

    // Verify shapes match
    EXPECT_EQ(result_kernel_xtensor.shape(), result_reference.shape())
        << "Shape mismatch between kernel and reference results";
    // Verify both results are finite
    EXPECT_TRUE(xt::all(xt::isfinite(result_kernel_xtensor))) << "SwiGLU kernel result contains NaN or Inf values";
    EXPECT_TRUE(xt::all(xt::isfinite(result_reference))) << "SwiGLU reference result contains NaN or Inf values";

    // We validate using relative L2 error instead of elementwise allclose().
    //
    // SwiGLU involves two matmuls + SiLU, so the output magnitude scales with
    // hidden_dim and tensor size. Combined with BF16 internal math (≈1e-2 relative
    // noise per element), elementwise tolerances become unstable: they may fail on
    // large tensors (outliers) or fail on small ones (tiny reference values).
    //
    // Relative L2 is scale-invariant and reflects the total numerical deviation of
    // the tensor, giving consistent results across all shapes. A threshold of 0.01
    // is standard for BF16 vs FP32 reference comparisons.
    const float rel_l2 = test_utils::relative_l2(result_kernel_xtensor, result_reference);

    // Check the error bound.
    const float tolerance = 1e-2f;
    EXPECT_LT(rel_l2, tolerance) << "Relative L2 error too large: " << rel_l2 << " (expected < " << tolerance << ")";
}

/**
 * Helper function to test SwiGLU forward pass with given input shape
 *
 * @param input_shape Input tensor shape [B, N, S, C] where:
 *   - B: batch size
 *   - N: number of channels (usually 1 for transformers)
 *   - S: sequence length (height for transformers)
 *   - C: feature dimension (width/embedding dimension)
 * @param hidden_dim Hidden dimension for the weight matrices
 */
static void CompareKernelVsReferenceWithShape(const std::vector<uint32_t>& input_shape, const uint32_t hidden_dim) {
    using namespace ttml;

    // Generate random input data using parallel_generate.
    // Use non-zero-mean distribution [0, 1] so that outputs have meaningful magnitude;
    // zero-mean inputs (e.g. [-1, 1]) often yield near-zero outputs, making precision
    // checks less discriminating (see code review discussion on test faithfulness).
    auto& rng = autograd::ctx().get_generator();

    const float low = 0.0f;
    const float high = 1.0f;

    xt::xarray<float> input_data = xt::empty<float>(input_shape);
    core::parallel_generate<float>(
        input_data, [low, high]() { return std::uniform_real_distribution<float>(low, high); }, /* seed */ rng());

    // Create weight tensors: w1, w3 [1, 1, C, H], w2 [1, 1, H, C]
    const uint32_t input_dim = input_shape.back();
    std::vector<uint32_t> w1_w3_shape = {1, 1, input_dim, hidden_dim};
    std::vector<uint32_t> w2_shape = {1, 1, hidden_dim, input_dim};

    xt::xarray<float> w1_data = xt::empty<float>(w1_w3_shape);
    core::parallel_generate<float>(
        w1_data, [low, high]() { return std::uniform_real_distribution<float>(low, high); }, /* seed */ rng());

    xt::xarray<float> w2_data = xt::empty<float>(w2_shape);
    core::parallel_generate<float>(
        w2_data, [low, high]() { return std::uniform_real_distribution<float>(low, high); }, /* seed */ rng());
    xt::xarray<float> w3_data = xt::empty<float>(w1_w3_shape);
    core::parallel_generate<float>(
        w3_data, [low, high]() { return std::uniform_real_distribution<float>(low, high); }, /* seed */ rng());

    CompareKernelVsReference(input_data, w1_data, w2_data, w3_data);
}

std::pair<xt::xarray<float>, xt::xarray<float>> swiglu_elemwise_bw_reference(
    const xt::xarray<float>& gate,
    const xt::xarray<float>& up,
    const xt::xarray<float>& dL_dh,
    const ttml::metal::GluActivation& activation = {}) {
    xt::xarray<float> dgate = xt::empty_like(gate);
    xt::xarray<float> dup = xt::empty_like(up);
    for (size_t i = 0; i < gate.size(); ++i) {
        const auto element = ttml::test_utils::glu_reference(activation, gate.flat(i), up.flat(i));
        dgate.flat(i) = static_cast<float>(dL_dh.flat(i) * element.dh_dgate);
        dup.flat(i) = static_cast<float>(dL_dh.flat(i) * element.dh_dup);
    }
    return {dgate, dup};
}

struct SwigluBackwardReference {
    xt::xarray<float> out;
    xt::xarray<float> linear1;
    xt::xarray<float> gate;
    xt::xarray<float> dL_dprod;
    xt::xarray<float> dL_dlinear1;
    xt::xarray<float> dL_dgate;
    xt::xarray<float> dL_dx;
    xt::xarray<float> dL_dw1;
    xt::xarray<float> dL_dw2;
    xt::xarray<float> dL_dw3;
};

xt::xarray<float> flatten_to_2d(const xt::xarray<float>& tensor) {
    const size_t trailing = tensor.shape().back();
    const size_t leading = tensor.size() / trailing;
    return xt::xarray<float>(xt::reshape_view(tensor, {leading, trailing}));
}

SwigluBackwardReference build_swiglu_backward_reference(
    const xt::xarray<float>& input,
    const xt::xarray<float>& w1,
    const xt::xarray<float>& w2,
    const xt::xarray<float>& w3,
    const ttml::metal::GluActivation& activation) {
    // ops::swiglu uses matmul(x, w*, false, true), so linear projections use w*.T
    auto linear1 = xt::xarray<float>(xt::linalg::tensordot(input, xt::transpose(w1), {3}, {0}));
    auto gate = xt::xarray<float>(xt::linalg::tensordot(input, xt::transpose(w3), {3}, {0}));
    auto gated = glu_h(linear1, gate, activation);
    auto out = xt::xarray<float>(xt::linalg::tensordot(gated, xt::transpose(w2), {3}, {0}));

    auto dL_dout = xt::ones_like(out);
    auto dL_dprod = xt::xarray<float>(xt::linalg::tensordot(dL_dout, w2, {3}, {0}));
    auto [dL_dlinear1, dL_dgate] = swiglu_elemwise_bw_reference(linear1, gate, dL_dprod, activation);

    auto dL_dx_from_w1 = xt::xarray<float>(xt::linalg::tensordot(dL_dlinear1, w1, {3}, {0}));
    auto dL_dx_from_w3 = xt::xarray<float>(xt::linalg::tensordot(dL_dgate, w3, {3}, {0}));
    auto dL_dx = dL_dx_from_w1 + dL_dx_from_w3;

    auto dL_dw1 =
        xt::xarray<float>(xt::linalg::dot(xt::transpose(flatten_to_2d(dL_dlinear1)), flatten_to_2d(input)));  // [H, D]
    auto dL_dw2 =
        xt::xarray<float>(xt::linalg::dot(xt::transpose(flatten_to_2d(dL_dout)), flatten_to_2d(gated)));  // [D, H]
    auto dL_dw3 =
        xt::xarray<float>(xt::linalg::dot(xt::transpose(flatten_to_2d(dL_dgate)), flatten_to_2d(input)));  // [H, D]

    return SwigluBackwardReference{
        .out = std::move(out),
        .linear1 = std::move(linear1),
        .gate = std::move(gate),
        .dL_dprod = std::move(dL_dprod),
        .dL_dlinear1 = std::move(dL_dlinear1),
        .dL_dgate = std::move(dL_dgate),
        .dL_dx = std::move(dL_dx),
        .dL_dw1 = std::move(dL_dw1),
        .dL_dw2 = std::move(dL_dw2),
        .dL_dw3 = std::move(dL_dw3)};
}

// ops::swiglu's output and its four gradients (dL/dout = 1), and swiglu_elemwise_bw run on the reference's own
// intermediates, against the reference. w1 and w3 are [H, D], w2 is [D, H].
void CompareSwiGLUBackward(
    const xt::xarray<float>& input_data,
    const xt::xarray<float>& w1_data,
    const xt::xarray<float>& w2_data,
    const xt::xarray<float>& w3_data,
    const ttml::metal::GluActivation& activation) {
    using namespace ttml;

    auto* device = &autograd::ctx().get_device();
    auto ref = build_swiglu_backward_reference(input_data, w1_data, w2_data, w3_data, activation);

    // Full op run (forward + full backward grads)
    auto x = autograd::create_tensor(core::from_xtensor(input_data, device), /*requires_grad=*/true);
    auto w1 = autograd::create_tensor(core::from_xtensor(w1_data, device), /*requires_grad=*/true);
    auto w2 = autograd::create_tensor(core::from_xtensor(w2_data, device), /*requires_grad=*/true);
    auto w3 = autograd::create_tensor(core::from_xtensor(w3_data, device), /*requires_grad=*/true);

    auto out = ops::swiglu(x, w1, w2, w3, /*dropout_prob=*/0.0F, activation);
    auto out_kernel = core::to_xtensor(out->get_value());
    out->set_grad(core::ones_like(out->get_value()));
    out->backward();

    auto dx_kernel = core::to_xtensor(x->get_grad());
    auto dw1_kernel = core::to_xtensor(w1->get_grad());
    auto dw2_kernel = core::to_xtensor(w2->get_grad());
    auto dw3_kernel = core::to_xtensor(w3->get_grad());
    autograd::ctx().reset_graph();

    // Elemwise BW kernel run on the same reference intermediates.
    auto linear1_tt = core::from_xtensor(ref.linear1, device);
    auto gate_tt = core::from_xtensor(ref.gate, device);
    auto dL_dprod_tt = core::from_xtensor(ref.dL_dprod, device);
    auto elemwise_result = metal::swiglu_elemwise_bw(linear1_tt, gate_tt, dL_dprod_tt, activation);
    auto dL_dlinear1_kernel = core::to_xtensor(elemwise_result.dgate);
    auto dL_dgate_kernel = core::to_xtensor(elemwise_result.dup);

    const float tol = 1e-2f;
    EXPECT_LT(test_utils::relative_l2(out_kernel, ref.out), tol) << "forward mismatch";
    EXPECT_LT(test_utils::relative_l2(dL_dlinear1_kernel, ref.dL_dlinear1), tol)
        << "swiglu_elemwise_bw dL_dlinear1 mismatch";
    EXPECT_LT(test_utils::relative_l2(dL_dgate_kernel, ref.dL_dgate), tol) << "swiglu_elemwise_bw dL_dgate mismatch";
    EXPECT_LT(test_utils::relative_l2(dx_kernel, ref.dL_dx), tol) << "dL/dx mismatch";
    EXPECT_LT(test_utils::relative_l2(dw1_kernel, ref.dL_dw1), tol) << "dL/dW1 mismatch";
    EXPECT_LT(test_utils::relative_l2(dw2_kernel, ref.dL_dw2), tol) << "dL/dW2 mismatch";
    EXPECT_LT(test_utils::relative_l2(dw3_kernel, ref.dL_dw3), tol) << "dL/dW3 mismatch";
}

void CompareSwiGLUBackwardAgainstReference(
    const std::vector<uint32_t>& input_shape, uint32_t hidden_dim, const ttml::metal::GluActivation& activation = {}) {
    using namespace ttml;

    auto& rng = autograd::ctx().get_generator();

    const uint32_t input_dim = input_shape.back();
    const float act_std = 1.0f;
    const float w13_std = 1.0f / std::sqrt(static_cast<float>(input_dim));
    const float w2_std = 1.0f / std::sqrt(static_cast<float>(hidden_dim));

    xt::xarray<float> input_data = xt::empty<float>(input_shape);
    core::parallel_generate<float>(
        input_data, [act_std]() { return std::normal_distribution<float>(0.0f, act_std); }, rng());

    std::vector<uint32_t> w13_shape = {hidden_dim, input_dim};  // [H, D]
    std::vector<uint32_t> w2_shape = {input_dim, hidden_dim};   // [D, H]
    xt::xarray<float> w1_data = xt::empty<float>(w13_shape);
    core::parallel_generate<float>(
        w1_data, [w13_std]() { return std::normal_distribution<float>(0.0f, w13_std); }, rng());
    xt::xarray<float> w2_data = xt::empty<float>(w2_shape);
    core::parallel_generate<float>(
        w2_data, [w2_std]() { return std::normal_distribution<float>(0.0f, w2_std); }, rng());
    xt::xarray<float> w3_data = xt::empty<float>(w13_shape);
    core::parallel_generate<float>(
        w3_data, [w13_std]() { return std::normal_distribution<float>(0.0f, w13_std); }, rng());

    CompareSwiGLUBackward(input_data, w1_data, w2_data, w3_data, activation);
}

}  // namespace

// ============================================================================
// Section 2: Forward suite (SwiGLUForwardTest)
// ============================================================================

TEST_F(SwiGLUForwardTest, Basic_1x1x32x32) {
    CompareKernelVsReferenceWithShape({1, 1, 32, 32}, 32);
}
TEST_F(SwiGLUForwardTest, MultiTile_1x1x32x64) {
    CompareKernelVsReferenceWithShape({1, 1, 32, 64}, 64);
}
TEST_F(SwiGLUForwardTest, MultiTile_1x1x64x32) {
    CompareKernelVsReferenceWithShape({1, 1, 64, 32}, 32);
}
TEST_F(SwiGLUForwardTest, MultiBatch_8x1x32x32) {
    CompareKernelVsReferenceWithShape({8, 1, 32, 32}, 32);
}
TEST_F(SwiGLUForwardTest, Medium_2x1x32x128) {
    CompareKernelVsReferenceWithShape({2, 1, 32, 128}, 128);
}
TEST_F(SwiGLUForwardTest, Large_4x1x64x256) {
    CompareKernelVsReferenceWithShape({4, 1, 64, 256}, 256);
}

TEST_F(SwiGLUForwardTest, RepeatedRuns_NoHang) {
    for (int iteration = 0; iteration < 3; ++iteration) {
        CompareKernelVsReferenceWithShape({100, 1, 32, 64}, 128);
    }
}

TEST_F(SwiGLUForwardTest, NIGHTLY_Large_2x1x128x512) {
    CompareKernelVsReferenceWithShape({2, 1, 128, 512}, 512);
}
TEST_F(SwiGLUForwardTest, NIGHTLY_VeryLarge_1x1x1024x1024) {
    CompareKernelVsReferenceWithShape({1, 1, 1024, 1024}, 1024);
}
TEST_F(SwiGLUForwardTest, NIGHTLY_NanoLlama_64x1x256x384) {
    CompareKernelVsReferenceWithShape({64, 1, 256, 384}, 1024);
}
TEST_F(SwiGLUForwardTest, UnbalancedWorkload_57x1x32x32) {
    CompareKernelVsReferenceWithShape({57, 1, 32, 32}, 32);
}

// Shape validation tests.
TEST_F(SwiGLUForwardTest, ShapeMismatch_W1WrongTrailingDims) {
    using namespace ttml;

    const size_t embed_dim = 64;
    const size_t hidden_dim = 128;

    std::vector<size_t> input_shape = {1, 1, 32, embed_dim};
    std::vector<size_t> w1_wrong_shape = {hidden_dim, embed_dim / 2};
    std::vector<size_t> w2_shape = {embed_dim, hidden_dim};
    std::vector<size_t> w3_shape = {hidden_dim, embed_dim};

    xt::xarray<float> input_data = xt::ones<float>(input_shape);
    xt::xarray<float> w1_wrong = xt::ones<float>(w1_wrong_shape);
    xt::xarray<float> w2_data = xt::ones<float>(w2_shape);
    xt::xarray<float> w3_data = xt::ones<float>(w3_shape);

    auto input = autograd::create_tensor(core::from_xtensor(input_data, &autograd::ctx().get_device()));
    auto w1 = autograd::create_tensor(core::from_xtensor(w1_wrong, &autograd::ctx().get_device()));
    auto w2 = autograd::create_tensor(core::from_xtensor(w2_data, &autograd::ctx().get_device()));
    auto w3 = autograd::create_tensor(core::from_xtensor(w3_data, &autograd::ctx().get_device()));

    testing::internal::CaptureStdout();
    EXPECT_THROW(ops::swiglu(input, w1, w2, w3), std::exception);
    testing::internal::GetCapturedStdout();
}

TEST_F(SwiGLUForwardTest, ShapeMismatch_W3DoesntMatchW1) {
    using namespace ttml;

    const size_t embed_dim = 64;
    const size_t hidden_dim = 128;

    std::vector<size_t> input_shape = {1, 1, 32, embed_dim};
    std::vector<size_t> w1_shape = {hidden_dim, embed_dim};
    std::vector<size_t> w2_shape = {embed_dim, hidden_dim};
    std::vector<size_t> w3_wrong_shape = {hidden_dim * 2, embed_dim};

    xt::xarray<float> input_data = xt::ones<float>(input_shape);
    xt::xarray<float> w1_data = xt::ones<float>(w1_shape);
    xt::xarray<float> w2_data = xt::ones<float>(w2_shape);
    xt::xarray<float> w3_wrong = xt::ones<float>(w3_wrong_shape);

    auto input = autograd::create_tensor(core::from_xtensor(input_data, &autograd::ctx().get_device()));
    auto w1 = autograd::create_tensor(core::from_xtensor(w1_data, &autograd::ctx().get_device()));
    auto w2 = autograd::create_tensor(core::from_xtensor(w2_data, &autograd::ctx().get_device()));
    auto w3 = autograd::create_tensor(core::from_xtensor(w3_wrong, &autograd::ctx().get_device()));

    testing::internal::CaptureStdout();
    EXPECT_THROW(ops::swiglu(input, w1, w2, w3), std::exception);
    testing::internal::GetCapturedStdout();
}

TEST_F(SwiGLUForwardTest, ShapeMismatch_W2WrongDimensions) {
    using namespace ttml;

    const size_t embed_dim = 64;
    const size_t hidden_dim = 128;

    std::vector<size_t> input_shape = {1, 1, 32, embed_dim};
    std::vector<size_t> w1_shape = {hidden_dim, embed_dim};
    std::vector<size_t> w2_wrong_shape = {hidden_dim};
    std::vector<size_t> w3_shape = {hidden_dim, embed_dim};

    xt::xarray<float> input_data = xt::ones<float>(input_shape);
    xt::xarray<float> w1_data = xt::ones<float>(w1_shape);
    xt::xarray<float> w2_wrong = xt::ones<float>(w2_wrong_shape);
    xt::xarray<float> w3_data = xt::ones<float>(w3_shape);

    auto input = autograd::create_tensor(core::from_xtensor(input_data, &autograd::ctx().get_device()));
    auto w1 = autograd::create_tensor(core::from_xtensor(w1_data, &autograd::ctx().get_device()));
    auto w2 = autograd::create_tensor(core::from_xtensor(w2_wrong, &autograd::ctx().get_device()));
    auto w3 = autograd::create_tensor(core::from_xtensor(w3_data, &autograd::ctx().get_device()));

    testing::internal::CaptureStdout();
    EXPECT_THROW(ops::swiglu(input, w1, w2, w3), std::exception);
    testing::internal::GetCapturedStdout();
}

// TTML_SWIGLU_FORCE_COMPOSITE switches swiglu to swiglu_composite, which computes SiLU only: swigluoai has to fail
// there rather than run as SiLU.
TEST_F(SwiGLUForwardTest, ForcedCompositeRejectsSwigluOai) {
    using namespace ttml;
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    const ScopedEnv force_composite("TTML_SWIGLU_FORCE_COMPOSITE", "1");

    auto* device = &autograd::ctx().get_device();
    auto ones = [device](const std::vector<size_t>& shape) {
        return autograd::create_tensor(core::from_xtensor(xt::xarray<float>(xt::ones<float>(shape)), device));
    };
    auto x = ones({1, 1, 32, 32});
    auto w1 = ones({32, 32});
    auto w2 = ones({32, 32});
    auto w3 = ones({32, 32});
    EXPECT_THAT(
        [&] { (void)ops::swiglu(x, w1, w2, w3, /*dropout_prob=*/0.0F, kSwigluOai); },
        ThrowsMessage<std::runtime_error>(HasSubstr("TTML_SWIGLU_FORCE_COMPOSITE runs SiLU only")));
}

// ============================================================================
// Section 3: Backward suite (SwiGLUBackwardTest)
// ============================================================================
// Full backward equivalence against xtensor reference.
TEST_F(SwiGLUBackwardTest, BackwardAccuracy_1x1x32x32) {
    CompareSwiGLUBackwardAgainstReference({1, 1, 32, 32}, 32);
}
TEST_F(SwiGLUBackwardTest, BackwardAccuracy_1x1x32x64) {
    CompareSwiGLUBackwardAgainstReference({1, 1, 32, 64}, 64);
}
TEST_F(SwiGLUBackwardTest, BackwardAccuracy_8x1x32x32) {
    CompareSwiGLUBackwardAgainstReference({8, 1, 32, 32}, 32);
}
TEST_F(SwiGLUBackwardTest, BackwardAccuracy_2x1x32x128) {
    CompareSwiGLUBackwardAgainstReference({2, 1, 32, 128}, 128);
}
TEST_F(SwiGLUBackwardTest, BackwardAccuracy_4x1x64x256) {
    CompareSwiGLUBackwardAgainstReference({4, 1, 64, 256}, 256);
}

// swigluoai at M3.1's constants on the random values above, where its clamps at +-7 are out of reach.
TEST_F(SwiGLUBackwardTest, SwigluOai_BackwardAccuracy_2x1x32x128) {
    CompareSwiGLUBackwardAgainstReference({2, 1, 32, 128}, 128, kSwigluOai);
}

// swigluoai with other constants on values beyond and exactly at both limits. Every input row is a single 1, so
// linear1 and gate are columns of w1 and w3, exact on the device: bf16 rounding cannot move a value across a limit.
TEST_F(SwiGLUBackwardTest, SwigluOai_ClampedValues_1x1x64x64) {
    using namespace ttml;

    constexpr float kLimit = 4.0F;
    const metal::GluActivation activation{.kind = metal::GluActivationKind::SwigluOai, .alpha = 1.0F, .limit = kLimit};
    constexpr uint32_t kRows = 64U;
    constexpr uint32_t kDim = 64U;
    constexpr uint32_t kHidden = 64U;

    xt::xarray<float> input = xt::zeros<float>({1U, 1U, kRows, kDim});
    for (uint32_t row = 0; row < kRows; ++row) {
        input(0U, 0U, row, row % kDim) = 1.0F;
    }
    auto& rng = autograd::ctx().get_generator();
    const std::vector<uint32_t> w13_shape = {kHidden, kDim};  // [H, D]
    const std::vector<uint32_t> w2_shape = {kDim, kHidden};   // [D, H]
    auto w1 = test_utils::round_to_bf16(test_utils::make_uniform_xarray<float>(w13_shape, -6.0F, 6.0F, rng()));
    auto w3 = test_utils::round_to_bf16(test_utils::make_uniform_xarray<float>(w13_shape, -6.0F, 6.0F, rng()));
    auto w2 = test_utils::round_to_bf16(test_utils::make_uniform_xarray<float>(w2_shape, -0.25F, 0.25F, rng()));
    // Gates exactly at the limit (hidden unit 0), ups exactly at the limit and at minus the limit (units 1 and 2).
    xt::view(w1, 0, xt::all()) = kLimit;
    xt::view(w3, 1, xt::all()) = kLimit;
    xt::view(w3, 2, xt::all()) = -kLimit;
    // Each clamp acts on more than 1% of the elements, or a missing one would pass unnoticed.
    const auto share = [](const xt::xarray<float>& values, const auto& predicate) {
        return static_cast<double>(std::count_if(values.begin(), values.end(), predicate)) /
               static_cast<double>(values.size());
    };
    ASSERT_GT(share(w1, [](float value) { return value > kLimit; }), 0.01) << "gates above the limit";
    ASSERT_GT(share(w3, [](float value) { return value > kLimit; }), 0.01) << "ups above the limit";
    ASSERT_GT(share(w3, [](float value) { return value < -kLimit; }), 0.01) << "ups below minus the limit";

    CompareSwiGLUBackward(input, w1, w2, w3, activation);
}
TEST_F(SwiGLUBackwardTest, NIGHTLY_BackwardAccuracy_2x1x128x512) {
    CompareSwiGLUBackwardAgainstReference({2, 1, 128, 512}, 512);
}
TEST_F(SwiGLUBackwardTest, NIGHTLY_BackwardAccuracy_1x1x1024x1024) {
    CompareSwiGLUBackwardAgainstReference({1, 1, 1024, 1024}, 1024);
}
TEST_F(SwiGLUBackwardTest, NIGHTLY_BackwardAccuracy_32x1x256x384) {
    CompareSwiGLUBackwardAgainstReference({32, 1, 256, 384}, 1024);
}

// ============================================================================
// Section 4: Backward nightly-only stress coverage
// ============================================================================
// Extra non-aligned and very large backward cases kept under NIGHTLY to avoid
// inflating default test runtime.
// ============================================================================

TEST_F(SwiGLUBackwardTest, ElemwiseBw_NonAligned_1x1x32x48) {
    CompareSwiGLUBackwardAgainstReference({1, 1, 32, 48}, 48);
}
TEST_F(SwiGLUBackwardTest, ElemwiseBw_NonAligned_2x1x32x96) {
    CompareSwiGLUBackwardAgainstReference({2, 1, 32, 96}, 96);
}
TEST_F(SwiGLUBackwardTest, NIGHTLY_ElemwiseBw_NonAligned_1x1x64x160) {
    CompareSwiGLUBackwardAgainstReference({1, 1, 64, 160}, 160);
}
TEST_F(SwiGLUBackwardTest, NIGHTLY_ElemwiseBw_NonAlignedH_1x1x48x64) {
    CompareSwiGLUBackwardAgainstReference({1, 1, 48, 64}, 64);
}
TEST_F(SwiGLUBackwardTest, NIGHTLY_ElemwiseBw_NonAlignedH_4x1x96x128) {
    CompareSwiGLUBackwardAgainstReference({4, 1, 96, 128}, 128);
}
TEST_F(SwiGLUBackwardTest, NIGHTLY_ElemwiseBw_VeryLarge_1x1x1024x1024) {
    CompareSwiGLUBackwardAgainstReference({1, 1, 1024, 1024}, 1024);
}

// ============================================================================
// Section 5: metal::swiglu_elemwise_bw program-cache hits
// ============================================================================
// A launch whose specs match a cached program reuses it, and only the buffer addresses of the new
// tensors are patched in. Each test clears the cache so that its first launch is the miss, and keeps
// every tensor of the earlier launches alive so that a later launch cannot land on a freed address:
// the hit must read and write the new buffers and leave the earlier ones untouched. Production runs the
// op in place (dgate overwrites gate, swiglu_op.cpp and moe_ffn_swiglu_op.cpp), so that pattern
// is covered on its own, after launches that preallocate differently, and on a batched shape that leaves
// most of the grid idle.
// ============================================================================

namespace {

using ttml::test_utils::device_with_empty_program_cache;
using ttml::test_utils::expect_unchanged;
using ttml::test_utils::two_core_group_rows_shape;
using ttml::test_utils::zeros_on_device;

// The outputs a launch hands to the op instead of letting it allocate them.
enum class ElemwiseBwOutputs { Allocated, InPlace, PreallocatedDGate, PreallocatedDUp, PreallocatedBoth };

std::string to_string(ElemwiseBwOutputs outputs) {
    switch (outputs) {
        case ElemwiseBwOutputs::Allocated: return "allocated outputs";
        case ElemwiseBwOutputs::InPlace: return "dgate in place over gate";
        case ElemwiseBwOutputs::PreallocatedDGate: return "preallocated dgate";
        case ElemwiseBwOutputs::PreallocatedDUp: return "preallocated dup";
        case ElemwiseBwOutputs::PreallocatedBoth: return "both outputs preallocated";
    }
    return "unknown";
}

struct ElemwiseBwLaunch {
    ElemwiseBwOutputs outputs = ElemwiseBwOutputs::Allocated;
    ttnn::Tensor gate;
    ttnn::Tensor up;
    ttnn::Tensor dL_dh;
    xt::xarray<float> gate_stored;  // what the kernels read: the values rounded to bf16
    xt::xarray<float> up_stored;
    xt::xarray<float> dL_dh_stored;
    ttml::metal::SwigluElemwiseBwResult result;
    xt::xarray<float> dgate_result;  // read back right after the launch
    xt::xarray<float> dup_result;
    size_t entries_added = 0;  // program-cache entries the launch added
};

// Launches swiglu_elemwise_bw on fresh inputs of `shape`, handing it the `outputs` pattern, and checks
// both outputs against the reference.
ElemwiseBwLaunch launch_elemwise_bw(
    const std::vector<uint32_t>& shape, uint32_t seed, ElemwiseBwOutputs outputs, const std::string& label) {
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();

    ElemwiseBwLaunch launch;
    launch.outputs = outputs;
    launch.gate = core::from_xtensor(test_utils::make_uniform_xarray<float>(shape, -3.0F, 3.0F, seed), device);
    launch.up = core::from_xtensor(test_utils::make_uniform_xarray<float>(shape, -2.0F, 2.0F, seed + 1U), device);
    launch.dL_dh = core::from_xtensor(test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed + 2U), device);
    launch.gate_stored = core::to_xtensor(launch.gate);
    launch.up_stored = core::to_xtensor(launch.up);
    launch.dL_dh_stored = core::to_xtensor(launch.dL_dh);

    std::optional<ttnn::Tensor> preallocated_dgate;
    std::optional<ttnn::Tensor> preallocated_dup;
    if (outputs == ElemwiseBwOutputs::InPlace) {
        preallocated_dgate = launch.gate;
    }
    if (outputs == ElemwiseBwOutputs::PreallocatedDGate || outputs == ElemwiseBwOutputs::PreallocatedBoth) {
        preallocated_dgate = zeros_on_device(shape);
    }
    if (outputs == ElemwiseBwOutputs::PreallocatedDUp || outputs == ElemwiseBwOutputs::PreallocatedBoth) {
        preallocated_dup = zeros_on_device(shape);
    }

    const auto entries_before = device->num_program_cache_entries();
    launch.result = metal::swiglu_elemwise_bw(
        launch.gate,
        launch.up,
        launch.dL_dh,
        /*activation=*/{},
        preallocated_dgate,
        preallocated_dup);
    launch.entries_added = device->num_program_cache_entries() - entries_before;

    if (preallocated_dgate.has_value()) {
        EXPECT_EQ(launch.result.dgate.buffer()->address(), preallocated_dgate->buffer()->address())
            << label << ": dgate must be the preallocated tensor";
    }
    if (preallocated_dup.has_value()) {
        EXPECT_EQ(launch.result.dup.buffer()->address(), preallocated_dup->buffer()->address())
            << label << ": dup must be the preallocated tensor";
    }
    launch.dgate_result = core::to_xtensor(preallocated_dgate.value_or(launch.result.dgate));
    launch.dup_result = core::to_xtensor(preallocated_dup.value_or(launch.result.dup));

    const auto [expected_dgate, expected_dup] =
        swiglu_elemwise_bw_reference(launch.gate_stored, launch.up_stored, launch.dL_dh_stored);
    const float tol = 1e-2f;
    EXPECT_LT(test_utils::relative_l2(launch.dgate_result, expected_dgate), tol) << label << ": dgate mismatch";
    EXPECT_LT(test_utils::relative_l2(launch.dup_result, expected_dup), tol) << label << ": dup mismatch";
    return launch;
}

// Every tensor of `launch` still holds what it held right after the launch.
void expect_launch_unchanged(const ElemwiseBwLaunch& launch, const std::string& label) {
    if (launch.outputs != ElemwiseBwOutputs::InPlace) {  // in place, gate is dgate, checked below
        expect_unchanged(launch.gate, launch.gate_stored, label + " gate");
    }
    expect_unchanged(launch.up, launch.up_stored, label + " up");
    expect_unchanged(launch.dL_dh, launch.dL_dh_stored, label + " dL_dh");
    expect_unchanged(launch.result.dgate, launch.dgate_result, label + " dgate");
    expect_unchanged(launch.result.dup, launch.dup_result, label + " dup");
}

void expect_distinct_buffers(const ElemwiseBwLaunch& a, const ElemwiseBwLaunch& b) {
    EXPECT_NE(b.gate.buffer()->address(), a.gate.buffer()->address());
    EXPECT_NE(b.up.buffer()->address(), a.up.buffer()->address());
    EXPECT_NE(b.dL_dh.buffer()->address(), a.dL_dh.buffer()->address());
    EXPECT_NE(b.result.dgate.buffer()->address(), a.result.dgate.buffer()->address());
    EXPECT_NE(b.result.dup.buffer()->address(), a.result.dup.buffer()->address());
}

// Launches the patterns in order on fresh inputs of the same specs, every launch alive until the end. A
// pattern that already ran in this sequence must hit its cached program; a new pattern may or may not,
// depending on whether the cache keys on which outputs are preallocated, and must write its own outputs
// either way.
void run_elemwise_bw_pattern_sequence(const std::vector<ElemwiseBwOutputs>& patterns, uint32_t seed) {
    device_with_empty_program_cache();
    const auto shape = two_core_group_rows_shape(32U);

    std::vector<ElemwiseBwLaunch> launches;
    std::set<ElemwiseBwOutputs> launched;
    for (size_t i = 0; i < patterns.size(); ++i) {
        const auto label = "launch " + std::to_string(i) + " (" + to_string(patterns[i]) + ")";
        launches.push_back(launch_elemwise_bw(shape, seed + 10U * static_cast<uint32_t>(i), patterns[i], label));
        if (i == 0U) {
            ASSERT_GT(launches.back().entries_added, 0U) << "the first launch must compile a program";
        } else {
            expect_distinct_buffers(launches[i - 1U], launches[i]);
            if (launched.contains(patterns[i])) {
                EXPECT_EQ(launches.back().entries_added, 0U) << label << " must reuse the program of the same pattern";
            }
        }
        launched.insert(patterns[i]);
    }
    for (size_t i = 0; i < launches.size(); ++i) {
        expect_launch_unchanged(launches[i], "launch " + std::to_string(i));
    }
}

// Launch A compiles the program of `outputs`; launch B, on new inputs of the same specs while launch A's tensors stay
// alive, must reuse it.
void run_hit_after_miss(
    const std::vector<uint32_t>& shape, ElemwiseBwOutputs outputs, uint32_t seed_a, uint32_t seed_b) {
    device_with_empty_program_cache();
    const bool in_place = outputs == ElemwiseBwOutputs::InPlace;
    const auto a = launch_elemwise_bw(shape, seed_a, outputs, in_place ? "launch A (in place)" : "launch A");
    ASSERT_GT(a.entries_added, 0U) << "the first launch must compile a program";
    const auto b = launch_elemwise_bw(
        shape, seed_b, outputs, in_place ? "launch B (in place, cache hit)" : "launch B (cache hit)");
    EXPECT_EQ(b.entries_added, 0U) << "launch B must reuse launch A's program";
    expect_distinct_buffers(a, b);
    expect_launch_unchanged(a, "launch A");
}

}  // namespace

TEST_F(SwiGLUBackwardTest, ElemwiseBw_CacheHitReadsFreshBuffers_TwoCoreGroups) {
    run_hit_after_miss(two_core_group_rows_shape(64U), ElemwiseBwOutputs::Allocated, 101U, 201U);
}

// The production call: dgate is written over gate, so gate's buffer appears twice among the
// op's tensors.
TEST_F(SwiGLUBackwardTest, ElemwiseBw_InPlaceCacheHit_TwoCoreGroups) {
    run_hit_after_miss(two_core_group_rows_shape(64U), ElemwiseBwOutputs::InPlace, 301U, 401U);
}

// The production call on fewer tile-rows than any grid has cores: two batch entries of 71 rows pad to
// 2 * 3 = 6 tile-rows, one per core. The hit must patch exactly those six cores; on the full-grid shapes
// above, a walk over logical tile-rows (4 here), one batch entry (3) or tiles (12) patches the same cores.
TEST_F(SwiGLUBackwardTest, ElemwiseBw_InPlaceCacheHit_BatchedPartialGrid) {
    run_hit_after_miss({2U, 1U, 71U, 64U}, ElemwiseBwOutputs::InPlace, 701U, 801U);
}

// Allocated outputs first, then the production in-place call and every preallocation pattern. The last
// two launches repeat the dup patterns, so that they hit the programs those patterns compiled when
// the cache keys on which outputs are preallocated.
TEST_F(SwiGLUBackwardTest, ElemwiseBw_PreallocatedOutputsAfterAllocatedOutputs_TwoCoreGroups) {
    using enum ElemwiseBwOutputs;
    run_elemwise_bw_pattern_sequence(
        {Allocated,
         InPlace,
         InPlace,
         PreallocatedDGate,
         PreallocatedDUp,
         PreallocatedBoth,
         Allocated,
         PreallocatedDUp,
         PreallocatedBoth},
        501U);
}

// A preallocated output first, then patterns that hand the op fewer or different tensors.
TEST_F(SwiGLUBackwardTest, ElemwiseBw_AllocatedOutputsAfterPreallocatedOutputs_TwoCoreGroups) {
    using enum ElemwiseBwOutputs;
    run_elemwise_bw_pattern_sequence({PreallocatedDGate, Allocated, PreallocatedDUp, InPlace, PreallocatedDGate}, 601U);
}
