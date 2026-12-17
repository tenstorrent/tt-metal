// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/moe_ffn_swiglu_op.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/common/glu/glu_activation.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"

namespace {

constexpr uint32_t kTile = 32;

class MoeFfnSwigluForwardTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ttml::autograd::ctx().open_device();
    }
    static void TearDownTestSuite() {
        ttml::autograd::ctx().close_device();
    }
    void SetUp() override {
        if (ttml::autograd::ctx().get_device().arch() != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "moe_ffn_swiglu is only supported on Blackhole.";
        }
    }
};

// CPU reference: for each expert slice X_e, compute
// (silu(X_e @ W_gate_e^T) * (X_e @ W_up_e^T)) @ W_down_e^T and splat into
// rows [offsets[e], offsets[e]+counts[e]) of a zero-initialized output.
// Weights are in [out, in] layout (LinearLayer convention).
xt::xarray<float> moe_ffn_swiglu_reference(
    const xt::xarray<float>& grouped,  // [T_cap, H]
    const std::vector<uint32_t>& offsets,
    const std::vector<uint32_t>& counts,  // active rows per expert
    const xt::xarray<float>& w_gate,      // [E, I, H]
    const xt::xarray<float>& w_up,        // [E, I, H]
    const xt::xarray<float>& w_down) {    // [E, H, I]
    const std::size_t T_cap = grouped.shape()[0];
    const std::size_t H = grouped.shape()[1];
    xt::xarray<float> out = xt::zeros<float>(std::vector<std::size_t>{T_cap, H});

    const std::size_t E = counts.size();
    for (std::size_t e = 0; e < E; ++e) {
        const std::size_t row_lo = offsets[e];
        const std::size_t n_rows = counts[e];
        if (n_rows == 0U) {
            continue;
        }
        const std::size_t row_hi = row_lo + n_rows;

        const xt::xarray<float> X = xt::view(grouped, xt::range(row_lo, row_hi), xt::all());
        const xt::xarray<float> Wg = xt::view(w_gate, e, xt::all(), xt::all());
        const xt::xarray<float> Wu = xt::view(w_up, e, xt::all(), xt::all());
        const xt::xarray<float> Wd = xt::view(w_down, e, xt::all(), xt::all());

        const xt::xarray<float> G = xt::linalg::tensordot(X, Wg, {1}, {1});  // [n, I]  X @ Wg^T
        const xt::xarray<float> U = xt::linalg::tensordot(X, Wu, {1}, {1});  // [n, I]  X @ Wu^T
        const xt::xarray<float> sigmoid_G = 1.0f / (1.0f + xt::exp(-G));
        const xt::xarray<float> A = (G * sigmoid_G) * U;                     // [n, I]
        const xt::xarray<float> Y = xt::linalg::tensordot(A, Wd, {1}, {1});  // [n, H]  A @ Wd^T

        xt::view(out, xt::range(row_lo, row_hi), xt::all()) = Y;
    }
    return out;
}

struct FfnCase {
    uint32_t E;
    uint32_t H;
    uint32_t I;
    std::vector<uint32_t> counts;
    // Extra tile-rows of trailing slack between offsets[-1] and T_cap,
    // mirroring moe_group's worst-case T_cap upper-bound. The op pads this
    // region with zeros to produce an output of shape [1,1,T_cap,H].
    uint32_t tail_pad_tiles = 0U;
};

// Build a list of per-expert rank-4 TensorPtrs from a stacked rank-3 xtensor
// [E, K, N]. The list is what the op consumes; the stacked xtensor stays
// around for the CPU reference to use.
std::vector<ttml::autograd::TensorPtr> make_expert_weight_list(
    const xt::xarray<float>& w3d, ttnn::distributed::MeshDevice* device) {
    const std::size_t E = w3d.shape()[0];
    const std::size_t K = w3d.shape()[1];
    const std::size_t N = w3d.shape()[2];
    std::vector<ttml::autograd::TensorPtr> out;
    out.reserve(E);
    const std::vector<std::size_t> shape4d{1U, 1U, K, N};
    for (std::size_t e = 0; e < E; ++e) {
        xt::xarray<float> w4d = xt::xarray<float>::from_shape(shape4d);
        const auto src = xt::view(w3d, e, xt::all(), xt::all());
        std::copy(src.cbegin(), src.cend(), w4d.begin());
        out.push_back(ttml::autograd::create_tensor(ttml::core::from_xtensor(w4d, device), /*requires_grad=*/true));
    }
    return out;
}

void RunCase(const FfnCase& c) {
    using namespace ttml;

    std::vector<uint32_t> offsets(c.E + 1, 0U);
    for (uint32_t e = 0; e < c.E; ++e) {
        const uint32_t padded = ((c.counts[e] + kTile - 1U) / kTile) * kTile;
        offsets[e + 1U] = offsets[e] + padded;
    }
    const uint32_t used_rows = offsets.back();
    const uint32_t T_cap = used_rows + c.tail_pad_tiles * kTile;
    ASSERT_GT(T_cap, 0U);

    auto& rng = autograd::ctx().get_generator();

    // 2D grouped ref, zeros everywhere except active per-expert slices.
    xt::xarray<float> grouped =
        xt::zeros<float>(std::vector<std::size_t>{static_cast<std::size_t>(T_cap), static_cast<std::size_t>(c.H)});
    for (uint32_t e = 0; e < c.E; ++e) {
        if (c.counts[e] == 0U) {
            continue;
        }
        const std::array<std::size_t, 2U> slice_shape{
            static_cast<std::size_t>(c.counts[e]), static_cast<std::size_t>(c.H)};
        const auto slice = test_utils::make_uniform_xarray<float>(slice_shape, 0.0f, 1.0f, rng());
        xt::view(grouped, xt::range(offsets[e], offsets[e] + c.counts[e]), xt::all()) = slice;
    }

    // [out, in] layout: w_gate/w_up are [E, I, H], w_down is [E, H, I].
    const std::array<std::size_t, 3U> w_gate_up_shape{
        static_cast<std::size_t>(c.E), static_cast<std::size_t>(c.I), static_cast<std::size_t>(c.H)};
    const std::array<std::size_t, 3U> w_down_shape{
        static_cast<std::size_t>(c.E), static_cast<std::size_t>(c.H), static_cast<std::size_t>(c.I)};
    const auto w_gate = test_utils::make_uniform_xarray<float>(w_gate_up_shape, 0.0f, 1.0f, rng());
    const auto w_up = test_utils::make_uniform_xarray<float>(w_gate_up_shape, 0.0f, 1.0f, rng());
    const auto w_down = test_utils::make_uniform_xarray<float>(w_down_shape, 0.0f, 1.0f, rng());

    auto* device = &autograd::ctx().get_device();

    // Materialize the rank-4 [1,1,T_cap,H] device tensor for `grouped`.
    const std::vector<std::size_t> grouped_4d_shape{
        1U, 1U, static_cast<std::size_t>(T_cap), static_cast<std::size_t>(c.H)};
    xt::xarray<float> grouped_4d = xt::xarray<float>::from_shape(grouped_4d_shape);
    std::copy(grouped.begin(), grouped.end(), grouped_4d.begin());
    const auto t_grouped = autograd::create_tensor(core::from_xtensor(grouped_4d, device), /*requires_grad=*/true);

    const auto t_offsets = core::from_vector<uint32_t, ttnn::DataType::UINT32>(
        offsets, ttnn::Shape({static_cast<uint32_t>(offsets.size())}), device, ttnn::Layout::ROW_MAJOR);

    const auto t_wg = make_expert_weight_list(w_gate, device);
    const auto t_wu = make_expert_weight_list(w_up, device);
    const auto t_wd = make_expert_weight_list(w_down, device);

    const auto t_out = ops::moe_ffn_swiglu_fw(t_grouped, t_offsets, t_wg, t_wu, t_wd);
    const xt::xarray<float> out_xt = core::to_xtensor(t_out->get_value());  // [1,1,T_cap,H]

    // Flatten to [T_cap, H] for comparison.
    const std::vector<std::size_t> out_2d_shape{static_cast<std::size_t>(T_cap), static_cast<std::size_t>(c.H)};
    xt::xarray<float> out_2d = xt::xarray<float>::from_shape(out_2d_shape);
    std::copy(out_xt.begin(), out_xt.end(), out_2d.begin());

    const xt::xarray<float> ref = moe_ffn_swiglu_reference(grouped, offsets, c.counts, w_gate, w_up, w_down);

    ASSERT_EQ(out_2d.shape(), ref.shape());
    EXPECT_TRUE(xt::all(xt::isfinite(out_2d))) << "non-finite values in output";

    constexpr float kRtol = 1e-2f;
    constexpr float kAtol = 1e-2f;
    EXPECT_TRUE(xt::allclose(out_2d, ref, kRtol, kAtol))
        << "allclose failed (rtol=" << kRtol << " atol=" << kAtol << ")";

    // Per-expert pad rows must be zero in the output.
    for (uint32_t e = 0; e < c.E; ++e) {
        const uint32_t pad_lo = offsets[e] + c.counts[e];
        const uint32_t pad_hi = offsets[e + 1U];
        if (pad_hi == pad_lo) {
            continue;
        }
        const xt::xarray<float> pad_slice = xt::view(out_2d, xt::range(pad_lo, pad_hi), xt::all());
        const float max_abs = xt::amax(xt::abs(pad_slice))();
        EXPECT_NEAR(max_abs, 0.0f, 1e-4f) << "pad rows for expert " << e << " not zero";
    }

    // Trailing slack [used_rows, T_cap) must be exactly zero
    if (T_cap > used_rows) {
        const xt::xarray<float> tail = xt::view(out_2d, xt::range(used_rows, T_cap), xt::all());
        EXPECT_EQ(xt::amax(xt::abs(tail))(), 0.0f) << "trailing slack rows not zero";
    }
}

}  // namespace

TEST_F(MoeFfnSwigluForwardTest, Small_E2_H64_I128) {
    RunCase({/*E*/ 2U, /*H*/ 64U, /*I*/ 128U, /*counts*/ {48U, 16U}});
}

TEST_F(MoeFfnSwigluForwardTest, NIGHTLY_EmptyExpert) {
    RunCase({/*E*/ 3U, /*H*/ 64U, /*I*/ 128U, /*counts*/ {32U, 0U, 40U}});
}

TEST_F(MoeFfnSwigluForwardTest, NIGHTLY_Medium_E4_H512_I1408) {
    RunCase({/*E*/ 4U, /*H*/ 512U, /*I*/ 1408U, /*counts*/ {200U, 150U, 100U, 180U}});
}

TEST_F(MoeFfnSwigluForwardTest, NIGHTLY_AlignedShapes_E4_H512_I1024) {
    RunCase({/*E*/ 4U, /*H*/ 512U, /*I*/ 1024U, /*counts*/ {64U, 96U, 32U, 128U}});
}

TEST_F(MoeFfnSwigluForwardTest, NIGHTLY_AlignedShapes_E4_H4096_I512) {
    RunCase({/*E*/ 4U, /*H*/ 4096U, /*I*/ 512U, /*counts*/ {64U, 32U, 96U, 64U}});
}

TEST_F(MoeFfnSwigluForwardTest, NIGHTLY_TrailingPad_E3_H64_I128) {
    RunCase({/*E*/ 3U, /*H*/ 64U, /*I*/ 128U, /*counts*/ {32U, 16U, 48U}, /*tail_pad_tiles*/ 5U});
}

// Backward sanity + empty-expert regression. Runs fwd+bwd on E=3 with one empty expert
// (counts={32,0,40}). Asserts shape correctness, finiteness, pad-row zeroing, AND that
// the empty expert's dW_gate/dW_up/dW_down are exactly zero (the kernel-side fix for
// K_active=0 garbage). Non-empty experts must produce non-zero finite gradients.
//
// Before the kernel fix the empty expert's K-axis OffsetsRole dW matmuls would copy
// uninitialized DRAM into the output → ~1e37 / NaN gradients → loss blew up on step 2
// of training. This is the regression guard at the moe_ffn op level (complementary to
// VariableMatmulTest.EmptyExpertProbe_InputAndWeightK_TransposeA at the kernel level).
class MoeFfnSwigluBackwardTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ttml::autograd::ctx().open_device();
    }
    static void TearDownTestSuite() {
        ttml::autograd::ctx().close_device();
    }
    void SetUp() override {
        if (ttml::autograd::ctx().get_device().arch() != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "moe_ffn_swiglu is only supported on Blackhole.";
        }
    }
};

TEST_F(MoeFfnSwigluBackwardTest, NIGHTLY_EmptyExpert_dWZeroForEmpty) {
    using namespace ttml;

    constexpr uint32_t E = 3U;
    constexpr uint32_t H = 64U;
    constexpr uint32_t I = 128U;
    // Expert 1 is empty.
    const std::vector<uint32_t> counts = {32U, 0U, 40U};

    std::vector<uint32_t> offsets(E + 1U, 0U);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t padded = ((counts[e] + 31U) / 32U) * 32U;
        offsets[e + 1U] = offsets[e] + padded;
    }
    const uint32_t T_cap = offsets.back();

    auto& rng = autograd::ctx().get_generator();

    xt::xarray<float> grouped_4d = xt::zeros<float>(
        std::vector<std::size_t>{1U, 1U, static_cast<std::size_t>(T_cap), static_cast<std::size_t>(H)});
    for (uint32_t e = 0; e < E; ++e) {
        if (counts[e] == 0U) {
            continue;
        }
        const std::array<std::size_t, 4U> slice_shape{
            1U, 1U, static_cast<std::size_t>(counts[e]), static_cast<std::size_t>(H)};
        const auto slice = test_utils::make_uniform_xarray<float>(slice_shape, 0.0f, 1.0f, rng());
        xt::view(grouped_4d, 0, 0, xt::range(offsets[e], offsets[e] + counts[e]), xt::all()) = xt::view(slice, 0, 0);
    }

    const auto w_gate = test_utils::make_uniform_xarray<float>(
        std::array<std::size_t, 3U>{static_cast<std::size_t>(E), I, H}, 0.0f, 1.0f, rng());
    const auto w_up = test_utils::make_uniform_xarray<float>(
        std::array<std::size_t, 3U>{static_cast<std::size_t>(E), I, H}, 0.0f, 1.0f, rng());
    const auto w_down = test_utils::make_uniform_xarray<float>(
        std::array<std::size_t, 3U>{static_cast<std::size_t>(E), H, I}, 0.0f, 1.0f, rng());

    auto* device = &autograd::ctx().get_device();

    const auto t_grouped = autograd::create_tensor(core::from_xtensor(grouped_4d, device), /*requires_grad=*/true);
    const auto t_offsets = core::from_vector<uint32_t, ttnn::DataType::UINT32>(
        offsets, ttnn::Shape({static_cast<uint32_t>(offsets.size())}), device, ttnn::Layout::ROW_MAJOR);
    const auto t_wg = make_expert_weight_list(w_gate, device);
    const auto t_wu = make_expert_weight_list(w_up, device);
    const auto t_wd = make_expert_weight_list(w_down, device);

    const auto t_out = ops::moe_ffn_swiglu_fw(t_grouped, t_offsets, t_wg, t_wu, t_wd);
    t_out->set_grad(core::ones_like(t_out->get_value()));
    t_out->backward();

    // ----- dgrouped: shape, finiteness, pad-row zeroing -----
    const auto dgrouped = core::to_xtensor(t_grouped->get_grad());
    EXPECT_EQ(dgrouped.shape(), grouped_4d.shape());
    EXPECT_TRUE(xt::all(xt::isfinite(dgrouped))) << "non-finite dgrouped";

    // Per-expert pad rows of `grouped` had zero input → must have zero gradient.
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t pad_lo = offsets[e] + counts[e];
        const uint32_t pad_hi = offsets[e + 1U];
        if (pad_hi == pad_lo) {
            continue;
        }
        const auto pad = xt::view(dgrouped, 0, 0, xt::range(pad_lo, pad_hi), xt::all());
        EXPECT_NEAR(xt::amax(xt::abs(pad))(), 0.0f, 1e-3f) << "non-zero dgrouped on pad rows for expert " << e;
    }

    // ----- Per-expert dW: shape, finiteness, empty-expert = 0, non-empty = nonzero. -----
    auto check_shape = [E](const std::vector<autograd::TensorPtr>& list,
                           const std::vector<std::size_t>& expected,
                           const std::string& name) {
        ASSERT_EQ(list.size(), E);
        for (uint32_t e = 0; e < E; ++e) {
            EXPECT_EQ(core::to_xtensor(list[e]->get_grad()).shape(), expected)
                << name << "[" << e << "] shape mismatch";
        }
    };
    check_shape(t_wg, {1U, 1U, I, H}, "dW_gate");
    check_shape(t_wu, {1U, 1U, I, H}, "dW_up");
    check_shape(t_wd, {1U, 1U, H, I}, "dW_down");

    constexpr uint32_t kEmptyExpert = 1U;
    auto check_zero = [](const std::vector<autograd::TensorPtr>& list, uint32_t e, const std::string& name) {
        const auto g = core::to_xtensor(list[e]->get_grad());
        EXPECT_TRUE(xt::all(xt::isfinite(g))) << "non-finite " << name << "[" << e << "]";
        const float max_abs = xt::amax(xt::abs(g))();
        EXPECT_EQ(max_abs, 0.0f) << name << "[" << e << "] non-zero for empty expert; max_abs=" << max_abs
                                 << " (kernel returned uninitialized memory for K_active=0)";
    };
    check_zero(t_wg, kEmptyExpert, "dW_gate");
    check_zero(t_wu, kEmptyExpert, "dW_up");
    check_zero(t_wd, kEmptyExpert, "dW_down");

    // Non-empty experts must produce some signal — guards against accidentally zeroing
    // every dW (which would also pass the empty-expert check trivially).
    auto check_nonzero_finite = [](const std::vector<autograd::TensorPtr>& list, uint32_t e, const std::string& name) {
        const auto g = core::to_xtensor(list[e]->get_grad());
        EXPECT_TRUE(xt::all(xt::isfinite(g))) << "non-finite " << name << "[" << e << "]";
        EXPECT_GT(xt::amax(xt::abs(g))(), 0.0f)
            << name << "[" << e << "] zero for non-empty expert — backward not connected";
    };
    for (uint32_t e : {0U, 2U}) {
        check_nonzero_finite(t_wg, e, "dW_gate");
        check_nonzero_finite(t_wu, e, "dW_up");
        check_nonzero_finite(t_wd, e, "dW_down");
    }

    autograd::ctx().reset_graph();
}

// ============================================================================
// Forward and backward against a float64 reference, for both activations
// ============================================================================
// The op's output, the gradient it sends to `grouped` and the three weight gradients of every expert, compared with
// the same computation in float64 on the values the device holds, as tests/python/test_moe_ffn_swiglu.py does.
//
// swigluoai's gradients jump at its clamp limits: a gate or up that bf16 rounding puts on the other side of a limit
// than float64 changes that element's gradient entirely. So no case leaves the side of a limit to rounding:
//   - a dense case draws gate and up with a standard deviation of 1, at least 1 inside the limits;
//   - an exact case gives every real row a single 1.0, so its gate and up are a column of the weights, exact on the
//     device, with values beyond the limit on each side.

namespace {

constexpr float kLimit = 7.0F;
// gate, up and the activation are rounded to bf16 before the next matmul reads them, so a result differs from the
// float64 one by a few tenths of a percent of the tensor's size (measured: 0.43% at most).
constexpr double kMaxRelL2 = 7.0e-3;
// Weights of an exact case are uniform in [-8, 8]: an eighth of the up values and a sixteenth of the gates lie
// beyond the limit of 7.
constexpr float kExactWeight = 8.0F;

using Matrix = xt::xarray<double>;

ttml::metal::GluActivation swigluoai(float alpha = 1.702F, float limit = kLimit) {
    return {.kind = ttml::metal::GluActivationKind::SwigluOai, .alpha = alpha, .limit = limit};
}

struct ExpertCase {
    uint32_t H;
    uint32_t I;
    std::vector<uint32_t> counts;  // real rows per expert; 0 is an expert no token was routed to
    uint32_t tail_tiles = 0U;      // unused tile-rows after the last slot
    bool exact = false;            // every real row is a single 1.0
};

// What the op returns, as [rows, columns] arrays: one weight gradient per expert.
struct ExpertTensors {
    Matrix y;
    Matrix d_grouped;
    std::vector<Matrix> d_w_gate;
    std::vector<Matrix> d_w_up;
    std::vector<Matrix> d_w_down;
};

// The op's inputs as the device holds them.
struct ExpertStored {
    std::vector<uint32_t> offsets;
    Matrix grouped;
    Matrix d_y;
    std::vector<Matrix> w_gate;
    std::vector<Matrix> w_up;
    std::vector<Matrix> w_down;
};

// The last two dimensions of a device tensor's values, in float64.
Matrix as_matrix(const ttnn::Tensor& tensor) {
    const xt::xarray<float> values = ttml::core::to_xtensor(tensor);
    const auto& shape = values.shape();
    Matrix out = xt::cast<double>(values);
    out.reshape({shape[shape.size() - 2U], shape[shape.size() - 1U]});
    return out;
}

// One forward and backward of the op on random inputs laid out as moe_group and moe_ungroup's backward leave them:
// `grouped` is zero outside the real rows, and the gradient that arrives is zero in the padding rows of a slot and
// random elsewhere, the unused tail included.
std::pair<ExpertTensors, ExpertStored> run_expert_op(
    const ExpertCase& c, const ttml::metal::GluActivation& activation, uint32_t seed) {
    using namespace ttml;
    const auto experts = static_cast<uint32_t>(c.counts.size());
    ExpertStored stored;
    stored.offsets.assign(experts + 1U, 0U);
    for (uint32_t e = 0; e < experts; ++e) {
        stored.offsets[e + 1U] = stored.offsets[e] + ((c.counts[e] + kTile - 1U) / kTile) * kTile;
    }
    const std::size_t rows = stored.offsets.back() + c.tail_tiles * kTile;
    const std::size_t H = c.H;
    const std::size_t I = c.I;

    xt::xarray<float> grouped = xt::zeros<float>(std::vector<std::size_t>{1U, 1U, rows, H});
    xt::xarray<float> d_y =
        test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4U>{1U, 1U, rows, H}, -1.0F, 1.0F, seed);
    std::mt19937 column(seed);
    for (uint32_t e = 0; e < experts; ++e) {
        const std::size_t lo = stored.offsets[e];
        const std::size_t n = c.counts[e];
        if (c.exact) {
            for (std::size_t row = lo; row < lo + n; ++row) {
                grouped(0U, 0U, row, column() % H) = 1.0F;
            }
        } else if (n > 0U) {
            xt::view(grouped, 0, 0, xt::range(lo, lo + n), xt::all()) =
                test_utils::make_uniform_xarray<float>(std::array<std::size_t, 2U>{n, H}, -1.0F, 1.0F, seed + 10U + e);
        }
        const std::size_t slot_end = stored.offsets[e + 1U];
        xt::view(d_y, 0, 0, xt::range(lo + n, slot_end), xt::all()) = 0.0F;
    }
    // A sum of H products of two uniform values in [-1, 1] and [-w, w] has a standard deviation of sqrt(H) * w / 3.
    const float w_in = c.exact ? kExactWeight : 3.0F / std::sqrt(static_cast<float>(H));
    const float w_out = 3.0F / std::sqrt(static_cast<float>(I));
    const std::array<std::size_t, 3U> gate_up_shape{experts, I, H};
    const std::array<std::size_t, 3U> down_shape{experts, H, I};
    const auto w_gate = test_utils::make_uniform_xarray<float>(gate_up_shape, -w_in, w_in, seed + 1U);
    const auto w_up = test_utils::make_uniform_xarray<float>(gate_up_shape, -w_in, w_in, seed + 2U);
    const auto w_down = test_utils::make_uniform_xarray<float>(down_shape, -w_out, w_out, seed + 3U);

    auto* device = &autograd::ctx().get_device();
    const auto t_grouped = autograd::create_tensor(core::from_xtensor(grouped, device), /*requires_grad=*/true);
    const auto t_offsets = core::from_vector<uint32_t, ttnn::DataType::UINT32>(
        stored.offsets, ttnn::Shape({experts + 1U}), device, ttnn::Layout::ROW_MAJOR);
    const auto t_wg = make_expert_weight_list(w_gate, device);
    const auto t_wu = make_expert_weight_list(w_up, device);
    const auto t_wd = make_expert_weight_list(w_down, device);
    const auto t_d_y = core::from_xtensor(d_y, device);

    const auto t_out = ops::moe_ffn_swiglu_fw(t_grouped, t_offsets, t_wg, t_wu, t_wd, activation);
    t_out->set_grad(t_d_y);
    t_out->backward();

    ExpertTensors got;
    got.y = as_matrix(t_out->get_value());
    got.d_grouped = as_matrix(t_grouped->get_grad());
    stored.grouped = as_matrix(t_grouped->get_value());
    stored.d_y = as_matrix(t_d_y);
    for (uint32_t e = 0; e < experts; ++e) {
        got.d_w_gate.push_back(as_matrix(t_wg[e]->get_grad()));
        got.d_w_up.push_back(as_matrix(t_wu[e]->get_grad()));
        got.d_w_down.push_back(as_matrix(t_wd[e]->get_grad()));
        stored.w_gate.push_back(as_matrix(t_wg[e]->get_value()));
        stored.w_up.push_back(as_matrix(t_wu[e]->get_value()));
        stored.w_down.push_back(as_matrix(t_wd[e]->get_value()));
    }
    autograd::ctx().reset_graph();
    return {got, stored};
}

// a @ b for [n, k] and [k, m]. xt::linalg has no tuned BLAS behind it in this build and needs minutes for one
// expert of M3.1's shape. Here a large product spreads its output rows over threads, and rows of `a` that are mostly
// zero, as in an exact case, cost next to nothing.
Matrix matmul(const Matrix& a, const Matrix& b) {
    const std::size_t n = a.shape()[0];
    const std::size_t k = a.shape()[1];
    const std::size_t m = b.shape()[1];
    Matrix out = xt::zeros<double>(std::vector<std::size_t>{n, m});
    const auto rows = [&](std::size_t first, std::size_t step) {
        for (std::size_t i = first; i < n; i += step) {
            double* const out_row = out.data() + i * m;
            for (std::size_t j = 0; j < k; ++j) {
                const double value = a.data()[i * k + j];
                if (value == 0.0) {
                    continue;
                }
                const double* const b_row = b.data() + j * m;
                for (std::size_t t = 0; t < m; ++t) {
                    out_row[t] += value * b_row[t];
                }
            }
        }
    };
    const std::size_t threads =
        n * k * m < 100'000'000U ? 1U : std::clamp(std::thread::hardware_concurrency(), 1U, 16U);
    std::vector<std::thread> pool;
    for (std::size_t first = 1; first < threads; ++first) {
        pool.emplace_back(rows, first, threads);
    }
    rows(0U, threads);
    for (auto& thread : pool) {
        thread.join();
    }
    return out;
}

Matrix transposed(const Matrix& a) {
    return xt::transpose(a);
}

// Where gate and up of a case lie against the clamp limit.
struct GateUpStats {
    double largest = 0.0;  // the largest |gate| or |up|
    std::size_t beyond = 0U;
    std::size_t total = 0U;
    std::size_t gate_at_limit = 0U;  // exactly at the limit: not clamped, the gradient passes
    std::size_t up_at_limit = 0U;
    std::size_t up_at_minus_limit = 0U;
};

// The op in float64: every expert on its real rows, gradients by the chain rule for the gradient d_y that arrives.
ExpertTensors expert_reference(
    const ExpertCase& c, const ExpertStored& in, const ttml::metal::GluActivation& activation, GateUpStats& stats) {
    const bool oai = activation.kind == ttml::metal::GluActivationKind::SwigluOai;
    const double alpha = activation.alpha;
    const double limit = activation.limit;
    const auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    const std::size_t rows = in.grouped.shape()[0];
    const std::size_t H = c.H;
    const std::size_t I = c.I;

    ExpertTensors out;
    out.y = xt::zeros<double>(std::vector<std::size_t>{rows, H});
    out.d_grouped = xt::zeros<double>(std::vector<std::size_t>{rows, H});
    for (std::size_t e = 0; e < c.counts.size(); ++e) {
        const std::size_t lo = in.offsets[e];
        const std::size_t n = c.counts[e];
        if (n == 0U) {
            out.d_w_gate.emplace_back(xt::zeros<double>(std::vector<std::size_t>{I, H}));
            out.d_w_up.emplace_back(xt::zeros<double>(std::vector<std::size_t>{I, H}));
            out.d_w_down.emplace_back(xt::zeros<double>(std::vector<std::size_t>{H, I}));
            continue;
        }
        const Matrix x = xt::view(in.grouped, xt::range(lo, lo + n), xt::all());
        const Matrix dy = xt::view(in.d_y, xt::range(lo, lo + n), xt::all());
        const Matrix gate = matmul(x, transposed(in.w_gate[e]));  // [n, I]
        const Matrix up = matmul(x, transposed(in.w_up[e]));      // [n, I]

        // h = act(gate, up) and its two partial derivatives, element by element.
        Matrix h = xt::zeros_like(gate);
        Matrix dh_dgate = xt::zeros_like(gate);
        Matrix dh_dup = xt::zeros_like(gate);
        for (std::size_t i = 0; i < gate.size(); ++i) {
            const double g = gate.data()[i];
            const double u = up.data()[i];
            stats.largest = std::max({stats.largest, std::abs(g), std::abs(u)});
            stats.beyond += (g > limit ? 1U : 0U) + (std::abs(u) > limit ? 1U : 0U);
            stats.total += 2U;
            stats.gate_at_limit += g == limit ? 1U : 0U;
            stats.up_at_limit += u == limit ? 1U : 0U;
            stats.up_at_minus_limit += u == -limit ? 1U : 0U;
            if (oai) {
                const double gc = std::min(g, limit);
                const double uc = std::clamp(u, -limit, limit);
                const double s = sigmoid(alpha * gc);
                h.data()[i] = (uc + 1.0) * gc * s;
                dh_dgate.data()[i] = g <= limit ? (uc + 1.0) * s * (1.0 + alpha * gc * (1.0 - s)) : 0.0;
                dh_dup.data()[i] = u >= -limit && u <= limit ? gc * s : 0.0;
            } else {
                const double s = sigmoid(g);
                h.data()[i] = g * s * u;
                dh_dgate.data()[i] = u * s * (1.0 + g * (1.0 - s));
                dh_dup.data()[i] = g * s;
            }
        }

        xt::view(out.y, xt::range(lo, lo + n), xt::all()) = matmul(h, transposed(in.w_down[e]));
        const Matrix d_h = matmul(dy, in.w_down[e]);  // [n, I]
        const Matrix d_gate = d_h * dh_dgate;
        const Matrix d_up = d_h * dh_dup;
        out.d_w_down.emplace_back(matmul(transposed(dy), h));      // [H, I]
        out.d_w_gate.emplace_back(matmul(transposed(d_gate), x));  // [I, H]
        out.d_w_up.emplace_back(matmul(transposed(d_up), x));
        xt::view(out.d_grouped, xt::range(lo, lo + n), xt::all()) =
            matmul(d_gate, in.w_gate[e]) + matmul(d_up, in.w_up[e]);
    }
    return out;
}

void expect_close(const Matrix& got, const Matrix& expected, const std::string& label) {
    ASSERT_EQ(got.shape(), expected.shape()) << label;
    const double norm = std::sqrt(xt::sum(xt::square(expected))());
    ASSERT_GT(norm, 0.0) << label << ": the reference is all zero";
    const double rel_l2 = std::sqrt(xt::sum(xt::square(got - expected))()) / norm;
    EXPECT_LE(rel_l2, kMaxRelL2) << label << ": relative L2 error " << rel_l2;
}

// Counts the elements that are not zero rather than taking a maximum, which would skip a NaN.
void expect_all_zero(const Matrix& got, const std::string& label) {
    const auto not_zero = std::count_if(got.begin(), got.end(), [](double value) { return !(value == 0.0); });
    EXPECT_EQ(not_zero, 0) << label << " is not zero";
}

void check_expert_op(const ExpertCase& c, const ttml::metal::GluActivation& activation, uint32_t seed) {
    const auto [got, stored] = run_expert_op(c, activation, seed);
    GateUpStats stats;
    const auto expected = expert_reference(c, stored, activation, stats);
    if (c.exact) {
        ASSERT_GT(stats.beyond * 50U, stats.total) << "an exact case must send gate and up beyond the limit";
        ASSERT_GT(stats.gate_at_limit, 0U) << "an exact case must put a gate exactly at the limit";
        ASSERT_GT(stats.up_at_limit, 0U) << "an exact case must put an up exactly at the limit";
        ASSERT_GT(stats.up_at_minus_limit, 0U) << "an exact case must put an up exactly at minus the limit";
    } else {
        ASSERT_LE(stats.largest, static_cast<double>(activation.limit) - 1.0)
            << "a dense case must keep gate and up inside the limits, or bf16 rounding decides a clamp";
    }

    expect_close(got.y, expected.y, "y");
    expect_close(got.d_grouped, expected.d_grouped, "d_grouped");
    std::vector<bool> real_row(got.y.shape()[0], false);
    for (std::size_t e = 0; e < c.counts.size(); ++e) {
        const std::string expert = "[" + std::to_string(e) + "]";
        std::fill_n(real_row.begin() + stored.offsets[e], c.counts[e], true);
        if (c.counts[e] > 0U) {
            expect_close(got.d_w_gate[e], expected.d_w_gate[e], "d_w_gate" + expert);
            expect_close(got.d_w_up[e], expected.d_w_up[e], "d_w_up" + expert);
            expect_close(got.d_w_down[e], expected.d_w_down[e], "d_w_down" + expert);
        } else {
            expect_all_zero(got.d_w_gate[e], "d_w_gate" + expert + " of an expert without tokens");
            expect_all_zero(got.d_w_up[e], "d_w_up" + expert + " of an expert without tokens");
            expect_all_zero(got.d_w_down[e], "d_w_down" + expert + " of an expert without tokens");
        }
    }
    for (std::size_t row = 0; row < real_row.size(); ++row) {
        if (!real_row[row]) {
            expect_all_zero(xt::view(got.y, row, xt::all()), "y in row " + std::to_string(row) + " (no token)");
            expect_all_zero(
                xt::view(got.d_grouped, row, xt::all()), "d_grouped in row " + std::to_string(row) + " (no token)");
        }
    }
}

}  // namespace

TEST_F(MoeFfnSwigluBackwardTest, Silu_MatchesReference_E2_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {48U, 16U}}, {}, 1000U);
}

TEST_F(MoeFfnSwigluBackwardTest, SwigluOai_MatchesReference_E2_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {48U, 16U}}, swigluoai(), 1100U);
}

// gate and up on both sides of the clamps and exactly at them.
TEST_F(MoeFfnSwigluBackwardTest, NIGHTLY_SwigluOai_ClampedValues_E2_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {48U, 16U}, .exact = true}, swigluoai(), 1200U);
}

TEST_F(MoeFfnSwigluBackwardTest, NIGHTLY_SwigluOai_EmptyExpertAndUnusedTail_E4_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {1U, 0U, 100U, 33U}, .tail_tiles = 2U}, swigluoai(), 1300U);
    check_expert_op(
        {.H = 64U, .I = 128U, .counts = {1U, 0U, 100U, 33U}, .tail_tiles = 2U, .exact = true}, swigluoai(), 1400U);
}

// alpha and limit reach both kernels through the op: another pair gives the reference's result for that pair.
TEST_F(MoeFfnSwigluBackwardTest, NIGHTLY_SwigluOai_OtherConstants_E2_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {48U, 16U}, .exact = true}, swigluoai(1.0F, 4.0F), 1900U);
}

// Two experts of MiniMax-M3.1's shape.
TEST_F(MoeFfnSwigluBackwardTest, NIGHTLY_SwigluOai_M31Expert_E2_H6144_I3072) {
    check_expert_op({.H = 6144U, .I = 3072U, .counts = {128U, 256U}}, swigluoai(), 1500U);
}

TEST_F(MoeFfnSwigluBackwardTest, NIGHTLY_SwigluOai_M31ExpertClampedValues_E2_H6144_I3072) {
    check_expert_op({.H = 6144U, .I = 3072U, .counts = {128U, 256U}, .exact = true}, swigluoai(), 1600U);
}

// Another split of the tokens over the experts fills the same buffer differently: no program may be compiled for it.
// Both splits take a buffer of 160 rows: 48 + 16 rows with two unused tile-rows, then 20 + 70 rows with one.
TEST_F(MoeFfnSwigluBackwardTest, NIGHTLY_SwigluOai_ReusesItsProgramsWhenTheCountsChange) {
    auto& device = ttml::test_utils::device_with_empty_program_cache();
    check_expert_op({.H = 64U, .I = 128U, .counts = {48U, 16U}, .tail_tiles = 2U}, swigluoai(), 1700U);
    const auto entries = device.num_program_cache_entries();
    ASSERT_GT(entries, 0U) << "the first run must compile programs";
    check_expert_op({.H = 64U, .I = 128U, .counts = {20U, 70U}, .tail_tiles = 1U}, swigluoai(), 1800U);
    EXPECT_EQ(device.num_program_cache_entries(), entries) << "a new split of the same buffer must reuse every program";
}
