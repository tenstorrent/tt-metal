// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/moe_ffn_swiglu_op.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/common/glu/glu_activation.hpp"
#include "test_utils/bf16_ulp.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"

// The op's output, the gradient it sends to `grouped` and the three weight gradients of every expert, compared with
// the same computation in float64 on the values the device holds, for both activations.
//
// swigluoai's gradients jump at its clamp limits: a gate or up that bf16 rounding puts on the other side of a limit
// than float64 changes that element's gradient entirely. So no swigluoai case leaves the side of a limit to rounding:
//   - a dense case draws gate and up with a standard deviation of 1, at least 1 inside the limits;
//   - an exact case gives every real row a single 1.0, so its gate and up are a column of the weights, exact on the
//     device, with values beyond the limit on each side.

namespace {

constexpr uint32_t kTile = 32;

class MoeFfnSwigluOpTest : public ::testing::Test {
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

// The op's list of per-expert [1, 1, K, N] weights, from a stacked [E, K, N] array.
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

constexpr float kLimit = 7.0F;
// gate, up and the activation are rounded to bf16 before the next matmul reads them, so a result differs from the
// float64 one by a few tenths of a percent of the tensor's size, whatever the element's own size. Two bounds per
// result: the relative L2 error, and the largest error in bf16 ULP at the largest expected value, which also catches
// a few wrong tiles in a large tensor. Measured worst cases over the tests below: 0.40% and 1.44 ULP.
constexpr double kMaxRelL2 = 7.0e-3;
constexpr double kMaxUlp = 3.0;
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
    double largest = 0.0;         // the largest |gate| or |up|
    std::size_t elements = 0U;    // gate and up have this many elements each
    std::size_t gate_above = 0U;  // beyond a limit: clamped, no gradient passes
    std::size_t up_above = 0U;
    std::size_t up_below = 0U;
    std::size_t gate_at_limit = 0U;  // exactly at a limit: not clamped, the gradient passes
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
            stats.elements += 1U;
            stats.gate_above += g > limit ? 1U : 0U;
            stats.up_above += u > limit ? 1U : 0U;
            stats.up_below += u < -limit ? 1U : 0U;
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
    const xt::xarray<float> got_bf16 = xt::cast<float>(got);
    ttml::test_utils::expect_within_bf16_ulp(
        got_bf16, expected, label, kMaxUlp, std::numeric_limits<double>::infinity());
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
        // Each clamp has to act on more than 1% of the elements, or a missing one would pass unnoticed.
        ASSERT_GT(stats.gate_above * 100U, stats.elements) << "an exact case must send gates above the limit";
        ASSERT_GT(stats.up_above * 100U, stats.elements) << "an exact case must send ups above the limit";
        ASSERT_GT(stats.up_below * 100U, stats.elements) << "an exact case must send ups below minus the limit";
        ASSERT_GT(stats.gate_at_limit, 0U) << "an exact case must put a gate exactly at the limit";
        ASSERT_GT(stats.up_at_limit, 0U) << "an exact case must put an up exactly at the limit";
        ASSERT_GT(stats.up_at_minus_limit, 0U) << "an exact case must put an up exactly at minus the limit";
    } else if (activation.kind == ttml::metal::GluActivationKind::SwigluOai) {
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

TEST_F(MoeFfnSwigluOpTest, Silu_MatchesReference_E2_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {48U, 16U}}, {}, 1000U);
}

// An expert without tokens: its three weight gradients are exactly zero, whatever its output buffers held before.
TEST_F(MoeFfnSwigluOpTest, NIGHTLY_Silu_EmptyExpert_E3_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {32U, 0U, 40U}}, {}, 1010U);
}

TEST_F(MoeFfnSwigluOpTest, NIGHTLY_Silu_Medium_E4_H512_I1408) {
    check_expert_op({.H = 512U, .I = 1408U, .counts = {200U, 150U, 100U, 180U}}, {}, 1020U);
}

// Every count is a whole number of tiles: no slot has padding rows.
TEST_F(MoeFfnSwigluOpTest, NIGHTLY_Silu_AlignedShapes_E4_H512_I1024) {
    check_expert_op({.H = 512U, .I = 1024U, .counts = {64U, 96U, 32U, 128U}}, {}, 1030U);
}

TEST_F(MoeFfnSwigluOpTest, NIGHTLY_Silu_AlignedShapes_E4_H4096_I512) {
    check_expert_op({.H = 4096U, .I = 512U, .counts = {64U, 32U, 96U, 64U}}, {}, 1040U);
}

// Unused tile-rows after the last slot, as in moe_group's worst-case buffer: they stay zero.
TEST_F(MoeFfnSwigluOpTest, NIGHTLY_Silu_UnusedTail_E3_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {32U, 16U, 48U}, .tail_tiles = 5U}, {}, 1050U);
}

TEST_F(MoeFfnSwigluOpTest, SwigluOai_MatchesReference_E2_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {48U, 16U}}, swigluoai(), 1100U);
}

// gate and up on both sides of the clamps and exactly at them.
TEST_F(MoeFfnSwigluOpTest, NIGHTLY_SwigluOai_ClampedValues_E2_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {48U, 16U}, .exact = true}, swigluoai(), 1200U);
}

TEST_F(MoeFfnSwigluOpTest, NIGHTLY_SwigluOai_EmptyExpertAndUnusedTail_E4_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {1U, 0U, 100U, 33U}, .tail_tiles = 2U}, swigluoai(), 1300U);
    check_expert_op(
        {.H = 64U, .I = 128U, .counts = {1U, 0U, 100U, 33U}, .tail_tiles = 2U, .exact = true}, swigluoai(), 1400U);
}

// alpha and limit reach both kernels through the op: another pair gives the reference's result for that pair.
TEST_F(MoeFfnSwigluOpTest, NIGHTLY_SwigluOai_OtherConstants_E2_H64_I128) {
    check_expert_op({.H = 64U, .I = 128U, .counts = {48U, 16U}, .exact = true}, swigluoai(1.0F, 4.0F), 1900U);
}

// Two experts of MiniMax-M3.1's shape.
TEST_F(MoeFfnSwigluOpTest, NIGHTLY_SwigluOai_M31Expert_E2_H6144_I3072) {
    check_expert_op({.H = 6144U, .I = 3072U, .counts = {128U, 256U}}, swigluoai(), 1500U);
}

TEST_F(MoeFfnSwigluOpTest, NIGHTLY_SwigluOai_M31ExpertClampedValues_E2_H6144_I3072) {
    check_expert_op({.H = 6144U, .I = 3072U, .counts = {128U, 256U}, .exact = true}, swigluoai(), 1600U);
}

// Another split of the tokens over the experts fills the same buffer differently: no program may be compiled for it.
// Both splits take a buffer of 160 rows: 48 + 16 rows with two unused tile-rows, then 20 + 70 rows with one.
TEST_F(MoeFfnSwigluOpTest, NIGHTLY_SwigluOai_ReusesItsProgramsWhenTheCountsChange) {
    auto& device = ttml::test_utils::device_with_empty_program_cache();
    check_expert_op({.H = 64U, .I = 128U, .counts = {48U, 16U}, .tail_tiles = 2U}, swigluoai(), 1700U);
    const auto entries = device.num_program_cache_entries();
    ASSERT_GT(entries, 0U) << "the first run must compile programs";
    check_expert_op({.H = 64U, .I = 128U, .counts = {20U, 70U}, .tail_tiles = 1U}, swigluoai(), 1800U);
    EXPECT_EQ(device.num_program_cache_entries(), entries) << "a new split of the same buffer must reuse every program";
}
