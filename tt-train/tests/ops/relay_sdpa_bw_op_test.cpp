// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <utility>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/common/const_utils.hpp"
#include "metal/ops/relay_sdpa_bw/device/relay_layout.hpp"
#include "metal/ops/relay_sdpa_bw/device/relay_sdpa_bw_device_operation.hpp"
#include "metal/ops/relay_sdpa_bw/relay_sdpa_bw.hpp"
#include "metal/ops/sdpa_bw/sdpa_bw.hpp"
#include "metal/ops/sdpa_fw/sdpa_fw.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"

namespace {

bool relay_on_blackhole() {
    return ttml::autograd::ctx().get_device().arch() == tt::ARCH::BLACKHOLE;
}

}  // namespace

class RelaySdpaBwTest : public ttml::test_utils::DeviceSuiteTest {
protected:
    void SetUp() override {
        if (!relay_on_blackhole()) {
            GTEST_SKIP() << "relay_sdpa_bw is Blackhole only";
        }
    }
};

class RelaySdpaBwCacheTest : public ttml::test_utils::ProgramCacheSuiteTest {
protected:
    void SetUp() override {
        if (!relay_on_blackhole()) {
            GTEST_SKIP() << "relay_sdpa_bw is Blackhole only";
        }
        ProgramCacheSuiteTest::SetUp();
    }
};

namespace {

using ttml::metal::AttentionMaskType;
using Grads = std::array<ttnn::Tensor, 3>;
using HostGrads = std::array<xt::xarray<float>, 3>;

constexpr uint32_t kSeed = 42U;
// BF16 inputs and outputs each add up to a half ULP (~3.9e-3); measured max_rel vs FP64 up to S = 1024 is ~2e-3..5.5e-3.
constexpr double kMaxRel = 7.5e-3;
constexpr double kRelL2 = 5e-3;
constexpr double kVsSdpaBw = 1.25;
// Elementwise bar between two BF16 outputs on identical inputs: |relay - sdpa_bw| <= atol + rtol * |sdpa_bw|, with
// atol = kVsSdpaBwAtolFrac * max|sdpa_bw| of that gradient: about one BF16 ULP of its largest element.
constexpr double kVsSdpaBwAtolFrac = 1e-2;
constexpr double kVsSdpaBwRtol = 2e-2;
constexpr std::array<const char*, 3> kGradNames{"dQ", "dK", "dV"};

struct RelayShape {
    uint32_t B;
    uint32_t H;
    uint32_t S;
    uint32_t d;
    std::optional<uint32_t> block_tiles;
    uint32_t Hk = 0U;  // key and value heads; 0 means H
};

uint32_t relay_key_heads(const RelayShape& s) {
    return s.Hk == 0U ? s.H : s.Hk;
}

struct RelayProblem {
    ttnn::Tensor q, k, v, dout, out, interm;
};

ttnn::Tensor relay_upload(
    const std::array<uint32_t, 4>& shape, uint32_t seed, float low = -1.0F, float high = 1.0F) {
    return ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(shape, low, high, seed), &ttml::autograd::ctx().get_device());
}

ttnn::Tensor relay_empty(
    const ttnn::Shape& shape,
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16,
    tt::tt_metal::Layout layout = tt::tt_metal::Layout::TILE) {
    return ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG)),
        &ttml::autograd::ctx().get_device());
}

RelayProblem relay_forward(
    const ttnn::Tensor& q, const ttnn::Tensor& k, const ttnn::Tensor& v, const ttnn::Tensor& dout) {
    const auto fw = ttml::metal::sdpa_fw(
        q, k, v, AttentionMaskType::Causal, std::nullopt, 0.0F, /*return_intermediates=*/true);
    return {.q = q, .k = k, .v = v, .dout = dout, .out = fw[0].value(), .interm = fw[1].value()};
}

RelayProblem relay_forward(
    const xt::xarray<float>& q, const xt::xarray<float>& k, const xt::xarray<float>& v, const xt::xarray<float>& dout) {
    auto* device = &ttml::autograd::ctx().get_device();
    return relay_forward(
        ttml::core::from_xtensor(q, device),
        ttml::core::from_xtensor(k, device),
        ttml::core::from_xtensor(v, device),
        ttml::core::from_xtensor(dout, device));
}

RelayProblem relay_problem(const RelayShape& s, uint32_t seed, float qk_bound = 1.0F) {
    const std::array<uint32_t, 4> shape{s.B, s.H, s.S, s.d};
    const std::array<uint32_t, 4> key_shape{s.B, relay_key_heads(s), s.S, s.d};
    auto q = relay_upload(shape, seed, -qk_bound, qk_bound);
    auto k = relay_upload(key_shape, seed + 1U, -qk_bound, qk_bound);
    auto v = relay_upload(key_shape, seed + 2U);
    return relay_forward(q, k, v, relay_upload(shape, seed + 3U));
}

RelayProblem relay_dummy(uint32_t q_heads, uint32_t kv_heads, uint32_t q_len, uint32_t kv_len, uint32_t d) {
    const ttnn::Shape q_shape({1U, q_heads, q_len, d});
    const ttnn::Shape kv_shape({1U, kv_heads, kv_len, d});
    return {
        .q = relay_empty(q_shape),
        .k = relay_empty(kv_shape),
        .v = relay_empty(kv_shape),
        .dout = relay_empty(q_shape),
        .out = relay_empty(q_shape),
        .interm = relay_empty(ttnn::Shape({1U, q_heads, q_len, 32U}), tt::tt_metal::DataType::FLOAT32)};
}

Grads relay_run(const RelayProblem& p, std::optional<uint32_t> block_tiles) {
    return ttml::metal::relay_sdpa_bw(p.dout, p.out, p.q, p.k, p.v, p.interm, block_tiles);
}

Grads sdpa_bw_run(const RelayProblem& p) {
    const auto grads = ttml::metal::sdpa_bw(p.dout, p.out, p.q, p.k, p.v, p.interm, AttentionMaskType::Causal);
    return {std::get<0>(grads).value(), std::get<1>(grads).value(), std::get<2>(grads).value()};
}

std::pair<ttnn::Tensor, ttnn::Tensor> relay_make_prim_stats(const RelayProblem& p, uint32_t d) {
    const auto row_scalar = ttml::ttnn_fixed::sum_ttnn(
        ttnn::multiply(p.dout, p.out, ttnn::DataType::FLOAT32), /*dim=*/3, /*keep_dim=*/true);
    const auto head_dim = static_cast<float>(d);
    const auto score_seed = ttnn::multiply(p.interm, -std::sqrt(head_dim));
    return {score_seed, row_scalar};
}

HostGrads relay_read(const Grads& g) {
    return {ttml::core::to_xtensor(g[0]), ttml::core::to_xtensor(g[1]), ttml::core::to_xtensor(g[2])};
}

double relay_dot(const float* a, const float* b, uint32_t d) {
    double acc = 0.0;
    for (uint32_t e = 0; e < d; ++e) {
        acc += static_cast<double>(a[e]) * static_cast<double>(b[e]);
    }
    return acc;
}

// FP64 causal dQ, dK, dV from the bf16 values the device holds; D_i = sum_j p_j dp_j.
std::array<std::vector<double>, 3> relay_reference_fp64(const RelayProblem& p) {
    const auto q = ttml::core::to_xtensor(p.q);
    const auto k = ttml::core::to_xtensor(p.k);
    const auto v = ttml::core::to_xtensor(p.v);
    const auto dout = ttml::core::to_xtensor(p.dout);
    const auto S = static_cast<uint32_t>(q.shape()[2]);
    const auto d = static_cast<uint32_t>(q.shape()[3]);
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    const std::size_t heads = q.shape()[0] * q.shape()[1];
    const std::size_t group = q.shape()[1] / k.shape()[1];
    const std::size_t head_size = static_cast<std::size_t>(S) * d;
    std::array<std::vector<double>, 3> grads;
    grads[0].assign(heads * head_size, 0.0);
    grads[1].assign((heads / group) * head_size, 0.0);
    grads[2].assign((heads / group) * head_size, 0.0);
    std::vector<double> prob(S), dprob(S);

    for (std::size_t bh = 0; bh < heads; ++bh) {
        const std::size_t off = bh * head_size;
        const std::size_t key_off = (bh / group) * head_size;
        for (uint32_t i = 0; i < S; ++i) {
            const uint32_t cols = i + 1U;
            const float* qi = q.data() + off + static_cast<std::size_t>(i) * d;
            const float* doi = dout.data() + off + static_cast<std::size_t>(i) * d;
            double row_max = -std::numeric_limits<double>::infinity();
            for (uint32_t j = 0; j < cols; ++j) {
                prob[j] = scale * relay_dot(qi, k.data() + key_off + static_cast<std::size_t>(j) * d, d);
                row_max = std::max(row_max, prob[j]);
            }
            double sum = 0.0;
            for (uint32_t j = 0; j < cols; ++j) {
                prob[j] = std::exp(prob[j] - row_max);
                sum += prob[j];
            }
            double row_scalar = 0.0;
            for (uint32_t j = 0; j < cols; ++j) {
                prob[j] /= sum;
                dprob[j] = relay_dot(doi, v.data() + key_off + static_cast<std::size_t>(j) * d, d);
                row_scalar += prob[j] * dprob[j];
            }
            for (uint32_t j = 0; j < cols; ++j) {
                const double ds = scale * prob[j] * (dprob[j] - row_scalar);
                const float* kj = k.data() + key_off + static_cast<std::size_t>(j) * d;
                for (uint32_t e = 0; e < d; ++e) {
                    grads[0][off + static_cast<std::size_t>(i) * d + e] += ds * kj[e];
                    grads[1][key_off + static_cast<std::size_t>(j) * d + e] += ds * qi[e];
                    grads[2][key_off + static_cast<std::size_t>(j) * d + e] += prob[j] * doi[e];
                }
            }
        }
    }
    return grads;
}

struct RelayError {
    double max_rel = 0.0;
    double rel_l2 = 0.0;
};

// Worst head: max|got - ref| / max|ref| and ||got - ref|| / ||ref||.
template <typename Reference>
RelayError relay_error(const xt::xarray<float>& got, const Reference& ref) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    RelayError worst;
    if (got.size() != ref.size()) {
        return {kInf, kInf};
    }
    const std::size_t heads = got.shape()[0] * got.shape()[1];
    const std::size_t n = ref.size() / heads;
    for (std::size_t h = 0; h < heads; ++h) {
        double max_diff = 0.0, max_ref = 0.0, diff_sq = 0.0, ref_sq = 0.0;
        for (std::size_t idx = h * n; idx < (h + 1) * n; ++idx) {
            const double val = static_cast<double>(got.flat(idx));
            const double expected = ref.data()[idx];
            if (!std::isfinite(val) || !std::isfinite(expected)) {
                return {kInf, kInf};
            }
            const double diff = val - expected;
            max_diff = std::max(max_diff, std::abs(diff));
            max_ref = std::max(max_ref, std::abs(expected));
            diff_sq += diff * diff;
            ref_sq += expected * expected;
        }
        worst.max_rel = std::max(worst.max_rel, max_ref == 0.0 ? (max_diff == 0.0 ? 0.0 : kInf) : max_diff / max_ref);
        worst.rel_l2 = std::max(worst.rel_l2, ref_sq == 0.0 ? (diff_sq == 0.0 ? 0.0 : kInf) : std::sqrt(diff_sq / ref_sq));
    }
    return worst;
}

std::array<RelayError, 3> relay_errors(
    const HostGrads& got, const std::array<std::vector<double>, 3>& ref, const std::string& label) {
    std::array<RelayError, 3> errors;
    for (std::size_t g = 0; g < 3; ++g) {
        errors[g] = relay_error(got[g], ref[g]);
        std::cout << label << " " << kGradNames[g] << " max_rel=" << errors[g].max_rel << " rel_l2=" << errors[g].rel_l2
                  << "\n";
    }
    return errors;
}

std::array<RelayError, 3> relay_expect_close(
    const HostGrads& got,
    const std::array<std::vector<double>, 3>& ref,
    double max_rel_bar = kMaxRel,
    double rel_l2_bar = kRelL2) {
    const auto errors = relay_errors(got, ref, "relay");
    for (std::size_t g = 0; g < 3; ++g) {
        EXPECT_TRUE(std::isfinite(errors[g].max_rel) && std::isfinite(errors[g].rel_l2)) << kGradNames[g];
        EXPECT_LT(errors[g].max_rel, max_rel_bar) << kGradNames[g];
        EXPECT_LT(errors[g].rel_l2, rel_l2_bar) << kGradNames[g];
    }
    return errors;
}

void relay_expect_no_worse_than_sdpa_bw(
    const std::array<RelayError, 3>& ours, const HostGrads& legacy, const std::array<std::vector<double>, 3>& ref) {
    const auto base = relay_errors(legacy, ref, "sdpa_bw");
    for (std::size_t g = 0; g < 3; ++g) {
        ASSERT_TRUE(std::isfinite(base[g].rel_l2) && std::isfinite(base[g].max_rel)) << kGradNames[g];
        EXPECT_LE(ours[g].rel_l2, kVsSdpaBw * base[g].rel_l2 + 1e-4) << kGradNames[g];
        EXPECT_LE(ours[g].max_rel, kVsSdpaBw * base[g].max_rel + 1e-4) << kGradNames[g];
    }
}

// Both sides are BF16 device outputs, compared in FP64.
void relay_expect_matches_sdpa_bw(const HostGrads& relay, const HostGrads& legacy) {
    for (std::size_t g = 0; g < 3; ++g) {
        ASSERT_EQ(relay[g].shape(), legacy[g].shape()) << kGradNames[g];
        double max_ref = 0.0;
        for (std::size_t idx = 0; idx < legacy[g].size(); ++idx) {
            max_ref = std::max(max_ref, std::abs(static_cast<double>(legacy[g].flat(idx))));
        }
        const double atol = kVsSdpaBwAtolFrac * max_ref;
        std::size_t violations = 0;
        double max_abs = 0.0, worst = 0.0;
        for (std::size_t idx = 0; idx < legacy[g].size(); ++idx) {
            const double ref = static_cast<double>(legacy[g].flat(idx));
            const double diff = std::abs(static_cast<double>(relay[g].flat(idx)) - ref);
            const double bar = atol + kVsSdpaBwRtol * std::abs(ref);
            const double ratio = diff == 0.0 ? 0.0 : diff / bar;
            violations += std::isfinite(diff) && diff <= bar ? 0U : 1U;
            max_abs = std::max(max_abs, diff);
            worst = std::max(worst, ratio);
        }
        // A tensor-wide absolute floor can hide a missing low-magnitude head or long tail.
        const auto error = relay_error(relay[g], legacy[g]);
        EXPECT_LT(error.rel_l2, 2 * kRelL2) << kGradNames[g];
        std::cout << "relay vs sdpa_bw " << kGradNames[g] << " rel_l2=" << error.rel_l2 << " atol=" << atol
                  << " max_abs=" << max_abs << " worst_ratio=" << worst << " violations=" << violations << "\n";
        EXPECT_EQ(violations, 0U) << kGradNames[g];
    }
}

enum class RelayBar { Fp64, Fp64AndSdpaBw };

void relay_check_output_contract(const Grads& grads, const RelayProblem& problem) {
    const std::array<ttnn::Shape, 3> expected_shapes{
        problem.q.logical_shape(), problem.k.logical_shape(), problem.v.logical_shape()};
    for (std::size_t g = 0; g < 3; ++g) {
        EXPECT_EQ(grads[g].dtype(), tt::tt_metal::DataType::BFLOAT16) << kGradNames[g];
        EXPECT_EQ(grads[g].logical_shape(), expected_shapes[g]) << kGradNames[g];
    }
}

HostGrads checked_read(const Grads& grads, const RelayProblem& problem) {
    relay_check_output_contract(grads, problem);
    return relay_read(grads);
}

void relay_check_against_fp64(const RelayShape& s, RelayBar bar = RelayBar::Fp64) {
    const auto problem = relay_problem(s, kSeed);
    const auto grads = relay_run(problem, s.block_tiles);
    const auto got = checked_read(grads, problem);
    const auto ref = relay_reference_fp64(problem);
    const auto ours = relay_expect_close(got, ref);
    for (std::size_t g = 0; g < 3; ++g) {
        ASSERT_TRUE(std::isfinite(ours[g].rel_l2) && std::isfinite(ours[g].max_rel)) << kGradNames[g];
    }
    if (bar == RelayBar::Fp64) {
        return;
    }
    const auto legacy = checked_read(sdpa_bw_run(problem), problem);
    relay_expect_matches_sdpa_bw(got, legacy);
    relay_expect_no_worse_than_sdpa_bw(ours, legacy, ref);
}

void relay_expect_bitwise(const HostGrads& expected, const HostGrads& actual, const std::string& label) {
    for (std::size_t g = 0; g < 3; ++g) {
        EXPECT_EQ(ttml::test_utils::count_bit_mismatches(expected[g], actual[g]), 0U) << label << " " << kGradNames[g];
    }
}

void relay_expect_cache_hit_reads_new_inputs(const RelayShape& s) {
    using ttml::test_utils::CacheExpectation;
    auto& device = ttml::autograd::ctx().get_device();
    const auto p1 = relay_problem(s, 5U);
    auto entries = device.num_program_cache_entries();
    const auto first = relay_run(p1, s.block_tiles);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Miss, "first launch");
    const auto first_host = relay_read(first);

    const auto p2 = relay_problem(s, 105U);
    ttml::test_utils::expect_new_buffers(
        {p1.q, p1.k, p1.v, p1.dout, p1.out, p1.interm}, {p2.q, p2.k, p2.v, p2.dout, p2.out, p2.interm}, "inputs");

    entries = device.num_program_cache_entries();
    const auto second = relay_run(p2, s.block_tiles);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Hit, "launch on new inputs");
    ttml::test_utils::expect_new_buffers(
        std::vector<ttnn::Tensor>(first.begin(), first.end()),
        std::vector<ttnn::Tensor>(second.begin(), second.end()),
        "outputs");
    for (std::size_t g = 0; g < 3; ++g) {
        ttml::test_utils::expect_unchanged(first[g], first_host[g], std::string("first ") + kGradNames[g]);
    }
    const auto hit = relay_read(second);
    relay_expect_close(hit, relay_reference_fp64(p2));
    device.clear_program_cache();
    relay_expect_bitwise(relay_read(relay_run(p2, s.block_tiles)), hit, "hit vs fresh");
    for (std::size_t g = 0; g < 3; ++g) {
        EXPECT_GT(ttml::test_utils::count_bit_mismatches(first_host[g], hit[g]), 0U) << kGradNames[g];
    }
}

RelayShape relay_gqa_multi_kv_rounds_shape(uint32_t S) {
    const auto capacity =
        ttml::metal::ops::relay_sdpa_bw::device::plan_relay_layout(ttml::autograd::ctx().get_device(), S, 64U, 1U)
            .capacity;
    const uint32_t hk = capacity + 1U;
    return {.B = 1, .H = 2U * hk, .S = S, .d = 64, .block_tiles = 1, .Hk = hk};
}

struct RelayShapeCase {
    const char* name;
    RelayShape shape;
    RelayBar bar = RelayBar::Fp64;
};

}  // namespace

class RelaySdpaBwShapeTest : public RelaySdpaBwTest, public ::testing::WithParamInterface<RelayShapeCase> {};

TEST_P(RelaySdpaBwShapeTest, MatchesFp64Reference) {
    relay_check_against_fp64(GetParam().shape, GetParam().bar);
}

INSTANTIATE_TEST_SUITE_P(
    Variants,
    RelaySdpaBwShapeTest,
    ::testing::Values(
        RelayShapeCase{"Causal_C3_Bt1_Wt6_BlockSize3", {.B = 1, .H = 1, .S = 192, .d = 192, .block_tiles = 1}},
        RelayShapeCase{"Causal_Wt1_BlockSize1", {.B = 1, .H = 1, .S = 128, .d = 32, .block_tiles = 1}},
        RelayShapeCase{"Causal_Wt7_BlockSize1", {.B = 1, .H = 1, .S = 512, .d = 224, .block_tiles = 4}},
        RelayShapeCase{"Causal_Wt8_BlockSize4", {.B = 1, .H = 1, .S = 128, .d = 256, .block_tiles = 1}},
        RelayShapeCase{"Causal_Bt2", {.B = 1, .H = 1, .S = 512, .d = 64, .block_tiles = 2}},
        RelayShapeCase{
            "Causal_Bt4_Wt4_VsSdpaBw",
            {.B = 1, .H = 1, .S = 1024, .d = 128, .block_tiles = 4},
            RelayBar::Fp64AndSdpaBw}),
    [](const ::testing::TestParamInfo<RelayShapeCase>& info) { return info.param.name; });

TEST_F(RelaySdpaBwTest, DefaultBlockTilesPicksLargestFitting) {
    // B = 2, G = 3 exercises batched multi-head GQA with a middle query head (gi = 1: seeded, carry_in, carry_out).
    const RelayShape s{.B = 2, .H = 3, .S = 512, .d = 64, .block_tiles = std::nullopt, .Hk = 1};
    const auto& device = ttml::autograd::ctx().get_device();
    const auto pick = [&](uint32_t seq_len, std::optional<uint32_t> head_dim = std::nullopt) {
        return ttml::metal::ops::relay_sdpa_bw::device::plan_relay_layout(
                   device, seq_len, head_dim.value_or(s.d), std::nullopt)
            .block_tiles;
    };
    EXPECT_EQ(pick(128U), 1U);
    EXPECT_EQ(pick(256U), 2U);
    EXPECT_EQ(pick(512U), 4U);
    // d = 288 overflows L1 at block_tiles = 4, so auto-selection falls back to block_tiles = 2.
    EXPECT_EQ(pick(512U, 288U), 2U);
    relay_check_against_fp64(s);
}

TEST_F(RelaySdpaBwTest, GqaLongSequenceMatchesSdpaBw) {
    const RelayShape s{.B = 1, .H = 8, .S = 8192, .d = 128, .block_tiles = 2, .Hk = 2};
    for (const auto seed : {kSeed, 117U, 2026U}) {
        SCOPED_TRACE(seed);
        const auto problem = relay_problem(s, seed);
        const auto relay = checked_read(relay_run(problem, s.block_tiles), problem);
        relay_expect_matches_sdpa_bw(relay, checked_read(sdpa_bw_run(problem), problem));
    }
}

TEST_F(RelaySdpaBwTest, UniformGqaPreservesSmallGradients) {
    constexpr uint32_t H = 8U, Hk = 2U, S = 8192U, d = 128U;
    auto* device = &ttml::autograd::ctx().get_device();
    xt::xarray<float> dout = xt::zeros<float>({1U, H, S, d});
    const auto q = ttml::core::from_xtensor(dout, device);
    const auto kv = ttml::core::from_xtensor(xt::xarray<float>(xt::zeros<float>({1U, Hk, S, d})), device);
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t e = 0; e < d; ++e) {
            dout(0, h, 0, e) = 1.0F / 64;
            dout(0, h, S - 1, e) = 1.0F;
        }
    }
    // Parity: both backward ops consume the same saved forward output and LSE. They can agree
    // even if sdpa_fw overestimates LSE on long rows (https://github.com/tenstorrent/tt-metal/issues/64302).
    auto p = relay_forward(q, kv, kv, ttml::core::from_xtensor(dout, device));
    relay_expect_matches_sdpa_bw(checked_read(relay_run(p, 2U), p), checked_read(sdpa_bw_run(p), p));

    // Independent backward check: query i sees i+1 zero logits, so P[i,j] = 1/(i+1) for j <= i.
    // Replace only LSE with log(i+1). The saved output is already exact because V is zero.
    xt::xarray<float> stats = xt::zeros<float>({1U, H, S, 32U});
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t i = 0; i < S; ++i) {
            stats(0, h, i, 0) = std::log(static_cast<float>(i + 1));
        }
    }
    p.interm = ttml::core::from_xtensor<float, ttnn::DataType::FLOAT32>(stats, device);
    const auto grads = checked_read(relay_run(p, 2U), p);
    ASSERT_TRUE(std::all_of(grads[0].begin(), grads[0].end(), [](float x) { return x == 0; }));
    ASSERT_TRUE(std::all_of(grads[1].begin(), grads[1].end(), [](float x) { return x == 0; }));
    // In dV = P^T dO, the last query contributes 1/S to every key and query 0 adds 1/64 only to key 0.
    // Sum over H/Hk query heads. Key 0 is 129x larger than the rest, so a 1%-of-peak absolute
    // tolerance alone would accept zero for every other key. Scale the tolerance per element instead.
    for (std::size_t i = 0; i < grads[2].size(); ++i) {
        const bool first_key = (i / d) % S == 0;
        const float expected = (static_cast<float>(H) / Hk) * (1.0F / S + (first_key ? 1.0F / 64 : 0.0F));
        ASSERT_NEAR(grads[2].flat(i), expected, expected * kMaxRel) << "dV index " << i;
    }
}

TEST_F(RelaySdpaBwTest, EqualValuesCancelRowStatistic) {
    constexpr uint32_t S = 256U, d = 64U;
    xt::xarray<float> q = xt::zeros<float>({1U, 1U, S, d});
    auto k = q, v = q, dout = q;
    k.fill(128.0F);
    // Identical visible values imply dP = D = 256 + 1 + 1/256 and dQ = dK = 0.
    // The second query tests all three parts of D independently of the single-key derivative.
    for (const auto& [row, channel] : {std::pair{0U, 2U}, std::pair{0U, 32U}, std::pair{1U, 32U}}) {
        SCOPED_TRACE(row);
        SCOPED_TRACE(channel);
        q.fill(0.0F);
        v.fill(0.0F);
        dout.fill(0.0F);
        // For two keys keep log(2) resolvable in the FP32 LSE; this case isolates D, not score rounding.
        std::fill_n(q.begin() + row * d, d, row == 0 ? 128.0F : 1.0F);
        for (uint32_t i = 0; i <= row; ++i) {
            v.flat(i * d) = 256.0F;
            v.flat(i * d + 1) = 1.0F;
            v.flat(i * d + channel) = 1.0F / 256;
        }
        dout.flat(row * d) = dout.flat(row * d + 1) = dout.flat(row * d + channel) = 1.0F;
        const auto p = relay_forward(q, k, v, dout);
        const auto reference = relay_reference_fp64(p);
        // The first query has one live tile, but its gradient starts at DEST tile 1 or 2.
        for (const auto block_tiles : {1U, 2U}) {
            SCOPED_TRACE(block_tiles);
            relay_expect_close(checked_read(relay_run(p, block_tiles), p), reference);
        }
    }
}

TEST_F(RelaySdpaBwTest, PartialAndFullScoreGroupsPreserveGradientLanes) {
    constexpr uint32_t S = 256U, d = 64U;
    xt::xarray<float> q = xt::zeros<float>({1U, 1U, S, d});
    auto k = q, v = q, dout = q;
    // With block_tiles=2 the diagonal group has one live tile at query 31 and two at query 63.
    // Orthogonal Q and K give uniform probabilities. Opposite values make dS change sign
    // across the midpoint, so swapping the two gradient tiles cannot pass.
    for (const auto visible : {32U, 64U}) {
        SCOPED_TRACE(visible);
        q.fill(0.0F);
        dout.fill(0.0F);
        q(0, 0, visible - 1, 0) = 8.0F;
        dout(0, 0, visible - 1, 0) = 1.0F;
        for (uint32_t i = 0; i < visible; ++i) {
            k(0, 0, i, 1) = v(0, 0, i, 0) = i < visible / 2 ? 1.0F : -1.0F;
        }
        const auto p = relay_forward(q, k, v, dout);
        relay_expect_close(checked_read(relay_run(p, 2U), p), relay_reference_fp64(p));
    }
}

TEST_F(RelaySdpaBwTest, LargeTiedScoresPreserveNonzeroGradients) {
    constexpr uint32_t S = 128U, d = 64U;
    xt::xarray<float> q = xt::zeros<float>({1U, 1U, S, d});
    auto k = q, v = q, dout = q;
    // Query 1 sees equal large scores. Opposite values and a key difference orthogonal to Q
    // give nonzero dQ and dK, so omitting either final scale cannot pass.
    std::fill_n(q.begin() + d, d - 1, 128.0F);
    std::fill_n(k.begin(), 2 * d, 128.0F);
    k.flat(d - 1) = v.flat(0) = dout.flat(d) = 1.0F;
    k.flat(2 * d - 1) = v.flat(d) = -1.0F;
    const auto p = relay_forward(q, k, v, dout);
    relay_expect_close(checked_read(relay_run(p, 1U), p), relay_reference_fp64(p));
}

// L * sqrt(d) = 128^2 * d would dwarf a log-scale correction folded into the seed. Query 0 attends only to key 0,
// so every channel of dV[0] is 1. At d = 64, L = 2^17 is exact; at d = 128, L ~ 1.85e5 has fp32 spacing 1.6e-2, which
// bounds P to a few percent, and sdpa_bw returns |dV| ~ 4e8.
static void relay_check_large_log_sum_exp(uint32_t d, float dv_tol, bool compare_sdpa_bw) {
    constexpr uint32_t S = 128U;
    xt::xarray<float> q = xt::zeros<float>({1U, 1U, S, d});
    xt::xarray<float> dout = xt::zeros<float>({1U, 1U, S, d});
    xt::xarray<float> k = xt::zeros<float>({1U, 1U, S, d});
    k.fill(128.0F);
    for (uint32_t e = 0; e < d; ++e) {
        q.flat(e) = 128.0F;
        dout.flat(e) = 1.0F;
    }
    const auto p = relay_forward(q, k, xt::zeros<float>({1U, 1U, S, d}), dout);
    const auto relay = checked_read(relay_run(p, 1U), p);
    for (std::size_t g = 0; g < relay.size(); ++g) {
        for (std::size_t i = 0; i < relay[g].size(); ++i) {
            const bool unit = g == 2 && i < d;
            ASSERT_NEAR(relay[g].flat(i), unit ? 1.0F : 0.0F, unit ? dv_tol : 0.0F)
                << kGradNames[g] << " d=" << d << " index=" << i;
        }
    }
    if (compare_sdpa_bw) {
        relay_expect_matches_sdpa_bw(relay, checked_read(sdpa_bw_run(p), p));
    }
}

TEST_F(RelaySdpaBwTest, LargeLogSumExpPreservesUnitProbability) {
    relay_check_large_log_sum_exp(64U, 1e-2F, /*compare_sdpa_bw=*/true);
    relay_check_large_log_sum_exp(128U, 4e-2F, /*compare_sdpa_bw=*/false);
}

TEST_F(RelaySdpaBwTest, ZeroGradOutputAndPeakedScoresMatchFp64) {
    const RelayShape s{.B = 1, .H = 1, .S = 128, .d = 64, .block_tiles = 1};
    auto zero_p = relay_problem(s, kSeed);
    zero_p.dout = ttml::core::from_xtensor(
        xt::xarray<float>(std::vector<std::size_t>{s.B, s.H, s.S, s.d}, 0.0F), &ttml::autograd::ctx().get_device());
    const auto zero_grads = relay_run(zero_p, s.block_tiles);
    const auto zero_host = relay_read(zero_grads);
    relay_check_output_contract(zero_grads, zero_p);
    for (std::size_t g = 0; g < 3; ++g) {
        for (std::size_t idx = 0; idx < zero_host[g].size(); ++idx) {
            ASSERT_EQ(zero_host[g].flat(idx), 0.0F) << kGradNames[g] << " idx=" << idx;
        }
    }

    // Wider Q/K range produces peaked softmax rows and larger |score_seed| / |D| magnitudes.
    // Upstream BF16 attn_output quantization and sdpa_fw LSE TF32 truncation add ~3e-3..6e-3 max_rel
    // floor on peaked rows, so check both an absolute ceiling and parity against sdpa_bw.
    const auto peaked_p = relay_problem(s, kSeed + 7U, /*qk_bound=*/3.0F);
    const auto peaked_grads = relay_run(peaked_p, s.block_tiles);
    const auto peaked_host = checked_read(peaked_grads, peaked_p);
    const auto peaked_ref = relay_reference_fp64(peaked_p);
    const auto peaked_ours = relay_expect_close(peaked_host, peaked_ref, /*max_rel_bar=*/1e-2, /*rel_l2_bar=*/kRelL2);
    const auto legacy = checked_read(sdpa_bw_run(peaked_p), peaked_p);
    relay_expect_matches_sdpa_bw(peaked_host, legacy);
    relay_expect_no_worse_than_sdpa_bw(peaked_ours, legacy, peaked_ref);
}

TEST_F(RelaySdpaBwTest, BackToBackLaunchesAreBitwiseIdentical) {
    const RelayShape s{.B = 1, .H = 1, .S = 512, .d = 64, .block_tiles = 1};
    const auto a = relay_problem(s, 11U), b = relay_problem(s, 23U);
    const auto a1 = relay_run(a, s.block_tiles), b1 = relay_run(b, s.block_tiles);
    const auto a2 = relay_run(a, s.block_tiles), b2 = relay_run(b, s.block_tiles);
    const auto b1_host = relay_read(b1);
    relay_expect_bitwise(relay_read(a1), relay_read(a2), "A");
    relay_expect_bitwise(b1_host, relay_read(b2), "B");
    relay_expect_close(b1_host, relay_reference_fp64(b));
}

TEST(RelaySdpaBwAssignmentTest, GqaHeadsNeverRaceAndSeedsComeFromTheSameGroup) {
    namespace device = ttml::metal::ops::relay_sdpa_bw::device;
    for (uint32_t B = 1U; B <= 3U; ++B) {
        for (uint32_t Hk = 1U; Hk <= 6U; ++Hk) {
            for (uint32_t G = 1U; G <= 8U; ++G) {
                for (uint32_t cap = 1U; cap <= 40U; ++cap) {
                    const uint32_t H = Hk * G;
                    const auto groups = device::relay_assign_groups(cap, B, H, Hk);
                    ASSERT_EQ(groups.size(), std::min(cap, B * Hk));
                    std::vector<uint32_t> seen(B * H, 0U);
                    std::vector<uint32_t> owner(B * Hk, std::numeric_limits<uint32_t>::max());
                    for (uint32_t g = 0U; g < groups.size(); ++g) {
                        const auto& grp = groups[g];
                        ASSERT_EQ(grp.first_kv, g);
                        ASSERT_EQ(grp.kv_stride, groups.size());
                        ASSERT_EQ(grp.group_size, G);
                        ASSERT_GT(grp.num_kv, 0U);
                        for (uint32_t r = 0U, kv = grp.first_kv; r < grp.num_kv; ++r, kv += grp.kv_stride) {
                            for (uint32_t gi = 0U; gi < grp.group_size; ++gi) {
                                const uint32_t bh = kv * grp.group_size + gi;
                                ASSERT_EQ(bh / H, kv / Hk);
                                ASSERT_EQ((bh % H) / G, kv % Hk);
                                ++seen[bh];
                                const uint32_t prev = owner[kv];
                                const bool seeded = gi > 0U;
                                ASSERT_EQ(seeded, prev != std::numeric_limits<uint32_t>::max());
                                ASSERT_TRUE(!seeded || prev == g);
                                owner[kv] = g;
                            }
                        }
                    }
                    ASSERT_TRUE(std::all_of(seen.begin(), seen.end(), [](uint32_t n) { return n == 1U; }));
                }
            }
        }
    }
    EXPECT_THROW((void)device::relay_assign_groups(0U, 1U, 1U, 1U), std::runtime_error);
    EXPECT_THROW((void)device::relay_assign_groups(4U, 0U, 1U, 1U), std::runtime_error);
    EXPECT_THROW((void)device::relay_assign_groups(4U, 1U, 3U, 2U), std::runtime_error);
}

TEST_F(RelaySdpaBwCacheTest, GqaCacheHitAcrossMultiKvRounds) {
    // Hk = capacity + 1 exercises the full grid, uneven multi-KV rounds, GQA boundary resets, and cache-hit rebinding.
    relay_expect_cache_hit_reads_new_inputs(relay_gqa_multi_kv_rounds_shape(512U));
}

TEST_F(RelaySdpaBwCacheTest, DirectPrimCacheHitRebindsAllNineBuffers) {
    using ttml::test_utils::CacheExpectation;
    auto& device = ttml::autograd::ctx().get_device();
    const auto plan = ttml::metal::ops::relay_sdpa_bw::device::plan_relay_layout(device, 256U, 64U, 1U);
    // Partial-row group count (groups_across + 1) exercises a non-rectangular CoreRangeSet; G = 2 with sentinel outputs
    // verifies every preallocated dQ/dK/dV tile is written.
    const uint32_t hk = std::min(plan.capacity, plan.groups_across + 1U);
    const RelayShape s{.B = 1, .H = 2U * hk, .S = 256, .d = 64, .block_tiles = 1, .Hk = hk};
    const auto sentinel = [&](const ttnn::Shape& shape) {
        return ttml::core::from_xtensor<float, tt::tt_metal::DataType::BFLOAT16>(
            xt::xarray<float>(std::vector<std::size_t>{shape[0], shape[1], shape[2], shape[3]}, 1234.5F), &device);
    };
    const auto p1 = relay_problem(s, 17U), p2 = relay_problem(s, 117U);
    const auto [seed1, row1] = relay_make_prim_stats(p1, s.d);
    const auto [seed2, row2] = relay_make_prim_stats(p2, s.d);
    auto dq1 = sentinel(p1.q.logical_shape()), dk1 = sentinel(p1.k.logical_shape()), dv1 = sentinel(p1.v.logical_shape());
    auto dq2 = sentinel(p2.q.logical_shape()), dk2 = sentinel(p2.k.logical_shape()), dv2 = sentinel(p2.v.logical_shape());

    auto entries = device.num_program_cache_entries();
    const auto [o_dq1, o_dk1, o_dv1] =
        ttnn::prim::ttml_relay_sdpa_bw(p1.q, p1.k, p1.v, p1.dout, seed1, row1, s.block_tiles, dq1, dk1, dv1);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Miss, "first prim launch");
    EXPECT_EQ(o_dq1.buffer()->address(), dq1.buffer()->address());
    EXPECT_EQ(o_dk1.buffer()->address(), dk1.buffer()->address());
    EXPECT_EQ(o_dv1.buffer()->address(), dv1.buffer()->address());
    const Grads out1{o_dq1, o_dk1, o_dv1};
    const HostGrads first_host = relay_read(out1);
    relay_expect_close(first_host, relay_reference_fp64(p1));
    ttml::test_utils::expect_new_buffers(
        {p1.q, p1.k, p1.v, p1.dout, seed1, row1, dq1, dk1, dv1},
        {p2.q, p2.k, p2.v, p2.dout, seed2, row2, dq2, dk2, dv2},
        "prim buffers");

    entries = device.num_program_cache_entries();
    const auto [o_dq2, o_dk2, o_dv2] =
        ttnn::prim::ttml_relay_sdpa_bw(p2.q, p2.k, p2.v, p2.dout, seed2, row2, s.block_tiles, dq2, dk2, dv2);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Hit, "second prim launch");
    EXPECT_EQ(o_dq2.buffer()->address(), dq2.buffer()->address());
    EXPECT_EQ(o_dk2.buffer()->address(), dk2.buffer()->address());
    EXPECT_EQ(o_dv2.buffer()->address(), dv2.buffer()->address());
    for (std::size_t g = 0; g < 3; ++g) {
        ttml::test_utils::expect_unchanged(out1[g], first_host[g], kGradNames[g]);
    }
    const HostGrads hit_host = relay_read({o_dq2, o_dk2, o_dv2});
    relay_check_output_contract({o_dq2, o_dk2, o_dv2}, p2);
    relay_expect_close(hit_host, relay_reference_fp64(p2));
    for (std::size_t g = 0; g < 3; ++g) {
        EXPECT_GT(ttml::test_utils::count_bit_mismatches(first_host[g], hit_host[g]), 0U) << kGradNames[g];
    }
    device.clear_program_cache();
    const auto [f_dq2, f_dk2, f_dv2] =
        ttnn::prim::ttml_relay_sdpa_bw(p2.q, p2.k, p2.v, p2.dout, seed2, row2, s.block_tiles);
    relay_expect_bitwise(relay_read({f_dq2, f_dk2, f_dv2}), hit_host, "prim hit vs fresh");

    // Partial preallocation (preallocated_grad_key only) allocates fresh BF16 dQ/dV and reuses dK.
    auto dk_partial = sentinel(p2.k.logical_shape());
    const auto [p_dq2, p_dk2, p_dv2] = ttnn::prim::ttml_relay_sdpa_bw(
        p2.q, p2.k, p2.v, p2.dout, seed2, row2, s.block_tiles, std::nullopt, dk_partial, std::nullopt);
    EXPECT_EQ(p_dk2.buffer()->address(), dk_partial.buffer()->address());
    const HostGrads partial_host = relay_read({p_dq2, p_dk2, p_dv2});
    relay_check_output_contract({p_dq2, p_dk2, p_dv2}, p2);
    relay_expect_bitwise(hit_host, partial_host, "partial prealloc");

    // (B, H, S, 32) row_scalar is accepted and reads only column 0 (columns 1..31 hold non-zero sentinel values).
    const auto row2_host = ttml::core::to_xtensor(row2);
    xt::xarray<float> row2_wide(std::vector<std::size_t>{s.B, s.H, s.S, 32U}, 7.5F);
    for (uint32_t b = 0; b < s.B; ++b) {
        for (uint32_t h = 0; h < s.H; ++h) {
            for (uint32_t r = 0; r < s.S; ++r) {
                row2_wide(b, h, r, 0U) = row2_host(b, h, r, 0U);
            }
        }
    }
    const auto row2_32 = ttml::core::from_xtensor<float, tt::tt_metal::DataType::FLOAT32>(row2_wide, &device);
    const auto [w_dq2, w_dk2, w_dv2] =
        ttnn::prim::ttml_relay_sdpa_bw(p2.q, p2.k, p2.v, p2.dout, seed2, row2_32, s.block_tiles);
    relay_expect_bitwise(hit_host, relay_read({w_dq2, w_dk2, w_dv2}), "row_scalar width 32");
}

TEST_F(RelaySdpaBwCacheTest, CacheMissesOnBlockTilesAndL1Placement) {
    using ttml::test_utils::CacheExpectation;
    auto& device = ttml::autograd::ctx().get_device();
    const auto p = relay_problem({.B = 1, .H = 1, .S = 512, .d = 64, .block_tiles = 1}, kSeed);
    (void)relay_run(p, 1U);
    auto n = device.num_program_cache_entries();
    (void)relay_run(p, 2U);
    ttml::test_utils::expect_cache(n, CacheExpectation::Miss, "block_tiles change");

    // GQA shape exercises both dQ inter-streak reload and dK/dV GQA seed read-back when outputs live in L1.
    const auto p_l1 = relay_problem({.B = 1, .H = 2, .S = 256, .d = 64, .block_tiles = 1, .Hk = 1}, kSeed);
    const auto [seed_d, row_d] = relay_make_prim_stats(p_l1, 64U);
    const auto [dq_d, dk_d, dv_d] = ttnn::prim::ttml_relay_sdpa_bw(p_l1.q, p_l1.k, p_l1.v, p_l1.dout, seed_d, row_d, 1U);
    const HostGrads dram_host = relay_read({dq_d, dk_d, dv_d});

    // Materialize all L1 inputs before sampling the cache counter so only ttml_relay_sdpa_bw can add an entry.
    const auto q_l1 = ttml::ttnn_fixed::to_l1_interleaved(p_l1.q);
    const auto k_l1 = ttml::ttnn_fixed::to_l1_interleaved(p_l1.k);
    const auto v_l1 = ttml::ttnn_fixed::to_l1_interleaved(p_l1.v);
    const auto dout_l1 = ttml::ttnn_fixed::to_l1_interleaved(p_l1.dout);
    const auto seed_l1 = ttml::ttnn_fixed::to_l1_interleaved(seed_d);
    const auto row_l1 = ttml::ttnn_fixed::to_l1_interleaved(row_d);
    n = device.num_program_cache_entries();
    const auto [dq_l1, dk_l1, dv_l1] = ttnn::prim::ttml_relay_sdpa_bw(q_l1, k_l1, v_l1, dout_l1, seed_l1, row_l1, 1U);
    ttml::test_utils::expect_cache(n, CacheExpectation::Miss, "L1 inputs");
    relay_expect_bitwise(dram_host, relay_read({dq_l1, dk_l1, dv_l1}), "L1 inputs vs DRAM");

    // Preallocated L1-interleaved outputs must also miss vs DRAM outputs and produce bitwise-identical grads.
    const auto l1_sentinel = [&](const ttnn::Shape& shape) {
        return ttml::ttnn_fixed::to_l1_interleaved(
            ttml::core::from_xtensor<float, tt::tt_metal::DataType::BFLOAT16>(
                xt::xarray<float>(std::vector<std::size_t>{shape[0], shape[1], shape[2], shape[3]}, 1234.5F), &device));
    };
    auto dq_l1_out = l1_sentinel(p_l1.q.logical_shape());
    auto dk_l1_out = l1_sentinel(p_l1.k.logical_shape());
    auto dv_l1_out = l1_sentinel(p_l1.v.logical_shape());
    n = device.num_program_cache_entries();
    const auto [o_dq_l1, o_dk_l1, o_dv_l1] = ttnn::prim::ttml_relay_sdpa_bw(
        p_l1.q, p_l1.k, p_l1.v, p_l1.dout, seed_d, row_d, 1U, dq_l1_out, dk_l1_out, dv_l1_out);
    ttml::test_utils::expect_cache(n, CacheExpectation::Miss, "L1 preallocated outputs");
    EXPECT_EQ(o_dq_l1.buffer()->address(), dq_l1_out.buffer()->address());
    EXPECT_EQ(o_dk_l1.buffer()->address(), dk_l1_out.buffer()->address());
    EXPECT_EQ(o_dv_l1.buffer()->address(), dv_l1_out.buffer()->address());
    relay_expect_bitwise(dram_host, relay_read({o_dq_l1, o_dk_l1, o_dv_l1}), "L1 outputs vs DRAM");
}

TEST_F(RelaySdpaBwTest, RejectsInvalidShapesAndLayouts) {
    namespace device = ttml::metal::ops::relay_sdpa_bw::device;
    const auto expect_throw = [](auto&& fn, const char* substr) {
        EXPECT_THAT(fn, ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr(substr)));
    };
    const auto gqa_bad = relay_dummy(3U, 2U, 128U, 128U, 64U);
    const auto kv_len_bad = relay_dummy(1U, 1U, 128U, 256U, 64U);
    const auto d_bad = relay_dummy(1U, 1U, 128U, 128U, 48U);
    const auto s_bad = relay_dummy(1U, 1U, 144U, 144U, 64U);
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(gqa_bad.q, gqa_bad.k, gqa_bad.v).has_value());
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(kv_len_bad.q, kv_len_bad.k, kv_len_bad.v).has_value());
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(d_bad.q, d_bad.k, d_bad.v).has_value());
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(s_bad.q, s_bad.k, s_bad.v).has_value());
    expect_throw([&] { (void)relay_run(gqa_bad, 1U); }, "a multiple of");
    expect_throw([&] { (void)relay_run(kv_len_bad, 1U); }, "key must be");
    expect_throw([&] { (void)relay_run(d_bad, 1U); }, "multiples of 32");
    expect_throw([&] { (void)relay_run(s_bad, 1U); }, "multiples of 32");

    const auto p = relay_dummy(2U, 2U, 128U, 128U, 64U);
    const auto bad = relay_empty(ttnn::Shape({1U, 1U, 128U, 64U}));
    EXPECT_EQ(ttml::metal::relay_sdpa_bw_unsupported_reason(p.q, p.k, p.v), std::nullopt);
    const auto valid_gqa = relay_dummy(6U, 2U, 512U, 512U, 64U);
    EXPECT_EQ(ttml::metal::relay_sdpa_bw_unsupported_reason(valid_gqa.q, valid_gqa.k, valid_gqa.v), std::nullopt);
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(p.q, p.k, bad).has_value());
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(p.dout, bad, p.q, p.k, p.v, p.interm, 1U); }, "attn_output");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(p.dout, p.out, p.q, p.k, bad, p.interm, 1U); }, "value");

    // Sequence not split over >= 2 cores, invalid block_tiles, prime C = 17, L1 overflow (d = 288, Bt = 4).
    expect_throw([] { (void)relay_run(relay_dummy(1U, 1U, 96U, 96U, 64U), 1U); }, "does not fit block_tiles");
    expect_throw([] { (void)relay_run(relay_dummy(1U, 1U, 256U, 256U, 64U), 4U); }, "does not fit block_tiles");
    expect_throw([] { (void)relay_run(relay_dummy(1U, 1U, 384U, 384U, 64U), 0U); }, "block_tiles");
    expect_throw([] { (void)relay_run(relay_dummy(1U, 1U, 384U, 384U, 64U), 3U); }, "block_tiles");
    const auto prime_p = relay_dummy(1U, 1U, 1088U, 1088U, 64U);
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(prime_p.q, prime_p.k, prime_p.v).has_value());
    expect_throw([&] { (void)relay_run(prime_p, std::nullopt); }, "fits no block_tiles");
    const auto big_q = relay_empty(ttnn::Shape({1U, 1U, 512U, 288U}));
    const auto big_stat = relay_empty(ttnn::Shape({1U, 1U, 512U, 32U}), tt::tt_metal::DataType::FLOAT32);
    expect_throw(
        [&] { (void)ttnn::prim::ttml_relay_sdpa_bw(big_q, big_q, big_q, big_q, big_stat, big_stat, 4U); },
        "does not fit block_tiles");

    // Empty batch, host tensor, bad key rank, custom tile padding, and unbounded head count per group.
    const auto valid_q = relay_empty(ttnn::Shape({1U, 1U, 128U, 64U}));
    const auto valid_stat = relay_empty(ttnn::Shape({1U, 1U, 128U, 32U}), tt::tt_metal::DataType::FLOAT32);
    const auto host_q = valid_q.cpu();
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(host_q, valid_q, valid_q).has_value());
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(valid_q, host_q, valid_q).has_value());
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(valid_q, valid_q, host_q).has_value());
    const auto zero_b = relay_empty(ttnn::Shape({0U, 1U, 128U, 64U}));
    expect_throw(
        [&] { (void)ttnn::prim::ttml_relay_sdpa_bw(zero_b, zero_b, zero_b, zero_b, valid_stat, valid_stat, 1U); },
        "non-empty");
    expect_throw(
        [&] {
            (void)ttnn::prim::ttml_relay_sdpa_bw(
                valid_q, relay_empty(ttnn::Shape({128U, 64U})), valid_q, valid_q, valid_stat, valid_stat, 1U);
        },
        "key must be");
    const auto custom_padded_q = ttnn::experimental::view(
        relay_empty(ttnn::Shape({1U, 1U, 160U, 64U})),
        ttnn::Shape({1U, 1U, 128U, 64U}),
        ttnn::Shape({1U, 1U, 160U, 64U}));
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(custom_padded_q, valid_q, valid_q).has_value());
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(valid_q, custom_padded_q, valid_q).has_value());
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(valid_q, valid_q, custom_padded_q).has_value());
    expect_throw(
        [&] {
            (void)ttnn::prim::ttml_relay_sdpa_bw(
                custom_padded_q, valid_q, valid_q, valid_q, valid_stat, valid_stat, 1U);
        },
        "padded shape");

    // Strided O(1) runtime args impose no per-group head cap (e.g. 256 query heads on a single group).
    const auto auto_plan = device::find_relay_plan(ttml::autograd::ctx().get_device(), 4032U, 64U);
    ASSERT_TRUE(auto_plan.has_value());
    const auto large_q = relay_empty(ttnn::Shape({1U, 256U, 4032U, 64U}));
    const auto large_kv = relay_empty(ttnn::Shape({1U, 1U, 4032U, 64U}));
    EXPECT_EQ(ttml::metal::relay_sdpa_bw_unsupported_reason(large_q, large_kv, large_kv), std::nullopt);
}

TEST_F(RelaySdpaBwTest, RejectsInvalidDtypesStatsAndPreallocated) {
    const auto expect_throw = [](auto&& fn, const char* substr) {
        EXPECT_THAT(fn, ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr(substr)));
    };
    const auto q = relay_empty(ttnn::Shape({1U, 1U, 256U, 64U}));
    const auto stat = relay_empty(ttnn::Shape({1U, 1U, 256U, 32U}), tt::tt_metal::DataType::FLOAT32);
    const auto fp32_q = relay_empty(ttnn::Shape({1U, 1U, 256U, 64U}), tt::tt_metal::DataType::FLOAT32);
    const auto rm_q =
        relay_empty(ttnn::Shape({1U, 1U, 256U, 64U}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::ROW_MAJOR);
    const auto sharded_q = ttnn::interleaved_to_sharded(
        q,
        tt::tt_metal::MemoryConfig{
            tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED,
            tt::tt_metal::BufferType::L1,
            tt::tt_metal::ShardSpec{
                tt::tt_metal::CoreRangeSet{tt::tt_metal::CoreRange{{0, 0}, {0, 1}}},
                {128U, 64U},
                tt::tt_metal::ShardOrientation::ROW_MAJOR}});
    const auto tiny_tile = [](const ttnn::Shape& shape, tt::tt_metal::DataType dtype) {
        return ttnn::create_device_tensor(
            tt::tt_metal::TensorSpec(
                shape,
                tt::tt_metal::TensorLayout(
                    dtype,
                    tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE, tt::tt_metal::Tile({16U, 32U})),
                    ttnn::DRAM_MEMORY_CONFIG)),
            &ttml::autograd::ctx().get_device());
    };
    const auto tiny_q = tiny_tile(q.logical_shape(), tt::tt_metal::DataType::BFLOAT16);
    const auto tiny_stat = tiny_tile(stat.logical_shape(), tt::tt_metal::DataType::FLOAT32);

    for (const auto& bad_tensor : {fp32_q, rm_q, sharded_q, tiny_q}) {
        EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(bad_tensor, q, q).has_value());
        EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(q, bad_tensor, q).has_value());
        EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(q, q, bad_tensor).has_value());
    }
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(fp32_q, fp32_q, fp32_q, q, q, stat, 1U); }, "dtype");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(rm_q, rm_q, rm_q, q, q, stat, 1U); }, "TILE");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(q, q, sharded_q, q, q, stat, 1U); }, "INTERLEAVED");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(q, q, tiny_q, q, q, stat, 1U); }, "tiles must be 32x32");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(q, tiny_q, q, q, q, stat, 1U); }, "tiles must be 32x32");
    expect_throw([&] { (void)ttnn::prim::ttml_relay_sdpa_bw(q, q, q, q, stat, tiny_stat, 1U); }, "tiles must be 32x32");
    expect_throw(
        [&] { (void)ttnn::prim::ttml_relay_sdpa_bw(q, q, q, q, stat, stat, 1U, tiny_q); }, "tiles must be 32x32");

    const auto bad_dout = relay_empty(ttnn::Shape({1U, 2U, 256U, 64U}));
    const auto bad_row = relay_empty(ttnn::Shape({1U, 1U, 240U, 1U}), tt::tt_metal::DataType::FLOAT32);
    const auto bf16_interm = relay_empty(ttnn::Shape({1U, 1U, 256U, 32U}), tt::tt_metal::DataType::BFLOAT16);
    expect_throw([&] { (void)ttnn::prim::ttml_relay_sdpa_bw(q, q, q, fp32_q, stat, stat, 1U); }, "grad_output");
    expect_throw([&] { (void)ttnn::prim::ttml_relay_sdpa_bw(q, q, q, bad_dout, stat, stat, 1U); }, "grad_output");
    expect_throw([&] { (void)ttnn::prim::ttml_relay_sdpa_bw(q, q, q, q, bf16_interm, stat, 1U); }, "score_seed");
    expect_throw([&] { (void)ttnn::prim::ttml_relay_sdpa_bw(q, q, q, q, bad_row, stat, 1U); }, "score_seed");
    expect_throw([&] { (void)ttnn::prim::ttml_relay_sdpa_bw(q, q, q, q, stat, bad_row, 1U); }, "row_scalar");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(q, q, q, q, q, bf16_interm, 1U); }, "intermediates");

    const auto gqa_q = relay_empty(ttnn::Shape({2U, 4U, 512U, 64U}));
    const auto gqa_k = relay_empty(ttnn::Shape({2U, 1U, 512U, 64U}));
    const auto gqa_s = relay_empty(ttnn::Shape({2U, 4U, 512U, 32U}), tt::tt_metal::DataType::FLOAT32);
    expect_throw(
        [&] {
            (void)ttnn::prim::ttml_relay_sdpa_bw(
                gqa_q, gqa_k, gqa_k, gqa_q, gqa_s, gqa_s, 1U,
                relay_empty(gqa_q.logical_shape(), tt::tt_metal::DataType::FLOAT32));
        },
        "preallocated_grad_query");
    expect_throw(
        [&] {
            (void)ttnn::prim::ttml_relay_sdpa_bw(
                gqa_q, gqa_k, gqa_k, gqa_q, gqa_s, gqa_s, 1U, std::nullopt, relay_empty(gqa_q.logical_shape()));
        },
        "preallocated_grad_key");
}

class RelaySdpaBwNonBlackholeTest : public ttml::test_utils::DeviceSuiteTest {};

TEST_F(RelaySdpaBwNonBlackholeTest, RejectsNonBlackholeArchitecture) {
    if (relay_on_blackhole()) {
        GTEST_SKIP() << "Non-Blackhole architecture rejection test";
    }
    const auto p = relay_dummy(1U, 1U, 128U, 128U, 64U);
    const auto reason = ttml::metal::relay_sdpa_bw_unsupported_reason(p.q, p.k, p.v);
    ASSERT_TRUE(reason.has_value());
    EXPECT_THAT(*reason, ::testing::HasSubstr("Blackhole"));
    EXPECT_THAT(
        [&] { (void)relay_run(p, 1U); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("Blackhole")));
}
