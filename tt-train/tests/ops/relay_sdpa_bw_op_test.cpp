// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/common/const_utils.hpp"
#include "metal/operations.hpp"
#include "metal/ops/relay_sdpa_bw/device/relay_layout.hpp"
#include "metal/ops/relay_sdpa_bw/device/relay_sdpa_bw_device_operation.hpp"
#include "metal/ops/relay_sdpa_bw/relay_sdpa_bw.hpp"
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
// BF16 inputs have half-ULP ~3.9e-3; measured error vs FP64 up to S = 1024 is ~1e-3..3e-3.
constexpr double kMaxRel = 5e-3;
constexpr double kRelL2 = 5e-3;
constexpr double kVsSdpaBw = 1.25;
constexpr std::array<const char*, 3> kGradNames{"dQ", "dK", "dV"};

struct RelayShape {
    uint32_t B;
    uint32_t H;
    uint32_t S;
    uint32_t d;
    std::optional<uint32_t> block_tiles;
    AttentionMaskType mask_type = AttentionMaskType::Causal;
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

RelayProblem relay_problem(const RelayShape& s, uint32_t seed, float qk_bound = 1.0F) {
    const std::array<uint32_t, 4> shape{s.B, s.H, s.S, s.d};
    const std::array<uint32_t, 4> key_shape{s.B, relay_key_heads(s), s.S, s.d};
    auto q = relay_upload(shape, seed, -qk_bound, qk_bound);
    auto k = relay_upload(key_shape, seed + 1U, -qk_bound, qk_bound);
    auto v = relay_upload(key_shape, seed + 2U);
    const auto fw = ttml::metal::sdpa_fw(q, k, v, s.mask_type, std::nullopt, 0.0F, /*return_intermediates=*/true);
    return {.q = q, .k = k, .v = v, .dout = relay_upload(shape, seed + 3U), .out = fw[0].value(), .interm = fw[1].value()};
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

Grads relay_run(
    const RelayProblem& p,
    std::optional<uint32_t> block_tiles,
    AttentionMaskType mask_type = AttentionMaskType::Causal) {
    return ttml::metal::relay_sdpa_bw(p.dout, p.out, p.q, p.k, p.v, p.interm, block_tiles, mask_type);
}

Grads sdpa_bw_run(const RelayProblem& p, AttentionMaskType mask_type = AttentionMaskType::Causal) {
    const auto grads = ttml::metal::sdpa_bw(p.dout, p.out, p.q, p.k, p.v, p.interm, mask_type);
    return {std::get<0>(grads).value(), std::get<1>(grads).value(), std::get<2>(grads).value()};
}

std::pair<ttnn::Tensor, ttnn::Tensor> relay_make_prim_stats(const RelayProblem& p, uint32_t d) {
    const auto row_scalar = ttml::ttnn_fixed::sum_ttnn(
        ttnn::multiply(p.dout, p.out, ttnn::DataType::FLOAT32), /*dim=*/3, /*keep_dim=*/true);
    const auto head_dim = static_cast<float>(d);
    const auto score_seed = ttnn::multiply(ttnn::add(p.interm, 0.5F * std::log(head_dim)), -std::sqrt(head_dim));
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

struct RelayForwardReference {
    xt::xarray<float> out;
    xt::xarray<float> lse;
};

// FP64 dQ, dK, dV from the bf16 values the device holds; D_i = sum_j p_j dp_j.
std::array<std::vector<double>, 3> relay_reference_fp64(
    const RelayProblem& p,
    AttentionMaskType mask_type = AttentionMaskType::Causal,
    RelayForwardReference* forward = nullptr) {
    const bool causal = mask_type == AttentionMaskType::Causal;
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
    std::vector<double> out_row(d);
    if (forward != nullptr) {
        forward->out.resize(q.shape());
        forward->lse = xt::zeros<float>({q.shape()[0], q.shape()[1], q.shape()[2], std::size_t{32}});
    }

    for (std::size_t bh = 0; bh < heads; ++bh) {
        const std::size_t off = bh * head_size;
        const std::size_t key_off = (bh / group) * head_size;
        for (uint32_t i = 0; i < S; ++i) {
            const uint32_t cols = causal ? i + 1U : S;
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
            // Reuse the normalized row to isolate backward accuracy without another QK^T pass.
            if (forward != nullptr) {
                const auto row = bh * S + i;
                forward->lse.flat(row * 32U) = static_cast<float>(row_max + std::log(sum));
                std::fill(out_row.begin(), out_row.end(), 0.0);
                for (uint32_t j = 0; j < cols; ++j) {
                    const float* vj = v.data() + key_off + static_cast<std::size_t>(j) * d;
                    for (uint32_t e = 0; e < d; ++e) {
                        out_row[e] += prob[j] * vj[e];
                    }
                }
                std::copy(out_row.begin(), out_row.end(), forward->out.data() + row * d);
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
RelayError relay_error(const xt::xarray<float>& got, const std::vector<double>& ref, std::size_t heads) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    RelayError worst;
    if (got.size() != ref.size()) {
        return {kInf, kInf};
    }
    const std::size_t n = ref.size() / heads;
    for (std::size_t h = 0; h < heads; ++h) {
        double max_diff = 0.0, max_ref = 0.0, diff_sq = 0.0, ref_sq = 0.0;
        for (std::size_t idx = h * n; idx < (h + 1) * n; ++idx) {
            const double val = static_cast<double>(got.flat(idx));
            if (!std::isfinite(val)) {
                return {kInf, kInf};
            }
            const double diff = val - ref[idx];
            max_diff = std::max(max_diff, std::abs(diff));
            max_ref = std::max(max_ref, std::abs(ref[idx]));
            diff_sq += diff * diff;
            ref_sq += ref[idx] * ref[idx];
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
        errors[g] = relay_error(got[g], ref[g], got[g].shape()[0] * got[g].shape()[1]);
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
    const std::array<RelayError, 3>& ours,
    const RelayProblem& problem,
    const std::array<std::vector<double>, 3>& ref,
    AttentionMaskType mask_type = AttentionMaskType::Causal) {
    const auto base = relay_errors(relay_read(sdpa_bw_run(problem, mask_type)), ref, "sdpa_bw");
    for (std::size_t g = 0; g < 3; ++g) {
        ASSERT_TRUE(std::isfinite(base[g].rel_l2) && std::isfinite(base[g].max_rel)) << kGradNames[g];
        EXPECT_LE(ours[g].rel_l2, kVsSdpaBw * base[g].rel_l2 + 1e-4) << kGradNames[g];
        EXPECT_LE(ours[g].max_rel, kVsSdpaBw * base[g].max_rel + 1e-4) << kGradNames[g];
    }
}

enum class RelayBar { Fp64, Fp64AndSdpaBw };

// Check FP32 dtype, exact 4D shape, and nonzero low-13 mantissa bits (catches stale set_pack_round_10b_mant).
void relay_check_output_contract(
    const Grads& grads, const HostGrads& host, const RelayProblem& problem, bool expect_full_fp32_precision = true) {
    const std::array<ttnn::Shape, 3> expected_shapes{
        problem.q.logical_shape(), problem.k.logical_shape(), problem.v.logical_shape()};
    for (std::size_t g = 0; g < 3; ++g) {
        EXPECT_EQ(grads[g].dtype(), tt::tt_metal::DataType::FLOAT32) << kGradNames[g];
        EXPECT_EQ(grads[g].logical_shape(), expected_shapes[g]) << kGradNames[g];
        if (expect_full_fp32_precision) {
            std::size_t low_mantissa_nonzero = 0U;
            for (std::size_t idx = 0; idx < host[g].size(); ++idx) {
                if ((std::bit_cast<uint32_t>(host[g].flat(idx)) & 0x1FFFU) != 0U) {
                    ++low_mantissa_nonzero;
                }
            }
            EXPECT_GT(low_mantissa_nonzero, 0U) << kGradNames[g] << " appears truncated below FP32";
        }
    }
}

void relay_check_against_fp64(const RelayShape& s, RelayBar bar = RelayBar::Fp64) {
    const auto problem = relay_problem(s, kSeed);
    const auto grads = relay_run(problem, s.block_tiles, s.mask_type);
    const auto got = relay_read(grads);
    relay_check_output_contract(grads, got, problem);
    const auto ref = relay_reference_fp64(problem, s.mask_type);
    const auto ours = relay_expect_close(got, ref);
    if (bar == RelayBar::Fp64AndSdpaBw) {
        relay_expect_no_worse_than_sdpa_bw(ours, problem, ref, s.mask_type);
    }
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
    const auto first = relay_run(p1, s.block_tiles, s.mask_type);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Miss, "first launch");
    const auto first_host = relay_read(first);

    const auto p2 = relay_problem(s, 105U);
    ttml::test_utils::expect_new_buffers(
        {p1.q, p1.k, p1.v, p1.dout, p1.out, p1.interm}, {p2.q, p2.k, p2.v, p2.dout, p2.out, p2.interm}, "inputs");

    entries = device.num_program_cache_entries();
    const auto second = relay_run(p2, s.block_tiles, s.mask_type);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Hit, "launch on new inputs");
    ttml::test_utils::expect_new_buffers(
        std::vector<ttnn::Tensor>(first.begin(), first.end()),
        std::vector<ttnn::Tensor>(second.begin(), second.end()),
        "outputs");
    for (std::size_t g = 0; g < 3; ++g) {
        ttml::test_utils::expect_unchanged(first[g], first_host[g], std::string("first ") + kGradNames[g]);
    }
    const auto hit = relay_read(second);
    relay_expect_close(hit, relay_reference_fp64(p2, s.mask_type));
    device.clear_program_cache();
    relay_expect_bitwise(relay_read(relay_run(p2, s.block_tiles, s.mask_type)), hit, "hit vs fresh");
    for (std::size_t g = 0; g < 3; ++g) {
        EXPECT_GT(ttml::test_utils::count_bit_mismatches(first_host[g], hit[g]), 0U) << kGradNames[g];
    }
}

RelayShape relay_gqa_multi_kv_rounds_shape(uint32_t S, uint32_t group_size, AttentionMaskType mask_type) {
    const auto capacity = ttml::metal::ops::relay_sdpa_bw::device::plan_relay_layout(
                              ttml::autograd::ctx().get_device(), S, 64U, 1U, mask_type)
                              .capacity;
    const uint32_t hk = capacity + 1U;
    return {.B = 1, .H = group_size * hk, .S = S, .d = 64, .block_tiles = 1, .mask_type = mask_type, .Hk = hk};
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
            RelayBar::Fp64AndSdpaBw},
        RelayShapeCase{
            "Full_C3_Bt1_Wt2",
            {.B = 1, .H = 1, .S = 96, .d = 64, .block_tiles = 1, .mask_type = AttentionMaskType::None}},
        RelayShapeCase{
            "Full_C8_Bt2_Wt4_VsSdpaBw",
            {.B = 1, .H = 2, .S = 512, .d = 128, .block_tiles = 2, .mask_type = AttentionMaskType::None},
            RelayBar::Fp64AndSdpaBw},
        RelayShapeCase{
            "Full_C3_Bt4_Wt2",
            {.B = 1, .H = 1, .S = 384, .d = 64, .block_tiles = 4, .mask_type = AttentionMaskType::None}}),
    [](const ::testing::TestParamInfo<RelayShapeCase>& info) { return info.param.name; });

TEST_F(RelaySdpaBwTest, NIGHTLY_FullAttentionEightKGradientAccuracy) {
    const RelayShape s{.B = 1, .H = 1, .S = 8192, .d = 128, .block_tiles = 4, .mask_type = AttentionMaskType::None};
    auto problem = relay_problem(s, kSeed);
    RelayForwardReference forward;
    const auto ref = relay_reference_fp64(problem, s.mask_type, &forward);

    // At 8K the saved forward LSE carries a long-row bias (see NIGHTLY_SDPAForwardTest_LongRows_Fp64Reference).
    // Worst Blackhole errors across dQ/dK/dV: 3.91% max_rel, 3.60% rel_l2. Allow ~25% headroom on each.
    const auto grads = relay_run(problem, s.block_tiles, s.mask_type);
    const auto got = relay_read(grads);
    relay_check_output_contract(grads, got, problem);
    const auto ours = relay_expect_close(got, ref, /*max_rel_bar=*/0.05, /*rel_l2_bar=*/0.045);
    relay_expect_no_worse_than_sdpa_bw(ours, problem, ref, s.mask_type);

    // Same inputs and gradient oracle, but only the contractual BF16 O and FP32 LSE rounding.
    SCOPED_TRACE("backward with host-computed O and LSE");
    auto* device = &ttml::autograd::ctx().get_device();
    problem.out = ttml::core::from_xtensor(forward.out, device);
    problem.interm = ttml::core::from_xtensor<float, tt::tt_metal::DataType::FLOAT32>(forward.lse, device);
    relay_expect_close(relay_read(relay_run(problem, s.block_tiles, s.mask_type)), ref);
}

TEST_F(RelaySdpaBwTest, NIGHTLY_FullAttentionConstantValueCancellation) {
    // Uniform attention with V = dO = 1 gives dV = 1 and dP - D = 0. Nonzero Q and K
    // make any residual score gradient visible in both dQ and dK.
    auto* device = &ttml::autograd::ctx().get_device();
    constexpr uint32_t d = 128U;
    for (const uint32_t S : {256U, 8192U}) {
        SCOPED_TRACE(S);
        const auto ones =
            ttml::core::from_xtensor(xt::xarray<float>(std::vector<std::size_t>{1, 1, S, d}, 1.0F), device);
        const auto check = [&](const ttnn::Tensor& out, const ttnn::Tensor& lse, float dqk_tol, float dv_tol) {
            const RelayProblem problem{ones, ones, ones, ones, out, lse};
            const auto grads = relay_read(relay_run(problem, std::nullopt, AttentionMaskType::None));
            for (std::size_t g = 0; g < grads.size(); ++g) {
                ASSERT_TRUE(xt::all(xt::isfinite(grads[g]))) << kGradNames[g];
                const float expected = g == 2 ? 1.0F : 0.0F;
                const float max_abs = xt::amax(xt::abs(grads[g] - expected))();
                std::cout << "S=" << S << " " << kGradNames[g] << " max_abs=" << max_abs << "\n";
                EXPECT_LT(max_abs, g == 2 ? dv_tol : dqk_tol) << kGradNames[g];
            }
        };

        // At 8K the device forward bias gives up to 0.254 absolute dQ/dK error and 0.043 dV error.
        const auto fw = ttml::metal::sdpa_fw(
            ones, ones, ones, AttentionMaskType::None, std::nullopt, 0.0F, /*return_intermediates=*/true);
        check(fw[0].value(), fw[1].value(), S == 8192U ? 0.30F : 0.005F, S == 8192U ? 0.05F : 0.005F);

        // Every logit is sqrt(d), so the exact saved values are O = 1 and LSE = sqrt(d) + log(S).
        SCOPED_TRACE("backward with analytic O and LSE");
        const auto lse = ttml::core::from_xtensor<float, tt::tt_metal::DataType::FLOAT32>(
            xt::xarray<float>(std::vector<std::size_t>{1, 1, S, 32}, static_cast<float>(std::sqrt(d) + std::log(S))),
            device);
        check(ones, lse, 0.005F, 0.005F);
    }
}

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
    // Three 128-token blocks fit a full ring, but causal needs pairs of blocks.
    EXPECT_EQ(pick(384U), 2U);
    const auto full = ttml::metal::ops::relay_sdpa_bw::device::plan_relay_layout(
        device, 384U, s.d, std::nullopt, AttentionMaskType::None);
    EXPECT_TRUE(full.is_full());
    EXPECT_EQ(full.block_tiles, 4U);
    EXPECT_EQ(full.cores, 3U);
    // d = 288 overflows L1 at block_tiles = 4, so auto-selection falls back to block_tiles = 2.
    EXPECT_EQ(pick(512U, 288U), 2U);
    relay_check_against_fp64(s);
}

TEST_F(RelaySdpaBwTest, ZeroGradOutputAndPeakedScoresMatchFp64) {
    const RelayShape s{.B = 1, .H = 1, .S = 128, .d = 64, .block_tiles = 1};
    auto zero_p = relay_problem(s, kSeed);
    zero_p.dout = ttml::core::from_xtensor(
        xt::xarray<float>(std::vector<std::size_t>{s.B, s.H, s.S, s.d}, 0.0F), &ttml::autograd::ctx().get_device());
    const auto zero_grads = relay_run(zero_p, s.block_tiles);
    const auto zero_host = relay_read(zero_grads);
    relay_check_output_contract(zero_grads, zero_host, zero_p, /*expect_full_fp32_precision=*/false);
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
    const auto peaked_host = relay_read(peaked_grads);
    relay_check_output_contract(peaked_grads, peaked_host, peaked_p);
    const auto peaked_ref = relay_reference_fp64(peaked_p);
    const auto peaked_ours = relay_expect_close(peaked_host, peaked_ref, /*max_rel_bar=*/1e-2, /*rel_l2_bar=*/kRelL2);
    relay_expect_no_worse_than_sdpa_bw(peaked_ours, peaked_p, peaked_ref);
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
    relay_expect_cache_hit_reads_new_inputs(
        relay_gqa_multi_kv_rounds_shape(/*S=*/512U, /*group_size=*/2U, AttentionMaskType::Causal));
    // Three ring steps per head × three heads flips the ping-pong slot at the next KV round.
    // The middle query head both receives and passes on the accumulated dK/dV.
    relay_expect_cache_hit_reads_new_inputs(
        relay_gqa_multi_kv_rounds_shape(/*S=*/96U, /*group_size=*/3U, AttentionMaskType::None));
}

TEST_F(RelaySdpaBwCacheTest, DirectPrimCacheHitRebindsAllNineBuffers) {
    using ttml::test_utils::CacheExpectation;
    auto& device = ttml::autograd::ctx().get_device();
    const auto plan = ttml::metal::ops::relay_sdpa_bw::device::plan_relay_layout(device, 256U, 64U, 1U);
    // Partial-row group count (groups_across + 1) exercises a non-rectangular CoreRangeSet; G = 2 with sentinel outputs
    // verifies gi = 0 overwrites preallocated dK/dV before gi = 1 seeds from DRAM.
    const uint32_t hk = std::min(plan.capacity, plan.groups_across + 1U);
    const RelayShape s{.B = 1, .H = 2U * hk, .S = 256, .d = 64, .block_tiles = 1, .Hk = hk};
    const auto sentinel = [&](const ttnn::Shape& shape) {
        return ttml::core::from_xtensor<float, tt::tt_metal::DataType::FLOAT32>(
            xt::xarray<float>(std::vector<std::size_t>{shape[0], shape[1], shape[2], shape[3]}, 1234.5F), &device);
    };
    const auto p1 = relay_problem(s, 17U), p2 = relay_problem(s, 117U);
    const auto [seed1, row1] = relay_make_prim_stats(p1, s.d);
    const auto [seed2, row2] = relay_make_prim_stats(p2, s.d);
    auto dq1 = sentinel(p1.q.logical_shape()), dk1 = sentinel(p1.k.logical_shape()), dv1 = sentinel(p1.v.logical_shape());
    auto dq2 = sentinel(p2.q.logical_shape()), dk2 = sentinel(p2.k.logical_shape()), dv2 = sentinel(p2.v.logical_shape());

    auto entries = device.num_program_cache_entries();
    const auto [o_dq1, o_dk1, o_dv1] = ttnn::prim::ttml_relay_sdpa_bw(
        p1.q, p1.k, p1.v, p1.dout, seed1, row1, s.block_tiles, s.mask_type, dq1, dk1, dv1);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Miss, "first prim launch");
    EXPECT_EQ(o_dq1.buffer()->address(), dq1.buffer()->address());
    EXPECT_EQ(o_dk1.buffer()->address(), dk1.buffer()->address());
    EXPECT_EQ(o_dv1.buffer()->address(), dv1.buffer()->address());
    const Grads out1{o_dq1, o_dk1, o_dv1};
    const HostGrads first_host = relay_read(out1);
    ttml::test_utils::expect_new_buffers(
        {p1.q, p1.k, p1.v, p1.dout, seed1, row1, dq1, dk1, dv1},
        {p2.q, p2.k, p2.v, p2.dout, seed2, row2, dq2, dk2, dv2},
        "prim buffers");

    entries = device.num_program_cache_entries();
    const auto [o_dq2, o_dk2, o_dv2] = ttnn::prim::ttml_relay_sdpa_bw(
        p2.q, p2.k, p2.v, p2.dout, seed2, row2, s.block_tiles, s.mask_type, dq2, dk2, dv2);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Hit, "second prim launch");
    EXPECT_EQ(o_dq2.buffer()->address(), dq2.buffer()->address());
    EXPECT_EQ(o_dk2.buffer()->address(), dk2.buffer()->address());
    EXPECT_EQ(o_dv2.buffer()->address(), dv2.buffer()->address());
    for (std::size_t g = 0; g < 3; ++g) {
        ttml::test_utils::expect_unchanged(out1[g], first_host[g], kGradNames[g]);
    }
    const HostGrads hit_host = relay_read({o_dq2, o_dk2, o_dv2});
    relay_check_output_contract({o_dq2, o_dk2, o_dv2}, hit_host, p2);
    relay_expect_close(hit_host, relay_reference_fp64(p2));
    for (std::size_t g = 0; g < 3; ++g) {
        EXPECT_GT(ttml::test_utils::count_bit_mismatches(first_host[g], hit_host[g]), 0U) << kGradNames[g];
    }
    device.clear_program_cache();
    const auto [f_dq2, f_dk2, f_dv2] =
        ttnn::prim::ttml_relay_sdpa_bw(p2.q, p2.k, p2.v, p2.dout, seed2, row2, s.block_tiles, s.mask_type);
    relay_expect_bitwise(relay_read({f_dq2, f_dk2, f_dv2}), hit_host, "prim hit vs fresh");

    // Partial preallocation (preallocated_grad_key only) allocates fresh FP32 dQ/dV and reuses dK.
    auto dk_partial = sentinel(p2.k.logical_shape());
    const auto [p_dq2, p_dk2, p_dv2] = ttnn::prim::ttml_relay_sdpa_bw(
        p2.q, p2.k, p2.v, p2.dout, seed2, row2, s.block_tiles, s.mask_type, std::nullopt, dk_partial, std::nullopt);
    EXPECT_EQ(p_dk2.buffer()->address(), dk_partial.buffer()->address());
    const HostGrads partial_host = relay_read({p_dq2, p_dk2, p_dv2});
    relay_check_output_contract({p_dq2, p_dk2, p_dv2}, partial_host, p2);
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

TEST_F(RelaySdpaBwCacheTest, CacheMissesOnMaskBlockTilesAndL1Placement) {
    using ttml::test_utils::CacheExpectation;
    auto& device = ttml::autograd::ctx().get_device();
    // Build both forward results before counting backward programs: O and LSE depend on the mask.
    RelayShape shape{.B = 1, .H = 1, .S = 512, .d = 64, .block_tiles = 1};
    const auto causal = relay_problem(shape, kSeed);
    shape.mask_type = AttentionMaskType::None;
    const auto full = relay_problem(shape, kSeed);
    (void)relay_run(causal, 1U);
    auto n = device.num_program_cache_entries();
    const auto full_grads = relay_run(full, 1U, AttentionMaskType::None);
    ttml::test_utils::expect_cache(n, CacheExpectation::Miss, "mask change");
    relay_expect_close(relay_read(full_grads), relay_reference_fp64(full, AttentionMaskType::None));
    n = device.num_program_cache_entries();
    (void)relay_run(causal, 2U);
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
            ttml::core::from_xtensor<float, tt::tt_metal::DataType::FLOAT32>(
                xt::xarray<float>(std::vector<std::size_t>{shape[0], shape[1], shape[2], shape[3]}, 1234.5F), &device));
    };
    auto dq_l1_out = l1_sentinel(p_l1.q.logical_shape());
    auto dk_l1_out = l1_sentinel(p_l1.k.logical_shape());
    auto dv_l1_out = l1_sentinel(p_l1.v.logical_shape());
    n = device.num_program_cache_entries();
    const auto [o_dq_l1, o_dk_l1, o_dv_l1] = ttnn::prim::ttml_relay_sdpa_bw(
        p_l1.q,
        p_l1.k,
        p_l1.v,
        p_l1.dout,
        seed_d,
        row_d,
        1U,
        AttentionMaskType::Causal,
        dq_l1_out,
        dk_l1_out,
        dv_l1_out);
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
    expect_throw([] { (void)relay_run(relay_dummy(1U, 1U, 64U, 64U, 64U), 1U, AttentionMaskType::None); }, "C >= 3");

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

TEST_F(RelaySdpaBwTest, RejectsInvalidDtypesMasksStatsAndPreallocated) {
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
    const auto tiny_fp32_q = tiny_tile(q.logical_shape(), tt::tt_metal::DataType::FLOAT32);
    const auto tiny_stat = tiny_tile(stat.logical_shape(), tt::tt_metal::DataType::FLOAT32);

    for (const auto& bad_tensor : {fp32_q, rm_q, sharded_q, tiny_q}) {
        EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(bad_tensor, q, q).has_value());
        EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(q, bad_tensor, q).has_value());
        EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(q, q, bad_tensor).has_value());
    }
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(q, q, q, AttentionMaskType::Arbitrary).has_value());
    expect_throw(
        [&] { (void)ttml::metal::relay_sdpa_bw(q, q, q, q, q, stat, 1U, AttentionMaskType::Arbitrary); }, "Arbitrary");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(fp32_q, fp32_q, fp32_q, q, q, stat, 1U); }, "dtype");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(rm_q, rm_q, rm_q, q, q, stat, 1U); }, "TILE");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(q, q, sharded_q, q, q, stat, 1U); }, "INTERLEAVED");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(q, q, tiny_q, q, q, stat, 1U); }, "32x32 tiles");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(q, tiny_q, q, q, q, stat, 1U); }, "32x32 tiles");
    expect_throw([&] { (void)ttnn::prim::ttml_relay_sdpa_bw(q, q, q, q, stat, tiny_stat, 1U); }, "32x32 tiles");
    expect_throw(
        [&] {
            (void)ttnn::prim::ttml_relay_sdpa_bw(q, q, q, q, stat, stat, 1U, AttentionMaskType::Causal, tiny_fp32_q);
        },
        "32x32 tiles");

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
                gqa_q, gqa_k, gqa_k, gqa_q, gqa_s, gqa_s, 1U, AttentionMaskType::Causal, gqa_q);
        },
        "preallocated_grad_query");
    expect_throw(
        [&] {
            (void)ttnn::prim::ttml_relay_sdpa_bw(
                gqa_q,
                gqa_k,
                gqa_k,
                gqa_q,
                gqa_s,
                gqa_s,
                1U,
                AttentionMaskType::Causal,
                std::nullopt,
                relay_empty(gqa_q.logical_shape(), tt::tt_metal::DataType::FLOAT32));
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
