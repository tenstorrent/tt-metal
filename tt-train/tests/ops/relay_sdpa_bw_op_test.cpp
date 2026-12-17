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
#include <tt-metalium/utils/math.hpp>
#include <ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp>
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
constexpr double kLongSeqFiniteBar = 0.1;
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

ttnn::Tensor relay_upload(const std::array<uint32_t, 4>& shape, uint32_t seed) {
    return ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed), &ttml::autograd::ctx().get_device());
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

RelayProblem relay_problem(const RelayShape& s, uint32_t seed) {
    const std::array<uint32_t, 4> shape{s.B, s.H, s.S, s.d};
    const std::array<uint32_t, 4> key_shape{s.B, relay_key_heads(s), s.S, s.d};
    auto q = relay_upload(shape, seed);
    auto k = relay_upload(key_shape, seed + 1U);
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

// FP64 dQ, dK, dV from the bf16 values the device holds; D_i = sum_j p_j dp_j.
std::array<std::vector<double>, 3> relay_reference_fp64(
    const RelayProblem& p, AttentionMaskType mask_type = AttentionMaskType::Causal) {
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

std::array<RelayError, 3> relay_expect_close(const HostGrads& got, const std::array<std::vector<double>, 3>& ref) {
    const auto errors = relay_errors(got, ref, "relay");
    for (std::size_t g = 0; g < 3; ++g) {
        EXPECT_TRUE(std::isfinite(errors[g].max_rel) && std::isfinite(errors[g].rel_l2)) << kGradNames[g];
        EXPECT_LT(errors[g].max_rel, kMaxRel) << kGradNames[g];
        EXPECT_LT(errors[g].rel_l2, kRelL2) << kGradNames[g];
    }
    return errors;
}

enum class RelayBar { Fp64, Fp64AndSdpaBw, SdpaBwOnly };

void relay_check_against_fp64(const RelayShape& s, RelayBar bar = RelayBar::Fp64) {
    const auto problem = relay_problem(s, kSeed);
    const auto got = relay_read(relay_run(problem, s.block_tiles, s.mask_type));
    const auto ref = relay_reference_fp64(problem, s.mask_type);
    const auto ours = bar == RelayBar::SdpaBwOnly ? relay_errors(got, ref, "relay") : relay_expect_close(got, ref);
    for (std::size_t g = 0; g < 3; ++g) {
        ASSERT_TRUE(std::isfinite(ours[g].rel_l2) && std::isfinite(ours[g].max_rel)) << kGradNames[g];
        if (bar == RelayBar::SdpaBwOnly) {
            EXPECT_LT(ours[g].rel_l2, kLongSeqFiniteBar) << kGradNames[g];
            EXPECT_LT(ours[g].max_rel, kLongSeqFiniteBar) << kGradNames[g];
        }
    }
    if (bar == RelayBar::Fp64) {
        return;
    }
    const auto base = relay_errors(relay_read(sdpa_bw_run(problem, s.mask_type)), ref, "sdpa_bw");
    for (std::size_t g = 0; g < 3; ++g) {
        ASSERT_TRUE(std::isfinite(base[g].rel_l2) && std::isfinite(base[g].max_rel)) << kGradNames[g];
        EXPECT_LE(ours[g].rel_l2, kVsSdpaBw * base[g].rel_l2 + 1e-4) << kGradNames[g];
        EXPECT_LE(ours[g].max_rel, kVsSdpaBw * base[g].max_rel + 1e-4) << kGradNames[g];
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

RelayShape relay_gqa_seeded_shape(uint32_t S, AttentionMaskType mask_type) {
    const auto capacity =
        ttml::metal::ops::relay_sdpa_bw::device::plan_relay_layout(
            ttml::autograd::ctx().get_device(), S, 64U, 1U, mask_type)
            .capacity;
    return {.B = 1, .H = 2U * capacity, .S = S, .d = 64, .block_tiles = 1, .mask_type = mask_type, .Hk = capacity};
}

uint32_t relay_heads_beyond_grid(uint32_t cores) {
    return ttml::test_utils::num_worker_cores() / cores + 1U;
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
        RelayShapeCase{"Causal_C2_Bt1_Wt2", {.B = 1, .H = 1, .S = 128, .d = 64, .block_tiles = 1}},
        RelayShapeCase{
            "Causal_C4_Bt1_Wt4_VsSdpaBw",
            {.B = 1, .H = 1, .S = 256, .d = 128, .block_tiles = 1},
            RelayBar::Fp64AndSdpaBw},
        RelayShapeCase{"Causal_Wt1_BlockSize1", {.B = 1, .H = 1, .S = 128, .d = 32, .block_tiles = 1}},
        RelayShapeCase{"Causal_Wt7_BlockSize1", {.B = 1, .H = 1, .S = 512, .d = 224, .block_tiles = 4}},
        RelayShapeCase{"Causal_Wt8_BlockSize4", {.B = 1, .H = 1, .S = 128, .d = 256, .block_tiles = 1}},
        RelayShapeCase{"Causal_Bt2", {.B = 1, .H = 1, .S = 512, .d = 64, .block_tiles = 2}},
        RelayShapeCase{"Causal_Bt4_Wt4", {.B = 1, .H = 1, .S = 1024, .d = 128, .block_tiles = 4}},
        RelayShapeCase{
            "Full_C3_Bt1_Wt2", {.B = 1, .H = 1, .S = 96, .d = 64, .block_tiles = 1, .mask_type = AttentionMaskType::None}},
        RelayShapeCase{
            "Full_C8_Bt2_Wt4_VsSdpaBw",
            {.B = 1, .H = 2, .S = 512, .d = 128, .block_tiles = 2, .mask_type = AttentionMaskType::None},
            RelayBar::Fp64AndSdpaBw},
        RelayShapeCase{
            "Full_C3_Bt4_Wt2",
            {.B = 1, .H = 1, .S = 384, .d = 64, .block_tiles = 4, .mask_type = AttentionMaskType::None}}),
    [](const ::testing::TestParamInfo<RelayShapeCase>& info) { return info.param.name; });

TEST_F(RelaySdpaBwTest, NIGHTLY_FullAttentionEightKNoWorseThanSdpaBw) {
    relay_check_against_fp64(
        {.B = 1, .H = 1, .S = 8192, .d = 128, .block_tiles = 4, .mask_type = AttentionMaskType::None},
        RelayBar::SdpaBwOnly);
}

TEST_F(RelaySdpaBwTest, HeadsBeyondGridRunInRounds) {
    relay_check_against_fp64({.B = 1, .H = relay_heads_beyond_grid(8U), .S = 512, .d = 64, .block_tiles = 1});
}

TEST_F(RelaySdpaBwTest, DefaultBlockTilesPicksLargestFitting) {
    const RelayShape s{.B = 2, .H = 8, .S = 512, .d = 64, .block_tiles = std::nullopt};
    const auto& device = ttml::autograd::ctx().get_device();
    const auto pick = [&](uint32_t seq_len) {
        return ttml::metal::ops::relay_sdpa_bw::device::plan_relay_layout(device, seq_len, s.d, std::nullopt).block_tiles;
    };
    EXPECT_EQ(pick(128U), 1U);
    EXPECT_EQ(pick(256U), 2U);
    EXPECT_EQ(pick(512U), 4U);
    relay_check_against_fp64(s);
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
                    const auto groups = device::relay_assign_heads(cap, B, H, Hk);
                    ASSERT_LE(groups.size(), cap);
                    std::vector<uint32_t> seen(B * H, 0U);
                    std::vector<uint32_t> owner(B * Hk, std::numeric_limits<uint32_t>::max());
                    std::size_t rounds = 0U;
                    for (uint32_t g = 0U; g < groups.size(); ++g) {
                        rounds = std::max(rounds, groups[g].size());
                        for (const auto& slot : groups[g]) {
                            ASSERT_EQ(slot.query_head / H, slot.key_head / Hk);
                            ASSERT_EQ(slot.query_head % H / G, slot.key_head % Hk);
                            ASSERT_EQ(slot.grad_head, slot.key_head);
                            ++seen[slot.query_head];
                            const uint32_t prev = owner[slot.grad_head];
                            ASSERT_EQ(slot.seeded, prev != std::numeric_limits<uint32_t>::max());
                            ASSERT_TRUE(!slot.seeded || prev == g);
                            owner[slot.grad_head] = g;
                        }
                    }
                    ASSERT_EQ(device::relay_max_group_heads(cap, B, H, Hk), static_cast<uint32_t>(rounds));
                    ASSERT_TRUE(std::all_of(seen.begin(), seen.end(), [](uint32_t n) { return n == 1U; }));
                }
            }
        }
    }
    EXPECT_THROW((void)device::relay_assign_heads(0U, 1U, 1U, 1U), std::runtime_error);
    EXPECT_THROW((void)device::relay_assign_heads(4U, 0U, 1U, 1U), std::runtime_error);
    EXPECT_THROW((void)device::relay_assign_heads(4U, 1U, 3U, 2U), std::runtime_error);
    EXPECT_THROW((void)device::relay_max_group_heads(4U, 0U, 2U, 2U), std::runtime_error);
}

TEST_F(RelaySdpaBwTest, GqaSeedsAcrossRounds) {
    relay_check_against_fp64(relay_gqa_seeded_shape(512U, AttentionMaskType::Causal));
}

TEST_F(RelaySdpaBwTest, FullAttentionGqaSeedsAcrossRounds) {
    relay_check_against_fp64(relay_gqa_seeded_shape(256U, AttentionMaskType::None));
}

TEST_F(RelaySdpaBwCacheTest, CacheHitReadsNewInputs) {
    relay_expect_cache_hit_reads_new_inputs({.B = 1, .H = 1, .S = 256, .d = 64, .block_tiles = 1});
    relay_expect_cache_hit_reads_new_inputs(
        {.B = 1, .H = 1, .S = 256, .d = 64, .block_tiles = 1, .mask_type = AttentionMaskType::None});
}

TEST_F(RelaySdpaBwCacheTest, CacheHitInRoundsReadsNewInputs) {
    relay_expect_cache_hit_reads_new_inputs(
        {.B = 1, .H = relay_heads_beyond_grid(8U), .S = 512, .d = 64, .block_tiles = 1});
}

TEST_F(RelaySdpaBwCacheTest, GqaCacheHitInRoundsReadsNewInputs) {
    relay_expect_cache_hit_reads_new_inputs(relay_gqa_seeded_shape(512U, AttentionMaskType::Causal));
}

TEST_F(RelaySdpaBwCacheTest, DirectPrimCacheHitRebindsAllNineBuffers) {
    using ttml::test_utils::CacheExpectation;
    const RelayShape s{.B = 1, .H = 2, .S = 256, .d = 64, .block_tiles = 1};
    auto& device = ttml::autograd::ctx().get_device();
    const auto p1 = relay_problem(s, 17U), p2 = relay_problem(s, 117U);
    const auto [seed1, row1] = relay_make_prim_stats(p1, s.d);
    const auto [seed2, row2] = relay_make_prim_stats(p2, s.d);
    auto dq1 = relay_empty(p1.q.logical_shape(), tt::tt_metal::DataType::FLOAT32);
    auto dk1 = relay_empty(p1.k.logical_shape(), tt::tt_metal::DataType::FLOAT32);
    auto dv1 = relay_empty(p1.v.logical_shape(), tt::tt_metal::DataType::FLOAT32);
    auto dq2 = relay_empty(p2.q.logical_shape(), tt::tt_metal::DataType::FLOAT32);
    auto dk2 = relay_empty(p2.k.logical_shape(), tt::tt_metal::DataType::FLOAT32);
    auto dv2 = relay_empty(p2.v.logical_shape(), tt::tt_metal::DataType::FLOAT32);

    auto entries = device.num_program_cache_entries();
    const auto [o_dq1, o_dk1, o_dv1] =
        ttnn::prim::ttml_relay_sdpa_bw(p1.q, p1.k, p1.v, p1.dout, seed1, row1, s.block_tiles, s.mask_type, dq1, dk1, dv1);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Miss, "first prim launch");
    const Grads out1{o_dq1, o_dk1, o_dv1};
    const HostGrads first_host = relay_read(out1);
    ttml::test_utils::expect_new_buffers(
        {p1.q, p1.k, p1.v, p1.dout, seed1, row1, dq1, dk1, dv1},
        {p2.q, p2.k, p2.v, p2.dout, seed2, row2, dq2, dk2, dv2},
        "prim buffers");

    entries = device.num_program_cache_entries();
    const auto [o_dq2, o_dk2, o_dv2] =
        ttnn::prim::ttml_relay_sdpa_bw(p2.q, p2.k, p2.v, p2.dout, seed2, row2, s.block_tiles, s.mask_type, dq2, dk2, dv2);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Hit, "second prim launch");
    for (std::size_t g = 0; g < 3; ++g) {
        ttml::test_utils::expect_unchanged(out1[g], first_host[g], kGradNames[g]);
    }
    const HostGrads hit_host = relay_read({o_dq2, o_dk2, o_dv2});
    device.clear_program_cache();
    const auto [f_dq2, f_dk2, f_dv2] =
        ttnn::prim::ttml_relay_sdpa_bw(p2.q, p2.k, p2.v, p2.dout, seed2, row2, s.block_tiles, s.mask_type);
    relay_expect_bitwise(relay_read({f_dq2, f_dk2, f_dv2}), hit_host, "prim hit vs fresh");
}

TEST_F(RelaySdpaBwCacheTest, CacheMissesOnMaskBlockTilesAndL1Placement) {
    auto& device = ttml::autograd::ctx().get_device();
    const auto p = relay_problem({.B = 1, .H = 1, .S = 512, .d = 64, .block_tiles = 1}, kSeed);
    (void)relay_run(p, 1U, AttentionMaskType::Causal);
    auto n = device.num_program_cache_entries();
    (void)relay_run(p, 1U, AttentionMaskType::None);
    EXPECT_GT(device.num_program_cache_entries(), n);
    n = device.num_program_cache_entries();
    (void)relay_run(p, 2U, AttentionMaskType::Causal);
    EXPECT_GT(device.num_program_cache_entries(), n);

    const auto p_l1 = relay_problem({.B = 1, .H = 1, .S = 256, .d = 64, .block_tiles = 1}, kSeed);
    const auto [seed_d, row_d] = relay_make_prim_stats(p_l1, 64U);
    const auto [dq_d, dk_d, dv_d] = ttnn::prim::ttml_relay_sdpa_bw(p_l1.q, p_l1.k, p_l1.v, p_l1.dout, seed_d, row_d, 1U);
    n = device.num_program_cache_entries();
    const auto [dq_l1, dk_l1, dv_l1] = ttnn::prim::ttml_relay_sdpa_bw(
        ttml::ttnn_fixed::to_l1_interleaved(p_l1.q),
        ttml::ttnn_fixed::to_l1_interleaved(p_l1.k),
        ttml::ttnn_fixed::to_l1_interleaved(p_l1.v),
        ttml::ttnn_fixed::to_l1_interleaved(p_l1.dout),
        ttml::ttnn_fixed::to_l1_interleaved(seed_d),
        ttml::ttnn_fixed::to_l1_interleaved(row_d),
        1U);
    EXPECT_GT(device.num_program_cache_entries(), n);
    relay_expect_bitwise(relay_read({dq_d, dk_d, dv_d}), relay_read({dq_l1, dk_l1, dv_l1}), "L1 vs DRAM");
}

TEST_F(RelaySdpaBwTest, RejectsInvalidShapesAndLayouts) {
    namespace device = ttml::metal::ops::relay_sdpa_bw::device;
    const auto expect_throw = [](auto&& fn, const char* substr) {
        EXPECT_THAT(fn, ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr(substr)));
    };
    expect_throw([] { (void)relay_run(relay_dummy(1U, 1U, 64U, 64U, 64U), 1U, AttentionMaskType::None); }, "C >= 3");
    expect_throw([] { (void)relay_run(relay_dummy(3U, 2U, 128U, 128U, 64U), 1U); }, "a multiple of");
    expect_throw([] { (void)relay_run(relay_dummy(1U, 1U, 128U, 256U, 64U), 1U); }, "key must be");
    expect_throw([] { (void)relay_run(relay_dummy(1U, 1U, 128U, 128U, 48U), 1U); }, "multiples of 32");
    expect_throw([] { (void)relay_run(relay_dummy(1U, 1U, 144U, 144U, 64U), 1U); }, "multiples of 32");

    const auto p = relay_dummy(2U, 2U, 128U, 128U, 64U);
    const auto bad = relay_empty(ttnn::Shape({1U, 1U, 128U, 64U}));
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

    // Empty batch, bad key rank, and runtime-arg head cap.
    const auto valid_q = relay_empty(ttnn::Shape({1U, 1U, 128U, 64U}));
    const auto valid_stat = relay_empty(ttnn::Shape({1U, 1U, 128U, 32U}), tt::tt_metal::DataType::FLOAT32);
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

    const auto auto_plan =
        device::find_relay_plan(ttml::autograd::ctx().get_device(), 4032U, 64U, AttentionMaskType::Causal);
    ASSERT_TRUE(auto_plan.has_value());
    const uint32_t overflow_h = auto_plan->capacity * device::kMaxHeadsPerGroup + 1U;
    const auto hq = relay_empty(ttnn::Shape({1U, overflow_h, 4032U, 64U}));
    const auto hs = relay_empty(ttnn::Shape({1U, overflow_h, 4032U, 32U}), tt::tt_metal::DataType::FLOAT32);
    EXPECT_THAT(ttml::metal::relay_sdpa_bw_unsupported_reason(hq, hq, hq).value(), ::testing::HasSubstr("runtime-arg"));
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(hq, hq, hq, hq, hq, hs, auto_plan->block_tiles); }, "runtime args");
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

    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(q, q, q, AttentionMaskType::Arbitrary).has_value());
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(fp32_q, q, q).has_value());
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(rm_q, q, q).has_value());
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(sharded_q, q, q).has_value());
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(q, q, q, q, q, stat, 1U, AttentionMaskType::Arbitrary); }, "Arbitrary");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(fp32_q, fp32_q, fp32_q, q, q, stat, 1U); }, "dtype");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(rm_q, rm_q, rm_q, q, q, stat, 1U); }, "TILE");
    expect_throw([&] { (void)ttml::metal::relay_sdpa_bw(q, q, sharded_q, q, q, stat, 1U); }, "INTERLEAVED");

    const auto bad_row = relay_empty(ttnn::Shape({1U, 1U, 240U, 1U}), tt::tt_metal::DataType::FLOAT32);
    const auto bf16_interm = relay_empty(ttnn::Shape({1U, 1U, 256U, 32U}), tt::tt_metal::DataType::BFLOAT16);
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
                gqa_q, gqa_k, gqa_k, gqa_q, gqa_s, gqa_s, 1U, AttentionMaskType::Causal, std::nullopt,
                relay_empty(gqa_q.logical_shape(), tt::tt_metal::DataType::FLOAT32));
        },
        "preallocated_grad_key");
}

TEST_F(RelaySdpaBwTest, OverwritesSentinelPreallocatedOutputs) {
    auto& dev = ttml::autograd::ctx().get_device();
    const auto sentinel = [&](const ttnn::Shape& shape) {
        return ttml::core::from_xtensor<float, tt::tt_metal::DataType::FLOAT32>(
            xt::xarray<float>(std::vector<std::size_t>{shape[0], shape[1], shape[2], shape[3]}, 1234.5F), &dev);
    };
    const RelayShape s{.B = 1, .H = 2, .S = 256, .d = 64, .block_tiles = 1};
    const auto p = relay_problem(s, kSeed);
    const auto ref = relay_run(p, s.block_tiles, s.mask_type);
    const auto [seed, row] = relay_make_prim_stats(p, s.d);
    auto dq = sentinel(p.q.logical_shape()), dk = sentinel(p.k.logical_shape()), dv = sentinel(p.v.logical_shape());
    const auto [out_dq, out_dk, out_dv] =
        ttnn::prim::ttml_relay_sdpa_bw(p.q, p.k, p.v, p.dout, seed, row, s.block_tiles, s.mask_type, dq, dk, dv);
    EXPECT_EQ(out_dq.buffer()->address(), dq.buffer()->address());
    EXPECT_EQ(out_dk.buffer()->address(), dk.buffer()->address());
    EXPECT_EQ(out_dv.buffer()->address(), dv.buffer()->address());
    relay_expect_bitwise(relay_read(ref), relay_read({out_dq, out_dk, out_dv}), "sentinel");
}
