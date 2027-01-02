// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A SpanMask with different spans per device: each device gets its own mask, and the SDPA ops build one program per
// device, each visiting its own device's key tiles. ops/sdpa_bw_op_test.cpp covers the single-device behavior.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/operations.hpp"
#include "ops/span_mask.hpp"
#include "test_utils/mesh_utils.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "test_utils/relative_l2.hpp"

namespace {

using ttml::ops::SpanMask;
using ttml::test_utils::CacheExpectation;

constexpr uint32_t kDevices = 2U;
constexpr uint32_t kSq = 256U;
constexpr uint32_t kSk = 512U;
constexpr uint32_t kTile = 32U;
constexpr float kMaxRelL2 = 1e-2F;
constexpr std::array<const char*, 5> kOutputs = {"output", "LSE", "dQ", "dK", "dV"};

class Mesh1x2SpanMaskTest : public ttml::test_utils::Mesh1x2SuiteFixture {};

// Query tile row t of a device sees two whole key tiles: `offset` + t, and one of the last eight.
std::vector<uint32_t> device_spans(uint32_t offset) {
    std::vector<uint32_t> spans;
    for (uint32_t row = 0; row < kSq; ++row) {
        const uint32_t t = row / kTile;
        const uint32_t first = (t + offset) % 8U * kTile;
        const uint32_t second = (8U + (t + 3U * offset) % 8U) * kTile;
        spans.insert(spans.end(), {first, first + kTile, second, second + kTile});
    }
    return spans;
}

SpanMask make_mask(const std::array<uint32_t, kDevices>& offsets) {
    std::vector<uint32_t> spans;
    for (const uint32_t offset : offsets) {
        const auto device = device_spans(offset);
        spans.insert(spans.end(), device.begin(), device.end());
    }
    return SpanMask(spans, kSq, kSk, &ttml::autograd::ctx().get_device());
}

struct Inputs {
    ttnn::Tensor query, key, value, grad_output;
};

Inputs make_inputs(uint32_t seed) {
    const auto uniform = [](const std::array<std::size_t, 4>& shape, uint32_t tensor_seed) {
        return ttml::core::from_xtensor(
            ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, tensor_seed),
            &ttml::autograd::ctx().get_device());
    };
    return {
        .query = uniform({1U, 8U, kSq, 64U}, seed),
        .key = uniform({1U, 2U, kSk, 64U}, seed + 1U),
        .value = uniform({1U, 2U, kSk, 64U}, seed + 2U),
        .grad_output = uniform({1U, 8U, kSq, 64U}, seed + 3U)};
}

std::array<ttnn::Tensor, 5> run_sdpa(
    const Inputs& in, const ttnn::Tensor& mask, const ttml::metal::DeviceTileRanges& ranges) {
    using namespace ttml::metal;
    // One-tile K steps, so that the forward visits exactly the ranges.
    const SDPAForwardProgramConfig config{.q_chunk_size = kTile, .k_chunk_size = kTile, .heads_per_item = 1U};
    const auto fw = sdpa_fw(
        in.query, in.key, in.value, AttentionMaskType::Arbitrary, mask, 0.0F, true, std::nullopt, config, ranges);
    const auto [dQ, dK, dV, dG] = sdpa_bw(
        in.grad_output,
        fw[0].value(),
        in.query,
        in.key,
        in.value,
        fw[1].value(),
        AttentionMaskType::Arbitrary,
        mask,
        0.0F,
        std::nullopt,
        std::nullopt,
        /*grads=*/{},
        /*program_config=*/{},
        ranges);
    return {fw[0].value(), fw[1].value(), dQ.value(), dK.value(), dV.value()};
}

void expect_close(
    const std::array<ttnn::Tensor, 5>& actual, const std::array<ttnn::Tensor, 5>& expected, const std::string& label) {
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto got = ttml::core::to_xtensor(actual[i], ttml::core::IdentityComposer{});
        const auto want = ttml::core::to_xtensor(expected[i], ttml::core::IdentityComposer{});
        ASSERT_EQ(got.size(), kDevices);
        ASSERT_EQ(want.size(), kDevices);
        // The inputs are replicated, so only the masks make the devices differ: enough that the other device's result
        // would fail the check below.
        EXPECT_GT(ttml::test_utils::relative_l2(want[0], want[1]), kMaxRelL2) << label << ": " << kOutputs[i];
        for (uint32_t d = 0; d < kDevices; ++d) {
            EXPECT_LT(ttml::test_utils::relative_l2(got[d], want[d]), kMaxRelL2)
                << label << ": " << kOutputs[i] << " on device " << d;
        }
    }
}

}  // namespace

TEST_F(Mesh1x2SpanMaskTest, EachDeviceVisitsItsOwnKeyTiles) {
    auto& device = ttml::test_utils::device_with_empty_program_cache();
    const std::array<SpanMask, 2> masks = {make_mask({0U, 1U}), make_mask({3U, 2U})};
    const std::array<Inputs, 2> inputs = {make_inputs(11U), make_inputs(21U)};
    // Keeps every key, so the ranges alone decide what a query row sees: a program holding another device's ranges
    // gives that device's result.
    const auto all_visible = ttml::core::ones(ttnn::Shape({1U, 1U, kSq, kSk}), &device);

    std::vector<std::array<ttnn::Tensor, 5>> ranged;
    for (std::size_t pass = 0; pass < masks.size(); ++pass) {
        ASSERT_EQ(masks[pass].key_tile_ranges().size(), kDevices);
        const auto entries = device.num_program_cache_entries();
        ranged.push_back(run_sdpa(inputs[pass], all_visible, masks[pass].key_tile_ranges()));
        ttml::test_utils::expect_cache(
            entries, pass == 0U ? CacheExpectation::Miss : CacheExpectation::Hit, "pass " + std::to_string(pass));
    }
    for (std::size_t pass = 0; pass < masks.size(); ++pass) {
        const auto dense = run_sdpa(inputs[pass], masks[pass].mask(), /*ranges=*/{});
        expect_close(ranged[pass], dense, "pass " + std::to_string(pass));
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
    }
}

// One set of spans for a mesh keeps one program for all devices, a different cache entry from the per-device ones.
TEST_F(Mesh1x2SpanMaskTest, SharedAndPerDeviceSpansUseSeparatePrograms) {
    auto& device = ttml::test_utils::device_with_empty_program_cache();
    const auto in = make_inputs(31U);
    const SpanMask shared(device_spans(1U), kSq, kSk, &device);
    ASSERT_EQ(shared.key_tile_ranges().size(), 1U);
    const SpanMask per_device = make_mask({1U, 1U});
    const auto from_shared = run_sdpa(in, shared.mask(), shared.key_tile_ranges());
    const auto entries = device.num_program_cache_entries();
    const auto from_per_device = run_sdpa(in, per_device.mask(), per_device.key_tile_ranges());
    ttml::test_utils::expect_cache(entries, CacheExpectation::Miss, "per-device spans after shared ones");
    for (std::size_t i = 0; i < from_shared.size(); ++i) {
        const auto a = ttml::core::to_xtensor(from_shared[i], ttml::core::IdentityComposer{});
        const auto b = ttml::core::to_xtensor(from_per_device[i], ttml::core::IdentityComposer{});
        for (uint32_t d = 0; d < kDevices; ++d) {
            EXPECT_TRUE(a[d] == b[d]) << kOutputs[i] << " on device " << d;
        }
    }
}
