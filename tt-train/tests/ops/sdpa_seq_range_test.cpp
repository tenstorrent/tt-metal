// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "metal/common/sdpa_seq_range.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <xtensor/views/xview.hpp>

#include "metal/ops/sdpa_bw/device/sdpa_bw_kv_device_operation.hpp"
#include "metal/ops/sdpa_bw/device/sdpa_bw_q_device_operation.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_device_operation.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"

namespace {

using namespace ttml;
using metal::AttentionMaskType;
using metal::resolve_and_validate_seq_range;
using metal::SDPASequenceRange;
using test_utils::CacheExpectation;

TEST(SDPASequenceRangeTest, DefaultAndExplicitFullRangesAllowMasks) {
    for (auto mask : {AttentionMaskType::None, AttentionMaskType::Causal, AttentionMaskType::Arbitrary}) {
        EXPECT_TRUE(resolve_and_validate_seq_range(4, 4, {}, mask).is_full());
        EXPECT_TRUE(resolve_and_validate_seq_range(4, 4, {.q_num_tiles = 4, .k_num_tiles = 4}, mask).is_full());
    }
    const auto tail =
        resolve_and_validate_seq_range(4, 5, {.q_tile_offset = 3, .k_tile_offset = 2}, AttentionMaskType::None);
    EXPECT_EQ(tail.St_active, 1U);
    EXPECT_EQ(tail.Kt_active, 3U);
}

TEST(SDPASequenceRangeTest, RejectsInvalidBoundsAndMaskedSubranges) {
    constexpr auto max_count = std::numeric_limits<uint32_t>::max();
    for (const auto range :
         {SDPASequenceRange{.q_tile_offset = 4},
          SDPASequenceRange{.k_tile_offset = 5},
          SDPASequenceRange{.q_tile_offset = 2, .q_num_tiles = 3},
          SDPASequenceRange{.k_tile_offset = 1, .k_num_tiles = 5},
          SDPASequenceRange{.q_tile_offset = 1, .q_num_tiles = max_count},
          SDPASequenceRange{.k_tile_offset = 1, .k_num_tiles = max_count}}) {
        EXPECT_THROW(resolve_and_validate_seq_range(4, 5, range, AttentionMaskType::None), std::runtime_error);
    }
    for (auto mask : {AttentionMaskType::Causal, AttentionMaskType::Arbitrary}) {
        EXPECT_THROW(resolve_and_validate_seq_range(4, 4, {.q_tile_offset = 1}, mask), std::runtime_error);
        EXPECT_THROW(resolve_and_validate_seq_range(4, 4, {.k_num_tiles = 2}, mask), std::runtime_error);
    }
}

constexpr uint32_t B = 2, Hq = 4, Hkv = 2, Sq = 128, Sk = 160, D = 64, Dv = 32;
constexpr uint32_t tile = tt::constants::TILE_HEIGHT;
constexpr float sentinel = -123.0F;

struct Inputs {
    ttnn::Tensor q, k, v, grad;
    std::optional<ttnn::Tensor> gate;
};

Inputs make_inputs(uint32_t seed, bool gated) {
    auto random = [&](uint32_t heads, uint32_t rows, uint32_t width) {
        return core::from_xtensor(
            test_utils::make_uniform_xarray<float>(std::array{B, heads, rows, width}, -1.0F, 1.0F, seed++),
            &autograd::ctx().get_device());
    };
    Inputs inputs{random(Hq, Sq, D), random(Hkv, Sk, D), random(Hkv, Sk, Dv), random(Hq, Sq, Dv), std::nullopt};
    if (gated) {
        inputs.gate = random(Hq, Sq, Dv);
    }
    return inputs;
}

struct Outputs {
    ttnn::Tensor output, lse, dq, u, dk, dv;
    std::optional<ttnn::Tensor> dgate;
};

Outputs run_sdpa(const Inputs& in, const SDPASequenceRange& range, CacheExpectation cache) {
    auto& device = autograd::ctx().get_device();
    const uint32_t rows = in.q.logical_shape()[2];
    const auto fill = [&](const ttnn::Shape& shape, ttnn::DataType dtype = ttnn::DataType::BFLOAT16) {
        return core::full(shape, sentinel, &device, dtype);
    };
    auto output = fill(in.grad.logical_shape());
    auto lse = fill(ttnn::Shape{B, Hq, rows, tile}, ttnn::DataType::FLOAT32);
    auto dq = fill(in.q.logical_shape());
    auto u = fill(ttnn::Shape{1, 1, B * Hq * rows, tile}, ttnn::DataType::FLOAT32);
    auto dk = fill(in.k.logical_shape());
    auto dv = fill(in.v.logical_shape());
    std::optional<ttnn::Tensor> dgate;
    if (in.gate) {
        dgate = fill(in.gate->logical_shape());
    }

    constexpr auto mask = AttentionMaskType::None;
    auto entries = device.num_program_cache_entries();
    ttnn::prim::ttml_sdpa_fw(in.q, in.k, in.v, mask, std::nullopt, 0.0F, true, {}, lse, output, in.gate, range);
    test_utils::expect_cache(entries, cache, "sdpa_fw");
    entries = device.num_program_cache_entries();
    const auto [grad_q, scaler, grad_gate, gated_grad] = ttnn::prim::ttml_sdpa_q_bw(
        in.grad, output, in.q, in.k, in.v, mask, std::nullopt, lse, 0.0F, std::nullopt, dq, u, in.gate, dgate, range);
    test_utils::expect_cache(entries, cache, "sdpa_q_bw");
    entries = device.num_program_cache_entries();
    ttnn::prim::ttml_sdpa_kv_bw(
        gated_grad ? *gated_grad : in.grad, in.q, in.k, in.v, mask, std::nullopt, lse, scaler, 0.0F, {}, dk, dv, range);
    test_utils::expect_cache(entries, cache, "sdpa_kv_bw");
    return {output, lse, dq, u, dk, dv, dgate};
}

// Use compact host slices as the reference: the math and chunk selection are identical, only addressing differs.
void check_range(const Inputs& in, const Outputs& out, uint32_t q0, uint32_t q1, uint32_t k0, uint32_t k1) {
    const auto slice = [](const ttnn::Tensor& tensor, uint32_t begin, uint32_t end) {
        const auto host = core::to_xtensor(tensor);
        const xt::xarray<float> part = xt::view(host, xt::all(), xt::all(), xt::range(begin, end), xt::all());
        return core::from_xtensor(part, &autograd::ctx().get_device());
    };
    Inputs compact{slice(in.q, q0, q1), slice(in.k, k0, k1), slice(in.v, k0, k1), slice(in.grad, q0, q1), std::nullopt};
    if (in.gate) {
        compact.gate = slice(*in.gate, q0, q1);
    }
    const auto ref = run_sdpa(compact, {}, CacheExpectation::Unchecked);
    const auto check = [](const char* name,
                          const ttnn::Tensor& actual,
                          const ttnn::Tensor& expected,
                          uint32_t full_rows,
                          uint32_t begin,
                          uint32_t end) {
        SCOPED_TRACE(name);
        auto full = core::to_xtensor(actual);
        auto part = core::to_xtensor(expected);
        const auto width = actual.logical_shape()[-1];
        // u_scaler flattens batch, heads and sequence. Only column 0 of u_scaler and LSE is defined.
        const auto heads = full.size() / (full_rows * width);
        full.reshape(std::array<std::size_t, 3>{heads, full_rows, width});
        part.reshape(std::array<std::size_t, 3>{heads, end - begin, width});
        const auto cols = actual.dtype() == ttnn::DataType::FLOAT32 ? 1U : width;
        const auto active = xt::view(full, xt::all(), xt::range(begin, end), xt::range(0U, cols));
        EXPECT_TRUE(xt::all(xt::not_equal(active, sentinel)));
        EXPECT_TRUE(xt::all(xt::equal(active, xt::view(part, xt::all(), xt::all(), xt::range(0U, cols)))));
        if (begin != 0) {
            EXPECT_TRUE(xt::all(xt::equal(xt::view(full, xt::all(), xt::range(0U, begin), xt::all()), sentinel)));
        }
        if (end != full_rows) {
            EXPECT_TRUE(xt::all(xt::equal(xt::view(full, xt::all(), xt::range(end, full_rows), xt::all()), sentinel)));
        }
    };
    check("output", out.output, ref.output, Sq, q0, q1);
    check("LSE", out.lse, ref.lse, Sq, q0, q1);
    check("dQ", out.dq, ref.dq, Sq, q0, q1);
    check("u_scaler", out.u, ref.u, Sq, q0, q1);
    check("dK", out.dk, ref.dk, Sk, k0, k1);
    check("dV", out.dv, ref.dv, Sk, k0, k1);
    if (in.gate) {
        check("dGate", out.dgate.value(), ref.dgate.value(), Sq, q0, q1);
    }
}

class SDPASequenceRangeDeviceTest : public test_utils::ProgramCacheSuiteTest {};

TEST_F(SDPASequenceRangeDeviceTest, RejectsCompactBackwardBuffers) {
    using namespace ttml::metal::ops::sdpa_bw::device;
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    const auto in = make_inputs(41, false);
    auto* device = &autograd::ctx().get_device();
    constexpr SDPASequenceRange range{.q_tile_offset = 1, .q_num_tiles = 2, .k_tile_offset = 2, .k_num_tiles = 1};
    const auto lse = core::zeros(ttnn::Shape{B, Hq, Sq, tile}, device, ttnn::DataType::FLOAT32);
    const auto scaler = core::zeros(ttnn::Shape{1, 1, B * Hq * Sq, tile}, device, ttnn::DataType::FLOAT32);
    const auto short_dq = core::zeros(ttnn::Shape{B, Hq, range.q_num_tiles * tile, D}, device);
    const auto short_u =
        core::zeros(ttnn::Shape{1, 1, B * Hq * range.q_num_tiles * tile, tile}, device, ttnn::DataType::FLOAT32);
    const auto short_dk = core::zeros(ttnn::Shape{B, Hkv, range.k_num_tiles * tile, D}, device);
    const auto short_dv = core::zeros(ttnn::Shape{B, Hkv, range.k_num_tiles * tile, Dv}, device);

    // Call the validators directly so a missing check cannot launch an out-of-bounds write.
    const std::optional<ttnn::Tensor> none;
    const auto validate_q = [&](const auto& dq, const auto& u) {
        SDPABackwardQDeviceOperation::validate_on_program_cache_miss(
            {.mask_type = AttentionMaskType::None, .seq_range = range},
            {in.grad, in.grad, in.q, in.k, in.v, none, lse, dq, u, none, none});
    };
    const auto validate_kv = [&](const auto& dk, const auto& dv) {
        SDPABackwardKVDeviceOperation::validate_on_program_cache_miss(
            {.mask_type = AttentionMaskType::None, .seq_range = range},
            {in.grad, in.q, in.k, in.v, none, lse, scaler, dk, dv});
    };
    EXPECT_THAT(
        [&] { validate_q(short_dq, none); },
        ThrowsMessage<std::runtime_error>(HasSubstr("preallocated_grad_query shape")));
    EXPECT_THAT(
        [&] { validate_q(none, short_u); },
        ThrowsMessage<std::runtime_error>(HasSubstr("preallocated_u_scaler shape")));
    EXPECT_THAT(
        [&] { validate_kv(short_dk, none); },
        ThrowsMessage<std::runtime_error>(HasSubstr("preallocated_grad_key shape")));
    EXPECT_THAT(
        [&] { validate_kv(none, short_dv); },
        ThrowsMessage<std::runtime_error>(HasSubstr("preallocated_grad_value shape")));
}

TEST_F(SDPASequenceRangeDeviceTest, InteriorRangesMatchSlicesOnMissAndHit) {
    const auto first = make_inputs(11, false);
    const auto fresh = make_inputs(21, false);
    constexpr SDPASequenceRange range{.q_tile_offset = 1, .q_num_tiles = 2, .k_tile_offset = 2, .k_num_tiles = 1};
    const auto miss = run_sdpa(first, range, CacheExpectation::Miss);
    // Same tensor shapes and active lengths: changing either offset must select a different program.
    auto moved = range;
    moved.q_tile_offset = 2;
    const auto moved_q = run_sdpa(first, moved, CacheExpectation::Miss);
    moved.k_tile_offset = 1;
    const auto moved_k = run_sdpa(first, moved, CacheExpectation::Miss);
    const auto hit = run_sdpa(fresh, range, CacheExpectation::Hit);
    check_range(first, miss, 32, 96, 64, 96);
    check_range(first, moved_q, 64, 128, 64, 96);
    check_range(first, moved_k, 64, 128, 32, 64);
    check_range(fresh, hit, 32, 96, 64, 96);
}

TEST_F(SDPASequenceRangeDeviceTest, GatedTailMatchesSlices) {
    const auto in = make_inputs(31, true);
    const auto out = run_sdpa(in, {.q_tile_offset = 3, .k_tile_offset = 2}, CacheExpectation::Miss);
    check_range(in, out, 96, Sq, 64, Sk);
}

}  // namespace
