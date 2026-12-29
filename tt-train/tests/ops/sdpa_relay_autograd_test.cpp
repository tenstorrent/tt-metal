// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp>
#include <vector>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/operations.hpp"
#include "metal/ops/relay_sdpa_bw/device/relay_sdpa_bw_device_operation.hpp"
#include "ops/scaled_dot_product_attention.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "test_utils/relative_l2.hpp"

class SdpaRelayAutogradTest : public ttml::test_utils::DeviceSuiteTest {
protected:
    void SetUp() override {
        if (ttml::autograd::ctx().get_device().arch() != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "relay_sdpa_bw is Blackhole only";
        }
    }
};

namespace {

using ttml::metal::ops::relay_sdpa_bw::device::RelaySDPABackwardDeviceOperation;
using ttml::ops::SDPABackward;
using HostGrads = std::array<xt::xarray<float>, 3>;

// BF16 typecast of relay's FP32 grads + reduction-order diff vs sdpa_bw is ~1e-3..4e-3 rel_l2.
constexpr double kAutogradRelL2 = 1e-2;

struct Inputs {
    ttnn::Tensor q, k, v, dout;
};

ttnn::Tensor upload(const std::array<uint32_t, 4>& shape, uint32_t seed) {
    return ttml::core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed), &ttml::autograd::ctx().get_device());
}

Inputs make_inputs(uint32_t q_heads, uint32_t kv_heads, uint32_t S, uint32_t d, uint32_t seed = 42U) {
    const std::array<uint32_t, 4> q_shape{1U, q_heads, S, d}, kv_shape{1U, kv_heads, S, d};
    return {upload(q_shape, seed), upload(kv_shape, seed + 1U), upload(kv_shape, seed + 2U), upload(q_shape, seed + 3U)};
}

bool calltrace_ran_relay(const std::vector<std::string>& trace) {
    const std::string name = ttml::test_utils::op_name<RelaySDPABackwardDeviceOperation>();
    return std::find(trace.begin(), trace.end(), name) != trace.end();
}

std::vector<std::string> backward_calltrace_with_retain(const ttml::autograd::TensorPtr& out, bool retain_graph) {
    ttnn::graph::ScopedGraphCapture capture(ttnn::graph::GraphProcessor::RunMode::NORMAL);
    out->backward(retain_graph);
    return ttnn::graph::extract_calltrace(capture.end_graph_capture());
}

struct BackwardResult {
    std::array<ttnn::Tensor, 3> grads;
    bool ran_relay = false;
};

BackwardResult autograd_grads_with_trace(
    const Inputs& in,
    SDPABackward backward,
    const std::optional<ttnn::Tensor>& mask = std::nullopt,
    float dropout_probability = 0.0F,
    const std::optional<ttnn::Tensor>& gate = std::nullopt,
    bool is_causal = true) {
    using ttml::autograd::create_tensor;
    auto q = create_tensor(in.q, true), k = create_tensor(in.k, true), v = create_tensor(in.v, true);
    auto mask_ptr = mask ? std::optional(create_tensor(*mask)) : std::nullopt;
    auto gate_ptr = gate ? std::optional(create_tensor(*gate, false)) : std::nullopt;
    auto out =
        ttml::ops::scaled_dot_product_attention(q, k, v, mask_ptr, dropout_probability, gate_ptr, backward, is_causal);
    out->set_grad(in.dout);
    const auto trace = ttml::test_utils::backward_calltrace(out);
    BackwardResult res{.grads = {q->get_grad(), k->get_grad(), v->get_grad()}, .ran_relay = calltrace_ran_relay(trace)};
    ttml::autograd::ctx().reset_graph();
    return res;
}

HostGrads to_host(const std::array<ttnn::Tensor, 3>& grads) {
    return {ttml::core::to_xtensor(grads[0]), ttml::core::to_xtensor(grads[1]), ttml::core::to_xtensor(grads[2])};
}

void expect_bitwise_fallback(
    const Inputs& in, const std::optional<ttnn::Tensor>& gate = std::nullopt, bool is_causal = true) {
    const auto relay_res = autograd_grads_with_trace(in, SDPABackward::Relay, std::nullopt, 0.0F, gate, is_causal);
    EXPECT_FALSE(relay_res.ran_relay);
    const auto fallback_res = autograd_grads_with_trace(in, SDPABackward::Default, std::nullopt, 0.0F, gate, is_causal);
    const HostGrads relay = to_host(relay_res.grads), fallback = to_host(fallback_res.grads);
    for (size_t g = 0; g < 3U; ++g) {
        EXPECT_EQ(ttml::test_utils::count_bit_mismatches(fallback[g], relay[g]), 0U) << "gradient " << g;
    }
}

void expect_relay_grads_are_the_ops_grads(const Inputs& in, bool is_causal) {
    using ttml::metal::AttentionMaskType;
    const auto mask_type = is_causal ? AttentionMaskType::Causal : AttentionMaskType::None;
    ASSERT_FALSE(ttml::metal::relay_sdpa_bw_unsupported_reason(in.q, in.k, in.v, mask_type).has_value());
    const auto relay_res =
        autograd_grads_with_trace(in, SDPABackward::Relay, std::nullopt, 0.0F, std::nullopt, is_causal);
    ASSERT_TRUE(relay_res.ran_relay);
    const auto fallback_res =
        autograd_grads_with_trace(in, SDPABackward::Default, std::nullopt, 0.0F, std::nullopt, is_causal);
    ASSERT_FALSE(fallback_res.ran_relay);
    const auto fw =
        ttml::metal::sdpa_fw(in.q, in.k, in.v, mask_type, std::nullopt, 0.0F, /*return_intermediates=*/true);
    const auto op =
        ttml::metal::relay_sdpa_bw(in.dout, fw[0].value(), in.q, in.k, in.v, fw[1].value(), std::nullopt, mask_type);
    const HostGrads relay_host = to_host(relay_res.grads), fallback_host = to_host(fallback_res.grads);
    for (size_t g = 0; g < 3U; ++g) {
        EXPECT_EQ(relay_res.grads[g].dtype(), fallback_res.grads[g].dtype());
        EXPECT_EQ(relay_res.grads[g].logical_shape(), fallback_res.grads[g].logical_shape());
        const auto op_host = ttml::core::to_xtensor(ttnn::typecast(op[g], relay_res.grads[g].dtype()));
        EXPECT_EQ(ttml::test_utils::count_bit_mismatches(op_host, relay_host[g]), 0U) << "gradient " << g;
        EXPECT_LT(ttml::test_utils::relative_l2(relay_host[g], fallback_host[g]), kAutogradRelL2) << "gradient " << g;
    }
}

}  // namespace

TEST_F(SdpaRelayAutogradTest, GroupedQueryRelayGradsAreTheOpsGrads) {
    expect_relay_grads_are_the_ops_grads(make_inputs(4U, 2U, 256U, 64U), /*is_causal=*/true);
}

TEST_F(SdpaRelayAutogradTest, FullAttentionUsesThreeCoreRing) {
    // S = 96 exercises the minimum 3-core full attention ring through autograd.
    expect_relay_grads_are_the_ops_grads(make_inputs(4U, 2U, 96U, 64U), /*is_causal=*/false);
}

TEST_F(SdpaRelayAutogradTest, AccumulatesGradientsAcrossRetainedGraphBackward) {
    using ttml::autograd::create_tensor;
    const Inputs in = make_inputs(2U, 2U, 256U, 64U, 50U);
    const auto dout2 = upload({1U, 2U, 256U, 64U}, 99U);
    auto q = create_tensor(in.q, true), k = create_tensor(in.k, true), v = create_tensor(in.v, true);
    auto out = ttml::ops::scaled_dot_product_attention(q, k, v, std::nullopt, 0.0F, std::nullopt, SDPABackward::Relay);
    out->set_grad(in.dout);
    EXPECT_TRUE(calltrace_ran_relay(backward_calltrace_with_retain(out, /*retain_graph=*/true)));
    const HostGrads pass1 = to_host({q->get_grad(), k->get_grad(), v->get_grad()});
    out->set_grad(dout2);
    EXPECT_TRUE(calltrace_ran_relay(backward_calltrace_with_retain(out, /*retain_graph=*/false)));
    const HostGrads acc = to_host({q->get_grad(), k->get_grad(), v->get_grad()});
    ttml::autograd::ctx().reset_graph();
    const HostGrads pass2 = to_host(autograd_grads_with_trace({in.q, in.k, in.v, dout2}, SDPABackward::Relay).grads);
    for (size_t g = 0; g < 3U; ++g) {
        EXPECT_LT(ttml::test_utils::relative_l2(acc[g], pass1[g] + pass2[g]), kAutogradRelL2) << "gradient " << g;
    }
}

TEST_F(SdpaRelayAutogradTest, RejectsExplicitMaskAndDropout) {
    const Inputs in = make_inputs(1U, 1U, 256U, 64U);
    const auto mask = ttml::core::from_xtensor(
        xt::xarray<float>(xt::ones<float>({1U, 1U, 256U, 256U})), &ttml::autograd::ctx().get_device());
    EXPECT_THAT(
        [&] { (void)autograd_grads_with_trace(in, SDPABackward::Relay, mask); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("explicit attention mask")));
    EXPECT_THAT(
        [&] { (void)autograd_grads_with_trace(in, SDPABackward::Relay, std::nullopt, 0.1F); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("does not support dropout")));
}

// Head dim exceeds relay's L1 budget at block_tiles = 1, so relay has no valid core layout and falls back.
TEST_F(SdpaRelayAutogradTest, FallsBackToDefaultWhenNoCoreLayoutFits) {
    const Inputs in = make_inputs(1U, 1U, 32U, 1280U);
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(in.q, in.k, in.v).has_value());
    expect_bitwise_fallback(in);
    EXPECT_TRUE(
        ttml::metal::relay_sdpa_bw_unsupported_reason(in.q, in.k, in.v, ttml::metal::AttentionMaskType::None)
            .has_value());
    expect_bitwise_fallback(in, std::nullopt, /*is_causal=*/false);
}

TEST_F(SdpaRelayAutogradTest, MultiPassRelayGradsAreTheOpsGrads) {
    // At 6K the reduced KV traffic can make a resident single pass cheaper on a 120-core grid.
    constexpr uint32_t seq_len = 12288U;
    const auto plan = ttml::metal::ops::relay_sdpa_bw::device::plan_relay_layout(
        ttml::autograd::ctx().get_device(),
        seq_len,
        128U,
        std::nullopt,
        8U,
        ttml::metal::AttentionMaskType::Causal,
        std::nullopt,
        2U);
    ASSERT_TRUE(plan.multi_pass());
    expect_relay_grads_are_the_ops_grads(make_inputs(8U, 2U, seq_len, 128U), /*is_causal=*/true);
}

TEST_F(SdpaRelayAutogradTest, FallsBackToDefaultOnUnsupportedInputs) {
    const Inputs in = make_inputs(1U, 1U, 256U, 64U);
    expect_bitwise_fallback(in, upload({1U, 1U, 256U, 64U}, 46U));  // gate

    // Dv != Dqk falls back to default sdpa_bw.
    const Inputs diff_vdim{
        .q = in.q, .k = in.k, .v = upload({1U, 1U, 256U, 128U}, 51U), .dout = upload({1U, 1U, 256U, 128U}, 52U)};
    EXPECT_TRUE(ttml::metal::relay_sdpa_bw_unsupported_reason(diff_vdim.q, diff_vdim.k, diff_vdim.v).has_value());
    expect_bitwise_fallback(diff_vdim);

    // All-frozen inputs skip relay cleanly without attaching a backward node or initializing grads.
    {
        auto q = ttml::autograd::create_tensor(in.q, false);
        auto k = ttml::autograd::create_tensor(in.k, false);
        auto v = ttml::autograd::create_tensor(in.v, false);
        auto out =
            ttml::ops::scaled_dot_product_attention(q, k, v, std::nullopt, 0.0F, std::nullopt, SDPABackward::Relay);
        EXPECT_FALSE(out->get_requires_grad());
        EXPECT_FALSE(q->is_grad_initialized());
        EXPECT_FALSE(k->is_grad_initialized());
        EXPECT_FALSE(v->is_grad_initialized());
        ttml::autograd::ctx().reset_graph();
    }

    Inputs sharded = in;
    sharded.dout = ttnn::interleaved_to_sharded(
        in.dout,
        tt::tt_metal::MemoryConfig{
            tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED,
            tt::tt_metal::BufferType::L1,
            tt::tt_metal::ShardSpec{
                tt::tt_metal::CoreRangeSet{tt::tt_metal::CoreRange{{0, 0}, {0, 1}}},
                {128U, 64U},
                tt::tt_metal::ShardOrientation::ROW_MAJOR}});
    expect_bitwise_fallback(sharded);

    Inputs fp32_dout = in;
    fp32_dout.dout = ttnn::typecast(in.dout, ttnn::DataType::FLOAT32);
    EXPECT_THAT(
        [&] { (void)autograd_grads_with_trace(fp32_dout, SDPABackward::Relay); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("SDPABackwardQ")));
    ttml::autograd::ctx().reset_graph();

    // Frozen input falls back without initializing grad on the frozen tensor.
    for (int frozen = 0; frozen < 3; ++frozen) {
        const auto run = [&](SDPABackward mode) {
            auto q = ttml::autograd::create_tensor(in.q, frozen != 0);
            auto k = ttml::autograd::create_tensor(in.k, frozen != 1);
            auto v = ttml::autograd::create_tensor(in.v, frozen != 2);
            auto out = ttml::ops::scaled_dot_product_attention(q, k, v, std::nullopt, 0.0F, std::nullopt, mode);
            out->set_grad(in.dout);
            const auto trace = ttml::test_utils::backward_calltrace(out);
            std::array<ttml::autograd::TensorPtr, 3> ts{q, k, v};
            EXPECT_FALSE(ts[frozen]->is_grad_initialized());
            std::array<std::optional<xt::xarray<float>>, 3> grads;
            for (int g = 0; g < 3; ++g) {
                if (g != frozen) {
                    grads[g] = ttml::core::to_xtensor(ts[g]->get_grad());
                }
            }
            ttml::autograd::ctx().reset_graph();
            return std::make_pair(std::move(grads), calltrace_ran_relay(trace));
        };
        const auto [rg, ran] = run(SDPABackward::Relay);
        EXPECT_FALSE(ran);
        const auto [dg, _] = run(SDPABackward::Default);
        for (int g = 0; g < 3; ++g) {
            if (g != frozen) {
                EXPECT_EQ(ttml::test_utils::count_bit_mismatches(*dg[g], *rg[g]), 0U);
            }
        }
    }
}
