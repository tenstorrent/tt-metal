// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/grouped_dynamic_causal_conv_op.hpp"

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <vector>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/ops/grouped_dynamic_conv/device/grouped_dynamic_conv_device_operation.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "test_utils/relative_l2.hpp"

namespace {

struct Case {
    std::string name;
    uint32_t batch, seq, channels, kernel_size, block, group;
    bool fused;  // whether grouped_dynamic_causal_conv takes the fused device op for these DRAM inputs

    [[nodiscard]] uint32_t rows() const {
        return batch * seq;
    }
    [[nodiscard]] uint32_t groups() const {
        return channels / group;
    }
    [[nodiscard]] uint32_t padded_groups() const {
        return (groups() + 31U) / 32U * 32U;
    }
};

void PrintTo(const Case& c, std::ostream* os) {
    *os << c.name;
}

xt::xarray<float> random_tensor(const std::vector<size_t>& shape, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    xt::xarray<float> out = xt::empty<float>(shape);
    for (auto& value : out) {
        value = static_cast<float>(bfloat16(dist(gen)));  // exact on device, so the reference sees the same inputs
    }
    return out;
}

struct Problem {
    xt::xarray<float> x, dynamic_kernel, base_kernel, grad_out;
};

// Every column of the dynamic kernel is random, its group padding included: the padding must not reach the output.
Problem random_problem(const Case& c, uint32_t seed) {
    return {
        random_tensor({c.batch, 1, c.seq, c.channels}, seed),
        random_tensor({c.batch, 1, c.seq, c.kernel_size * c.padded_groups()}, seed + 1),
        random_tensor({1, 1, c.kernel_size, c.channels}, seed + 2),
        random_tensor({c.batch, 1, c.seq, c.channels}, seed + 3),
    };
}

struct Reference {
    xt::xarray<float> out, grad_input, grad_dynamic_kernel, grad_base_kernel;
};

// The op's definition and its gradients over flattened rows; row t's block starts at t - t % block.
Reference reference(const Case& c, const Problem& p) {
    const size_t N = c.rows(), C = c.channels, K = c.kernel_size, Gp = c.padded_groups(), L = c.block, gs = c.group;
    const float* x = p.x.data();
    const float* dynamic_kernel = p.dynamic_kernel.data();
    const float* base_kernel = p.base_kernel.data();
    const float* gy = p.grad_out.data();
    Reference r{
        xt::zeros_like(p.x),
        xt::zeros_like(p.x),
        xt::zeros_like(p.dynamic_kernel),
        xt::zeros<float>(p.base_kernel.shape())};
    for (size_t t = 0; t < N; ++t) {
        for (size_t o = 0; o < K && o <= t % L; ++o) {
            const size_t s = t - o;  // the source row, same block
            for (size_t ch = 0; ch < C; ++ch) {
                const size_t d = t * K * Gp + o * Gp + ch / gs;
                const float w = base_kernel[o * C + ch] + dynamic_kernel[d];
                r.out.data()[t * C + ch] += w * x[s * C + ch];
                r.grad_input.data()[s * C + ch] += w * gy[t * C + ch];
                r.grad_dynamic_kernel.data()[d] += gy[t * C + ch] * x[s * C + ch];
                r.grad_base_kernel.data()[o * C + ch] += gy[t * C + ch] * x[s * C + ch];
            }
        }
    }
    return r;
}

// bf16 inputs and outputs against an fp32 reference: the largest error is bounded relative to the tensor's largest
// magnitude, and the relative L2 error catches errors spread over many small entries.
constexpr double kMaxOfMax = 2e-2;
constexpr double kRelativeL2 = 6e-3;

void expect_close(const xt::xarray<float>& expected, const xt::xarray<float>& actual, const std::string& name) {
    ASSERT_EQ(expected.shape(), actual.shape()) << name;
    const double scale = xt::amax(xt::abs(expected))();
    const double max_diff = xt::amax(xt::abs(xt::cast<double>(actual) - xt::cast<double>(expected)))();
    const double rel_l2 = ttml::test_utils::relative_l2(actual, expected);
    fmt::print("[conv] {}: max|diff| / max {:.3e}, relative L2 {:.3e}\n", name, max_diff / scale, rel_l2);
    EXPECT_LE(max_diff, kMaxOfMax * scale) << name << " max|diff| of max " << scale;
    EXPECT_LE(rel_l2, kRelativeL2) << name << " relative L2";
}

const std::string kFusedOp =
    ttml::test_utils::op_name<ttml::metal::ops::grouped_dynamic_conv::device::GroupedDynamicConvDeviceOperation>();

struct RunOptions {
    bool composite = false;  // call grouped_dynamic_causal_conv_composite
    bool l1 = false;         // inputs interleaved in L1 instead of DRAM
    bool fp32 = false;       // inputs stored as fp32 instead of bf16
};

class GroupedDynamicCausalConvTest : public ttml::test_utils::DeviceSuiteTest {
protected:
    void TearDown() override {
        ttml::autograd::ctx().reset_graph();
    }

    // Forward and all three grads against the reference, and the padding columns' grads exactly zero.
    static void run(const Case& c, RunOptions options = {}, uint32_t seed = 7) {
        auto* device = &ttml::autograd::ctx().get_device();
        const Problem p = random_problem(c, seed);
        const Reference ref = reference(c, p);
        const auto make = [&](const xt::xarray<float>& value) {
            auto t = options.fp32 ? ttml::core::from_xtensor<float, ttnn::DataType::FLOAT32>(value, device)
                                  : ttml::core::from_xtensor(value, device);
            if (options.l1) {
                t = ttnn::to_memory_config(t, ttnn::L1_MEMORY_CONFIG);
            }
            return ttml::autograd::create_tensor(t, /*requires_grad=*/true);
        };
        auto input = make(p.x);
        auto dynamic_kernel = make(p.dynamic_kernel);
        auto base_kernel = make(p.base_kernel);

        auto out =
            options.composite
                ? ttml::ops::grouped_dynamic_causal_conv_composite(input, dynamic_kernel, base_kernel, c.block, c.group)
                : ttml::ops::grouped_dynamic_causal_conv(input, dynamic_kernel, base_kernel, c.block, c.group);
        EXPECT_EQ(out->get_value(ttml::autograd::PreferredPrecision::NATIVE).dtype(), ttnn::DataType::BFLOAT16);
        expect_close(ref.out, ttml::core::to_xtensor(out->get_value()), "out");

        out->set_grad(ttml::core::from_xtensor(p.grad_out, device));
        const auto calls = ttml::test_utils::backward_calltrace(out);
        const bool fused = std::find(calls.begin(), calls.end(), kFusedOp) != calls.end();
        EXPECT_EQ(fused, c.fused && !options.composite && !options.l1) << "backward ran the wrong path";

        expect_close(ref.grad_input, ttml::core::to_xtensor(input->get_grad()), "grad_input");
        const xt::xarray<float> grad_dynamic = ttml::core::to_xtensor(dynamic_kernel->get_grad());
        expect_close(ref.grad_dynamic_kernel, grad_dynamic, "grad_dynamic_kernel");
        expect_close(ref.grad_base_kernel, ttml::core::to_xtensor(base_kernel->get_grad()), "grad_base_kernel");
        const size_t width = grad_dynamic.shape()[3];
        for (size_t i = 0; i < grad_dynamic.size(); ++i) {
            if (i % width % c.padded_groups() >= c.groups() && grad_dynamic.data()[i] != 0.0F) {
                ADD_FAILURE() << "padding column " << i % width << " got grad " << grad_dynamic.data()[i];
                break;
            }
        }
    }
};

class GroupedDynamicCausalConvCaseTest : public GroupedDynamicCausalConvTest,
                                         public ::testing::WithParamInterface<Case> {};

TEST_P(GroupedDynamicCausalConvCaseTest, MatchesReference) {
    run(GetParam());
}

// batch, seq, channels, K, block, group. The fused rows cover the kernels' loops over K and the group's channel tiles,
// and the shift tiles of every block size that divides 32. The composite rows take it because seq % 32 != 0 (each
// 8-row block its own batch entry), because blocks cross a tile, or because the group does not divide 32.
INSTANTIATE_TEST_SUITE_P(
    Cases,
    GroupedDynamicCausalConvCaseTest,
    ::testing::Values(
        // The shapes training uses: kernel 2, group 16, blocks of 8, as [1, 1, blocks * 8, C].
        Case{"FlatRows", 1, 64, 512, 2, 8, 16, true},
        Case{"KernelThreeBlockFour", 1, 96, 1024, 3, 4, 32, true},
        Case{"KernelOne", 2, 32, 512, 1, 8, 16, true},
        Case{"BlockOneGroupOne", 1, 64, 512, 1, 1, 1, true},
        Case{"BlockTwoGroupTwo", 1, 64, 512, 2, 2, 2, true},
        Case{"KernelFourBlockSixteenGroupFour", 1, 64, 512, 4, 16, 4, true},
        Case{"KernelFourBlockThirtyTwoGroupEight", 1, 64, 512, 4, 32, 8, true},
        // 48 groups padded to 64 per offset, with random values in the padding columns.
        Case{"PaddedGroups", 1, 64, 768, 2, 8, 16, true},
        // 512 blocks of 8 at hidden size 6144.
        Case{"Batch512Hidden6144", 1, 512 * 8, 6144, 2, 8, 16, true},
        Case{"OneBlockPerBatchEntry", 8, 8, 512, 2, 8, 16, false},
        Case{"Batch512AsBatchDim", 512, 8, 512, 2, 8, 16, false},
        Case{"BlocksCrossTileBoundaries", 2, 96, 512, 3, 48, 16, false},
        // Same padded groups (32) and channels (512), different group sizes: the composite's expansion constant must
        // be keyed on the group size too.
        Case{"GroupSize64", 1, 32, 512, 2, 8, 64, false},
        Case{"GroupSize128", 1, 32, 512, 2, 8, 128, false}),
    [](const ::testing::TestParamInfo<Case>& info) { return info.param.name; });

// The composite on shapes the fused op takes, in the same process, against the same reference.
TEST_F(GroupedDynamicCausalConvTest, CompositeMatchesReference) {
    run({"FlatRows", 1, 64, 512, 2, 8, 16, true}, {.composite = true});
    run({"PaddedGroups", 1, 64, 768, 2, 8, 16, true}, {.composite = true});
}

// L1 interleaved inputs take the composite instead of failing the fused op's DRAM validation.
TEST_F(GroupedDynamicCausalConvTest, L1InputsTakeComposite) {
    run({"FlatRows", 1, 64, 512, 2, 8, 16, true}, {.l1 = true});
}

// Autograd reads fp32 tensors at bf16, so they take the same paths and give bf16 results.
TEST_F(GroupedDynamicCausalConvTest, Float32InputsComputeInBf16) {
    run({"FlatRows", 1, 64, 512, 2, 8, 16, true}, {.fp32 = true});
    run({"FlatRows", 1, 64, 512, 2, 8, 16, true}, {.composite = true, .fp32 = true});
}

TEST_F(GroupedDynamicCausalConvTest, RejectsBadInputs) {
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    auto* device = &ttml::autograd::ctx().get_device();
    const auto make = [&](std::vector<size_t> shape) {
        return ttml::autograd::create_tensor(
            ttml::core::from_xtensor(xt::xarray<float>(xt::zeros<float>(shape)), device));
    };
    const auto conv = [](auto x, auto d, auto b, uint32_t block, uint32_t group) {
        return [=] { (void)ttml::ops::grouped_dynamic_causal_conv(x, d, b, block, group); };
    };
    auto x = make({1, 1, 64, 512});
    auto dynamic_kernel = make({1, 1, 64, 64});
    auto base_kernel = make({1, 1, 2, 512});
    EXPECT_THAT(
        conv(x, dynamic_kernel, base_kernel, 24, 16),
        ThrowsMessage<std::invalid_argument>(HasSubstr("must be a nonzero multiple of block_size 24")));
    // K * Gp = 2 * 32 columns, not 32.
    EXPECT_THAT(
        conv(x, make({1, 1, 64, 32}), base_kernel, 8, 16),
        ThrowsMessage<std::invalid_argument>(HasSubstr("dynamic_kernel must be [1, 1, 64, 64], got")));
    EXPECT_THAT(
        conv(x, dynamic_kernel, base_kernel, 8, 24),
        ThrowsMessage<std::invalid_argument>(HasSubstr("channels 512 must be a multiple of group_size 24")));
    EXPECT_THAT(
        conv(x, make({1, 1, 64, 96}), make({1, 1, 3, 512}), 2, 16),
        ThrowsMessage<std::invalid_argument>(HasSubstr("with 0 < K <= block_size 2")));
    const auto block_float = ttml::autograd::create_tensor(ttnn::typecast(x->get_value(), ttnn::DataType::BFLOAT8_B));
    EXPECT_THAT(
        conv(block_float, dynamic_kernel, base_kernel, 8, 16),
        ThrowsMessage<std::invalid_argument>(HasSubstr("must be bf16")));
}

}  // namespace
