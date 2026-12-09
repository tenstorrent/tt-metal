// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/views/xstrided_view.hpp>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "ops/binary_ops.hpp"
#include "ops/concat_slice_op.hpp"
#include "ops/unary_ops.hpp"
#include "test_utils/random_data.hpp"
#include "ttnn/operations/core/core.hpp"

namespace ttml::ops::tests {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

class SplitOpTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        autograd::ctx().open_device();
    }

    static void TearDownTestSuite() {
        autograd::ctx().close_device();
    }

    void TearDown() override {
        autograd::ctx().reset_graph();
    }
};

namespace {

using ShapeVec = std::vector<std::size_t>;

ttnn::Tensor make_device_tensor(const ShapeVec& shape, uint32_t seed, ttnn::Layout layout = ttnn::Layout::TILE) {
    auto* device = &autograd::ctx().get_device();
    return core::from_xtensor(test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed), device, layout);
}

autograd::TensorPtr make_input(
    const ShapeVec& shape, uint32_t seed, bool requires_grad, ttnn::Layout layout = ttnn::Layout::TILE) {
    return autograd::create_tensor(make_device_tensor(shape, seed, layout), requires_grad);
}

std::string layout_name(ttnn::Layout layout) {
    return layout == ttnn::Layout::ROW_MAJOR ? "RowMajor" : "Tile";
}

std::string dim_label(int32_t dim) {
    return dim < 0 ? "DimMinus" + std::to_string(-dim) : "Dim" + std::to_string(dim);
}

void expect_equal(const xt::xarray<float>& got, const xt::xarray<float>& want, const std::string& what) {
    ASSERT_EQ(got.shape(), want.shape()) << what;
    EXPECT_TRUE(xt::all(xt::equal(got, want))) << what << ": max |diff| " << xt::amax(xt::abs(got - want))();
}

xt::xarray<float> slice_ref(const xt::xarray<float>& x, std::size_t dim, std::size_t start, std::size_t end) {
    xt::xstrided_slice_vector sv(x.dimension(), xt::all());
    sv[dim] = xt::range(start, end);
    return xt::strided_view(x, sv);
}

}  // namespace

struct SplitCase {
    int32_t dim = 0;
    ShapeVec shape;
    std::vector<int32_t> sizes;
    ttnn::Layout layout = ttnn::Layout::TILE;
};

class SplitAutogradTest : public SplitOpTest, public ::testing::WithParamInterface<SplitCase> {};

// Forward splits into contiguous chunks; backward concatenates chunk gradients back into one input gradient.
TEST_P(SplitAutogradTest, ForwardAndBackwardMatchReference) {
    const auto& p = GetParam();
    const auto rank = static_cast<int32_t>(p.shape.size());
    const std::size_t d = p.dim < 0 ? static_cast<std::size_t>(p.dim + rank) : static_cast<std::size_t>(p.dim);

    auto x = make_input(p.shape, /*seed=*/5U, /*requires_grad=*/true, p.layout);
    const auto ref_x = core::to_xtensor(x->get_value());

    auto outs = split(x, p.sizes, p.dim);
    ASSERT_EQ(outs.size(), p.sizes.size());

    std::size_t offset = 0U;
    std::vector<xt::xarray<float>> ref_upstreams;
    for (std::size_t i = 0; i < outs.size(); ++i) {
        const auto len = static_cast<std::size_t>(p.sizes[i]);
        expect_equal(core::to_xtensor(outs[i]->get_value()), slice_ref(ref_x, d, offset, offset + len), "forward");
        offset += len;

        ShapeVec chunk_shape = p.shape;
        chunk_shape[d] = len;
        const auto up = make_device_tensor(chunk_shape, /*seed=*/31U + static_cast<uint32_t>(i), p.layout);
        ref_upstreams.push_back(core::to_xtensor(up));
        outs[i]->set_grad(up);
    }

    // Trigger backward from the last chunk: sync nodes must ensure all chunks' gradients are ready before concat runs.
    outs.back()->backward();

    xt::xarray<float> want_grad = ref_upstreams.front();
    for (std::size_t i = 1; i < ref_upstreams.size(); ++i) {
        xt::xarray<float> next = xt::concatenate(xt::xtuple(want_grad, ref_upstreams[i]), d);
        want_grad = std::move(next);
    }

    ASSERT_TRUE(x->is_grad_initialized());
    EXPECT_EQ(x->get_grad().layout(), p.layout);
    EXPECT_EQ(x->get_grad().memory_config(), outs.front()->get_grad().memory_config());
    expect_equal(core::to_xtensor(x->get_grad()), want_grad, "grad");
}

INSTANTIATE_TEST_SUITE_P(
    Dims,
    SplitAutogradTest,
    ::testing::Values(
        SplitCase{0, {4, 2, 32, 64}, {1, 2, 1}},
        SplitCase{1, {2, 6, 32, 64}, {1, 3, 2}},
        SplitCase{2, {2, 2, 128, 64}, {32, 64, 32}},
        SplitCase{3, {2, 1, 32, 192}, {64, 32, 96}},
        SplitCase{-1, {1, 1, 64, 128}, {32, 32, 64}},
        SplitCase{2, {1, 2, 64, 64}, {5, 32, 27}},  // not tile-aligned
        SplitCase{3, {2, 1, 32, 64}, {16, 48}},     // not tile-aligned (e.g. kv_down 2-way split)
        SplitCase{3, {2, 1, 32, 64}, {5, 11, 48}},  // multiple non-tile-aligned chunks
        SplitCase{3, {1, 1, 32, 64}, {64}},         // single-chunk pass-through
        SplitCase{3, {2, 1, 32, 64}, {16, 48}, ttnn::Layout::ROW_MAJOR},
        SplitCase{2, {2, 32, 64}, {16, 48}}),  // rank 3
    [](const ::testing::TestParamInfo<SplitCase>& info) {
        std::string name;
        if (info.param.shape.size() != 4U) {
            name += "Rank" + std::to_string(info.param.shape.size());
        }
        name += dim_label(info.param.dim) + "Sizes";
        for (const int32_t s : info.param.sizes) {
            name += "_" + std::to_string(s);
        }
        name += layout_name(info.param.layout);
        return name;
    });

// When only a subset of output chunks reaches the loss, unused chunks contribute zeros to the input gradient.
TEST_F(SplitOpTest, PartialOutputBackwardZeroFillsUnusedChunks) {
    for (const std::size_t active : {std::size_t{0}, std::size_t{1}, std::size_t{2}}) {
        auto x = make_input({1, 1, 32, 96}, /*seed=*/7U, /*requires_grad=*/true);
        auto outs = split(x, {32, 32, 32}, /*dim=*/3);

        const auto upstream = make_device_tensor({1, 1, 32, 32}, /*seed=*/17U);
        const auto ref_upstream = core::to_xtensor(upstream);
        outs[active]->set_grad(upstream);
        outs[active]->backward();

        xt::xarray<float> want_grad = xt::zeros<float>({1U, 1U, 32U, 96U});
        xt::xstrided_slice_vector sv(4, xt::all());
        sv[3] = xt::range(active * 32U, (active + 1U) * 32U);
        xt::strided_view(want_grad, sv) = ref_upstream;

        ASSERT_TRUE(x->is_grad_initialized());
        expect_equal(core::to_xtensor(x->get_grad()), want_grad, "partial grad active=" + std::to_string(active));
        autograd::ctx().reset_graph();
    }
}

// Splitting a no-grad tensor marks every output chunk as requires_grad=false and leaves the input grad unset.
TEST_F(SplitOpTest, SplitOfNoGradInputLeavesGradUnset) {
    auto frozen = make_input({1, 1, 32, 96}, /*seed=*/1U, /*requires_grad=*/false);
    auto outs = split(frozen, {32, 64}, /*dim=*/3);
    ASSERT_EQ(outs.size(), 2U);
    EXPECT_FALSE(outs[0]->get_requires_grad());
    EXPECT_FALSE(outs[1]->get_requires_grad());
    EXPECT_FALSE(frozen->is_grad_initialized());
}

// L1-interleaved upstream gradients must stay in L1 after split backward's concat.
TEST_F(SplitOpTest, SplitBackwardPreservesL1MemoryConfig) {
    auto x = make_input({1, 1, 32, 64}, /*seed=*/11U, /*requires_grad=*/true);
    auto outs = split(x, {32, 32}, /*dim=*/3);

    const auto up0_dram = make_device_tensor({1, 1, 32, 32}, /*seed=*/13U);
    const auto up1_dram = make_device_tensor({1, 1, 32, 32}, /*seed=*/14U);
    const auto ref0 = core::to_xtensor(up0_dram);
    const auto ref1 = core::to_xtensor(up1_dram);

    outs[0]->set_grad(ttnn::to_memory_config(up0_dram, ttnn::L1_MEMORY_CONFIG));
    outs[1]->set_grad(ttnn::to_memory_config(up1_dram, ttnn::L1_MEMORY_CONFIG));
    outs[1]->backward();

    ASSERT_TRUE(x->is_grad_initialized());
    EXPECT_EQ(x->get_grad().memory_config(), ttnn::L1_MEMORY_CONFIG);
    const xt::xarray<float> want = xt::concatenate(xt::xtuple(ref0, ref1), 3U);
    expect_equal(core::to_xtensor(x->get_grad()), want, "L1 split grad");
}

// Mixed non-sharded chunk memory configs (e.g. L1 + DRAM) normalize to the first active chunk's config before concat.
TEST_F(SplitOpTest, SplitBackwardWithMixedL1AndDramChunkGrads) {
    auto x = make_input({1, 1, 32, 64}, /*seed=*/15U, /*requires_grad=*/true);
    auto outs = split(x, {32, 32}, /*dim=*/3);

    const auto up0_dram = make_device_tensor({1, 1, 32, 32}, /*seed=*/16U);
    const auto up1_dram = make_device_tensor({1, 1, 32, 32}, /*seed=*/18U);
    const auto ref0 = core::to_xtensor(up0_dram);
    const auto ref1 = core::to_xtensor(up1_dram);

    outs[0]->set_grad(ttnn::to_memory_config(up0_dram, ttnn::L1_MEMORY_CONFIG));
    outs[1]->set_grad(up1_dram);
    outs[1]->backward();

    ASSERT_TRUE(x->is_grad_initialized());
    EXPECT_EQ(x->get_grad().memory_config(), ttnn::L1_MEMORY_CONFIG);
    const xt::xarray<float> want = xt::concatenate(xt::xtuple(ref0, ref1), 3U);
    expect_equal(core::to_xtensor(x->get_grad()), want, "mixed L1/DRAM split grad");
}

// Splitting the same input twice must accumulate both split backward gradients into x->get_grad().
TEST_F(SplitOpTest, SplitAccumulatesGradAcrossMultipleSplits) {
    auto x = make_input({1, 1, 32, 64}, /*seed=*/61U, /*requires_grad=*/true);
    auto s0 = split(x, {32, 32}, /*dim=*/3);
    auto s1 = split(x, {32, 32}, /*dim=*/3);
    auto loss = mean(add(add(s0[0], s0[1]), add(s1[0], s1[1])));
    loss->backward();

    ASSERT_TRUE(x->is_grad_initialized());
    const float inv_n = 1.0F / static_cast<float>(32U * 32U);
    const xt::xarray<float> want = xt::ones<float>({1U, 1U, 32U, 64U}) * (2.0F * inv_n);
    EXPECT_TRUE(xt::allclose(core::to_xtensor(x->get_grad()), want, 1e-2, 1e-4));
}

// Mixed FLOAT32 and BFLOAT16 chunk gradients (plus an unused chunk) must promote cleanly to FLOAT32 before concat.
TEST_F(SplitOpTest, SplitBackwardPromotesMixedDtypeChunkGradsToFp32) {
    auto* device = &autograd::ctx().get_device();
    auto x = make_input({1, 1, 32, 96}, /*seed=*/71U, /*requires_grad=*/true);
    auto outs = split(x, {32, 32, 32}, /*dim=*/3);

    const auto up0_host = test_utils::make_uniform_xarray<float>(ShapeVec{1U, 1U, 32U, 32U}, -1.0F, 1.0F, 72U);
    const auto up0_fp32 = core::from_xtensor<float, ttnn::DataType::FLOAT32>(up0_host, device, ttnn::Layout::TILE);
    const auto up1_bf16 = make_device_tensor({1, 1, 32, 32}, /*seed=*/73U);
    const auto ref0 = core::to_xtensor(up0_fp32);
    const auto ref1 = core::to_xtensor(up1_bf16);

    outs[0]->set_grad(up0_fp32);
    outs[1]->set_grad(up1_bf16);
    // outs[2] left uninitialized -> zero-filled in FLOAT32.
    outs[1]->backward();

    ASSERT_TRUE(x->is_grad_initialized());
    EXPECT_EQ(x->get_grad().dtype(), ttnn::DataType::FLOAT32);
    xt::xarray<float> want = xt::zeros<float>({1U, 1U, 32U, 96U});
    xt::view(want, xt::all(), xt::all(), xt::all(), xt::range(0, 32)) = ref0;
    xt::view(want, xt::all(), xt::all(), xt::all(), xt::range(32, 64)) = ref1;
    expect_equal(core::to_xtensor(x->get_grad()), want, "mixed dtype split grad");
}

// Under GradMode::DISABLED, split must not attach backward nodes while keeping requires_grad consistent on all chunks.
TEST_F(SplitOpTest, SplitUnderNoGradKeepsRequiresGradConsistentAcrossChunks) {
    auto x = make_input({1, 1, 32, 64}, /*seed=*/81U, /*requires_grad=*/true);
    autograd::ctx().set_gradient_mode(autograd::GradMode::DISABLED);
    auto outs = split(x, {32, 32}, /*dim=*/3);
    autograd::ctx().set_gradient_mode(autograd::GradMode::ENABLED);

    ASSERT_EQ(outs.size(), 2U);
    EXPECT_FALSE(outs[0]->get_node().has_value());
    EXPECT_FALSE(outs[1]->get_node().has_value());
    EXPECT_EQ(outs[0]->get_requires_grad(), outs[1]->get_requires_grad());
    EXPECT_TRUE(outs[0]->get_requires_grad());
}

// A height-sharded upstream gradient is sized for one chunk, so split backward must fall back to DRAM interleaved.
TEST_F(SplitOpTest, SplitBackwardWithShardedUpstreamGradientFallsBackToDram) {
    auto x = make_input({1, 1, 64, 32}, /*seed=*/41U, /*requires_grad=*/true);
    auto outs = split(x, {32, 32}, /*dim=*/2);

    auto core_range = ttnn::CoreRangeSet({ttnn::CoreRange({0, 0}, {0, 0})});
    auto shard_spec = tt::tt_metal::ShardSpec(core_range, {32, 32}, tt::tt_metal::ShardOrientation::ROW_MAJOR);
    auto sharded_mc =
        ttnn::MemoryConfig{tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, ttnn::BufferType::L1, shard_spec};

    const auto up0_dram = make_device_tensor({1, 1, 32, 32}, /*seed=*/53U);
    const auto up1_dram = make_device_tensor({1, 1, 32, 32}, /*seed=*/54U);
    const auto ref0 = core::to_xtensor(up0_dram);
    const auto ref1 = core::to_xtensor(up1_dram);

    outs[0]->set_grad(ttnn::to_memory_config(up0_dram, sharded_mc));
    outs[1]->set_grad(ttnn::to_memory_config(up1_dram, sharded_mc));
    outs[1]->backward();

    ASSERT_TRUE(x->is_grad_initialized());
    EXPECT_EQ(x->get_grad().memory_config(), ttnn::DRAM_MEMORY_CONFIG);
    const xt::xarray<float> want = xt::concatenate(xt::xtuple(ref0, ref1), 2U);
    expect_equal(core::to_xtensor(x->get_grad()), want, "sharded fallback split grad");
}

// Downstream graph consuming both split outputs through distinct ops must populate both grads before split backward.
TEST_F(SplitOpTest, DownstreamGraphCombiningAllChunksBackward) {
    auto x = make_input({1, 1, 32, 64}, /*seed=*/3U, /*requires_grad=*/true);
    auto outs = split(x, {32, 32}, /*dim=*/3);
    auto sum = add(mul(outs[0], 2.0F), mul(outs[1], 3.0F));
    auto loss = mean(sum);
    loss->backward();

    ASSERT_TRUE(x->is_grad_initialized());
    const float inv_n = 1.0F / static_cast<float>(32U * 32U);
    xt::xarray<float> want = xt::zeros<float>({1U, 1U, 32U, 64U});
    xt::view(want, xt::all(), xt::all(), xt::all(), xt::range(0, 32)) = 2.0F * inv_n;
    xt::view(want, xt::all(), xt::all(), xt::all(), xt::range(32, 64)) = 3.0F * inv_n;
    EXPECT_TRUE(xt::allclose(core::to_xtensor(x->get_grad()), want, 1e-2, 1e-4));
}

TEST_F(SplitOpTest, RejectsBadArguments) {
    auto a = make_input({1, 1, 32, 64}, /*seed=*/1U, /*requires_grad=*/true);

    EXPECT_THAT([&]() { (void)split(a, {}, 3); }, ThrowsMessage<std::invalid_argument>(HasSubstr("must not be empty")));
    EXPECT_THAT([&]() { (void)split(a, {0, 64}, 3); }, ThrowsMessage<std::invalid_argument>(HasSubstr("positive")));
    EXPECT_THAT([&]() { (void)split(a, {-16, 80}, 3); }, ThrowsMessage<std::invalid_argument>(HasSubstr("positive")));
    EXPECT_THAT(
        [&]() { (void)split(a, {32, 64}, 3); }, ThrowsMessage<std::invalid_argument>(HasSubstr("exceed extent")));
    EXPECT_THAT([&]() { (void)split(a, {16, 16}, 3); }, ThrowsMessage<std::invalid_argument>(HasSubstr("must sum to")));
    EXPECT_THAT([&]() { (void)split(a, {64}, 4); }, ThrowsMessage<std::invalid_argument>(HasSubstr("out of range")));
    EXPECT_THAT([&]() { (void)split(a, {64}, -5); }, ThrowsMessage<std::invalid_argument>(HasSubstr("out of range")));
}

}  // namespace ttml::ops::tests
