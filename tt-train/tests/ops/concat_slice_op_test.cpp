// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/concat_slice_op.hpp"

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
#include "test_utils/random_data.hpp"
#include "ttnn/operations/core/core.hpp"

namespace ttml::ops::tests {

class ConcatSliceOpTest : public ::testing::Test {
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

using Shape4 = std::vector<std::size_t>;

// A BF16 device tensor of uniform values in [-1, 1].
ttnn::Tensor make_device_tensor(const Shape4& shape, uint32_t seed, ttnn::Layout layout = ttnn::Layout::TILE) {
    auto* device = &autograd::ctx().get_device();
    return core::from_xtensor(test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed), device, layout);
}

autograd::TensorPtr make_input(
    const Shape4& shape, uint32_t seed, bool requires_grad, ttnn::Layout layout = ttnn::Layout::TILE) {
    return autograd::create_tensor(make_device_tensor(shape, seed, layout), requires_grad);
}

std::string layout_name(ttnn::Layout layout) {
    return layout == ttnn::Layout::ROW_MAJOR ? "RowMajor" : "Tile";
}

// Concat and slice only move data, so the device result must match the reference bit for bit.
void expect_equal(const xt::xarray<float>& got, const xt::xarray<float>& want, const std::string& what) {
    ASSERT_EQ(got.shape(), want.shape()) << what;
    EXPECT_TRUE(xt::all(xt::equal(got, want))) << what << ": max |diff| " << xt::amax(xt::abs(got - want))();
}

// Elements [start, end) of `x` along `dim`, as a copy.
xt::xarray<float> slice_ref(const xt::xarray<float>& x, std::size_t dim, std::size_t start, std::size_t end) {
    xt::xstrided_slice_vector sv(4, xt::all());
    sv[dim] = xt::range(start, end);
    return xt::strided_view(x, sv);
}

}  // namespace

struct ConcatCase {
    int32_t dim = 0;
    Shape4 base;                     // shape of every input outside `dim`
    std::vector<std::size_t> sizes;  // extent of each input along `dim`
    ttnn::Layout layout = ttnn::Layout::TILE;
};

class ConcatAutogradTest : public ConcatSliceOpTest, public ::testing::WithParamInterface<ConcatCase> {};

// Forward is the CPU concatenation; backward hands each input its slice of the output gradient, and skips an input
// that does not require one.
TEST_P(ConcatAutogradTest, ForwardAndBackwardMatchReference) {
    const auto& p = GetParam();
    const std::size_t d = p.dim < 0 ? static_cast<std::size_t>(p.dim + 4) : static_cast<std::size_t>(p.dim);

    std::vector<autograd::TensorPtr> inputs;
    std::vector<xt::xarray<float>> ref_inputs;
    for (std::size_t i = 0; i < p.sizes.size(); ++i) {
        Shape4 shape = p.base;
        shape[d] = p.sizes[i];
        // The middle input does not require a gradient.
        const bool requires_grad = i != 1U;
        inputs.push_back(make_input(shape, /*seed=*/11U + static_cast<uint32_t>(i), requires_grad, p.layout));
        ref_inputs.push_back(core::to_xtensor(inputs.back()->get_value()));
    }

    auto out = concat(inputs, p.dim);

    // Build each step into a new array: assigning a concatenate of `want` back to `want` reads it while resizing it.
    xt::xarray<float> want = ref_inputs.front();
    for (std::size_t i = 1; i < ref_inputs.size(); ++i) {
        xt::xarray<float> next = xt::concatenate(xt::xtuple(want, ref_inputs[i]), d);
        want = std::move(next);
    }
    expect_equal(core::to_xtensor(out->get_value()), want, "forward");

    Shape4 out_shape(want.shape().begin(), want.shape().end());
    const auto upstream = make_device_tensor(out_shape, /*seed=*/97U, p.layout);
    const auto ref_upstream = core::to_xtensor(upstream);
    out->set_grad(upstream);
    out->backward();

    std::size_t offset = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i]->get_requires_grad()) {
            ASSERT_TRUE(inputs[i]->is_grad_initialized()) << "input " << i;
            EXPECT_EQ(inputs[i]->get_grad().layout(), p.layout) << "input " << i;
            expect_equal(
                core::to_xtensor(inputs[i]->get_grad()),
                slice_ref(ref_upstream, d, offset, offset + p.sizes[i]),
                "grad of input " + std::to_string(i));
        } else {
            EXPECT_FALSE(inputs[i]->is_grad_initialized()) << "input " << i;
        }
        offset += p.sizes[i];
    }
}

INSTANTIATE_TEST_SUITE_P(
    Dims,
    ConcatAutogradTest,
    ::testing::Values(
        ConcatCase{0, {1, 2, 32, 64}, {1, 2, 1}},
        ConcatCase{1, {2, 1, 32, 64}, {1, 3, 2}},
        ConcatCase{2, {2, 2, 1, 64}, {32, 64, 32}},
        ConcatCase{3, {2, 1, 32, 1}, {64, 32, 96}},
        ConcatCase{-1, {1, 1, 64, 1}, {32, 32, 64}},
        ConcatCase{2, {1, 2, 1, 64}, {5, 32, 27}},  // not tile-aligned
        ConcatCase{3, {2, 1, 32, 1}, {16, 48}},     // not tile-aligned
        ConcatCase{3, {2, 1, 32, 1}, {16, 48}, ttnn::Layout::ROW_MAJOR}),
    [](const ::testing::TestParamInfo<ConcatCase>& info) {
        const int32_t dim = info.param.dim;
        const auto dim_name = dim < 0 ? "DimMinus" + std::to_string(-dim) : "Dim" + std::to_string(dim);
        return "Case" + std::to_string(info.index) + dim_name + layout_name(info.param.layout);
    });

struct SliceCase {
    int32_t dim = 0;
    Shape4 shape;
    uint32_t start = 0;
    uint32_t end = 0;
    ttnn::Layout layout = ttnn::Layout::TILE;
};

class SliceAutogradTest : public ConcatSliceOpTest, public ::testing::WithParamInterface<SliceCase> {};

// Forward is the CPU slice; backward places the upstream gradient at [start, end) of a zero gradient, in the
// upstream gradient's layout.
TEST_P(SliceAutogradTest, ForwardAndBackwardMatchReference) {
    const auto& p = GetParam();
    const std::size_t d = p.dim < 0 ? static_cast<std::size_t>(p.dim + 4) : static_cast<std::size_t>(p.dim);

    auto x = make_input(p.shape, /*seed=*/5U, /*requires_grad=*/true, p.layout);
    const auto ref_x = core::to_xtensor(x->get_value());

    auto out = slice(x, p.dim, p.start, p.end);
    const auto want = slice_ref(ref_x, d, p.start, p.end);
    expect_equal(core::to_xtensor(out->get_value()), want, "forward");

    Shape4 out_shape(want.shape().begin(), want.shape().end());
    const auto upstream = make_device_tensor(out_shape, /*seed=*/23U, p.layout);
    const auto ref_upstream = core::to_xtensor(upstream);
    out->set_grad(upstream);
    out->backward();

    xt::xarray<float> want_grad = xt::zeros<float>(ref_x.shape());
    xt::xstrided_slice_vector sv(4, xt::all());
    sv[d] = xt::range(static_cast<std::size_t>(p.start), static_cast<std::size_t>(p.end));
    xt::strided_view(want_grad, sv) = ref_upstream;
    ASSERT_TRUE(x->is_grad_initialized());
    EXPECT_EQ(x->get_grad().layout(), p.layout);
    EXPECT_EQ(x->get_grad().memory_config(), upstream.memory_config());
    expect_equal(core::to_xtensor(x->get_grad()), want_grad, "grad");
}

INSTANTIATE_TEST_SUITE_P(
    Ranges,
    SliceAutogradTest,
    ::testing::Values(
        SliceCase{1, {2, 4, 32, 64}, 1, 3},     // zeros on both sides, non-tile dim
        SliceCase{2, {1, 2, 128, 64}, 32, 96},  // zeros on both sides
        SliceCase{2, {1, 1, 96, 32}, 32, 96},   // runs to the end: zeros before only
        SliceCase{-1, {1, 1, 32, 128}, 64, 96},
        SliceCase{2, {1, 2, 64, 64}, 5, 37},  // not tile-aligned, zeros on both sides
        SliceCase{3, {1, 1, 32, 64}, 0, 17},  // not tile-aligned, zeros after only
        SliceCase{2, {1, 2, 64, 64}, 5, 37, ttnn::Layout::ROW_MAJOR},
        SliceCase{3, {1, 1, 32, 64}, 3, 17, ttnn::Layout::ROW_MAJOR}),
    [](const ::testing::TestParamInfo<SliceCase>& info) {
        return "Case" + std::to_string(info.index) + layout_name(info.param.layout);
    });

// A slice of a tensor that does not require a gradient adds nothing to the graph, and gradients still reach the other
// branch of a concat.
TEST_F(ConcatSliceOpTest, SliceOfNoGradInputLeavesItsGradUnset) {
    auto frozen = make_input({1, 1, 64, 32}, /*seed=*/1U, /*requires_grad=*/false);
    auto trained = make_input({1, 1, 32, 32}, /*seed=*/2U, /*requires_grad=*/true);

    auto head = slice(frozen, /*dim=*/2, /*start=*/32U, /*end=*/64U);
    EXPECT_FALSE(head->get_requires_grad());
    auto out = concat({head, trained}, /*dim=*/2);
    out->backward();

    EXPECT_FALSE(frozen->is_grad_initialized());
    ASSERT_TRUE(trained->is_grad_initialized());
    expect_equal(core::to_xtensor(trained->get_grad()), xt::ones<float>({1U, 1U, 32U, 32U}), "grad");
}

// A height-sharded upstream gradient is shape-specific: its shard spec is sized for the sliced-out shape, not the
// padded one, so backward must not reuse it verbatim for the zeros or the padded result.
TEST_F(ConcatSliceOpTest, SliceBackwardWithShardedUpstreamGradient) {
    auto x = make_input({1, 1, 256, 32}, /*seed=*/41U, /*requires_grad=*/true);
    const auto ref_x = core::to_xtensor(x->get_value());

    auto out = slice(x, /*dim=*/2, /*start=*/32U, /*end=*/64U);

    auto core_range = ttnn::CoreRangeSet({ttnn::CoreRange({0, 0}, {0, 0})});
    auto shard_spec = tt::tt_metal::ShardSpec(core_range, {32, 32}, tt::tt_metal::ShardOrientation::ROW_MAJOR);
    auto sharded_memory_config =
        ttnn::MemoryConfig{tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, ttnn::BufferType::L1, shard_spec};

    const auto upstream_dram = make_device_tensor({1, 1, 32, 32}, /*seed=*/53U);
    const auto ref_upstream = core::to_xtensor(upstream_dram);
    const auto upstream = ttnn::to_memory_config(upstream_dram, sharded_memory_config);

    out->set_grad(upstream);
    out->backward();

    xt::xarray<float> want_grad = xt::zeros<float>(ref_x.shape());
    xt::xstrided_slice_vector sv(4, xt::all());
    sv[2] = xt::range(std::size_t{32}, std::size_t{64});
    xt::strided_view(want_grad, sv) = ref_upstream;

    ASSERT_TRUE(x->is_grad_initialized());
    expect_equal(core::to_xtensor(x->get_grad()), want_grad, "grad");
}

TEST_F(ConcatSliceOpTest, RejectsBadArguments) {
    auto a = make_input({1, 1, 32, 32}, /*seed=*/1U, /*requires_grad=*/true);
    auto b = make_input({1, 1, 32, 64}, /*seed=*/2U, /*requires_grad=*/true);

    EXPECT_THROW(concat({}, 0), std::invalid_argument);
    EXPECT_THROW(concat({a, b}, 2), std::invalid_argument);  // widths differ outside dim 2
    EXPECT_THROW(concat({a, a}, 4), std::invalid_argument);
    EXPECT_THROW(slice(a, 2, 16U, 16U), std::invalid_argument);  // empty
    EXPECT_THROW(slice(a, 2, 0U, 64U), std::invalid_argument);   // past the end
    EXPECT_THROW(slice(a, -5, 0U, 1U), std::invalid_argument);
}

}  // namespace ttml::ops::tests
