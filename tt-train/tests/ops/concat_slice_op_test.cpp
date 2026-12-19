// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/concat_slice_op.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <utility>
#include <vector>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/views/xstrided_view.hpp>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "ops/binary_ops.hpp"
#include "ops/unary_ops.hpp"
#include "test_utils/random_data.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/tensor/host_buffer/functions.hpp"

namespace ttml::ops::tests {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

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

using ShapeVec = std::vector<std::size_t>;

// A BF16 device tensor of uniform values in [-1, 1].
ttnn::Tensor make_device_tensor(const ShapeVec& shape, uint32_t seed, ttnn::Layout layout = ttnn::Layout::TILE) {
    auto* device = &autograd::ctx().get_device();
    return core::from_xtensor(test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed), device, layout);
}

// A BF16 device tensor whose values are exact multiples of 1/8 in [-2, 2], so pairwise sums are bit-exact in BF16.
ttnn::Tensor make_exact_sum_tensor(const ShapeVec& shape, uint32_t seed, ttnn::Layout layout = ttnn::Layout::TILE) {
    auto* device = &autograd::ctx().get_device();
    auto raw = test_utils::make_uniform_xarray<float>(shape, -2.0F, 2.0F, seed);
    xt::xarray<float> quantized = xt::round(raw * 8.0F) / 8.0F;
    return core::from_xtensor(quantized, device, layout);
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

// Concat and slice only move data, so the device result must match the reference bit for bit.
void expect_equal(const xt::xarray<float>& got, const xt::xarray<float>& want, const std::string& what) {
    ASSERT_EQ(got.shape(), want.shape()) << what;
    EXPECT_TRUE(xt::all(xt::equal(got, want))) << what << ": max |diff| " << xt::amax(xt::abs(got - want))();
}

// Elements [start, end) of `x` along `dim`, as a copy.
xt::xarray<float> slice_ref(const xt::xarray<float>& x, std::size_t dim, std::size_t start, std::size_t end) {
    xt::xstrided_slice_vector sv(x.dimension(), xt::all());
    sv[dim] = xt::range(start, end);
    return xt::strided_view(x, sv);
}

std::size_t count_nonzero_values(const xt::xarray<float>& x) {
    return static_cast<std::size_t>(std::count_if(x.begin(), x.end(), [](float v) { return v != 0.0F; }));
}

// Nonzero elements of a BF16 device tensor's whole buffer, tile padding included (`to_xtensor` drops the padding), so
// comparing it with `count_nonzero_values` of the logical values shows whether the padding is zero.
std::size_t count_nonzero_with_padding(const ttnn::Tensor& t) {
    const auto host = t.cpu(/*blocking=*/true);
    const auto values = tt::tt_metal::host_buffer::get_as<const bfloat16>(host);
    return static_cast<std::size_t>(
        std::count_if(values.begin(), values.end(), [](bfloat16 v) { return static_cast<float>(v) != 0.0F; }));
}

}  // namespace

struct ConcatCase {
    int32_t dim = 0;
    ShapeVec base;                   // shape of every input outside `dim`
    std::vector<std::size_t> sizes;  // extent of each input along `dim`
    ttnn::Layout layout = ttnn::Layout::TILE;
    std::optional<std::size_t> no_grad_index = 1;  // input index with requires_grad=false, if any
};

class ConcatAutogradTest : public ConcatSliceOpTest, public ::testing::WithParamInterface<ConcatCase> {};

// Forward is the CPU concatenation; backward hands each input its slice of the output gradient, and skips an input
// that does not require one.
TEST_P(ConcatAutogradTest, ForwardAndBackwardMatchReference) {
    const auto& p = GetParam();
    const auto rank = static_cast<int32_t>(p.base.size());
    const std::size_t d = p.dim < 0 ? static_cast<std::size_t>(p.dim + rank) : static_cast<std::size_t>(p.dim);

    std::vector<autograd::TensorPtr> inputs;
    std::vector<xt::xarray<float>> ref_inputs;
    for (std::size_t i = 0; i < p.sizes.size(); ++i) {
        ShapeVec shape = p.base;
        shape[d] = p.sizes[i];
        const bool requires_grad = !p.no_grad_index.has_value() || i != *p.no_grad_index;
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

    ShapeVec out_shape(want.shape().begin(), want.shape().end());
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
        // Multiple unaligned offsets along dim 2 and dim 3 (all inputs need grad -> shared untilize path).
        ConcatCase{2, {1, 2, 1, 64}, {5, 32, 27}, ttnn::Layout::TILE, std::nullopt},
        ConcatCase{3, {2, 1, 32, 1}, {5, 11, 48}, ttnn::Layout::TILE, std::nullopt},
        // Unaligned width offset with input 0 frozen, so backward slices at offset 16.
        ConcatCase{3, {2, 1, 32, 1}, {16, 48}, ttnn::Layout::TILE, 0U},
        ConcatCase{3, {2, 1, 32, 1}, {16, 48}, ttnn::Layout::ROW_MAJOR, 0U},
        // Non-rank-4 (rank 3).
        ConcatCase{2, {2, 32, 1}, {16, 48}, ttnn::Layout::TILE, 0U},
        // Rank 1: every piece takes the untilize-once path.
        ConcatCase{0, {1}, {16, 48}, ttnn::Layout::TILE, std::nullopt}),
    [](const ::testing::TestParamInfo<ConcatCase>& info) {
        std::string name;
        if (info.param.base.size() != 4U) {
            name += "Rank" + std::to_string(info.param.base.size());
        }
        name += dim_label(info.param.dim) + "Sizes";
        for (const auto s : info.param.sizes) {
            name += "_" + std::to_string(s);
        }
        name += layout_name(info.param.layout);
        return name;
    });

struct SliceCase {
    int32_t dim = 0;
    ShapeVec shape;
    int32_t start = 0;
    int32_t end = 0;
    ttnn::Layout layout = ttnn::Layout::TILE;
};

class SliceAutogradTest : public ConcatSliceOpTest, public ::testing::WithParamInterface<SliceCase> {};

// Forward is the CPU slice; backward places the upstream gradient at [start, end) of a zero gradient, in the
// upstream gradient's layout.
TEST_P(SliceAutogradTest, ForwardAndBackwardMatchReference) {
    const auto& p = GetParam();
    const auto rank = static_cast<int32_t>(p.shape.size());
    const std::size_t d = p.dim < 0 ? static_cast<std::size_t>(p.dim + rank) : static_cast<std::size_t>(p.dim);

    auto x = make_input(p.shape, /*seed=*/5U, /*requires_grad=*/true, p.layout);
    const auto ref_x = core::to_xtensor(x->get_value());

    auto out = slice(x, p.dim, p.start, p.end);
    const auto want = slice_ref(ref_x, d, static_cast<std::size_t>(p.start), static_cast<std::size_t>(p.end));
    expect_equal(core::to_xtensor(out->get_value()), want, "forward");

    ShapeVec out_shape(want.shape().begin(), want.shape().end());
    const auto upstream = make_device_tensor(out_shape, /*seed=*/23U, p.layout);
    const auto ref_upstream = core::to_xtensor(upstream);
    out->set_grad(upstream);
    out->backward();

    xt::xarray<float> want_grad = xt::zeros<float>(ref_x.shape());
    xt::xstrided_slice_vector sv(p.shape.size(), xt::all());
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
        SliceCase{0, {4, 2, 32, 64}, 1, 3},      // dim 0, zeros on both sides
        SliceCase{0, {4, 2, 32, 64}, 0, 2},      // dim 0, start == 0 (ttnn::pad on an upper dim)
        SliceCase{1, {2, 4, 32, 64}, 1, 3},      // dim 1, zeros on both sides
        SliceCase{2, {1, 2, 128, 64}, 32, 96},   // TILE, start > 0, zeros on both sides
        SliceCase{2, {1, 1, 96, 32}, 64, 96},    // TILE, runs to the end: zeros before only
        SliceCase{-1, {1, 1, 32, 128}, 64, 96},  // negative dim, TILE, start > 0
        SliceCase{2, {1, 2, 64, 64}, 5, 37},     // not tile-aligned, TILE, zeros on both sides
        SliceCase{3, {1, 1, 32, 64}, 0, 17},     // start == 0, crosses tile boundary (ttnn::pad)
        SliceCase{3, {1, 1, 32, 64}, 0, 48},     // start == 0, within last tile (FillPad + view)
        SliceCase{3, {1, 1, 32, 50}, 0, 17},     // start == 0, non-tile-aligned full width (ttnn::pad)
        SliceCase{3, {1, 1, 32, 64}, 0, 64},     // whole-dim pass-through
        SliceCase{0, {4, 2, 32, 64}, 1, 3, ttnn::Layout::ROW_MAJOR},
        SliceCase{1, {2, 4, 32, 64}, 1, 3, ttnn::Layout::ROW_MAJOR},
        SliceCase{2, {1, 1, 128, 32}, 32, 96, ttnn::Layout::ROW_MAJOR},
        SliceCase{-1, {1, 1, 32, 96}, 32, 96, ttnn::Layout::ROW_MAJOR},
        SliceCase{2, {1, 2, 64, 64}, 5, 37, ttnn::Layout::ROW_MAJOR},
        SliceCase{3, {1, 1, 32, 64}, 3, 17, ttnn::Layout::ROW_MAJOR},
        SliceCase{3, {1, 1, 32, 64}, 0, 17, ttnn::Layout::ROW_MAJOR},
        SliceCase{3, {1, 1, 32, 64}, 0, 48, ttnn::Layout::ROW_MAJOR},
        SliceCase{3, {1, 1, 32, 64}, 0, 64, ttnn::Layout::ROW_MAJOR},
        SliceCase{2, {2, 32, 64}, 5, 37, ttnn::Layout::ROW_MAJOR},
        // Non-rank-4 (rank 3): both ttnn::pad (start == 0) and zeros+concat (start > 0).
        SliceCase{2, {2, 32, 64}, 0, 17},
        SliceCase{2, {2, 32, 64}, 5, 37},
        // Rank 1: zeros+concat (start > 0) and ttnn::pad (start == 0).
        SliceCase{0, {64}, 5, 37},
        SliceCase{0, {64}, 0, 17}),
    [](const ::testing::TestParamInfo<SliceCase>& info) {
        const auto& p = info.param;
        const auto rank = static_cast<int32_t>(p.shape.size());
        const std::size_t d = p.dim < 0 ? static_cast<std::size_t>(p.dim + rank) : static_cast<std::size_t>(p.dim);
        std::string name;
        if (p.shape.size() != 4U) {
            name += "Rank" + std::to_string(p.shape.size());
        }
        name += dim_label(p.dim) + "From" + std::to_string(p.start) + "To" + std::to_string(p.end) + "Of" +
                std::to_string(p.shape[d]) + layout_name(p.layout);
        return name;
    });

// A slice of a tensor that does not require a gradient adds nothing to the graph, and gradients still reach the other
// branch of a concat.
TEST_F(ConcatSliceOpTest, SliceOfNoGradInputLeavesItsGradUnset) {
    auto frozen = make_input({1, 1, 64, 32}, /*seed=*/1U, /*requires_grad=*/false);
    auto trained = make_input({1, 1, 32, 32}, /*seed=*/2U, /*requires_grad=*/true);

    auto head = slice(frozen, /*dim=*/2, /*start=*/32, /*end=*/64);
    EXPECT_FALSE(head->get_requires_grad());
    auto out = concat({head, trained}, /*dim=*/2);
    out->backward();

    EXPECT_FALSE(frozen->is_grad_initialized());
    ASSERT_TRUE(trained->is_grad_initialized());
    expect_equal(core::to_xtensor(trained->get_grad()), xt::ones<float>({1U, 1U, 32U, 32U}), "grad");
}

// Passing the same tensor twice to concat must accumulate both slices into its gradient.
TEST_F(ConcatSliceOpTest, ConcatAccumulatesGradForRepeatedInput) {
    auto a = make_input({1, 1, 32, 32}, /*seed=*/7U, /*requires_grad=*/true);
    auto out = concat({a, a}, /*dim=*/3);

    const auto upstream = make_exact_sum_tensor({1, 1, 32, 64}, /*seed=*/19U);
    const auto ref_upstream = core::to_xtensor(upstream);
    out->set_grad(upstream);
    out->backward();

    ASSERT_TRUE(a->is_grad_initialized());
    const xt::xarray<float> want = slice_ref(ref_upstream, 3U, 0U, 32U) + slice_ref(ref_upstream, 3U, 32U, 64U);
    expect_equal(core::to_xtensor(a->get_grad()), want, "accumulated concat grad");
}

// Two overlapping slices of the same tensor must accumulate both padded gradients into its gradient.
TEST_F(ConcatSliceOpTest, SliceAccumulatesGradAcrossMultipleSlices) {
    auto x = make_input({1, 1, 32, 96}, /*seed=*/13U, /*requires_grad=*/true);
    // First slice takes the ttnn::pad (start == 0) path; second takes the zeros+concat (start > 0, TILE) path.
    auto s0 = slice(x, /*dim=*/3, /*start=*/0, /*end=*/64);
    auto s1 = slice(x, /*dim=*/3, /*start=*/32, /*end=*/96);
    auto out = concat({s0, s1}, /*dim=*/3);

    const auto upstream = make_exact_sum_tensor({1, 1, 32, 128}, /*seed=*/29U);
    const auto ref_upstream = core::to_xtensor(upstream);
    out->set_grad(upstream);
    out->backward();

    xt::xarray<float> want = xt::zeros<float>({1U, 1U, 32U, 96U});
    xt::xstrided_slice_vector sv0(4, xt::all());
    sv0[3] = xt::range(std::size_t{0}, std::size_t{64});
    xt::strided_view(want, sv0) += slice_ref(ref_upstream, 3U, 0U, 64U);
    xt::xstrided_slice_vector sv1(4, xt::all());
    sv1[3] = xt::range(std::size_t{32}, std::size_t{96});
    xt::strided_view(want, sv1) += slice_ref(ref_upstream, 3U, 64U, 128U);

    ASSERT_TRUE(x->is_grad_initialized());
    expect_equal(core::to_xtensor(x->get_grad()), want, "accumulated slice grad");
}

// An L1-interleaved upstream gradient must stay in L1 across every slice backward path (ttnn::pad for start == 0
// TILE, zeros+concat for start > 0 TILE, and ttnn::pad for ROW_MAJOR).
TEST_F(ConcatSliceOpTest, SliceBackwardPreservesL1MemoryConfig) {
    const std::vector<SliceCase> cases = {
        SliceCase{3, {1, 1, 32, 64}, 0, 17, ttnn::Layout::TILE},
        SliceCase{2, {1, 1, 96, 32}, 32, 64, ttnn::Layout::TILE},
        SliceCase{3, {1, 1, 32, 64}, 3, 17, ttnn::Layout::ROW_MAJOR},
    };
    for (const auto& p : cases) {
        auto x = make_input(p.shape, /*seed=*/31U, /*requires_grad=*/true, p.layout);
        const auto d = static_cast<std::size_t>(p.dim);
        auto out = slice(x, p.dim, p.start, p.end);

        ShapeVec out_shape = p.shape;
        out_shape[d] = static_cast<std::size_t>(p.end - p.start);
        const auto upstream_dram = make_device_tensor(out_shape, /*seed=*/37U, p.layout);
        const auto ref_upstream = core::to_xtensor(upstream_dram);
        const auto upstream = ttnn::to_memory_config(upstream_dram, ttnn::L1_MEMORY_CONFIG);

        out->set_grad(upstream);
        out->backward();

        xt::xarray<float> want_grad = xt::zeros<float>(p.shape);
        xt::xstrided_slice_vector sv(p.shape.size(), xt::all());
        sv[d] = xt::range(static_cast<std::size_t>(p.start), static_cast<std::size_t>(p.end));
        xt::strided_view(want_grad, sv) = ref_upstream;

        ASSERT_TRUE(x->is_grad_initialized());
        EXPECT_EQ(x->get_grad().layout(), p.layout);
        EXPECT_EQ(x->get_grad().memory_config(), ttnn::L1_MEMORY_CONFIG);
        expect_equal(core::to_xtensor(x->get_grad()), want_grad, "L1 grad");
        autograd::ctx().reset_graph();
    }
}

// A height-sharded upstream gradient is shape-specific: its shard spec is sized for the sliced-out shape, not the
// padded one, so backward must fall back to DRAM interleaved on both the zeros+concat (start > 0) and ttnn::pad
// (start == 0) paths.
TEST_F(ConcatSliceOpTest, SliceBackwardWithShardedUpstreamGradient) {
    auto core_range = ttnn::CoreRangeSet({ttnn::CoreRange({0, 0}, {0, 0})});
    auto shard_spec = tt::tt_metal::ShardSpec(core_range, {32, 32}, tt::tt_metal::ShardOrientation::ROW_MAJOR);
    auto sharded_memory_config =
        ttnn::MemoryConfig{tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, ttnn::BufferType::L1, shard_spec};

    for (const auto& [start, end] : std::vector<std::pair<int32_t, int32_t>>{{32, 64}, {0, 32}}) {
        auto x = make_input({1, 1, 256, 32}, /*seed=*/41U, /*requires_grad=*/true);
        const auto ref_x = core::to_xtensor(x->get_value());
        auto out = slice(x, /*dim=*/2, start, end);

        const auto upstream_dram = make_device_tensor({1, 1, 32, 32}, /*seed=*/53U);
        const auto ref_upstream = core::to_xtensor(upstream_dram);
        const auto upstream = ttnn::to_memory_config(upstream_dram, sharded_memory_config);

        out->set_grad(upstream);
        out->backward();

        xt::xarray<float> want_grad = xt::zeros<float>(ref_x.shape());
        xt::xstrided_slice_vector sv(4, xt::all());
        sv[2] = xt::range(static_cast<std::size_t>(start), static_cast<std::size_t>(end));
        xt::strided_view(want_grad, sv) = ref_upstream;

        ASSERT_TRUE(x->is_grad_initialized());
        EXPECT_EQ(x->get_grad().memory_config(), ttnn::DRAM_MEMORY_CONFIG);
        expect_equal(core::to_xtensor(x->get_grad()), want_grad, "sharded fallback grad");
        autograd::ctx().reset_graph();
    }
}

struct SplitCase {
    int32_t dim = 0;
    ShapeVec shape;
    std::vector<int32_t> sizes;
    ttnn::Layout layout = ttnn::Layout::TILE;
};

class SplitAutogradTest : public ConcatSliceOpTest, public ::testing::WithParamInterface<SplitCase> {};

// Forward splits into contiguous chunks; backward concatenates the chunk gradients back into one input gradient, whose
// tile padding is zero.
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
    if (p.layout == ttnn::Layout::TILE) {
        EXPECT_EQ(count_nonzero_with_padding(x->get_grad()), count_nonzero_values(want_grad)) << "nonzero tile padding";
    }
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
        // Unaligned total extent: the input gradient has tile padding along the split dim.
        SplitCase{3, {1, 1, 32, 40}, {17, 23}},
        SplitCase{2, {1, 1, 40, 32}, {17, 23}},
        SplitCase{3, {1, 1, 32, 64}, {64}},  // single-chunk pass-through
        SplitCase{3, {2, 1, 32, 64}, {16, 48}, ttnn::Layout::ROW_MAJOR},
        SplitCase{2, {2, 32, 64}, {16, 48}},  // rank 3
        SplitCase{1, {32, 64}, {16, 48}},     // rank 2
        SplitCase{0, {64, 32}, {32, 32}},     // rank 2, along the tile height
        SplitCase{0, {64}, {16, 48}},         // rank 1
        SplitCase{0, {40}, {17, 23}}),        // rank 1, unaligned total extent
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
TEST_F(ConcatSliceOpTest, SplitPartialOutputBackwardZeroFillsUnusedChunks) {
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
TEST_F(ConcatSliceOpTest, SplitOfNoGradInputLeavesGradUnset) {
    auto frozen = make_input({1, 1, 32, 96}, /*seed=*/1U, /*requires_grad=*/false);
    auto outs = split(frozen, {32, 64}, /*dim=*/3);
    ASSERT_EQ(outs.size(), 2U);
    EXPECT_FALSE(outs[0]->get_requires_grad());
    EXPECT_FALSE(outs[1]->get_requires_grad());
    EXPECT_FALSE(frozen->is_grad_initialized());
}

// L1-interleaved upstream gradients must stay in L1 after split backward's concat.
TEST_F(ConcatSliceOpTest, SplitBackwardPreservesL1MemoryConfig) {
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
TEST_F(ConcatSliceOpTest, SplitBackwardWithMixedL1AndDramChunkGrads) {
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

// Chunk gradients in different layouts are converted to the first chunk gradient's layout before the concat.
TEST_F(ConcatSliceOpTest, SplitBackwardConvertsChunkGradsToFirstGradLayout) {
    for (const auto first_layout : {ttnn::Layout::TILE, ttnn::Layout::ROW_MAJOR}) {
        const auto other_layout = first_layout == ttnn::Layout::TILE ? ttnn::Layout::ROW_MAJOR : ttnn::Layout::TILE;
        auto x = make_input({1, 1, 32, 64}, /*seed=*/19U, /*requires_grad=*/true);
        auto outs = split(x, {16, 48}, /*dim=*/3);

        const auto up0 = make_device_tensor({1, 1, 32, 16}, /*seed=*/20U, first_layout);
        const auto up1 = make_device_tensor({1, 1, 32, 48}, /*seed=*/21U, other_layout);
        const auto ref0 = core::to_xtensor(up0);
        const auto ref1 = core::to_xtensor(up1);

        outs[0]->set_grad(up0);
        outs[1]->set_grad(up1);
        outs[1]->backward();

        const std::string what = "split grad, chunk 0 in " + layout_name(first_layout);
        ASSERT_TRUE(x->is_grad_initialized()) << what;
        EXPECT_EQ(x->get_grad().layout(), first_layout) << what;
        const xt::xarray<float> want = xt::concatenate(xt::xtuple(ref0, ref1), 3U);
        expect_equal(core::to_xtensor(x->get_grad()), want, what);
        autograd::ctx().reset_graph();
    }
}

// Splitting the same input twice must accumulate both split backward gradients into x->get_grad().
TEST_F(ConcatSliceOpTest, SplitAccumulatesGradAcrossMultipleSplits) {
    auto x = make_input({1, 1, 32, 64}, /*seed=*/61U, /*requires_grad=*/true);
    auto s0 = split(x, {32, 32}, /*dim=*/3);
    auto s1 = split(x, {32, 32}, /*dim=*/3);
    auto loss = mean(add(add(s0[0], s0[1]), add(s1[0], s1[1])));
    loss->backward();

    // Mean backward scales by 1/1024 = 2^-10, so every value here is exact in BF16.
    ASSERT_TRUE(x->is_grad_initialized());
    const float inv_n = 1.0F / static_cast<float>(32U * 32U);
    const xt::xarray<float> want = xt::ones<float>({1U, 1U, 32U, 64U}) * (2.0F * inv_n);
    expect_equal(core::to_xtensor(x->get_grad()), want, "accumulated split grad");
}

// A BFLOAT16 first chunk gradient and a FLOAT32 second one (plus an unused chunk) must promote to FLOAT32 before the
// concat, rather than take the first gradient's dtype.
TEST_F(ConcatSliceOpTest, SplitBackwardPromotesMixedDtypeChunkGradsToFp32) {
    auto* device = &autograd::ctx().get_device();
    auto x = make_input({1, 1, 32, 96}, /*seed=*/71U, /*requires_grad=*/true);
    auto outs = split(x, {32, 32, 32}, /*dim=*/3);

    const auto up0_bf16 = make_device_tensor({1, 1, 32, 32}, /*seed=*/72U);
    const auto up1_host = test_utils::make_uniform_xarray<float>(ShapeVec{1U, 1U, 32U, 32U}, -1.0F, 1.0F, 73U);
    const auto up1_fp32 = core::from_xtensor<float, ttnn::DataType::FLOAT32>(up1_host, device, ttnn::Layout::TILE);
    const auto ref0 = core::to_xtensor(up0_bf16);
    const auto ref1 = core::to_xtensor(up1_fp32);

    outs[0]->set_grad(up0_bf16);
    outs[1]->set_grad(up1_fp32);
    // outs[2] left uninitialized -> zero-filled in FLOAT32.
    outs[1]->backward();

    ASSERT_TRUE(x->is_grad_initialized());
    EXPECT_EQ(x->get_grad().dtype(), ttnn::DataType::FLOAT32);
    xt::xarray<float> want = xt::zeros<float>({1U, 1U, 32U, 96U});
    xt::view(want, xt::all(), xt::all(), xt::all(), xt::range(0, 32)) = ref0;
    xt::view(want, xt::all(), xt::all(), xt::all(), xt::range(32, 64)) = ref1;
    expect_equal(core::to_xtensor(x->get_grad()), want, "mixed dtype split grad");
}

// Chunk gradients outside BFLOAT16 and FLOAT32 have no promotion rule, so split backward refuses them.
TEST_F(ConcatSliceOpTest, SplitBackwardRejectsChunkGradsOutsideBf16AndFp32) {
    auto x = make_input({1, 1, 32, 64}, /*seed=*/75U, /*requires_grad=*/true);
    auto outs = split(x, {32, 32}, /*dim=*/3);

    outs[0]->set_grad(make_device_tensor({1, 1, 32, 32}, /*seed=*/76U));
    outs[1]->set_grad(ttnn::typecast(make_device_tensor({1, 1, 32, 32}, /*seed=*/77U), ttnn::DataType::BFLOAT8_B));
    EXPECT_THAT(
        [&]() { outs[1]->backward(); },
        ThrowsMessage<std::invalid_argument>(HasSubstr("BFLOAT16 or FLOAT32 chunk gradients")));
}

// Under GradMode::DISABLED, split must not attach backward nodes while keeping requires_grad consistent on all chunks.
TEST_F(ConcatSliceOpTest, SplitUnderNoGradKeepsRequiresGradConsistentAcrossChunks) {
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

// A height-sharded chunk gradient is sized for its chunk, so split backward must fall back to DRAM interleaved even
// when only a later chunk is sharded and the first is L1-interleaved.
TEST_F(ConcatSliceOpTest, SplitBackwardWithShardedChunkGradientFallsBackToDram) {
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

    outs[0]->set_grad(ttnn::to_memory_config(up0_dram, ttnn::L1_MEMORY_CONFIG));
    outs[1]->set_grad(ttnn::to_memory_config(up1_dram, sharded_mc));
    outs[1]->backward();

    ASSERT_TRUE(x->is_grad_initialized());
    EXPECT_EQ(x->get_grad().memory_config(), ttnn::DRAM_MEMORY_CONFIG);
    const xt::xarray<float> want = xt::concatenate(xt::xtuple(ref0, ref1), 2U);
    expect_equal(core::to_xtensor(x->get_grad()), want, "sharded fallback split grad");
}

// Downstream graph consuming both split outputs through distinct ops must populate both grads before split backward.
TEST_F(ConcatSliceOpTest, SplitDownstreamGraphCombiningAllChunksBackward) {
    auto x = make_input({1, 1, 32, 64}, /*seed=*/3U, /*requires_grad=*/true);
    auto outs = split(x, {32, 32}, /*dim=*/3);
    auto sum = add(mul(outs[0], 2.0F), mul(outs[1], 3.0F));
    auto loss = mean(sum);
    loss->backward();

    // Mean backward scales by 2^-10, so 2 * 2^-10 and 3 * 2^-10 are exact in BF16.
    ASSERT_TRUE(x->is_grad_initialized());
    const float inv_n = 1.0F / static_cast<float>(32U * 32U);
    xt::xarray<float> want = xt::zeros<float>({1U, 1U, 32U, 64U});
    xt::view(want, xt::all(), xt::all(), xt::all(), xt::range(0, 32)) = 2.0F * inv_n;
    xt::view(want, xt::all(), xt::all(), xt::all(), xt::range(32, 64)) = 3.0F * inv_n;
    expect_equal(core::to_xtensor(x->get_grad()), want, "downstream split grad");
}

TEST_F(ConcatSliceOpTest, RejectsBadArguments) {
    auto a = make_input({1, 1, 32, 32}, /*seed=*/1U, /*requires_grad=*/true);
    auto b = make_input({1, 1, 32, 64}, /*seed=*/2U, /*requires_grad=*/true);
    auto rank3 = make_input({1, 32, 32}, /*seed=*/3U, /*requires_grad=*/true);

    EXPECT_THAT([&]() { (void)concat({}, 0); }, ThrowsMessage<std::invalid_argument>(HasSubstr("at least one tensor")));
    EXPECT_THAT([&]() { (void)concat({a, rank3}, 2); }, ThrowsMessage<std::invalid_argument>(HasSubstr("same rank")));
    EXPECT_THAT(
        [&]() { (void)concat({a, b}, 2); },
        ThrowsMessage<std::invalid_argument>(HasSubstr("differ outside the concatenated dim")));
    EXPECT_THAT([&]() { (void)concat({a, a}, 4); }, ThrowsMessage<std::invalid_argument>(HasSubstr("out of range")));
    EXPECT_THAT([&]() { (void)concat({a, a}, -5); }, ThrowsMessage<std::invalid_argument>(HasSubstr("out of range")));

    EXPECT_THAT(
        [&]() { (void)slice(a, 2, -1, 16); }, ThrowsMessage<std::invalid_argument>(HasSubstr("negative start/end")));
    EXPECT_THAT(
        [&]() { (void)slice(a, 2, 0, -1); }, ThrowsMessage<std::invalid_argument>(HasSubstr("negative start/end")));
    EXPECT_THAT(
        [&]() { (void)slice(a, 2, 16, 16); }, ThrowsMessage<std::invalid_argument>(HasSubstr("empty or out of range")));
    EXPECT_THAT(
        [&]() { (void)slice(a, 2, 24, 16); }, ThrowsMessage<std::invalid_argument>(HasSubstr("empty or out of range")));
    EXPECT_THAT(
        [&]() { (void)slice(a, 2, 0, 64); }, ThrowsMessage<std::invalid_argument>(HasSubstr("empty or out of range")));
    EXPECT_THAT(
        [&]() { (void)slice(a, -5, 0, 1); }, ThrowsMessage<std::invalid_argument>(HasSubstr("dim -5 is out of range")));

    EXPECT_THAT([&]() { (void)split(b, {}, 3); }, ThrowsMessage<std::invalid_argument>(HasSubstr("must not be empty")));
    EXPECT_THAT(
        [&]() { (void)split(b, {0, 64}, 3); },
        ThrowsMessage<std::invalid_argument>(HasSubstr("must be positive, got sizes [0, 64]")));
    EXPECT_THAT(
        [&]() { (void)split(b, {-16, 80}, 3); },
        ThrowsMessage<std::invalid_argument>(HasSubstr("must be positive, got sizes [-16, 80]")));
    EXPECT_THAT(
        [&]() { (void)split(b, {32, 64}, 3); },
        ThrowsMessage<std::invalid_argument>(HasSubstr("sizes [32, 64] exceed extent 64")));
    EXPECT_THAT(
        [&]() { (void)split(b, {16, 16}, 3); },
        ThrowsMessage<std::invalid_argument>(HasSubstr("sizes [16, 16] must sum to extent 64")));
    EXPECT_THAT([&]() { (void)split(b, {64}, 4); }, ThrowsMessage<std::invalid_argument>(HasSubstr("out of range")));
    EXPECT_THAT([&]() { (void)split(b, {64}, -5); }, ThrowsMessage<std::invalid_argument>(HasSubstr("out of range")));
}

}  // namespace ttml::ops::tests
