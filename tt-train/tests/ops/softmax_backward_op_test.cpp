// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-umd-workload/cluster.hpp>
#include <utility>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/operations.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "tt-metalium/data_formats/bfloat16.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace {

struct SoftmaxBackwardCase {
    const char* name;
    uint32_t n;
    uint32_t c;
    uint32_t h;
    uint32_t w;
    int32_t dim;
    float atol;
    float rtol;
    float grad_min;
    float grad_max;
};

struct DTypeParam {
    const char* name;
    ttnn::DataType dtype;
};

constexpr uint32_t kSuiteSeed = 42U;

uint32_t make_case_seed(const SoftmaxBackwardCase& test_case, uint32_t salt) {
    // Small deterministic hash for stable test data generation regardless of execution order.
    uint32_t hash = 2166136261U ^ (kSuiteSeed + salt);
    auto mix = [&hash](uint32_t value) {
        hash ^= value + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
        hash *= 16777619U;
    };
    for (unsigned char ch : std::string_view(test_case.name)) {
        hash ^= static_cast<uint32_t>(ch);
        hash *= 16777619U;
    }
    mix(test_case.n);
    mix(test_case.c);
    mix(test_case.h);
    mix(test_case.w);
    mix(static_cast<uint32_t>(test_case.dim));
    return hash;
}

xt::xarray<float> xt_softmax(const xt::xarray<float>& input, uint32_t dim = 3U) {
    xt::xarray<float> max_value = xt::amax(input, dim, xt::keep_dims);
    xt::xarray<float> shifted_input = input - max_value;
    xt::xarray<float> exp_shifted_input = xt::exp(shifted_input);
    xt::xarray<float> exp_sum = xt::sum(exp_shifted_input, dim, xt::keep_dims);
    return exp_shifted_input / exp_sum;
}

xt::xarray<float> reference_softmax_backward(const xt::xarray<float>& y, const xt::xarray<float>& grad, uint32_t dim) {
    xt::xarray<float> dot = xt::sum(y * grad, {dim}, xt::keep_dims);
    return y * (grad - dot);
}

// Converts float xtensor to bfloat16 so from_xtensor<bfloat16, BFLOAT16> is used; that path does
// tilization on host (to_layout TILE then to_device), avoiding device tilize.
static xt::xarray<bfloat16> to_bf16_xtensor(const xt::xarray<float>& src) {
    xt::xarray<bfloat16> out = xt::empty<bfloat16>(src.shape());
    for (size_t i = 0; i < src.size(); ++i) {
        out.data()[i] = bfloat16(src.data()[i]);
    }
    return out;
}

ttnn::Tensor to_device_tensor(
    const xt::xarray<float>& host_tensor, ttnn::distributed::MeshDevice* device, ttnn::DataType dtype) {
    switch (dtype) {
        case ttnn::DataType::BFLOAT16: {
            auto bf16_host = to_bf16_xtensor(host_tensor);
            return ttml::core::from_xtensor<bfloat16, ttnn::DataType::BFLOAT16>(bf16_host, device);
        }
        case ttnn::DataType::FLOAT32:
            return ttml::core::from_xtensor<float, ttnn::DataType::FLOAT32>(host_tensor, device);
        case ttnn::DataType::BFLOAT8_B:
            return ttnn::typecast(
                to_device_tensor(host_tensor, device, ttnn::DataType::BFLOAT16), ttnn::DataType::BFLOAT8_B);
        default: TT_THROW("Unsupported dtype in softmax backward test");
    }
}

// The op's inputs on device, with the reference computed from the values they hold there.
struct SoftmaxBackwardDeviceInputs {
    ttnn::Tensor softmax_output;
    ttnn::Tensor grad;
    xt::xarray<float> expected;
};

// Uploads the case's inputs, sharded when `input_memory_config` is set. A non-zero `data_salt` gives the same case
// different values.
SoftmaxBackwardDeviceInputs make_softmax_backward_inputs(
    const SoftmaxBackwardCase& test_case,
    const DTypeParam& dtype_param,
    ttnn::distributed::MeshDevice* device,
    const std::optional<tt::tt_metal::MemoryConfig>& input_memory_config,
    uint32_t data_salt = 0U) {
    using namespace ttml;

    const uint32_t logits_seed = make_case_seed(test_case, 0xA5A5A5A5U + data_salt);
    const uint32_t grad_seed = make_case_seed(test_case, 0x5A5A5A5AU + data_salt);
    xt::xarray<float> logits_tensor = ttml::test_utils::make_uniform_xarray<float>(
        std::array<std::size_t, 4>{test_case.n, test_case.c, test_case.h, test_case.w}, -10.0F, 10.0F, logits_seed);
    const float grad_min = test_case.grad_min;
    const float grad_max = test_case.grad_max;
    xt::xarray<float> grad_tensor = ttml::test_utils::make_uniform_xarray<float>(
        std::array<std::size_t, 4>{test_case.n, test_case.c, test_case.h, test_case.w}, grad_min, grad_max, grad_seed);

    const int32_t rank = 4;
    const int32_t normalized_dim = test_case.dim >= 0 ? test_case.dim : rank + test_case.dim;
    const uint32_t dim_u32 = static_cast<uint32_t>(normalized_dim);

    auto y_tensor = xt_softmax(logits_tensor, dim_u32);
    auto y_tt = to_device_tensor(y_tensor, device, dtype_param.dtype);
    auto grad_tt = to_device_tensor(grad_tensor, device, dtype_param.dtype);
    if (input_memory_config.has_value()) {
        y_tt = ttnn::interleaved_to_sharded(y_tt, *input_memory_config);
        grad_tt = ttnn::interleaved_to_sharded(grad_tt, *input_memory_config);
    }

    auto expected = reference_softmax_backward(core::to_xtensor(y_tt), core::to_xtensor(grad_tt), dim_u32);
    return {std::move(y_tt), std::move(grad_tt), std::move(expected)};
}

ttnn::Tensor launch_softmax_backward(
    const SoftmaxBackwardCase& test_case,
    const SoftmaxBackwardDeviceInputs& inputs,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids) {
    return ttml::metal::softmax_backward(inputs.softmax_output, inputs.grad, test_case.dim, sub_core_grids);
}

// Checks `result` against the reference and returns the values it holds.
xt::xarray<float> expect_matches_reference(
    const SoftmaxBackwardCase& test_case, const SoftmaxBackwardDeviceInputs& inputs, const ttnn::Tensor& result) {
    // The output inherits the input's dtype and memory config, sharded included.
    EXPECT_EQ(result.dtype(), inputs.softmax_output.dtype());
    EXPECT_EQ(result.memory_config().memory_layout(), inputs.softmax_output.memory_config().memory_layout());
    auto result_xtensor = ttml::core::to_xtensor(result);

    const auto max_abs_diff = xt::amax(xt::abs(result_xtensor - inputs.expected))();
    EXPECT_TRUE(xt::allclose(result_xtensor, inputs.expected, test_case.rtol, test_case.atol))
        << "case=" << test_case.name << ", max_abs_diff=" << max_abs_diff << ", atol=" << test_case.atol
        << ", rtol=" << test_case.rtol;
    return result_xtensor;
}

void run_softmax_backward_case(
    const SoftmaxBackwardCase& test_case,
    const DTypeParam& dtype_param,
    ttnn::distributed::MeshDevice* device,
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids = std::nullopt,
    std::optional<tt::tt_metal::MemoryConfig> input_memory_config = std::nullopt) {
    const auto inputs = make_softmax_backward_inputs(test_case, dtype_param, device, input_memory_config);
    expect_matches_reference(test_case, inputs, launch_softmax_backward(test_case, inputs, sub_core_grids));
}

// A device tensor of `like`'s shape and dtype in `memory_config`, filled with 7s so a launch that skips it shows.
ttnn::Tensor make_preallocated_output(
    const ttnn::Tensor& like,
    const tt::tt_metal::MemoryConfig& memory_config,
    std::optional<ttnn::Shape> shape = std::nullopt,
    std::optional<ttnn::DataType> dtype = std::nullopt) {
    const auto out_shape = shape.value_or(like.logical_shape());
    const auto out_dtype = dtype.value_or(like.dtype());
    const auto upload_dtype = out_dtype == ttnn::DataType::BFLOAT8_B ? ttnn::DataType::BFLOAT16 : out_dtype;
    const tt::tt_metal::TensorSpec spec(
        out_shape,
        tt::tt_metal::TensorLayout(upload_dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), memory_config));
    auto tensor = ttnn::Tensor::from_vector(std::vector<float>(out_shape.volume(), 7.0F), spec, like.device());
    return upload_dtype == out_dtype ? tensor : ttnn::typecast(tensor, out_dtype, memory_config);
}

template <typename Fn>
void expect_error_containing(Fn&& fn, const std::string& message) {
    try {
        std::forward<Fn>(fn)();
        ADD_FAILURE() << "expected an error containing \"" << message << "\"";
    } catch (const std::exception& error) {
        EXPECT_THAT(error.what(), ::testing::HasSubstr(message));
    }
}

// Where a launch runs. Unset fields mean DRAM-interleaved inputs and the full grid.
struct LaunchConfig {
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids;
    std::optional<tt::tt_metal::MemoryConfig> input_memory_config;
};

// Launches the case twice under `config` from an empty program cache. The first launch builds the program. The second
// runs on fresh tensors while every tensor of the first stays alive, so all of its buffers are new: it must reuse the
// program, compute its own result and leave the first result untouched. With `other_config`, a third launch then runs
// the first launch's values under that config, which the program cache must key apart: it builds a second program.
void run_softmax_backward_cache_hit_case(
    const SoftmaxBackwardCase& test_case,
    const DTypeParam& dtype_param,
    ttnn::distributed::MeshDevice* device,
    const LaunchConfig& config = {},
    const std::optional<LaunchConfig>& other_config = std::nullopt) {
    device->clear_program_cache();

    const auto first = make_softmax_backward_inputs(test_case, dtype_param, device, config.input_memory_config);
    const auto entries_before = device->num_program_cache_entries();
    const auto first_result = launch_softmax_backward(test_case, first, config.sub_core_grids);
    const auto entries_after_miss = device->num_program_cache_entries();
    ASSERT_GT(entries_after_miss, entries_before) << "the first launch did not build a program";
    const auto first_result_values = expect_matches_reference(test_case, first, first_result);

    const auto second =
        make_softmax_backward_inputs(test_case, dtype_param, device, config.input_memory_config, /*data_salt=*/1U);
    const auto second_result = launch_softmax_backward(test_case, second, config.sub_core_grids);
    EXPECT_EQ(device->num_program_cache_entries(), entries_after_miss) << "the second launch did not hit";
    EXPECT_NE(second.softmax_output.buffer()->address(), first.softmax_output.buffer()->address());
    EXPECT_NE(second.grad.buffer()->address(), first.grad.buffer()->address());
    EXPECT_NE(second_result.buffer()->address(), first_result.buffer()->address());
    ASSERT_FALSE(xt::allclose(second.expected, first.expected, test_case.rtol, test_case.atol))
        << "the launches must be told apart";
    const auto second_result_values = expect_matches_reference(test_case, second, second_result);

    if (other_config.has_value()) {
        const auto third =
            make_softmax_backward_inputs(test_case, dtype_param, device, other_config->input_memory_config);
        const auto entries_before_third = device->num_program_cache_entries();
        const auto third_result = launch_softmax_backward(test_case, third, other_config->sub_core_grids);
        EXPECT_EQ(device->num_program_cache_entries(), entries_before_third + 1U)
            << "the third launch reused the program of another config";
        expect_matches_reference(test_case, third, third_result);
        ttml::test_utils::expect_unchanged(second_result, second_result_values, "the second result");
    }
    ttml::test_utils::expect_unchanged(first_result, first_result_values, "the first result");
}

// 64 rows over two cores, one 32x64 shard each.
tt::tt_metal::MemoryConfig two_core_height_sharded_l1() {
    return tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED,
        tt::tt_metal::BufferType::L1,
        tt::tt_metal::ShardSpec{
            tt::tt_metal::CoreRangeSet{
                tt::tt_metal::CoreRange{tt::tt_metal::CoreCoord{0, 0}, tt::tt_metal::CoreCoord{0, 1}}},
            {32U, 64U},
            tt::tt_metal::ShardOrientation::ROW_MAJOR}};
}

// Non-rectangular (L-shaped) sub-grid of 4 cores.
tt::tt_metal::CoreRangeSet l_shaped_sub_core_grids() {
    std::vector<tt::tt_metal::CoreRange> ranges = {
        tt::tt_metal::CoreRange(tt::tt_metal::CoreCoord(0, 0), tt::tt_metal::CoreCoord(2, 0)),  // row y=0
        tt::tt_metal::CoreRange(tt::tt_metal::CoreCoord(2, 1), tt::tt_metal::CoreCoord(2, 1)),  // (2,1) only
    };
    return tt::tt_metal::CoreRangeSet(std::move(ranges));
}

}  // namespace

class SoftmaxBackwardOpTest : public ::testing::Test {
protected:
    static ttnn::distributed::MeshDevice* s_device;

    static void SetUpTestSuite() {
        ttml::autograd::ctx().open_device();
        ttml::autograd::ctx().set_seed(kSuiteSeed);
        s_device = &ttml::autograd::ctx().get_device();
    }

    static void TearDownTestSuite() {
        ttml::autograd::ctx().close_device();
        s_device = nullptr;
    }
};

ttnn::distributed::MeshDevice* SoftmaxBackwardOpTest::s_device = nullptr;

class SoftmaxBackwardOpTypedTest : public SoftmaxBackwardOpTest, public ::testing::WithParamInterface<DTypeParam> {};

TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_LastDim_1Tile) {
    constexpr SoftmaxBackwardCase test_case{
        .name = "1tile_last_dim",
        .n = 1,
        .c = 1,
        .h = 32,
        .w = 32,
        .dim = 3,
        .atol = 2e-2F,
        .rtol = 2e-2F,
        .grad_min = -10.0F,
        .grad_max = 10.0F,
    };
    run_softmax_backward_case(test_case, GetParam(), s_device);
}

// The kernels address every tensor through TensorAccessor and the validator accepts any memory layout, so
// height-sharded L1 inputs work and produce a sharded output. Pins the contract the op had before the shared
// validation helper.
TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_HeightShardedInputs) {
    constexpr SoftmaxBackwardCase test_case{
        .name = "height_sharded_l1",
        .n = 1,
        .c = 1,
        .h = 64,
        .w = 64,
        .dim = 3,
        .atol = 2e-2F,
        .rtol = 2e-2F,
        .grad_min = -10.0F,
        .grad_max = 10.0F,
    };
    run_softmax_backward_case(test_case, GetParam(), s_device, std::nullopt, two_core_height_sharded_l1());
}

TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_SubCoreGrid_Rectangular) {
    // TODO: Accuracy issue with P150. Tracking: https://github.com/tenstorrent/tt-metal/issues/39312
    auto board = tt::umd::Cluster::create_cluster_descriptor()->get_board_type(0);
    if (board == tt::BoardType::P150) {
        GTEST_SKIP() << "Skipping on P150 boards";
    }
    // Rectangular sub-grid: 2x2 cores starting at (0,0). Requires device with at least 2x2 compute grid.
    const tt::tt_metal::CoreRange sub_range(tt::tt_metal::CoreCoord(0, 0), tt::tt_metal::CoreCoord(1, 1));
    const tt::tt_metal::CoreRangeSet sub_core_grids(sub_range);
    constexpr SoftmaxBackwardCase test_case{
        .name = "sub_grid_2x2",
        .n = 23,
        .c = 1,
        .h = 32,
        .w = 64,
        .dim = 3,
        .atol = 1e-2F,
        .rtol = 1e-2F,
        .grad_min = -10.0F,
        .grad_max = 10.0F,
    };
    run_softmax_backward_case(test_case, GetParam(), s_device, sub_core_grids);
}

TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_SubCoreGrid_NonRectangular) {
    constexpr SoftmaxBackwardCase test_case{
        .name = "sub_grid_L_shape",
        .n = 13,
        .c = 1,
        .h = 32,
        .w = 512,
        .dim = 3,
        .atol = 5e-3F,
        .rtol = 5e-3F,
        .grad_min = -10.0F,
        .grad_max = 10.0F,
    };
    run_softmax_backward_case(test_case, GetParam(), s_device, l_shaped_sub_core_grids());
}

// The op has one compute kernel for all cores and deals tile-rows out in contiguous chunks of ceil(rows / num_cores).
// 2 * num_cores + 1 rows, or + 2 when that is a multiple of 3, give 3-row chunks, a shorter last chunk and idle cores
// at the end of the grid, on any grid.
TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_CacheHit_FreshTensors_UnevenRowChunks) {
    uint32_t num_rows = 2U * ttml::test_utils::num_worker_cores() + 1U;
    if (num_rows % 3U == 0U) {
        ++num_rows;
    }
    // grad in [-1, 1] keeps the bf16 rounding of sum(y * grad) inside the tolerance on every one of these rows.
    const SoftmaxBackwardCase test_case{
        .name = "cache_hit_uneven_row_chunks",
        .n = 1,
        .c = 1,
        .h = num_rows * 32U,
        .w = 64,
        .dim = 3,
        .atol = 2e-2F,
        .rtol = 2e-2F,
        .grad_min = -1.0F,
        .grad_max = 1.0F,
    };
    run_softmax_backward_cache_hit_case(test_case, GetParam(), s_device);
}

// The second launch's shards land at new L1 addresses, which the hit must patch into the common runtime args. The
// same values as DRAM-interleaved inputs then need a program of their own: the memory config sets the kernels'
// TensorAccessor args.
TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_CacheHit_FreshTensors_HeightSharded) {
    // grad in [-1, 1] for the same bf16 margin as the uneven-row-chunks case.
    constexpr SoftmaxBackwardCase test_case{
        .name = "cache_hit_height_sharded_l1",
        .n = 1,
        .c = 1,
        .h = 64,
        .w = 64,
        .dim = 3,
        .atol = 2e-2F,
        .rtol = 2e-2F,
        .grad_min = -1.0F,
        .grad_max = 1.0F,
    };
    run_softmax_backward_cache_hit_case(
        test_case,
        GetParam(),
        s_device,
        LaunchConfig{.input_memory_config = two_core_height_sharded_l1()},
        /*other_config=*/LaunchConfig{});
}

// 13 rows over the 4 cores of the L-shaped sub-grid: 4, 4, 4 and 1. The same values on the full grid then need a
// program of their own.
TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_CacheHit_FreshTensors_SubCoreGrid) {
    constexpr SoftmaxBackwardCase test_case{
        .name = "cache_hit_sub_grid_L_shape",
        .n = 13,
        .c = 1,
        .h = 32,
        .w = 512,
        .dim = 3,
        .atol = 5e-3F,
        .rtol = 5e-3F,
        .grad_min = -10.0F,
        .grad_max = 10.0F,
    };
    run_softmax_backward_cache_hit_case(
        test_case,
        GetParam(),
        s_device,
        LaunchConfig{.sub_core_grids = l_shaped_sub_core_grids()},
        /*other_config=*/LaunchConfig{});
}

TEST_P(SoftmaxBackwardOpTypedTest, NIGHTLY_SoftmaxBackward_LongRows) {
    constexpr std::array<SoftmaxBackwardCase, 2> cases = {{
        {"long_rows_streaming_300_tiles", 1, 5, 32, 300 * 32, 3, 1e-3F, 1e-3F, -10.0F, 10.0F},
        {"long_rows_streaming_639_tiles", 1, 1, 32, 639 * 32, -1, 1e-3F, 1e-3F, -10.0F, 10.0F},
    }};
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        run_softmax_backward_case(test_case, GetParam(), s_device);
    }
}

TEST_P(SoftmaxBackwardOpTypedTest, NIGHTLY_SoftmaxBackward_ManyShortRows) {
    constexpr SoftmaxBackwardCase test_case{
        .name = "many_short_rows_non_streaming",
        .n = 1,
        .c = 30,
        .h = 6400,
        .w = 5 * 32,
        .dim = -1,
        .atol = 2.5e-2F,
        .rtol = 2.5e-2F,
        .grad_min = -10.0F,
        .grad_max = 10.0F,
    };
    run_softmax_backward_case(test_case, GetParam(), s_device);
}

// Type A - first face must be padded
// Type B - first face is full, second face is empty
// Type C - first face is full, second face must be padded

TEST_P(SoftmaxBackwardOpTypedTest, NIGHTLY_SoftmaxBackward_Padding_NonStreaming) {
    constexpr std::array<SoftmaxBackwardCase, 3> cases = {{
        {"padded_non_streaming_type_a", 1, 1, 128, 14 * 32 + 2, -1, 5e-3F, 1e-3F, -10.0F, 10.0F},
        {"padded_non_streaming_type_b", 2, 1, 256, 14 * 32 + 16, 3, 5e-3F, 1e-3F, -10.0F, 10.0F},
        {"padded_non_streaming_type_c", 2, 1, 128, 14 * 32 + 18, 3, 5e-3F, 1e-3F, -10.0F, 10.0F},
    }};
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        run_softmax_backward_case(test_case, GetParam(), s_device);
    }
}

TEST_P(SoftmaxBackwardOpTypedTest, NIGHTLY_SoftmaxBackward_Padding_Streaming) {
    constexpr std::array<SoftmaxBackwardCase, 3> cases = {{
        {"padded_streaming_type_a", 1, 5, 32, 300 * 32 + 3, -1, 1e-3F, 1e-3F, -10.0F, 10.0F},
        {"padded_streaming_type_b", 7, 1, 64, 300 * 32 + 16, 3, 1e-3F, 1e-3F, -10.0F, 10.0F},
        {"padded_streaming_type_c", 3, 1, 32, 300 * 32 + 19, 3, 1e-3F, 1e-3F, -10.0F, 10.0F},
    }};
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        run_softmax_backward_case(test_case, GetParam(), s_device);
    }
}

TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_ManyRowsPaddedWidth) {
    constexpr std::array<SoftmaxBackwardCase, 2> cases = {{
        // N*C*(W_padded - W) exceeds W here: a row count derived from the logical shape
        // instead of the padded shape overcounts tile-rows and writes past the output buffer.
        // bf16 on device measures max_abs_diff ~0.011 on both old and fixed kernels for the
        // padded-W shapes (grad ~O(1) row sums); 2e-2 keeps margin without hiding corruption.
        {"many_rows_padded_w", 64, 1, 32, 197, 3, 2e-2F, 1e-3F, -10.0F, 10.0F},
        // H not tile-aligned: the padded-H tile-rows are processed too; per-lane compute
        // must keep all logical rows exact.
        {"unaligned_h_padded_w", 1, 2, 59, 197, 3, 2e-2F, 1e-3F, -10.0F, 10.0F},
    }};
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        run_softmax_backward_case(test_case, GetParam(), s_device);
    }
}

TEST_P(SoftmaxBackwardOpTypedTest, NIGHTLY_SoftmaxBackward_WidthBoundaryStreamingSwitch) {
    constexpr std::array<SoftmaxBackwardCase, 5> cases = {{
        {"boundary_63_tiles", 1, 2, 32, 63 * 32, -1, 1e-3F, 1e-3F, -10.0F, 10.0F},
        {"boundary_64_tiles", 1, 3, 32, 64 * 32, -1, 1e-3F, 1e-3F, -10.0F, 10.0F},
        {"boundary_65_tiles", 1, 4, 32, 65 * 32, -1, 1e-3F, 1e-3F, -10.0F, 10.0F},
        {"boundary_127_tiles", 1, 1, 32, 127 * 32, -1, 1e-3F, 1e-3F, -10.0F, 10.0F},
        {"boundary_128_tiles", 3, 1, 32, 128 * 32, -1, 1e-3F, 1e-3F, -10.0F, 10.0F},
    }};
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        run_softmax_backward_case(test_case, GetParam(), s_device);
    }
}

// 2048 rows by 64 tiles each
TEST_P(SoftmaxBackwardOpTypedTest, NIGHTLY_SoftmaxBackward_llama8b) {
    constexpr std::array<SoftmaxBackwardCase, 1> cases = {{
        {"llama8b_b1", 1, 32, 2048, 2048, 3, 3e-3F, 3e-3F, -10.0F, 10.0F},
    }};
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        run_softmax_backward_case(test_case, GetParam(), s_device);
    }
}

// The kernel reduces the last dim; every other dim runs on it between two transposes. Cases from moreh's softmax
// backward tests, with 2D and 3D shapes padded to 4D. Rows shorter than a tile take grad in [-1, 1]: their softmax
// values are large, so the kernel's rounding of sum(y * grad) reaches the result almost undamped. One such case keeps
// moreh's [-10, 10] in SoftmaxBackward_ShortRowsLargeGrads.
TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_AnyDim) {
    constexpr std::array<SoftmaxBackwardCase, 11> cases = {{
        {"single_tile_dim_h", 1, 1, 32, 32, 2, 2e-2F, 2e-2F, -10.0F, 10.0F},
        {"multi_tile_dim_h", 1, 3, 5 * 32, 32, 2, 2e-2F, 2e-2F, -10.0F, 10.0F},
        {"multi_core_dim_h", 5, 6, 32, 32, 2, 2e-2F, 2e-2F, -10.0F, 10.0F},
        {"large_dim_h", 2, 3, 4 * 32, 5 * 32, -2, 2e-2F, 2e-2F, -10.0F, 10.0F},
        {"unaligned_dim_h", 1, 1, 15, 10, 2, 2e-2F, 2e-2F, -1.0F, 1.0F},
        {"unaligned_multi_tile_dim_h", 1, 1, 2 * 32 + 10, 32, 2, 2e-2F, 2e-2F, -10.0F, 10.0F},
        {"single_tile_dim_c", 1, 15, 32, 32, 1, 2e-2F, 2e-2F, -1.0F, 1.0F},
        {"single_tile_dim_n", 15, 1, 32, 32, 0, 2e-2F, 2e-2F, -1.0F, 1.0F},
        {"multi_tile_dim_w", 1, 3, 32, 5 * 32, 3, 2e-2F, 2e-2F, -10.0F, 10.0F},
        {"unaligned_dim_w", 1, 1, 10, 15, 3, 2e-2F, 2e-2F, -1.0F, 1.0F},
        {"unaligned_multi_tile_dim_w", 1, 1, 10, 2 * 32 + 10, -1, 2e-2F, 2e-2F, -10.0F, 10.0F},
    }};
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        run_softmax_backward_case(test_case, GetParam(), s_device);
    }
}

TEST_P(SoftmaxBackwardOpTypedTest, NIGHTLY_SoftmaxBackward_AnyDim) {
    constexpr std::array<SoftmaxBackwardCase, 7> cases = {{
        {"multi_tiles_per_core_dim_h", 10, 20, 3 * 32, 5 * 32, 2, 2e-2F, 2e-2F, -10.0F, 10.0F},
        {"multi_tiles_per_core_dim_w", 10, 20, 3 * 32, 5 * 32, 3, 2e-2F, 2e-2F, -10.0F, 10.0F},
        {"large_dim_w", 2, 3, 4 * 32, 5 * 32, 3, 2e-2F, 2e-2F, -10.0F, 10.0F},
        {"multi_core_dim_c", 1, 15, 7 * 32, 5 * 32, 1, 2e-2F, 2e-2F, -1.0F, 1.0F},
        {"multi_tiles_per_core_dim_c", 109, 15, 32, 32, 1, 2e-2F, 2e-2F, -1.0F, 1.0F},
        {"multi_core_dim_n", 15, 1, 7 * 32, 5 * 32, 0, 2e-2F, 2e-2F, -1.0F, 1.0F},
        {"multi_tiles_per_core_dim_n", 15, 109, 2 * 32, 2 * 32, 0, 2e-2F, 2e-2F, -1.0F, 1.0F},
    }};
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        run_softmax_backward_case(test_case, GetParam(), s_device);
    }
}

// Moreh's unaligned_dim_h case with its grads in [-10, 10]. For BFLOAT16 inputs the kernel rounds the column partials,
// sum(y * grad) and grad - sum to BFLOAT16: 0.052 off here, where moreh's softmax backward is 0.018 off
// (tt-metal#70847).
TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_ShortRowsLargeGrads) {
    constexpr SoftmaxBackwardCase test_case{"unaligned_dim_h", 1, 1, 15, 10, 2, 6e-2F, 2e-2F, -10.0F, 10.0F};
    run_softmax_backward_case(test_case, GetParam(), s_device);
}

// The result goes into a preallocated output in any memory config, on the kernel's own path (dim 3) and the
// composite's (dim 1). The same inputs with outputs in DRAM and then L1 need two programs, as the output's memory
// config sets the writer's TensorAccessor args.
TEST_P(SoftmaxBackwardOpTypedTest, SoftmaxBackward_PreallocatedOutput) {
    for (const int32_t dim : {3, 1}) {
        const SoftmaxBackwardCase test_case{
            .name = "preallocated_output",
            .n = 2,
            .c = 3,
            .h = 64,
            .w = 96,
            .dim = dim,
            .atol = 2e-2F,
            .rtol = 2e-2F,
            // dim 1 reduces rows of 3; see SoftmaxBackward_AnyDim.
            .grad_min = -1.0F,
            .grad_max = 1.0F,
        };
        SCOPED_TRACE("dim=" + std::to_string(dim));
        const auto inputs = make_softmax_backward_inputs(test_case, GetParam(), s_device, std::nullopt);
        for (const auto& memory_config : {ttnn::DRAM_MEMORY_CONFIG, ttnn::L1_MEMORY_CONFIG}) {
            const auto output = make_preallocated_output(inputs.softmax_output, memory_config);
            const auto result =
                ttml::metal::softmax_backward(inputs.softmax_output, inputs.grad, dim, std::nullopt, output);
            EXPECT_EQ(result.buffer()->address(), output.buffer()->address());
            EXPECT_EQ(result.memory_config(), memory_config);
            expect_matches_reference(test_case, inputs, result);
        }
    }
}

// BFLOAT8_B inputs are computed in BFLOAT16 and the result is BFLOAT8_B again. The first three cases are moreh's,
// the first of them with its preallocated output.
TEST_F(SoftmaxBackwardOpTest, SoftmaxBackward_Bfp8) {
    constexpr DTypeParam bfp8{"bfp8", ttnn::DataType::BFLOAT8_B};
    constexpr std::array<SoftmaxBackwardCase, 5> cases = {{
        {"bfp8_dim_c", 1, 4, 32, 32, 1, 3e-2F, 3e-2F, -1.0F, 1.0F},
        {"bfp8_multi_tile_dim_c", 2, 8, 64, 64, 1, 3e-2F, 3e-2F, -1.0F, 1.0F},
        {"bfp8_dim_n", 4, 3, 64, 64, 0, 3e-2F, 3e-2F, -1.0F, 1.0F},
        {"bfp8_dim_h", 5, 6, 32, 32, 2, 3e-2F, 3e-2F, -1.0F, 1.0F},
        {"bfp8_dim_w", 5, 6, 32, 32, 3, 3e-2F, 3e-2F, -1.0F, 1.0F},
    }};
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        run_softmax_backward_case(test_case, bfp8, s_device);
    }

    const auto& test_case = cases[0];
    const auto inputs = make_softmax_backward_inputs(test_case, bfp8, s_device, std::nullopt);
    const auto output = make_preallocated_output(inputs.softmax_output, ttnn::DRAM_MEMORY_CONFIG);
    const auto result =
        ttml::metal::softmax_backward(inputs.softmax_output, inputs.grad, test_case.dim, std::nullopt, output);
    EXPECT_EQ(result.buffer()->address(), output.buffer()->address());
    expect_matches_reference(test_case, inputs, result);
}

// Both paths reject a preallocated output of another shape, dtype, padding or tile, mixed input dtypes and empty
// inputs.
TEST_F(SoftmaxBackwardOpTest, SoftmaxBackward_RejectsMismatchedTensors) {
    constexpr DTypeParam bf16{"bf16", ttnn::DataType::BFLOAT16};
    constexpr SoftmaxBackwardCase test_case{
        .name = "rejects_mismatched_tensors",
        .n = 1,
        .c = 2,
        .h = 32,
        .w = 64,
        .dim = 3,
        .atol = 2e-2F,
        .rtol = 2e-2F,
        .grad_min = -10.0F,
        .grad_max = 10.0F,
    };
    const auto inputs = make_softmax_backward_inputs(test_case, bf16, s_device, std::nullopt);
    const auto& y = inputs.softmax_output;
    const auto wrong_shape = make_preallocated_output(y, ttnn::DRAM_MEMORY_CONFIG, ttnn::Shape({1U, 2U, 32U, 32U}));
    const auto wrong_dtype =
        make_preallocated_output(y, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ttnn::DataType::FLOAT32);
    const auto fp32_grad = ttnn::typecast(inputs.grad, ttnn::DataType::FLOAT32);
    // The kernel walks softmax_output's tile grid, so a tensor padded past whole tiles would get its tiles misplaced.
    const auto padded = ttml::test_utils::on_device_padded_to({1U, 2U, 32U, 64U}, {1U, 2U, 32U, 96U});
    // The kernel reads every tile as untransposed, so transposed tiles would come back transposed.
    const auto transposed = ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            y.logical_shape(),
            tt::tt_metal::TensorLayout(
                y.dtype(),
                tt::tt_metal::PageConfig(ttnn::Layout::TILE, tt::tt_metal::Tile({32U, 32U}, /*transpose_tile=*/true)),
                ttnn::DRAM_MEMORY_CONFIG)),
        s_device);
    // The kernel divides the volume by the padded width, which is zero here.
    const auto empty = ttnn::Tensor::from_vector(
        std::vector<float>{},
        tt::tt_metal::TensorSpec(
            ttnn::Shape({1U, 1U, 32U, 0U}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        s_device);
    for (const int32_t dim : {3, 1}) {
        SCOPED_TRACE("dim=" + std::to_string(dim));
        expect_error_containing(
            [&] { (void)ttml::metal::softmax_backward(y, inputs.grad, dim, std::nullopt, wrong_shape); },
            "does not match softmax_output shape");
        expect_error_containing(
            [&] { (void)ttml::metal::softmax_backward(y, inputs.grad, dim, std::nullopt, padded); },
            "preallocated_output padded shape");
        expect_error_containing(
            [&] { (void)ttml::metal::softmax_backward(y, inputs.grad, dim, std::nullopt, transposed); },
            "preallocated_output tiles must be 32x32");
        expect_error_containing(
            [&] { (void)ttml::metal::softmax_backward(empty, empty, dim); }, "softmax_output must be non-empty");
        expect_error_containing(
            [&] { (void)ttml::metal::softmax_backward(y, inputs.grad, dim, std::nullopt, wrong_dtype); },
            "preallocated_output has unsupported dtype");
        expect_error_containing(
            [&] { (void)ttml::metal::softmax_backward(y, fp32_grad, dim); }, "must have the same dtype");
    }
    expect_error_containing(
        [&] { (void)ttml::metal::softmax_backward(padded, inputs.grad, 3); }, "softmax_output padded shape");
    expect_error_containing([&] { (void)ttml::metal::softmax_backward(y, padded, 3); }, "upstream_grad padded shape");
    expect_error_containing(
        [&] { (void)ttml::metal::softmax_backward(transposed, inputs.grad, 3); }, "softmax_output tiles must be 32x32");
    const auto bfp4 = ttnn::typecast(y, ttnn::DataType::BFLOAT4_B);
    expect_error_containing(
        [&] { (void)ttml::metal::softmax_backward(bfp4, bfp4, 3); }, "supports BFLOAT16, FLOAT32 and BFLOAT8_B");
}

constexpr std::array<DTypeParam, 2> kDTypeParams = {{
    {"bf16", ttnn::DataType::BFLOAT16},
    {"fp32", ttnn::DataType::FLOAT32},
}};

INSTANTIATE_TEST_SUITE_P(
    SoftmaxBackward,
    SoftmaxBackwardOpTypedTest,
    ::testing::ValuesIn(kDTypeParams),
    [](const ::testing::TestParamInfo<SoftmaxBackwardOpTypedTest::ParamType>& info) { return info.param.name; });
