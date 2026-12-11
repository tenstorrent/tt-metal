// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "resnet50_cpp.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

// The Stable op set.
#include "ttnn/operations/conv/conv2d/conv2d.hpp"
#include "ttnn/operations/core/to_layout/to_layout_op.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/data_movement/fold/fold.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/untilize_with_unpadding/untilize_with_unpadding.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/pool/generic/generic_pools.hpp"

// The Quasar op set.
#include "ttnn/operations/experimental/quasar/binary/binary.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/conv2d.hpp"
#include "ttnn/operations/experimental/quasar/fold/fold.hpp"
#include "ttnn/operations/experimental/quasar/matmul/matmul.hpp"
#include "ttnn/operations/experimental/quasar/pool_generic/generic_pools.hpp"
#include "ttnn/operations/experimental/quasar/reallocate/reallocate.hpp"
#include "ttnn/operations/experimental/quasar/reshape_view/reshape.hpp"
#include "ttnn/operations/experimental/quasar/tilize/tilize.hpp"
#include "ttnn/operations/experimental/quasar/to_device/to_device.hpp"
#include "ttnn/operations/experimental/quasar/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/experimental/quasar/untilize_with_unpadding/untilize_with_unpadding.hpp"

namespace command_list_ladder::resnet50 {

namespace {

namespace qsr = ttnn::operations::experimental::quasar;

using tt::tt_metal::MathFidelity;
using ttnn::Conv2dConfig;
using ttnn::CoreCoord;
using ttnn::CoreRange;
using ttnn::CoreRangeSet;
using ttnn::DataType;
using ttnn::DeviceComputeKernelConfig;
using ttnn::Layout;
using ttnn::MemoryConfig;
using ttnn::MeshDevice;
using ttnn::Shape;
using ttnn::Tensor;
using ttnn::TensorMemoryLayout;
using ttnn::operations::unary::EltwiseUnaryWithParam;
using ttnn::operations::unary::UnaryOpType;
using ttnn::operations::unary::UnaryWithParam;

// The result alternative of conv2d(..., return_output_dim = true, return_weights_and_bias = true). It is the same
// type in both op sets.
using ConvFullResult = std::tuple<Tensor, std::tuple<uint32_t, uint32_t>, std::tuple<Tensor, std::optional<Tensor>>>;

// The fully connected layer's program config, the same numbers in both Python models on an 8x8 grid: stable
// ResnetLinear, and quasar fit_fc_grid(n_tiles=32, k_tiles=64), which picks (8, 4), per_core_N 1, in0_block_w 2.
// out_block_h/w and num_global_cb_receivers take the defaults of the Python constructor.
template <typename Config>
Config fc_program_config() {
    return Config{
        .compute_with_storage_grid_size = CoreCoord(8, 4),
        .in0_block_w = 2,
        .out_subblock_h = 1,
        .out_subblock_w = 1,
        .out_block_h = 1,
        .out_block_w = 1,
        .per_core_M = 1,
        .per_core_N = 1,
        .fuse_batch = true,
        .fused_activation = std::nullopt,
        .mcast_in0 = true,
        .gather_in0 = false,
        .hop_cores = CoreRangeSet(),
        .num_global_cb_receivers = 1,
        .untilize_out = false};
}

// ---------------------------------------------------------------------------------------------------------------
// The two op sets. Each names the ops its Python model calls; the forward pass below is written against these names.
// ---------------------------------------------------------------------------------------------------------------

struct StableOps {
    static constexpr OpSet kOpSet = OpSet::Stable;
    // ttnn_resnet/tests/test_resnet50_performant.py: (16, bfloat8_b, bfloat8_b, LoFi).
    static constexpr DataType kActivationsDtype = DataType::BFLOAT8_B;
    static constexpr DataType kWeightsDtype = DataType::BFLOAT8_B;
    static constexpr MathFidelity kMathFidelity = MathFidelity::LoFi;

    static Tensor fold(
        const Tensor& input,
        const std::array<uint32_t, 6>& padding,
        const CoreRangeSet& grid,
        const MemoryConfig& memory_config) {
        return ttnn::fold(input, 2, 2, /*use_transpose_as_fold=*/true, std::nullopt, padding, grid, memory_config);
    }
    static Tensor reshape(const Tensor& input, const Shape& shape) { return ttnn::reshape(input, shape); }
    static ConvFullResult conv2d(
        const Tensor& input,
        const ConvParams& params,
        MeshDevice* device,
        uint32_t in_channels,
        uint32_t out_channels,
        uint32_t input_height,
        uint32_t input_width,
        std::array<uint32_t, 2> kernel_size,
        std::array<uint32_t, 2> stride,
        std::array<uint32_t, 2> padding,
        const Conv2dConfig& conv_config,
        const DeviceComputeKernelConfig& compute_config) {
        return std::get<3>(ttnn::conv2d(
            input,
            params.weight,
            device,
            in_channels,
            out_channels,
            kBatchSize,
            input_height,
            input_width,
            kernel_size,
            stride,
            padding,
            /*dilation=*/std::array<uint32_t, 2>{1, 1},
            /*groups=*/1,
            kActivationsDtype,
            params.bias,
            conv_config,
            compute_config,
            /*memory_config=*/std::nullopt,
            /*dram_slice_config=*/std::nullopt,
            /*return_output_dim=*/true,
            /*return_weights_and_bias=*/true));
    }
    static Tensor max_pool2d(const Tensor& input, uint32_t input_h, uint32_t input_w, uint32_t channels) {
        return ttnn::max_pool2d(
                   input,
                   kBatchSize,
                   input_h,
                   input_w,
                   channels,
                   std::array<uint32_t, 2>{3, 3},
                   std::array<uint32_t, 2>{2, 2},
                   std::array<uint32_t, 2>{1, 1},
                   std::array<uint32_t, 2>{1, 1})
            .at(0);
    }
    static Tensor global_avg_pool2d(
        const Tensor& input,
        uint32_t input_h,
        uint32_t input_w,
        uint32_t channels,
        const DeviceComputeKernelConfig& compute_config) {
        return ttnn::avg_pool2d(
            input,
            kBatchSize,
            input_h,
            input_w,
            channels,
            std::array<uint32_t, 2>{input_h, input_w},
            std::array<uint32_t, 2>{1, 1},
            std::array<uint32_t, 4>{0, 0, 0, 0},
            /*ceil_mode=*/false,
            /*count_include_pad=*/true,
            /*divisor_override=*/std::nullopt,
            /*memory_config=*/std::nullopt,
            /*dram_slice_config=*/std::nullopt,
            /*applied_shard_scheme=*/std::nullopt,
            compute_config,
            /*deallocate_input=*/false,
            /*reallocate_halo_output=*/true,
            DataType::BFLOAT8_B,  // hard-coded in the Python model
            Layout::TILE);
    }
    static Tensor to_memory_config(const Tensor& input, const MemoryConfig& memory_config) {
        return ttnn::to_memory_config(input, memory_config);
    }
    // ttnn.to_layout(x, ttnn.TILE_LAYOUT, dtype=...)
    static Tensor tilize(const Tensor& input) { return ttnn::to_layout(input, Layout::TILE, kActivationsDtype); }
    static Tensor add_relu_(const Tensor& lhs, const Tensor& rhs) {
        const std::array<EltwiseUnaryWithParam, 1> relu = {EltwiseUnaryWithParam(UnaryOpType::RELU)};
        return ttnn::add_(lhs, rhs, ttsl::Span<const EltwiseUnaryWithParam>(relu));
    }
    static Tensor to_device(const Tensor& host, MeshDevice* device) {
        return ttnn::to_device(host, device, std::nullopt);
    }
    static Tensor linear(
        const Tensor& input,
        const HeadParams& params,
        const MemoryConfig& memory_config,
        const DeviceComputeKernelConfig& compute_config) {
        return ttnn::linear(
            input,
            params.weight,
            params.bias,
            /*transpose_a=*/false,
            /*transpose_b=*/false,
            memory_config,
            kActivationsDtype,
            ttnn::operations::matmul::MatmulProgramConfig{
                fc_program_config<ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>()},
            /*activation=*/std::nullopt,
            compute_config);
    }
    static Tensor untilize_with_unpadding(const Tensor& input, const Shape& end, const MemoryConfig& memory_config) {
        return ttnn::untilize_with_unpadding(input, end, memory_config);
    }
};

struct QuasarOps {
    static constexpr OpSet kOpSet = OpSet::Quasar;
    // quasar/tests/test_resnet50_functional.py runs batch 16 as (bfloat16, bfloat16) with HiFi2 and with LoFi. LoFi is
    // used here because it is the fidelity of the Stable model the logits are compared with.
    static constexpr DataType kActivationsDtype = DataType::BFLOAT16;
    static constexpr DataType kWeightsDtype = DataType::BFLOAT16;
    static constexpr MathFidelity kMathFidelity = MathFidelity::LoFi;

    static Tensor fold(
        const Tensor& input,
        const std::array<uint32_t, 6>& padding,
        const CoreRangeSet& grid,
        const MemoryConfig& memory_config) {
        return qsr::fold(input, 2, 2, /*use_transpose_as_fold=*/true, std::nullopt, padding, grid, memory_config);
    }
    static Tensor reshape(const Tensor& input, const Shape& shape) { return qsr::reshape(input, shape); }
    static ConvFullResult conv2d(
        const Tensor& input,
        const ConvParams& params,
        MeshDevice* device,
        uint32_t in_channels,
        uint32_t out_channels,
        uint32_t input_height,
        uint32_t input_width,
        std::array<uint32_t, 2> kernel_size,
        std::array<uint32_t, 2> stride,
        std::array<uint32_t, 2> padding,
        const Conv2dConfig& conv_config,
        const DeviceComputeKernelConfig& compute_config) {
        return std::get<3>(qsr::conv2d(
            input,
            params.weight,
            device,
            in_channels,
            out_channels,
            kBatchSize,
            input_height,
            input_width,
            kernel_size,
            stride,
            padding,
            /*dilation=*/std::array<uint32_t, 2>{1, 1},
            /*groups=*/1,
            kActivationsDtype,
            params.bias,
            conv_config,
            compute_config,
            /*memory_config=*/std::nullopt,
            /*dram_slice_config=*/std::nullopt,
            /*return_output_dim=*/true,
            /*return_weights_and_bias=*/true));
    }
    static Tensor max_pool2d(const Tensor& input, uint32_t input_h, uint32_t input_w, uint32_t channels) {
        return ttnn::operations::pool::quasar::max_pool2d(
                   input,
                   kBatchSize,
                   input_h,
                   input_w,
                   channels,
                   std::array<uint32_t, 2>{3, 3},
                   std::array<uint32_t, 2>{2, 2},
                   std::array<uint32_t, 2>{1, 1},
                   std::array<uint32_t, 2>{1, 1})
            .at(0);
    }
    static Tensor global_avg_pool2d(
        const Tensor& input,
        uint32_t input_h,
        uint32_t input_w,
        uint32_t channels,
        const DeviceComputeKernelConfig& compute_config) {
        return ttnn::operations::pool::quasar::avg_pool2d(
            input,
            kBatchSize,
            input_h,
            input_w,
            channels,
            std::array<uint32_t, 2>{input_h, input_w},
            std::array<uint32_t, 2>{1, 1},
            std::array<uint32_t, 4>{0, 0, 0, 0},
            /*ceil_mode=*/false,
            /*count_include_pad=*/true,
            /*divisor_override=*/std::nullopt,
            /*memory_config=*/std::nullopt,
            /*dram_slice_config=*/std::nullopt,
            /*applied_shard_scheme=*/std::nullopt,
            compute_config,
            /*deallocate_input=*/false,
            /*reallocate_halo_output=*/true,
            DataType::BFLOAT16,  // hard-coded in the Python model
            Layout::TILE);
    }
    static Tensor to_memory_config(const Tensor& input, const MemoryConfig& memory_config) {
        return qsr::to_memory_config(input, memory_config);
    }
    // ttnn.experimental.quasar.tilize(x, dtype=...)
    static Tensor tilize(const Tensor& input) { return qsr::tilize(input, std::nullopt, kActivationsDtype); }
    // Requires `input` to be the only handle of its tensor.
    static Tensor reallocate(const Tensor& input) { return qsr::reallocate(input); }
    static Tensor add_relu_(const Tensor& lhs, const Tensor& rhs) {
        const std::array<EltwiseUnaryWithParam, 1> relu = {EltwiseUnaryWithParam(UnaryOpType::RELU)};
        return qsr::binary::add_(lhs, rhs, ttsl::Span<const EltwiseUnaryWithParam>(relu));
    }
    static Tensor to_device(const Tensor& host, MeshDevice* device) {
        return qsr::to_device(host, device, std::nullopt);
    }
    static Tensor linear(
        const Tensor& input,
        const HeadParams& params,
        const MemoryConfig& memory_config,
        const DeviceComputeKernelConfig& compute_config) {
        return qsr::matmul::linear(
            input,
            params.weight,
            params.bias,
            /*transpose_a=*/false,
            /*transpose_b=*/false,
            memory_config,
            kActivationsDtype,
            qsr::matmul::MatmulProgramConfig{
                fc_program_config<qsr::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>()},
            /*activation=*/std::nullopt,
            compute_config);
    }
    static Tensor untilize_with_unpadding(const Tensor& input, const Shape& end, const MemoryConfig& memory_config) {
        return qsr::untilize_with_unpadding(input, end, memory_config);
    }
};

// ---------------------------------------------------------------------------------------------------------------
// Shapes and memory configs
// ---------------------------------------------------------------------------------------------------------------

constexpr uint32_t kTile = 32;

// The stem: the folded image is 115x115 over 16 channels, and the first convolution makes 64.
constexpr uint32_t kFoldedHw = 115;       // (224 + 2 * 3) / 2
constexpr uint32_t kFoldedChannels = 16;  // 3 channels padded to 4, times 2 * 2
constexpr uint32_t kStemChannels = 64;

constexpr uint32_t round_up(uint32_t value, uint32_t multiple) { return (value + multiple - 1) / multiple * multiple; }
constexpr uint32_t div_up(uint32_t value, uint32_t divisor) { return (value + divisor - 1) / divisor; }

CoreRangeSet rect_grid(uint32_t x, uint32_t y) {
    return CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(x - 1, y - 1)));
}

MemoryConfig l1_sharded(TensorMemoryLayout layout, const CoreRangeSet& grid, std::array<uint32_t, 2> shard_shape) {
    return MemoryConfig(
        layout,
        tt::tt_metal::BufferType::L1,
        tt::tt_metal::ShardSpec(grid, shard_shape, tt::tt_metal::ShardOrientation::ROW_MAJOR));
}

// The rows of a [.., H, W] activation: the product of every dimension but the last.
uint32_t rows_of(const Tensor& tensor) {
    const Shape& shape = tensor.logical_shape();
    return static_cast<uint32_t>(shape.volume() / shape[-1]);
}

// ttnn.create_sharded_memory_config(x.shape, ttnn.CoreGrid(x=grid_x, y=grid_y), ttnn.ShardStrategy.BLOCK)
MemoryConfig block_sharded_over(const Tensor& tensor, uint32_t grid_x, uint32_t grid_y) {
    const uint32_t rows = rows_of(tensor);
    const uint32_t width = tensor.logical_shape()[-1];
    TT_FATAL(rows % grid_y == 0 && width % grid_x == 0, "Invalid sharding core_grid");
    return l1_sharded(TensorMemoryLayout::BLOCK_SHARDED, rect_grid(grid_x, grid_y), {rows / grid_y, width / grid_x});
}

// ttnn.create_sharded_memory_config_([nearest_32(x.shape[2]), x.shape[3] // (grid_x * grid_y)],
//     ttnn.CoreGrid(x=grid_x, y=grid_y), WIDTH_SHARDED, ROW_MAJOR, tile_layout=True,
//     use_height_and_width_as_shard_shape=True)
MemoryConfig width_sharded_over(const Tensor& tensor, uint32_t grid_x, uint32_t grid_y) {
    const Shape& shape = tensor.logical_shape();
    return l1_sharded(
        TensorMemoryLayout::WIDTH_SHARDED,
        rect_grid(grid_x, grid_y),
        {round_up(shape[2], kTile), shape[3] / (grid_x * grid_y)});
}

// The memory config in front of layer1_module1 on Wormhole:
// ttnn.create_sharded_memory_config_(x.shape, ttnn.CoreGrid(x=8, y=7), HEIGHT_SHARDED, ROW_MAJOR, tile_layout=True)
// That function reads the shape as [*batch, height, width] and pads each batch's height to a whole tile.
MemoryConfig stage1_input_memory_config(const Shape& shape) {
    constexpr uint32_t kCores = 8 * 7;
    const uint32_t height = shape[-2];
    const uint32_t width = shape[-1];
    const uint32_t batch = static_cast<uint32_t>(shape.volume() / (uint64_t{height} * width));
    return l1_sharded(
        TensorMemoryLayout::HEIGHT_SHARDED,
        rect_grid(8, 7),
        {round_up(batch * round_up(height, kTile), kCores * kTile) / kCores, width});
}

tt::tt_metal::TensorSpec spec_of(
    const Shape& shape, DataType dtype, Layout layout, const MemoryConfig& memory_config = MemoryConfig{}) {
    return tt::tt_metal::TensorSpec(
        shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory_config));
}

// The model as the Python files write it supports more parts than this port does. Everything below assumes the 8x8
// worker grid of a Wormhole n150; the Quasar tests skip the 8x7 grid of an n300
// (quasar/tests/test_resnet50_functional.py:21).
void require_n150(MeshDevice& device) {
    const CoreCoord grid = device.compute_with_storage_grid_size();
    TT_FATAL(
        device.arch() == tt::ARCH::WORMHOLE_B0 && grid.x == 8 && grid.y == 8,
        "The ResNet50 port supports a Wormhole device with an 8x8 worker grid only, got a {}x{} grid",
        grid.x,
        grid.y);
}

// ---------------------------------------------------------------------------------------------------------------
// The per-module arguments of the Python run() for Wormhole
// ---------------------------------------------------------------------------------------------------------------

struct BlockSpec {
    uint32_t in_channels;
    uint32_t planes;
    uint32_t stride;
    uint32_t input_hw;
    bool downsample;
    bool height_sharding;
    uint32_t conv2_act_block_h_override;
};

template <typename Ops>
BlockSpec block_spec(BlockId block) {
    TT_FATAL(block.stage >= 1 && block.stage <= 4, "No layer{}", block.stage);
    TT_FATAL(
        block.number >= 1 && block.number <= kBlocksPerStage[block.stage - 1],
        "No layer{}_module{}",
        block.stage,
        block.number);
    constexpr std::array<uint32_t, 4> kStageInputHw = {56, 56, 28, 14};
    const uint32_t planes = 64u << (block.stage - 1);
    const uint32_t stage_stride = block.stage == 1 ? 1 : 2;
    const bool first = block.number == 1;

    BlockSpec spec{};
    spec.planes = planes;
    spec.downsample = first;
    spec.stride = first ? stage_stride : 1;
    spec.input_hw = first ? kStageInputHw[block.stage - 1] : kStageInputHw[block.stage - 1] / stage_stride;
    spec.in_channels = !first ? planes * 4 : (block.stage == 1 ? 64 : planes * 2);

    if constexpr (Ops::kOpSet == OpSet::Stable) {
        // height_sharding is passed to module 1 only, and is False from layer 3 on; the other modules take the
        // default, None, which selects BLOCK_SHARDED.
        spec.height_sharding = first && block.stage <= 2;
        // is_wormhole_b0(): layer1_module2 and layer1_module3 override conv2's act_block_h.
        spec.conv2_act_block_h_override = (block.stage == 1 && !first) ? 14 * 32 : 0;
    } else {
        // Every module of layers 1 and 2 is height sharded; layers 3 and 4 are not on Wormhole
        // (height_shard = is_blackhole() or is_quasar(), then is_quasar()).
        spec.height_sharding = block.stage <= 2;
        spec.conv2_act_block_h_override = 32;
    }
    return spec;
}

// reshard_if_not_optimal is is_blackhole() (or is_quasar()) or False for every module: False on Wormhole.
constexpr bool kReshardIfNotOptimal = false;

// ---------------------------------------------------------------------------------------------------------------
// The forward pass, written once
// ---------------------------------------------------------------------------------------------------------------

template <typename Ops>
struct Net {
    MeshDevice& device;

    DeviceComputeKernelConfig conv_compute_config() const {
        // ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=..., packer_l1_acc=True)
        return ttnn::init_device_compute_kernel_config(
            device.arch(), std::nullopt, Ops::kMathFidelity, true, false, /*packer_l1_acc=*/true);
    }

    static Conv2dConfig base_conv_config(TensorMemoryLayout shard_layout) {
        Conv2dConfig config;
        config.weights_dtype = Ops::kWeightsDtype;
        config.shard_layout = shard_layout;
        config.reshard_if_not_optimal = kReshardIfNotOptimal;
        return config;
    }

    // Runs one convolution and keeps the weights it returns: the prepared device tensors when `params` came in as host
    // tensors, and `params` unchanged otherwise. This is what the Python models do with return_weights_and_bias.
    Tensor conv(
        const Tensor& input,
        ConvParams& params,
        uint32_t in_channels,
        uint32_t out_channels,
        uint32_t input_hw,
        uint32_t kernel,
        uint32_t stride,
        uint32_t padding,
        const Conv2dConfig& config) const {
        ConvFullResult result = Ops::conv2d(
            input,
            params,
            &device,
            in_channels,
            out_channels,
            input_hw,
            input_hw,
            {kernel, kernel},
            {stride, stride},
            {padding, padding},
            config,
            conv_compute_config());
        const std::tuple<uint32_t, uint32_t>& output_dim = std::get<1>(result);
        const uint32_t expected_hw = (input_hw + 2 * padding - kernel) / stride + 1;
        TT_FATAL(
            std::get<0>(output_dim) == expected_hw && std::get<1>(output_dim) == expected_hw,
            "conv2d returned {}x{}, expected {}x{}",
            std::get<0>(output_dim),
            std::get<1>(output_dim),
            expected_hw,
            expected_hw);
        std::tuple<Tensor, std::optional<Tensor>>& weights_and_bias = std::get<2>(result);
        TT_FATAL(std::get<1>(weights_and_bias).has_value(), "conv2d returned no bias");
        params.weight = std::get<0>(weights_and_bias);
        params.bias = *std::get<1>(weights_and_bias);
        // Moved out, so that the caller holds the output's only handle.
        return std::move(std::get<0>(result));
    }

    // resnet50.__init__ (the fold setup) and the fold at the head of resnet50.run. Frees `image`.
    Tensor fold(Tensor image) const {
        const CoreCoord grid = device.compute_with_storage_grid_size();

        // batch_size == 16: an 8x8 fold grid. (The Quasar model also clamps it to the device grid: a no-op here.)
        const CoreRangeSet fold_grid = rect_grid(8, 8);
        // override_fold_mem_config: height sharded over the whole device grid.
        const MemoryConfig fold_memory_config = l1_sharded(
            TensorMemoryLayout::HEIGHT_SHARDED,
            rect_grid(grid.x, grid.y),
            {div_up(kFoldedHw * kFoldedHw * kBatchSize, grid.x * grid.y), kFoldedChannels});

        Tensor folded = Ops::fold(image, {3, 3, 3, 3, 0, 1}, fold_grid, fold_memory_config);
        const Shape folded_shape = folded.logical_shape();
        folded =
            Ops::reshape(folded, Shape({1, 1, folded_shape[0] * folded_shape[1] * folded_shape[2], folded_shape[3]}));
        ttnn::deallocate(image);
        return folded;
    }

    // resnet50.__init__ (the first-convolution setup) and the first convolution of resnet50.run: 4x4, stride 1, over
    // the folded image. Frees `folded`.
    Tensor stem_conv(ConvParams& params, const Tensor& folded) const {
        Conv2dConfig config = base_conv_config(TensorMemoryLayout::HEIGHT_SHARDED);
        config.activation = UnaryWithParam(UnaryOpType::RELU);
        config.deallocate_activation = true;  // dealloc_input
        // is_wormhole_b0() with at most 8 devices (issue #13145 lowers it to 64 on a Galaxy only).
        config.act_block_h_override = 49 * 32;
        if constexpr (Ops::kOpSet == OpSet::Stable) {
            config.enable_act_double_buffer = true;
            config.enable_activation_reuse = true;  // not is_wormhole_b0() or device.get_num_devices() <= 8
        } else {
            config.reallocate_halo_output = true;
        }
        return conv(folded, params, kFoldedChannels, kStemChannels, kFoldedHw, 4, 1, 0, config);
    }

    // The max pool behind the first convolution. Leaves its input allocated.
    static Tensor max_pool(const Tensor& x) { return Ops::max_pool2d(x, 112, 112, kStemChannels); }

    // The head of resnet50.run.
    Tensor stem(ConvParams& params, Tensor image) const {
        const Tensor folded = fold(std::move(image));
        Tensor x = stem_conv(params, folded);

        x = max_pool(x);

        // is_wormhole_b0(): reshard onto 8x7 nodes and tilize.
        x = Ops::to_memory_config(x, stage1_input_memory_config(x.logical_shape()));
        x = Ops::tilize(x);
        return x;
    }

    // resnet50Bottleneck.run_downsample_if_req, for a module that has a downsample convolution.
    Tensor downsample(ConvParams& params, Tensor& x, const BlockSpec& spec) const {
        const bool quasar = Ops::kOpSet == OpSet::Quasar;
        // "height_sharding and input_height != 28" in both models on Wormhole.
        Conv2dConfig config = base_conv_config(
            spec.height_sharding && spec.input_hw != 28 ? TensorMemoryLayout::HEIGHT_SHARDED
                                                        : TensorMemoryLayout::BLOCK_SHARDED);
        config.deallocate_activation = true;
        if (quasar) {
            config.reallocate_halo_output = true;
            config.act_block_h_override = 32;
        } else {
            config.reallocate_halo_output = false;
            config.enable_act_double_buffer = true;
            config.enable_weights_double_buffer = spec.input_hw < 56;
            config.full_inner_dim = true;
            config.enable_activation_reuse = spec.height_sharding && spec.stride == 1;
        }
        Tensor ds_out = conv(x, params, spec.in_channels, spec.planes * 4, spec.input_hw, 1, spec.stride, 0, config);
        if constexpr (Ops::kOpSet == OpSet::Quasar) {
            // Free the residual input and defragment the downsample output.
            ttnn::deallocate(x);
            ds_out = Ops::reallocate(ds_out);
        }
        return ds_out;
    }

    static TensorMemoryLayout shard_layout_of(const BlockSpec& spec) {
        return spec.height_sharding ? TensorMemoryLayout::HEIGHT_SHARDED : TensorMemoryLayout::BLOCK_SHARDED;
    }

    // The three convolutions of resnet50Bottleneck.__call__. conv1 leaves its input allocated; conv2 and conv3 free
    // theirs.
    Tensor conv1(const BlockSpec& spec, ConvParams& params, const Tensor& x) const {
        Conv2dConfig config = base_conv_config(shard_layout_of(spec));
        config.activation = UnaryWithParam(UnaryOpType::RELU);
        return conv(x, params, spec.in_channels, spec.planes, spec.input_hw, 1, 1, 0, config);
    }

    Tensor conv2(const BlockSpec& spec, ConvParams& params, const Tensor& out) const {
        Conv2dConfig config = base_conv_config(shard_layout_of(spec));
        config.activation = UnaryWithParam(UnaryOpType::RELU);
        config.deallocate_activation = true;
        config.reallocate_halo_output = false;
        config.act_block_h_override = spec.conv2_act_block_h_override;
        if constexpr (Ops::kOpSet == OpSet::Stable) {
            config.enable_act_double_buffer = true;
            config.enable_weights_double_buffer = true;
            config.full_inner_dim = true;
            config.enable_activation_reuse = spec.height_sharding && spec.stride == 1;
        }
        return conv(out, params, spec.planes, spec.planes, spec.input_hw, 3, spec.stride, 1, config);
    }

    Tensor conv3(const BlockSpec& spec, ConvParams& params, const Tensor& out) const {
        Conv2dConfig config = base_conv_config(shard_layout_of(spec));
        config.deallocate_activation = true;
        return conv(out, params, spec.planes, spec.planes * 4, spec.input_hw / spec.stride, 1, 1, 0, config);
    }

    // The residual add and ReLU that end a module, in place in `out`. Frees `ds_out`.
    static Tensor add_relu(Tensor out, Tensor ds_out) {
        out = Ops::add_relu_(out, ds_out);
        ttnn::deallocate(ds_out);
        return out;
    }

    // One convolution of a module, alone.
    Tensor block_conv(BlockId block, BlockConv which, ConvParams& params, Tensor& input) const {
        const BlockSpec spec = block_spec<Ops>(block);
        switch (which) {
            case BlockConv::Conv1: return conv1(spec, params, input);
            case BlockConv::Conv2: return conv2(spec, params, input);
            case BlockConv::Conv3: return conv3(spec, params, input);
            case BlockConv::Downsample: break;
        }
        TT_FATAL(spec.downsample, "layer{}_module{} has no downsample convolution", block.stage, block.number);
        return downsample(params, input, spec);
    }

    // resnet50Bottleneck.__call__
    Tensor bottleneck(BlockId block, BottleneckParams& params, Tensor x) const {
        const BlockSpec spec = block_spec<Ops>(block);
        TT_FATAL(params.downsample.has_value() == spec.downsample, "Wrong params for this module");

        // The residual: the downsample convolution's output, or x itself. Moving x into it keeps one handle.
        const auto residual = [&](Tensor& input) {
            return spec.downsample ? downsample(*params.downsample, input, spec) : std::move(input);
        };

        Tensor out = conv1(spec, params.conv1, x);

        // The Quasar model runs the downsample before conv2, so that the residual input is freed first, in every
        // module but layer1_module1.
        const bool downsample_before_conv2 =
            Ops::kOpSet == OpSet::Quasar && !(spec.input_hw == 56 && spec.in_channels == 64);
        std::optional<Tensor> ds_out;
        if constexpr (Ops::kOpSet == OpSet::Quasar) {
            if (downsample_before_conv2) {
                if (spec.input_hw == 56 && spec.in_channels == 256) {
                    // Relocate the pinned residual out of the way of conv2's buffers.
                    x = Ops::reallocate(x);
                }
                ds_out = residual(x);
            }
        }

        out = conv2(spec, params.conv2, out);
        out = conv3(spec, params.conv3, out);

        if (!downsample_before_conv2) {
            ds_out = residual(x);
        }

        if (ds_out->memory_config() != out.memory_config()) {
            ds_out = Ops::to_memory_config(*ds_out, out.memory_config());
        }
        return add_relu(std::move(out), std::move(*ds_out));
    }

    // The modules of one layer, behind the reshard resnet50.run puts in front of layers 3 and 4 on Wormhole.
    Tensor stage(uint32_t number, std::vector<BottleneckParams>& params, Tensor x) const {
        TT_FATAL(number >= 1 && number <= 4, "No layer{}", number);
        TT_FATAL(params.size() == kBlocksPerStage[number - 1], "Wrong number of modules for layer{}", number);
        if (number == 3) {
            x = Ops::to_memory_config(x, block_sharded_over(x, 8, 8));
        } else if (number == 4) {
            x = Ops::to_memory_config(x, block_sharded_over(x, 8, 7));
        }
        for (uint32_t m = 1; m <= params.size(); ++m) {
            x = bottleneck(BlockId{number, m}, params[m - 1], std::move(x));
        }
        return x;
    }

    // ResnetLinear: the fully connected layer.
    Tensor fc(const HeadParams& params, const Tensor& x) const {
        return Ops::linear(
            x,
            params,
            ttnn::L1_WIDTH_SHARDED_MEMORY_CONFIG,
            // math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True
            ttnn::init_device_compute_kernel_config(
                device.arch(), std::nullopt, Ops::kMathFidelity, true, false, true));
    }

    // The tail of resnet50.run, up to and including the global average pool.
    Tensor head_pool(Tensor x) const {
        constexpr uint32_t kFinalHw = 7;
        x = Ops::to_memory_config(x, width_sharded_over(x, 8, 8));

        x = Ops::global_avg_pool2d(
            x,
            kFinalHw,
            kFinalHw,
            x.logical_shape()[3],
            // ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.LoFi)
            ttnn::init_device_compute_kernel_config(device.arch(), std::nullopt, MathFidelity::LoFi));
        return x;
    }

    // The tail of resnet50.run behind the global average pool.
    Tensor head_classifier(const HeadParams& params, Tensor x) const {
        x = Ops::to_memory_config(x, width_sharded_over(x, 8, 4));

        x = fc(params, x);

        const Shape fc_shape = x.logical_shape();
        x = Ops::untilize_with_unpadding(
            x,
            Shape({fc_shape[0] - 1, fc_shape[1] - 1, fc_shape[2] - 1, kNumClasses - 1}),
            ttnn::L1_MEMORY_CONFIG);  // final_output_mem_config
        const Shape unpadded_shape = x.logical_shape();
        x = Ops::reshape(x, Shape({kBatchSize, unpadded_shape[1], unpadded_shape[2] / kBatchSize, unpadded_shape[3]}));
        return x;
    }

    Tensor head(const HeadParams& params, Tensor x) const {
        x = head_pool(std::move(x));
        return head_classifier(params, std::move(x));
    }

    // resnet50.run up to the head: the stem and the four layers.
    Tensor body(Params& params, Tensor image) const {
        Tensor x = stem(params.stem, std::move(image));
        for (uint32_t s = 1; s <= 4; ++s) {
            x = stage(s, params.stages[s - 1], std::move(x));
        }
        return x;
    }

    Tensor forward(Params& params, Tensor image) const { return head(params.head, body(params, std::move(image))); }

    HeadParams upload_head(const HeadParams& host) const {
        return HeadParams{.weight = Ops::to_device(host.weight, &device), .bias = Ops::to_device(host.bias, &device)};
    }

    static DataType activations_dtype() { return Ops::kActivationsDtype; }
};

// Calls fn with the Net of the op set. fn is a generic lambda that returns the same type for both.
template <typename Fn>
auto with_net(OpSet ops, MeshDevice& device, Fn&& fn) {
    require_n150(device);
    return ops == OpSet::Stable ? fn(Net<StableOps>{device}) : fn(Net<QuasarOps>{device});
}

// ---------------------------------------------------------------------------------------------------------------
// Prepared-ness
// ---------------------------------------------------------------------------------------------------------------

void require_prepared(const ConvParams& params) {
    TT_FATAL(
        ttnn::is_device_tensor(params.weight) && ttnn::is_device_tensor(params.bias),
        "The forward pass takes prepared (device) weights: call prepare_*() first");
}
void require_prepared(const BottleneckParams& params) {
    require_prepared(params.conv1);
    require_prepared(params.conv2);
    require_prepared(params.conv3);
    if (params.downsample) {
        require_prepared(*params.downsample);
    }
}
void require_prepared(const std::vector<BottleneckParams>& params) {
    for (const auto& block : params) {
        require_prepared(block);
    }
}
void require_prepared(const HeadParams& params) {
    TT_FATAL(
        ttnn::is_device_tensor(params.weight) && ttnn::is_device_tensor(params.bias),
        "The forward pass takes prepared (device) weights: call prepare_head() first");
}

// ---------------------------------------------------------------------------------------------------------------
// Host data
// ---------------------------------------------------------------------------------------------------------------

std::vector<float> normal_values(std::mt19937& rng, size_t count, float stddev) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> values(count);
    for (float& value : values) {
        value = dist(rng);
    }
    return values;
}

std::vector<float> uniform_values(std::mt19937& rng, size_t count, float low, float high) {
    std::uniform_real_distribution<float> dist(low, high);
    std::vector<float> values(count);
    for (float& value : values) {
        value = dist(rng);
    }
    return values;
}

// A convolution as the custom preprocessors hold it after fold_batch_norm2d_into_conv2d: weight [out, in, k, k] and
// bias [1, 1, 1, out], float32 row-major on the host. The weight is drawn as torchvision initialises it
// (kaiming_normal_, fan_out, relu). The bias is small and non-zero: torchvision's untrained batch norm folds to a zero
// bias, which would hide a bias that is not applied.
ConvParams random_conv(std::mt19937& rng, uint32_t out_channels, uint32_t in_channels, uint32_t kernel) {
    const float stddev = std::sqrt(2.0f / static_cast<float>(out_channels * kernel * kernel));
    const size_t count = size_t{out_channels} * in_channels * kernel * kernel;
    return ConvParams{
        .weight = Tensor::from_vector(
            normal_values(rng, count, stddev),
            spec_of(Shape({out_channels, in_channels, kernel, kernel}), DataType::FLOAT32, Layout::ROW_MAJOR)),
        .bias = Tensor::from_vector(
            uniform_values(rng, out_channels, -0.1f, 0.1f),
            spec_of(Shape({1, 1, 1, out_channels}), DataType::FLOAT32, Layout::ROW_MAJOR))};
}

// The first convolution: a 7x7 stride-2 kernel over 3 channels, folded for unity stride as
// pad_and_fold_conv_filters_for_unity_stride(weight, 2, 2) does: channels padded to 4, the kernel padded to 8x8, then
// each 2x2 patch moved into the channel dimension, giving [64, 16, 4, 4].
ConvParams random_stem_conv(std::mt19937& rng) {
    constexpr uint32_t kOut = 64;
    constexpr uint32_t kIn = 3;
    constexpr uint32_t kKernel = 7;
    constexpr uint32_t kPaddedIn = 4;
    constexpr uint32_t kFoldedKernel = 4;
    const float stddev = std::sqrt(2.0f / static_cast<float>(kOut * kKernel * kKernel));
    const std::vector<float> original = normal_values(rng, size_t{kOut} * kIn * kKernel * kKernel, stddev);

    std::vector<float> folded(size_t{kOut} * kPaddedIn * 4 * kFoldedKernel * kFoldedKernel, 0.0f);
    for (uint32_t o = 0; o < kOut; ++o) {
        for (uint32_t c = 0; c < kIn; ++c) {
            for (uint32_t h = 0; h < kKernel; ++h) {
                for (uint32_t w = 0; w < kKernel; ++w) {
                    const uint32_t patch = (h % 2) * 2 + (w % 2);
                    const uint32_t folded_channel = patch * kPaddedIn + c;
                    const size_t from = ((size_t{o} * kIn + c) * kKernel + h) * kKernel + w;
                    const size_t to =
                        ((size_t{o} * kPaddedIn * 4 + folded_channel) * kFoldedKernel + h / 2) * kFoldedKernel + w / 2;
                    folded[to] = original[from];
                }
            }
        }
    }
    return ConvParams{
        .weight = Tensor::from_vector(
            std::move(folded),
            spec_of(Shape({kOut, kPaddedIn * 4, kFoldedKernel, kFoldedKernel}), DataType::FLOAT32, Layout::ROW_MAJOR)),
        .bias = Tensor::from_vector(
            uniform_values(rng, kOut, -0.1f, 0.1f),
            spec_of(Shape({1, 1, 1, kOut}), DataType::FLOAT32, Layout::ROW_MAJOR))};
}

// A random post-ReLU activation [1, 1, rows, channels], tiled, uploaded with memory_config.
Tensor random_activation(
    MeshDevice& device,
    uint32_t seed,
    uint32_t rows,
    uint32_t channels,
    DataType dtype,
    const MemoryConfig& memory_config) {
    std::mt19937 rng(seed);
    return Tensor::from_vector(
               uniform_values(rng, size_t{rows} * channels, 0.0f, 1.0f),
               spec_of(Shape({1, 1, rows, channels}), dtype, Layout::TILE))
        .to_device(&device, memory_config);
}

}  // namespace

std::string_view to_string(OpSet ops) { return ops == OpSet::Stable ? "Stable" : "Quasar"; }

Params random_host_params(uint32_t seed) {
    std::mt19937 rng(seed);
    Params params;
    params.stem = random_stem_conv(rng);
    for (uint32_t s = 1; s <= 4; ++s) {
        for (uint32_t m = 1; m <= kBlocksPerStage[s - 1]; ++m) {
            // The channel counts do not depend on the op set.
            const BlockSpec spec = block_spec<StableOps>(BlockId{s, m});
            BottleneckParams block;
            block.conv1 = random_conv(rng, spec.planes, spec.in_channels, 1);
            block.conv2 = random_conv(rng, spec.planes, spec.planes, 3);
            block.conv3 = random_conv(rng, spec.planes * 4, spec.planes, 1);
            if (spec.downsample) {
                block.downsample = random_conv(rng, spec.planes * 4, spec.in_channels, 1);
            }
            params.stages[s - 1].push_back(std::move(block));
        }
    }
    // The fully connected layer as ttnn.model_preprocessing holds it: the weight transposed to [in, out], both
    // bfloat16 and tiled; ResnetLinear then reshapes them to rank 4. Drawn as torch.nn.Linear initialises them.
    constexpr uint32_t kFeatures = 2048;
    const float bound = 1.0f / std::sqrt(static_cast<float>(kFeatures));
    params.head.weight = Tensor::from_vector(
        uniform_values(rng, size_t{kFeatures} * kNumClasses, -bound, bound),
        spec_of(Shape({1, 1, kFeatures, kNumClasses}), DataType::BFLOAT16, Layout::TILE));
    params.head.bias = Tensor::from_vector(
        uniform_values(rng, kNumClasses, -bound, bound),
        spec_of(Shape({1, 1, 1, kNumClasses}), DataType::BFLOAT16, Layout::TILE));
    return params;
}

Tensor random_host_image(uint32_t seed) {
    std::mt19937 rng(seed);
    return Tensor::from_vector(
        uniform_values(rng, size_t{kBatchSize} * 3 * 224 * 224, 0.0f, 1.0f),
        spec_of(Shape({kBatchSize, 3, 224, 224}), DataType::BFLOAT16, Layout::ROW_MAJOR));
}

// resnet50_test_infra.py: setup_l1_sharded_input (stable) and setup_input (quasar). Batch 16 is height sharded in L1
// over 48 nodes, 224 rows a node: the stable model takes the 6x8 rectangle, the quasar one the first 48 nodes row-wise.
Tensor upload_image(OpSet ops, MeshDevice& device, const Tensor& host_image) {
    require_n150(device);
    constexpr uint32_t kCores = 6 * 8;
    const CoreRangeSet grid = ops == OpSet::Stable ? rect_grid(6, 8)
                                                   : tt::tt_metal::num_cores_to_corerangeset(
                                                         kCores, device.compute_with_storage_grid_size(), true);
    const MemoryConfig memory_config =
        l1_sharded(TensorMemoryLayout::HEIGHT_SHARDED, grid, {div_up(kBatchSize * 3 * 224, kCores), 224});
    return host_image.to_device(&device, memory_config);
}

Tensor random_stage1_input(OpSet ops, MeshDevice& device, uint32_t seed) {
    constexpr uint32_t kRows = kBatchSize * 56 * 56;
    constexpr uint32_t kChannels = 64;
    return with_net(ops, device, [&](auto net) {
        return random_activation(
            device,
            seed,
            kRows,
            kChannels,
            net.activations_dtype(),
            stage1_input_memory_config(Shape({1, 1, kRows, kChannels})));
    });
}

Tensor random_head_input(OpSet ops, MeshDevice& device, uint32_t seed) {
    constexpr uint32_t kRows = kBatchSize * 7 * 7;
    constexpr uint32_t kChannels = 2048;
    // 7 rows of nodes hold the 800 tiled rows in shards of 128.
    const MemoryConfig memory_config = l1_sharded(
        TensorMemoryLayout::BLOCK_SHARDED, rect_grid(8, 7), {round_up(div_up(round_up(kRows, kTile), 7), kTile), 256});
    return with_net(ops, device, [&](auto net) {
        return random_activation(device, seed, kRows, kChannels, net.activations_dtype(), memory_config);
    });
}

Tensor random_fc_input(OpSet ops, MeshDevice& device, uint32_t seed) {
    constexpr uint32_t kFeatures = 2048;
    // width_sharded_over() of the pooled features on 8x4 nodes: one tile row of 64 channels a node.
    const MemoryConfig memory_config =
        l1_sharded(TensorMemoryLayout::WIDTH_SHARDED, rect_grid(8, 4), {round_up(kBatchSize, kTile), kFeatures / 32});
    return with_net(ops, device, [&](auto net) {
        return random_activation(device, seed, kBatchSize, kFeatures, net.activations_dtype(), memory_config);
    });
}

ConvParams prepare_stem(OpSet ops, MeshDevice& device, const ConvParams& host, Tensor example_input) {
    ConvParams params = host;
    with_net(ops, device, [&](auto net) {
        Tensor output = net.stem(params, std::move(example_input));
        ttnn::deallocate(output);
        return 0;
    });
    return params;
}

BottleneckParams prepare_bottleneck(
    OpSet ops, MeshDevice& device, BlockId block, const BottleneckParams& host, Tensor example_input) {
    BottleneckParams params = host;
    with_net(ops, device, [&](auto net) {
        Tensor output = net.bottleneck(block, params, std::move(example_input));
        ttnn::deallocate(output);
        return 0;
    });
    return params;
}

std::vector<BottleneckParams> prepare_stage(
    OpSet ops,
    MeshDevice& device,
    uint32_t stage_number,
    const std::vector<BottleneckParams>& host,
    Tensor example_input) {
    std::vector<BottleneckParams> params = host;
    with_net(ops, device, [&](auto net) {
        Tensor output = net.stage(stage_number, params, std::move(example_input));
        ttnn::deallocate(output);
        return 0;
    });
    return params;
}

HeadParams prepare_head(OpSet ops, MeshDevice& device, const HeadParams& host) {
    return with_net(ops, device, [&](auto net) { return net.upload_head(host); });
}

Params prepare(OpSet ops, MeshDevice& device, const Params& host, Tensor example_image) {
    Params params = host;
    params.head = prepare_head(ops, device, host.head);
    with_net(ops, device, [&](auto net) {
        Tensor output = net.forward(params, std::move(example_image));
        ttnn::deallocate(output);
        return 0;
    });
    return params;
}

Tensor stem(OpSet ops, MeshDevice& device, const ConvParams& params, Tensor image) {
    require_prepared(params);
    ConvParams local = params;
    return with_net(ops, device, [&](auto net) { return net.stem(local, std::move(image)); });
}

Tensor bottleneck(OpSet ops, MeshDevice& device, BlockId block, const BottleneckParams& params, Tensor input) {
    require_prepared(params);
    BottleneckParams local = params;
    return with_net(ops, device, [&](auto net) { return net.bottleneck(block, local, std::move(input)); });
}

Tensor stage(
    OpSet ops, MeshDevice& device, uint32_t stage_number, const std::vector<BottleneckParams>& params, Tensor input) {
    require_prepared(params);
    std::vector<BottleneckParams> local = params;
    return with_net(ops, device, [&](auto net) { return net.stage(stage_number, local, std::move(input)); });
}

Tensor stem_fold(OpSet ops, MeshDevice& device, Tensor image) {
    return with_net(ops, device, [&](auto net) { return net.fold(std::move(image)); });
}

Tensor stem_conv(OpSet ops, MeshDevice& device, const ConvParams& params, Tensor folded) {
    require_prepared(params);
    ConvParams local = params;
    return with_net(ops, device, [&](auto net) { return net.stem_conv(local, folded); });
}

Tensor stem_max_pool(OpSet ops, MeshDevice& device, Tensor conv_output) {
    return with_net(ops, device, [&](auto net) { return net.max_pool(conv_output); });
}

Tensor block_conv(
    OpSet ops, MeshDevice& device, BlockId block, BlockConv which, const ConvParams& params, Tensor input) {
    require_prepared(params);
    ConvParams local = params;
    return with_net(ops, device, [&](auto net) { return net.block_conv(block, which, local, input); });
}

Tensor add_relu(OpSet ops, MeshDevice& device, Tensor lhs, Tensor rhs) {
    return with_net(ops, device, [&](auto net) { return net.add_relu(std::move(lhs), std::move(rhs)); });
}

Tensor fc(OpSet ops, MeshDevice& device, const HeadParams& params, Tensor input) {
    require_prepared(params);
    return with_net(ops, device, [&](auto net) { return net.fc(params, input); });
}

Tensor head(OpSet ops, MeshDevice& device, const HeadParams& params, Tensor input) {
    require_prepared(params);
    return with_net(ops, device, [&](auto net) { return net.head(params, std::move(input)); });
}

Tensor head_pool(OpSet ops, MeshDevice& device, Tensor input) {
    return with_net(ops, device, [&](auto net) { return net.head_pool(std::move(input)); });
}

Tensor head_classifier(OpSet ops, MeshDevice& device, const HeadParams& params, Tensor pooled) {
    require_prepared(params);
    return with_net(ops, device, [&](auto net) { return net.head_classifier(params, std::move(pooled)); });
}

Tensor body(OpSet ops, MeshDevice& device, const Params& params, Tensor image) {
    require_prepared(params.stem);
    for (const auto& stage_params : params.stages) {
        require_prepared(stage_params);
    }
    Params local = params;
    return with_net(ops, device, [&](auto net) { return net.body(local, std::move(image)); });
}

Tensor forward(OpSet ops, MeshDevice& device, const Params& params, Tensor image) {
    require_prepared(params.stem);
    for (const auto& stage_params : params.stages) {
        require_prepared(stage_params);
    }
    require_prepared(params.head);
    Params local = params;
    return with_net(ops, device, [&](auto net) { return net.forward(local, std::move(image)); });
}

}  // namespace command_list_ladder::resnet50
