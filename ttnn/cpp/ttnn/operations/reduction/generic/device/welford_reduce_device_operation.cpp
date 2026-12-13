// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "welford_reduce_device_operation.hpp"

#include <algorithm>
#include <cstdint>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/types.hpp"
#include "ttnn/operations/reduction/generic/device/common.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"

namespace ttnn::prim {

WelfordReduceDeviceOperation::program_factory_t WelfordReduceDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& /*tensor_args*/) {
    using namespace tt::tt_metal;

    if (operation_attributes.stage == WelfordStage::WideMerge) {
        return WelfordReduceDeviceOperation::WelfordWideMergeProgramFactory{};
    }
    return WelfordReduceDeviceOperation::WelfordReduceProgramFactory{};
}

void WelfordReduceDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    TT_FATAL(
        tensor_args.storage_type() == StorageType::DEVICE,
        "Operands to Std/Var reductions need to be on device! Got storage type: {}",
        tensor_args.storage_type());
    TT_FATAL(tensor_args.is_allocated(), "Operands to Std/Var reductions need to be allocated in buffers on device!");
    TT_FATAL(
        tensor_args.device()->arch() != tt::ARCH::QUASAR,
        "Std/Var stable statistics are not supported on Quasar; the two-pass SFPU implementation currently supports "
        "Wormhole and Blackhole only.");
    TT_FATAL((tensor_args.layout() == Layout::TILE), "Inputs to Std/Var reductions must be tilized");
    const auto tile = tensor_args.tensor_spec().tile();
    TT_FATAL(
        tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH,
        "Std/Var TILE input requires tile shape {}x{}, got: {}x{}",
        tt::constants::TILE_HEIGHT,
        tt::constants::TILE_WIDTH,
        tile.get_height(),
        tile.get_width());
    TT_FATAL(
        tensor_args.dtype() == DataType::BFLOAT16 || tensor_args.dtype() == DataType::FLOAT32 ||
            tensor_args.dtype() == DataType::BFLOAT8_B,
        "Only FLOAT32, BFLOAT16, and BFLOAT8_B are supported for Std/Var reduction - got {}",
        tensor_args.dtype());
    TT_FATAL(
        tensor_args.logical_shape().rank() >= 2,
        "Welford reduce only supports tensors with at least 2 dimensions, got rank: {}",
        tensor_args.logical_shape().rank());
    validate_reduce_sharded_buffer_types(
        tensor_args.memory_config(), operation_attributes.output_mem_config, "Std/Var reduction");

    if (operation_attributes.stage != WelfordStage::Single) {
        const auto& shape = tensor_args.padded_shape();
        TT_FATAL(
            operation_attributes.reduce_dim == tt::tt_metal::ReduceOpDim::W &&
                operation_attributes.reduce_batch_size == 1,
            "The wide Std/Var path only reduces the last dimension");
        TT_FATAL(operation_attributes.leaf_tiles > 0, "The wide Std/Var path needs a non-zero leaf size");
        TT_FATAL(!tensor_args.memory_config().is_sharded(), "The wide Std/Var path needs an interleaved input");
        const std::uint32_t Wt = shape[-1] / tt::constants::TILE_WIDTH;
        if (operation_attributes.stage == WelfordStage::WideLeaf) {
            TT_FATAL(
                tensor_args.logical_shape()[-1] % tt::constants::TILE_WIDTH == 0 &&
                    Wt % operation_attributes.leaf_tiles == 0,
                "Leaf size {} tiles must divide the width {} tiles and the width must be a multiple of the tile width",
                operation_attributes.leaf_tiles,
                Wt);
        } else {
            TT_FATAL(
                tensor_args.dtype() == DataType::FLOAT32 && Wt % 3 == 0,
                "WideMerge input must be the FP32 leaf statistics tiles written by WideLeaf");
        }
    }
}

ttsl::hash::hash_t WelfordReduceDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // Tripwire: adding a WelfordReduceParams field must be a deliberate choice -- hash it below, or
    // exclude it like `scalar`, which the kernels read as a runtime arg. `correction` stays hashed:
    // it selects a compile-time-folded divisor, and that constant measurably changes codegen.
    static_assert(
        reflect::size<operation_attributes_t>() == 11,
        "WelfordReduceParams gained or lost a field: add it to compute_program_hash or document why "
        "it is excluded, then update this count.");
    // WideMerge has no replay decision: its input CB is a fixed-size stream.
    const bool use_l1_replay = operation_attributes.stage == WelfordStage::WideMerge
                                   ? false
                                   : WelfordReduceProgramFactory::select_plan(operation_attributes, tensor_args)
                                         .use_l1_replay;
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<WelfordReduceDeviceOperation>,
        operation_attributes.math_op,
        operation_attributes.reduce_dim,
        operation_attributes.output_mem_config,
        operation_attributes.output_dtype,
        operation_attributes.compute_kernel_config,
        operation_attributes.sub_core_grids,
        operation_attributes.correction,
        operation_attributes.reduce_batch_size,
        operation_attributes.stage,
        operation_attributes.leaf_tiles,
        tensor_args,
        use_l1_replay);
}

WelfordReduceDeviceOperation::spec_return_value_t WelfordReduceDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto output_shape = tensor_args.logical_shape();
    if (operation_attributes.stage == WelfordStage::WideLeaf) {
        // Three FP32 tiles (mean_hi, variance, mean_lo) per leaf and row of tiles; only column 0 of each is meaningful.
        const std::uint32_t num_leaves =
            tensor_args.padded_shape()[-1] / tt::constants::TILE_WIDTH / operation_attributes.leaf_tiles;
        output_shape[-1] = 3 * num_leaves * tt::constants::TILE_WIDTH;
        return build_reduce_output_tensor_spec(
            output_shape,
            tt::tt_metal::DataType::FLOAT32,
            operation_attributes.output_mem_config,
            tensor_args.memory_config(),
            operation_attributes.reduce_dim);
    }
    // The reduced dimension(s) always have size of 1.
    if (operation_attributes.reduce_dim == tt::tt_metal::ReduceOpDim::HW) {
        output_shape[-2] = 1;
        output_shape[-1] = 1;
        // When reduce_batch_size > 1, extra reduction dims (between the kept
        // dims and H/W) were permuted to positions just before H and W by the
        // host dispatch.  Since they will also be reduced, set their dimensions to 1.
        if (operation_attributes.reduce_batch_size > 1) {
            TT_FATAL(output_shape.rank() >= 3, "Output shape rank should be at least 3");
            std::uint32_t remaining = operation_attributes.reduce_batch_size;
            for (int i = static_cast<int>(output_shape.rank()) - 3; i >= 0 && remaining > 1; --i) {
                TT_FATAL(
                    remaining % output_shape[i] == 0,
                    "reduce_batch_size {} is not divisible by dim {} size {}",
                    operation_attributes.reduce_batch_size,
                    i,
                    output_shape[i]);
                remaining /= output_shape[i];
                output_shape[i] = 1;
            }
        }
    } else if (operation_attributes.reduce_dim == tt::tt_metal::ReduceOpDim::H) {
        output_shape[-2] = 1;
    } else {
        output_shape[-1] = 1;
    }

    return build_reduce_output_tensor_spec(
        output_shape,
        operation_attributes.output_dtype,
        operation_attributes.output_mem_config,
        tensor_args.memory_config(),
        operation_attributes.reduce_dim);
}

WelfordReduceDeviceOperation::tensor_return_value_t WelfordReduceDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.device());
}

std::uint32_t select_wide_leaf_tiles(
    const Tensor& input_tensor,
    tt::tt_metal::ReduceOpDim reduce_dim,
    std::uint32_t reduce_batch_size,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config) {
    // Below this width a single core finishes before the second program of the split path has been dispatched.
    constexpr std::uint32_t min_width_tiles = 64;
    // Rows of tiles (N * C * Ht) above which the one-core-per-row path already keeps most of the grid busy.
    constexpr std::uint32_t max_row_tiles = 64;
    // Leaves per row of tiles to aim for; the merge walks them serially, the leaf program runs them in parallel.
    constexpr std::uint32_t target_leaves = 64;
    // Smallest leaf worth a core: below this the per-leaf fixed cost (DEST setup, replay, tile triple) dominates.
    constexpr std::uint32_t min_leaf_tiles = 4;
    constexpr std::uint32_t max_leaf_tiles = 128;

    if (reduce_dim != tt::tt_metal::ReduceOpDim::W || reduce_batch_size != 1) {
        return 0;
    }
    if (input_tensor.memory_config().is_sharded() || input_tensor.layout() != Layout::TILE) {
        return 0;
    }
    const auto tile = input_tensor.tensor_spec().tile();
    if (tile.get_height() != tt::constants::TILE_HEIGHT || tile.get_width() != tt::constants::TILE_WIDTH) {
        return 0;
    }
    // Leaves are whole tiles, so a partial last tile keeps the single program path.
    const auto& logical = input_tensor.logical_shape();
    const auto& padded = input_tensor.padded_shape();
    if (logical.rank() < 2 || logical[-1] != padded[-1] || padded[-1] % tt::constants::TILE_WIDTH != 0) {
        return 0;
    }
    // The leaf tiles are FP32 statistics, so the whole path needs the FP32 DEST accumulator.
    bool fp32_dest_acc_en = false;
    std::tie(std::ignore, std::ignore, fp32_dest_acc_en, std::ignore, std::ignore) =
        get_compute_kernel_config_args(input_tensor.device()->arch(), compute_kernel_config);
    if (!fp32_dest_acc_en) {
        return 0;
    }
    const std::uint32_t Wt = padded[-1] / tt::constants::TILE_WIDTH;
    const std::uint32_t Ht = padded[-2] / tt::constants::TILE_HEIGHT;
    const std::uint64_t NC = input_tensor.physical_volume() / (static_cast<std::uint64_t>(padded[-2]) * padded[-1]);
    if (Wt < min_width_tiles || NC * Ht > max_row_tiles) {
        return 0;
    }
    // Smallest leaf that keeps the leaf count near the target and divides the row into equal leaves.
    const std::uint32_t first_leaf_tiles = std::max(min_leaf_tiles, (Wt + target_leaves - 1) / target_leaves);
    for (std::uint32_t leaf_tiles = first_leaf_tiles; leaf_tiles <= std::min(max_leaf_tiles, Wt / 2); ++leaf_tiles) {
        if (Wt % leaf_tiles != 0) {
            continue;
        }
        // A leaf row is replayed from L1 (two passes over the same tiles); it must fit with the output buffers.
        const std::uint64_t footprint =
            static_cast<std::uint64_t>(leaf_tiles) * tt::tile_size(datatype_to_dataformat_converter(input_tensor.dtype())) +
            2 * 2 * tt::tile_size(tt::DataFormat::Float32);
        if (footprint >= ttnn::operations::core::usable_program_l1_capacity(input_tensor.device())) {
            return 0;
        }
        return leaf_tiles;
    }
    return 0;
}

ttnn::Tensor welford_reduce(
    const Tensor& input_tensor,
    tt::tt_metal::ReduceOpMath reduce_math,
    tt::tt_metal::ReduceOpDim reduce_dim,
    float scalar,
    const MemoryConfig& output_mem_config,
    const std::optional<DataType>& output_dtype,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    bool correction,
    const std::optional<CoreRangeSet>& sub_core_grids,
    std::uint32_t reduce_batch_size) {
    ttnn::DeviceComputeKernelConfig config = compute_kernel_config.value_or(ttnn::init_device_compute_kernel_config(
        input_tensor.device()->arch(),
        std::nullopt,
        tt::tt_metal::MathFidelity::HiFi4,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true));

    // Wide tensors with few rows: one program computes a (mean, variance) pair per fixed-size leaf of every row on all
    // cores, a second merges the leaves in a fixed order. See WelfordStage.
    if (const std::uint32_t leaf_tiles = select_wide_leaf_tiles(input_tensor, reduce_dim, reduce_batch_size, config);
        leaf_tiles != 0) {
        const Tensor leaves = ttnn::device_operation::launch<WelfordReduceDeviceOperation>(
            WelfordReduceParams{
                reduce_math,
                reduce_dim,
                /*scalar=*/1.0f,
                ttnn::DRAM_MEMORY_CONFIG,
                DataType::FLOAT32,
                config,
                sub_core_grids,
                /*correction=*/false,
                reduce_batch_size,
                WelfordStage::WideLeaf,
                leaf_tiles},
            input_tensor);
        return ttnn::device_operation::launch<WelfordReduceDeviceOperation>(
            WelfordReduceParams{
                reduce_math,
                reduce_dim,
                scalar,
                output_mem_config,
                output_dtype.value_or(input_tensor.dtype()),
                config,
                sub_core_grids,
                correction,
                reduce_batch_size,
                WelfordStage::WideMerge,
                leaf_tiles},
            leaves);
    }

    return ttnn::device_operation::launch<WelfordReduceDeviceOperation>(
        WelfordReduceParams{
            reduce_math,
            reduce_dim,
            scalar,
            output_mem_config,
            output_dtype.value_or(input_tensor.dtype()),
            config,
            sub_core_grids,
            correction,
            reduce_batch_size},
        input_tensor);
}

}  // namespace ttnn::prim
