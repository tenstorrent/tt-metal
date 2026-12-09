// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fold_device_op.hpp"

#include <fmt/core.h>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/common/synthesize_output_shard_spec.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/work_split.hpp>

namespace ttnn::operations::data_movement {

bool is_fast_path_input(const Tensor& t) {
    return t.memory_config().is_l1() && t.is_sharded() && t.shard_spec().has_value() &&
           t.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED && t.layout() == Layout::ROW_MAJOR;
}

tt::tt_metal::ShardSpec synthesize_fold_output_shard_spec(
    const Tensor& input_tensor,
    tt::tt_metal::TensorMemoryLayout layout,
    uint32_t rows,
    uint32_t cols,
    tt::tt_metal::BufferType buffer_type) {
    // COL_MAJOR input now yields column-wise H/W CoreRangeSet (documented via fold COL_MAJOR H/W shrink test).
    auto* device = input_tensor.device();
    return common::synthesize_output_shard_spec(
        common::shard_synthesis_grid(device, buffer_type),
        static_cast<uint64_t>(rows),
        static_cast<uint64_t>(cols),
        layout,
        {.is_tile = false,
         .input_orientation = input_tensor.shard_spec().has_value()
                                  ? std::optional{input_tensor.shard_spec()->orientation}
                                  : std::nullopt,
         .caller_tag = "Fold"});
}

Fold::program_factory_t Fold::select_program_factory(
    const operation_attributes_t& /*op_attr*/, const tensor_args_t& tensors) {
    return is_fast_path_input(tensors.input_tensor) ? program_factory_t{MultiCore{}}
                                                    : program_factory_t{MultiCoreDRAMFold{}};
}

void validate_fold(const std::vector<Tensor>& input_tensors, uint32_t stride_h, uint32_t stride_w) {
    const Tensor& input_tensor = input_tensors.at(0);
    const auto& logical_shape = input_tensor.logical_shape();

    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Fold: Expect input tensor to be stored on device.");
    TT_FATAL(input_tensor.is_allocated(), "Fold: Expect input tensor to be allocated on a device buffer.");
    // Row-major fold copies raw bytes, so its output must be declared with the input's dtype.
    const auto dtype = input_tensor.dtype();
    TT_FATAL(
        input_tensor.layout() != Layout::ROW_MAJOR || fold_output_dtype(dtype) == dtype,
        "Fold: row-major output dtype ({}) must match the input dtype ({}).",
        fold_output_dtype(dtype),
        dtype);

    // Reject zero strides before any modulo/div; guards both fast + composite paths and compute_output_specs.
    TT_FATAL(stride_h > 0 && stride_w > 0, "Fold: stride_h ({}) and stride_w ({}) must be > 0.", stride_h, stride_w);
    // Divisibility on logical (padded hides partial-tile W remainders that the tile-native writer would OOB into).
    TT_FATAL(
        logical_shape[1] % stride_h == 0,
        "Fold: logical H ({}) must be divisible by stride_h ({}).",
        logical_shape[1],
        stride_h);
    TT_FATAL(
        logical_shape[2] % stride_w == 0,
        "Fold: logical W ({}) must be divisible by stride_w ({}).",
        logical_shape[2],
        stride_w);

    // Composite falls back before prim, so this only reaches direct prim callers; reason carries
    // the distinguishing substring (c_bytes=…, exceed L1 budget, …).
    if (input_tensor.layout() == tt::tt_metal::Layout::TILE) {
        auto reason = tile_native_fold_rejection_reason(input_tensor, stride_h, stride_w);
        TT_FATAL(
            !reason.has_value(),
            "Fold (TILE): tile-native gate refused: {}; untilize input to RM first.",
            reason.value_or(""));
    }

    if (is_fast_path_input(input_tensor)) {
        auto shard_shape = input_tensor.shard_spec().value().shape;
        TT_FATAL(
            shard_shape[0] % (logical_shape[2] * stride_h) == 0,
            "Fold (fast path): shard height must be divisible by input width times stride_h.");
    } else if (input_tensor.is_sharded() && input_tensor.shard_spec().has_value()) {
        // Per-shard sticks must be patch_size-divisible; else fold silently truncates. Specless → compute_output_specs
        // synthesises.
        const auto& spec = input_tensor.shard_spec().value();
        const uint32_t patch_size = stride_h * stride_w;
        TT_FATAL(
            spec.shape[0] % patch_size == 0,
            "Fold: sharded input shard height ({}) must be divisible by patch_size ({}).",
            spec.shape[0],
            patch_size);
    }
}

void Fold::validate_on_program_cache_miss(const operation_attributes_t& op_attr, const tensor_args_t& tensors) {
    validate_fold({tensors.input_tensor}, op_attr.stride_h, op_attr.stride_w);
}

void Fold::validate_on_program_cache_hit(const operation_attributes_t& op_attr, const tensor_args_t& tensors) {
    validate_fold({tensors.input_tensor}, op_attr.stride_h, op_attr.stride_w);
}

Fold::spec_return_value_t Fold::compute_output_specs(
    const operation_attributes_t& op_attr, const tensor_args_t& tensors) {
    // launch calls compute_output_specs before validate; unguarded input_shape/stride_w SIGFPEs.
    TT_FATAL(
        op_attr.stride_h > 0 && op_attr.stride_w > 0,
        "Fold: stride_h ({}) and stride_w ({}) must be > 0.",
        op_attr.stride_h,
        op_attr.stride_w);
    const auto& input_tensor = tensors.input_tensor;
    const ttnn::Shape& input_shape = input_tensor.logical_shape();
    const tt::tt_metal::DataType output_dtype = fold_output_dtype(input_tensor.dtype());

    // NHWC pixel_unshuffle; folded_4d vs collapsed picked upfront — shard bytes identical.
    const uint32_t out_N = input_shape[0];
    const uint32_t out_H = input_shape[1] / op_attr.stride_h;
    const uint32_t out_W = input_shape[2] / op_attr.stride_w;
    const uint32_t out_C = input_shape[3] * op_attr.stride_h * op_attr.stride_w;
    ttnn::Shape output_shape = op_attr.collapse_output ? ttnn::Shape({1, 1, out_N * out_H * out_W, out_C})
                                                       : ttnn::Shape({out_N, out_H, out_W, out_C});

    tt::tt_metal::MemoryConfig out_mem_config = op_attr.output_mem_config.value_or(input_tensor.memory_config());
    if (!op_attr.output_mem_config.has_value() && input_tensor.is_sharded()) {
        const uint32_t patch_size = op_attr.stride_h * op_attr.stride_w;
        // Concrete spec → rescale (h/=patch, w*=patch); specless → synthesise via shared helper.
        tt::tt_metal::ShardSpec output_spec =
            input_tensor.shard_spec().has_value()
                ? [&] {
                      auto s = input_tensor.shard_spec().value();
                      s.shape[0] /= patch_size;
                      s.shape[1] *= patch_size;
                      return s;
                  }()
                : synthesize_fold_output_shard_spec(
                      input_tensor,
                      input_tensor.memory_config().memory_layout(),
                      out_N * out_H * out_W,
                      out_C,
                      input_tensor.memory_config().buffer_type());
        out_mem_config = MemoryConfig(
            input_tensor.memory_config().memory_layout(), input_tensor.memory_config().buffer_type(), output_spec);
    }

    // Single output-shape rule — folded_4d (or collapsed) for every mem_cfg/layout; composite (fold.cpp) handles any
    // TILE-input post-reshape it needs from the fixed contract.
    return {tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::TensorLayout(
            output_dtype, tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), out_mem_config))};
}

Fold::tensor_return_value_t Fold::create_output_tensors(
    const operation_attributes_t& op_attr, const tensor_args_t& tensors) {
    return create_device_tensor(compute_output_specs(op_attr, tensors), tensors.input_tensor.device());
}

}  // namespace ttnn::operations::data_movement

namespace ttnn::prim {
ttnn::operations::data_movement::Fold::tensor_return_value_t fold(
    const ttnn::Tensor& input_tensor, uint32_t stride_h, uint32_t stride_w, bool collapse_output) {
    using OperationType = ttnn::operations::data_movement::Fold;
    const auto attributes = [&](const std::optional<tt::tt_metal::MemoryConfig>& mem_config) {
        return OperationType::operation_attributes_t{
            .stride_h = stride_h,
            .stride_w = stride_w,
            .collapse_output = collapse_output,
            .output_mem_config = mem_config};
    };
    // An empty input folds to an empty output, and the DRAM factory divides by its zero patch count.
    if (input_tensor.logical_volume() == 0) {
        const auto operation_attributes = attributes(std::nullopt);
        const auto tensor_args = OperationType::tensor_args_t{.input_tensor = input_tensor};
        OperationType::validate_on_program_cache_miss(operation_attributes, tensor_args);
        return OperationType::create_output_tensors(operation_attributes, tensor_args);
    }
    // Fold derives its output config from its input's, so the output config to check is the input's.
    return ttnn::operations::data_movement::launch_with_aligned_shard_rows(
        input_tensor,
        input_tensor.memory_config(),
        std::nullopt,
        [&] {
            return OperationType::compute_output_specs(
                attributes(std::nullopt), OperationType::tensor_args_t{.input_tensor = input_tensor});
        },
        [&](const Tensor& input, const std::optional<tt::tt_metal::MemoryConfig>& explicit_mem_config) {
            return ttnn::device_operation::launch<OperationType>(
                attributes(explicit_mem_config), OperationType::tensor_args_t{.input_tensor = input});
        });
}
}  // namespace ttnn::prim
