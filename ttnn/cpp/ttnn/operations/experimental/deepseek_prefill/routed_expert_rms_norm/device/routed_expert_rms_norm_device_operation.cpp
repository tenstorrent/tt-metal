// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "routed_expert_rms_norm_device_operation.hpp"

#include <string>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm {

namespace {

bool is_dram_interleaved(const ttnn::Tensor& tensor) {
    const auto& mem_cfg = tensor.memory_config();
    return mem_cfg.buffer_type() == tt::tt_metal::BufferType::DRAM &&
           mem_cfg.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
}

void validate_index_tensor(const ttnn::Tensor& tensor, const std::string& name) {
    TT_FATAL(tensor.storage_type() == ttnn::StorageType::DEVICE, "{} must be on device", name);
    TT_FATAL(tensor.is_allocated(), "{} must have a buffer", name);
    TT_FATAL(tensor.dtype() == tt::tt_metal::DataType::UINT32, "{} must be UINT32, got {}", name, tensor.dtype());
    TT_FATAL(
        tensor.layout() == tt::tt_metal::Layout::ROW_MAJOR,
        "{} must be ROW_MAJOR layout, got {}",
        name,
        tensor.layout());
    TT_FATAL(is_dram_interleaved(tensor), "{} must be DRAM interleaved", name);

    const auto& shape = tensor.logical_shape();
    const auto rank = shape.rank();
    const bool valid_1d = rank == 1;
    const bool valid_2d = rank == 2 && shape[0] == 1;
    TT_FATAL(valid_1d || valid_2d, "{} must be 1D or 2D with first dimension == 1, got shape {}", name, shape);
}

}  // namespace

// Region bounds are device data; the reader asserts them.
void RoutedExpertRmsNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    const auto& y = tensor_args.y;
    const auto& gammas = tensor_args.gammas;

    TT_FATAL(y.storage_type() == ttnn::StorageType::DEVICE, "y must be on device");
    TT_FATAL(y.is_allocated(), "y must have a buffer");
    TT_FATAL(y.dtype() == tt::tt_metal::DataType::BFLOAT8_B, "y must be BFLOAT8_B, got {}", y.dtype());
    TT_FATAL(y.layout() == tt::tt_metal::Layout::TILE, "y must be TILE layout, got {}", y.layout());
    TT_FATAL(is_dram_interleaved(y), "y must be DRAM interleaved");
    TT_FATAL(y.logical_shape().rank() == 2, "y must be 2D, got rank {}", y.logical_shape().rank());
    const uint32_t rows = y.logical_shape()[0];
    const uint32_t hidden_dim = y.logical_shape()[-1];
    TT_FATAL(
        rows % tt::constants::TILE_HEIGHT == 0,
        "y rows ({}) must be a multiple of TILE_HEIGHT ({})",
        rows,
        tt::constants::TILE_HEIGHT);
    TT_FATAL(
        hidden_dim % tt::constants::TILE_WIDTH == 0,
        "y hidden_dim ({}) must be a multiple of TILE_WIDTH ({})",
        hidden_dim,
        tt::constants::TILE_WIDTH);

    validate_index_tensor(tensor_args.expert_region_offsets, "expert_region_offsets");
    validate_index_tensor(tensor_args.expert_token_counts, "expert_token_counts");
    validate_index_tensor(tensor_args.global_expert_idx_table, "global_expert_idx_table");
    TT_FATAL(
        tensor_args.expert_region_offsets.logical_shape()[-1] == tensor_args.expert_token_counts.logical_shape()[-1],
        "expert_region_offsets and expert_token_counts must have the same last dimension, got {} and {}",
        tensor_args.expert_region_offsets.logical_shape()[-1],
        tensor_args.expert_token_counts.logical_shape()[-1]);

    TT_FATAL(!gammas.empty(), "gammas must hold one tensor per local expert");
    TT_FATAL(
        gammas.size() <= tensor_args.global_expert_idx_table.logical_shape()[-1],
        "gammas ({}) must not outnumber global_expert_idx_table entries ({})",
        gammas.size(),
        tensor_args.global_expert_idx_table.logical_shape()[-1]);
    for (size_t e = 0; e < gammas.size(); ++e) {
        const auto& gamma = gammas[e];
        TT_FATAL(gamma.storage_type() == ttnn::StorageType::DEVICE, "gammas[{}] must be on device", e);
        TT_FATAL(gamma.dtype() == tt::tt_metal::DataType::BFLOAT16, "gammas[{}] must be BFLOAT16", e);
        TT_FATAL(gamma.layout() == tt::tt_metal::Layout::TILE, "gammas[{}] must be TILE layout", e);
        TT_FATAL(is_dram_interleaved(gamma), "gammas[{}] must be DRAM interleaved", e);
        // A single row: compute row-broadcasts it.
        const auto& shape = gamma.logical_shape();
        TT_FATAL(
            shape[-1] == hidden_dim && shape.volume() == hidden_dim,
            "gammas[{}] logical shape {} must be a single row of y's hidden_dim ({})",
            e,
            shape,
            hidden_dim);
    }
}

void RoutedExpertRmsNormDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& /*tensor_args*/) {}

RoutedExpertRmsNormDeviceOperation::spec_return_value_t RoutedExpertRmsNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    return tensor_args.y.tensor_spec();
}

RoutedExpertRmsNormDeviceOperation::tensor_return_value_t RoutedExpertRmsNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    return tensor_args.y;
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm

namespace ttnn::prim {

ttnn::Tensor routed_expert_rms_norm(
    const ttnn::Tensor& y,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const std::vector<ttnn::Tensor>& gammas,
    float epsilon,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config) {
    using OperationType =
        ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm::RoutedExpertRmsNormDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{.epsilon = epsilon, .compute_kernel_config = compute_kernel_config},
        OperationType::tensor_args_t{
            .y = y,
            .expert_region_offsets = expert_region_offsets,
            .expert_token_counts = expert_token_counts,
            .global_expert_idx_table = global_expert_idx_table,
            .gammas = gammas});
}

}  // namespace ttnn::prim
