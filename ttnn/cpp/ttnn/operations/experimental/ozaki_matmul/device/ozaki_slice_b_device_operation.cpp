// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_slice_b_device_operation.hpp"
#include "ozaki_common.hpp"

#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::tt_metal;

namespace {

void validate_slice_b_common(const OzakiSliceBParams& attrs, const OzakiSliceBInputs& tensor_args) {
    const auto& weight = tensor_args.weight_tensor;

    // Device and storage checks
    TT_FATAL(weight.storage_type() == StorageType::DEVICE, "ozaki_slice_weight input must be on device");
    TT_FATAL(weight.is_allocated(), "ozaki_slice_weight input must be allocated in a device buffer");
    TT_FATAL(
        weight.device()->arch() == tt::ARCH::BLACKHOLE,
        "ozaki_slice_weight is only supported on Blackhole architecture, got {}",
        weight.device()->arch());

    // Input tensor format and shape checks
    TT_FATAL(weight.layout() == Layout::TILE, "ozaki_slice_weight input must have TILE layout");
    TT_FATAL(
        weight.dtype() == DataType::FLOAT32,
        "ozaki_slice_weight input must have FLOAT32 dtype, got {}",
        weight.dtype());
    TT_FATAL(!weight.is_sharded(), "ozaki_slice_weight input must be interleaved (non-sharded)");
    TT_FATAL(
        weight.logical_shape().rank() >= 2,
        "ozaki_slice_weight input must have rank >= 2, got {}",
        weight.logical_shape());

    // Operation parameter checks
    TT_FATAL(
        attrs.num_slices_b >= 1 && attrs.num_slices_b <= kMaxSlicesB,
        "ozaki_slice_weight num_slices_b must be in [1, {}], got {}",
        kMaxSlicesB,
        attrs.num_slices_b);
    TT_FATAL(
        attrs.bits_b >= 1 && attrs.bits_b <= 7,
        "ozaki_slice_weight bits_b must be in [1, 7], got {}",
        attrs.bits_b);
    TT_FATAL(
        !attrs.output_mem_config.is_sharded(),
        "ozaki_slice_weight output memory_config must be interleaved");
    TT_FATAL(attrs.worker_core_grid.num_cores() > 0, "ozaki_slice_weight requires at least one worker core");
}

}  // namespace

void OzakiSliceBDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_slice_b_common(operation_attributes, tensor_args);
}

void OzakiSliceBDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_slice_b_common(operation_attributes, tensor_args);
}

OzakiSliceBDeviceOperation::spec_return_value_t OzakiSliceBDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& weight = tensor_args.weight_tensor;
    const auto& logical_shape = weight.logical_shape();
    const auto& padded_shape = weight.padded_shape();
    const uint32_t rank = logical_shape.rank();

    ttsl::SmallVector<uint32_t> out_dims(rank);
    for (uint32_t dim = 0; dim < rank - 2; ++dim) {
        out_dims[dim] = logical_shape[dim];
    }

    // Each slice occupies Kt = ceil32(K) / 32 consecutive tile rows so every slice starts on a tile boundary.
    const uint32_t k_padded = operation_attributes.transpose_b ? padded_shape[rank - 1] : padded_shape[rank - 2];
    const uint32_t n_logical = operation_attributes.transpose_b ? logical_shape[rank - 2] : logical_shape[rank - 1];
    out_dims[rank - 2] = operation_attributes.num_slices_b * k_padded;
    out_dims[rank - 1] = n_logical;

    return TensorSpec(
        Shape(out_dims),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), operation_attributes.output_mem_config));
}

OzakiSliceBDeviceOperation::tensor_return_value_t OzakiSliceBDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(
        compute_output_specs(operation_attributes, tensor_args), tensor_args.weight_tensor.device());
}

std::tuple<OzakiSliceBDeviceOperation::operation_attributes_t, OzakiSliceBDeviceOperation::tensor_args_t>
OzakiSliceBDeviceOperation::invoke(
    const Tensor& weight_tensor,
    uint32_t num_slices_b,
    uint32_t bits_b,
    bool transpose_b,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    TT_FATAL(weight_tensor.storage_type() == StorageType::DEVICE, "ozaki_slice_weight input must be on device");

    auto* device = weight_tensor.device();
    TT_FATAL(device != nullptr, "ozaki_slice_weight input must have a device");

    const auto grid_size = device->compute_with_storage_grid_size();
    const CoreRangeSet default_grid(CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1}));
    const CoreRangeSet resolved_grid = sub_core_grids.value_or(default_grid);
    const MemoryConfig output_mem_config = memory_config.value_or(weight_tensor.memory_config());

    return {
        OzakiSliceBParams{
            .num_slices_b = num_slices_b,
            .bits_b = bits_b,
            .transpose_b = transpose_b,
            .output_mem_config = output_mem_config,
            .worker_core_grid = resolved_grid,
        },
        OzakiSliceBInputs{
            .weight_tensor = weight_tensor,
        },
    };
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
