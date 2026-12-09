// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_slice_b_device_operation.hpp"
#include "ozaki_common.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t kMaxBitsB = 7;

void validate_slice_b_common(const OzakiSliceBParams& operation_attributes, const OzakiSliceBInputs& tensor_args) {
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
    const auto tile = weight.tensor_spec().tile();
    TT_FATAL(
        tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH &&
            !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
        "ozaki_slice_weight input must use standard non-transposed 32x32 tiles, got tile shape ({}, {}) "
        "transpose_within_face={} transpose_of_faces={}",
        tile.get_height(),
        tile.get_width(),
        tile.get_transpose_within_face(),
        tile.get_transpose_of_faces());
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
        operation_attributes.num_slices_b >= 1 && operation_attributes.num_slices_b <= kMaxSlicesB,
        "ozaki_slice_weight num_slices_b must be in [1, {}], got {}",
        kMaxSlicesB,
        operation_attributes.num_slices_b);
    TT_FATAL(
        operation_attributes.bits_b >= 1 && operation_attributes.bits_b <= kMaxBitsB,
        "ozaki_slice_weight bits_b must be in [1, {}], got {}",
        kMaxBitsB,
        operation_attributes.bits_b);
    TT_FATAL(
        !operation_attributes.output_mem_config.is_sharded(),
        "ozaki_slice_weight output memory_config must be interleaved");
    TT_FATAL(
        operation_attributes.worker_core_grid.num_cores() > 0, "ozaki_slice_weight requires at least one worker core");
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

    ttsl::SmallVector<uint32_t> output_dims(rank);
    for (uint32_t dim = 0; dim < rank - 2; ++dim) {
        output_dims[dim] = logical_shape[dim];
    }

    // Each slice occupies Kt = ceil32(K) / 32 consecutive tile rows so every slice starts on a tile boundary.
    uint32_t padded_k_dim = padded_shape[rank - 2];
    uint32_t logical_n_dim = logical_shape[rank - 1];
    if (operation_attributes.transpose_b) {
        padded_k_dim = padded_shape[rank - 1];
        logical_n_dim = logical_shape[rank - 2];
    }
    output_dims[rank - 2] = operation_attributes.num_slices_b * padded_k_dim;
    output_dims[rank - 1] = logical_n_dim;

    return TensorSpec(
        Shape(output_dims),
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

    const auto compute_grid_size = device->compute_with_storage_grid_size();
    const CoreRangeSet default_worker_grid(CoreRange({0, 0}, {compute_grid_size.x - 1, compute_grid_size.y - 1}));
    const CoreRangeSet resolved_worker_grid = sub_core_grids.value_or(default_worker_grid);
    const MemoryConfig output_mem_config = memory_config.value_or(weight_tensor.memory_config());

    return {
        OzakiSliceBParams{
            .num_slices_b = num_slices_b,
            .bits_b = bits_b,
            .transpose_b = transpose_b,
            .output_mem_config = output_mem_config,
            .worker_core_grid = resolved_worker_grid,
        },
        OzakiSliceBInputs{
            .weight_tensor = weight_tensor,
        },
    };
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
