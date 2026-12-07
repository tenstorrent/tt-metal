// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_slice_b_device_operation.hpp"
#include "ozaki_common.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

void validate_slice_b_common(const OzakiSliceBParams& attrs, const OzakiSliceBInputs& tensor_args) {
    const auto& b = tensor_args.weight_tensor;
    TT_FATAL(b.storage_type() == StorageType::DEVICE, "ozaki_slice_weight input must be on device");
    TT_FATAL(b.is_allocated(), "ozaki_slice_weight input must be allocated in a device buffer");
    TT_FATAL(
        b.device()->arch() == tt::ARCH::BLACKHOLE,
        "ozaki_slice_weight is only supported on Blackhole architecture, got {}",
        b.device()->arch());
    TT_FATAL(b.layout() == Layout::TILE, "ozaki_slice_weight input must have TILE layout");
    TT_FATAL(b.dtype() == DataType::FLOAT32, "ozaki_slice_weight input must have FLOAT32 dtype, got {}", b.dtype());
    TT_FATAL(!b.is_sharded(), "ozaki_slice_weight input must be interleaved (non-sharded)");
    TT_FATAL(b.logical_shape().rank() >= 2, "ozaki_slice_weight input must have rank >= 2, got {}", b.logical_shape());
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
    const auto& b = tensor_args.weight_tensor;
    const auto& b_logical = b.logical_shape();
    const auto& b_padded = b.padded_shape();
    const uint32_t rank = b_logical.rank();
    ttsl::SmallVector<uint32_t> out_dims(rank);
    for (uint32_t i = 0; i < rank - 2; ++i) {
        out_dims[i] = b_logical[i];
    }
    // Each slice occupies Kt = ceil32(K) / 32 consecutive tile rows so every slice starts on a tile boundary.
    out_dims[rank - 2] = operation_attributes.num_slices_b * b_padded[rank - 2];
    out_dims[rank - 1] = b_logical[rank - 1];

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
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    TT_FATAL(weight_tensor.storage_type() == StorageType::DEVICE, "ozaki_slice_weight input must be on device");
    auto* device = weight_tensor.device();
    TT_FATAL(device != nullptr, "ozaki_slice_weight input must have a device");
    const auto grid_size = device->compute_with_storage_grid_size();
    const CoreRangeSet default_grid(CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1}));
    const CoreRangeSet resolved_grid = sub_core_grids.value_or(default_grid);
    const MemoryConfig out_mem = memory_config.value_or(weight_tensor.memory_config());

    return {
        OzakiSliceBParams{
            .num_slices_b = num_slices_b,
            .bits_b = bits_b,
            .output_mem_config = out_mem,
            .worker_core_grid = resolved_grid},
        OzakiSliceBInputs{.weight_tensor = weight_tensor}};
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
