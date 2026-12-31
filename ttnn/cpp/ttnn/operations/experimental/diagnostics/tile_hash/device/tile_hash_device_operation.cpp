// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tile_hash_device_operation.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/device_operation.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

void TileHashDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& input) {
    TT_FATAL(input.storage_type() == StorageType::DEVICE, "tile_hash: input must be on a device");
    TT_FATAL(input.is_allocated(), "tile_hash: input buffer is not allocated");
    TT_FATAL(input.layout() == Layout::TILE, "tile_hash: input must be in TILE layout");
    TT_FATAL(input.padded_shape().rank() >= 2, "tile_hash: input must have at least 2 dimensions");
    TT_FATAL(input.physical_volume() > 0, "tile_hash: input must not be empty");
    const auto tile_shape = input.tensor_spec().tile().get_tile_shape();
    TT_FATAL(
        tile_shape[0] == tt::constants::TILE_HEIGHT && tile_shape[1] == tt::constants::TILE_WIDTH,
        "tile_hash: only 32x32 tiles are supported, got {}x{}",
        tile_shape[0],
        tile_shape[1]);
    // The SFPU hash's lane-to-word mapping and the writer's lane positions are Blackhole's Dest geometry, and the only
    // hardware it was checked on.
    TT_FATAL(input.device()->arch() == tt::ARCH::BLACKHOLE, "tile_hash: only Blackhole is supported");
    TT_FATAL(
        operation_attributes.output_memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "tile_hash: the output memory config must be interleaved");
}

TileHashDeviceOperation::spec_return_value_t TileHashDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& input) {
    // [*leading, H, W] -> [*leading, H/32, W/32]: one uint32 per tile, one tile row per output page.
    const auto& padded = input.padded_shape();
    // launch() builds the output before validate_on_program_cache_miss runs, so the rank is checked here too.
    TT_FATAL(padded.rank() >= 2, "tile_hash: the input must have at least 2 dimensions, got rank {}", padded.rank());
    ttsl::SmallVector<uint32_t> dims(padded.cbegin(), padded.cend());
    dims[dims.size() - 2] /= tt::constants::TILE_HEIGHT;
    dims[dims.size() - 1] /= tt::constants::TILE_WIDTH;
    return TensorSpec(
        ttnn::Shape(dims),
        TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), operation_attributes.output_memory_config));
}

TileHashDeviceOperation::tensor_return_value_t TileHashDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& input) {
    return create_device_tensor(compute_output_specs(operation_attributes, input), input.device());
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor tile_hash(const Tensor& input_tensor, const std::optional<MemoryConfig>& memory_config) {
    using OperationType = ttnn::experimental::prim::TileHashDeviceOperation;
    auto operation_attributes =
        OperationType::operation_attributes_t{.output_memory_config = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG)};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, input_tensor);
}

}  // namespace ttnn::prim
