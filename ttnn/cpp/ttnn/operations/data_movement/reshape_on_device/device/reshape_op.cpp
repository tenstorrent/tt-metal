// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "reshape_op.hpp"
#include "reshape_on_device/device/reshape_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/specification/tensor_spec_relaxations.hpp>

#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

ReshapeDeviceOperation::program_factory_t ReshapeDeviceOperation::select_program_factory(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    if (tensor_args.input_tensor.layout() == Layout::ROW_MAJOR) {
        return ReshapeRMProgramFactory{};
    }
    return ReshapeTileProgramFactory{};
}

void ReshapeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor_a = tensor_args.input_tensor;
    TT_FATAL(input_tensor_a.storage_type() == StorageType::DEVICE, "Operands to reshape need to be on device!");
    TT_FATAL(input_tensor_a.is_allocated(), "Operands to reshape need to be allocated in buffers on device!");
    TT_FATAL(
        input_tensor_a.dtype() == DataType::BFLOAT16 or input_tensor_a.dtype() == DataType::FLOAT32,
        "Input tensor dtype must be BFLOAT16 or FLOAT32 but got {}",
        input_tensor_a.dtype());

    TT_FATAL(
        input_tensor_a.layout() == Layout::TILE || input_tensor_a.layout() == Layout::ROW_MAJOR,
        "Only tile and row major reshape supported!");

    TT_FATAL(
        input_tensor_a.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Use ttnn::reshape for reshaping sharded inputs");
    TT_FATAL(
        operation_attributes.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Reshape does not currently support sharding. Use ttnn::reshape for reshaping sharded inputs");

    if (input_tensor_a.layout() == Layout::TILE) {
        // ReshapeTileProgramFactory sizes its DFBs and tile counts from the architectural 32x32 constants.
        // A non-standard tile would compile a mis-sized program.
        // Reject it here.
        // The cache key already separates tile shapes.
        // It hashes the input's page config, and a TILE page config carries its Tile.
        const auto tile = input_tensor_a.tensor_spec().tile();
        TT_FATAL(
            tile.get_height() == TILE_HEIGHT && tile.get_width() == TILE_WIDTH,
            "reshape_on_device does not currently support tiles other than 32x32, got {}x{}",
            tile.get_height(),
            tile.get_width());
        TT_FATAL(
            input_tensor_a.physical_volume() % TILE_HW == 0,
            "Input tensor physical volume ({}) must be divisible by TILE_HW ({})",
            input_tensor_a.physical_volume(),
            TILE_HW);
        // The tile reshape kernel reads/writes exactly one tile-padded volume: the reader maps every output tile
        // back into the input by row-major position, so input and output must have the same tile-padded volume.
        // Reshapes that change the tile padding (e.g. (1,1,1,1024) <-> (1,1,32,32)) break this contract: the writer
        // and reader disagree on the tile count (deadlock) and the reader indexes input pages that do not exist
        // (out-of-bounds NoC reads). Reject them here with a clear error instead of hanging; use ttnn::reshape for
        // such shapes. Use the tile-aligned output padded shape (padded_output_shape is the unpadded logical shape
        // when the caller does not pass an explicit padded shape, so it cannot be compared directly).
        const uint64_t output_physical_volume =
            compute_output_specs(operation_attributes, tensor_args).padded_shape().volume();
        TT_FATAL(
            input_tensor_a.physical_volume() == output_physical_volume,
            "Tile reshape requires the input and output to have the same tile-padded physical volume, but got input "
            "{} and output {}. Reshapes that change the tile padding are not supported on the tile path; use "
            "ttnn::reshape instead.",
            input_tensor_a.physical_volume(),
            output_physical_volume);
    } else if (input_tensor_a.layout() == Layout::ROW_MAJOR) {
        uint32_t ROW_MAJOR_WIDTH = 8;
        TT_FATAL(
            input_tensor_a.padded_shape()[3] % ROW_MAJOR_WIDTH == 0 &&
                operation_attributes.padded_output_shape[3] % ROW_MAJOR_WIDTH == 0,
            "Operand/target width must be a multiple of 8");
        // The row-major reader packs each input row at a running offset in L1, and a DRAM read needs that offset
        // aligned like its source: when the width changes, a DRAM input's rows must be a multiple of the DRAM
        // alignment, or the rows land at the wrong offsets.
        const uint32_t input_width = input_tensor_a.padded_shape()[3];
        if (input_tensor_a.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM &&
            input_width != operation_attributes.padded_output_shape[3]) {
            const uint32_t row_bytes = input_width * input_tensor_a.element_size();
            const uint32_t dram_alignment =
                tt::tt_metal::experimental::get_device_properties(*input_tensor_a.device()).dram_alignment();
            TT_FATAL(
                row_bytes % dram_alignment == 0,
                "A ROW_MAJOR input in DRAM whose width changes needs rows that are a multiple of the DRAM alignment "
                "({} "
                "B), but its rows are {} B. Move the input to L1 or use ttnn::reshape.",
                dram_alignment,
                row_bytes);
        }
    } else {
        TT_THROW("Unsupported layout for reshape");
    }
}

ReshapeDeviceOperation::spec_return_value_t ReshapeDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    return tt::tt_metal::TensorSpec(
        operation_attributes.logical_output_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            input_tensor.dtype(),
            input_tensor.tensor_spec().page_config(),
            operation_attributes.output_mem_config,
            operation_attributes.logical_output_shape,
            operation_attributes.padded_output_shape));
}

ReshapeDeviceOperation::tensor_return_value_t ReshapeDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(
        compute_output_specs(operation_attributes, tensor_args), tensor_args.input_tensor.device());
}

ttsl::hash::hash_t ReshapeDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    auto program_factory = select_program_factory(operation_attributes, tensor_args);

    // The input is keyed as Metal 2.0 matches it under match_padded_shape_only +
    // relax_tensor_layout_alignment: its padded shape and the rest of its TensorLayout (dtype, page config,
    // memory config) (#59915). Its logical shape and Alignment are left out: the factories work only from
    // the padded shape.
    return operation::hash_operation<ReshapeDeviceOperation>(
        operation_attributes.logical_output_shape,
        operation_attributes.padded_output_shape,
        operation_attributes.output_mem_config,
        program_factory.index(),
        tt::tt_metal::hash_tensorspec_with_relaxation(
            input_tensor.tensor_spec(), {.match_padded_shape_only = true, .relax_tensor_layout_alignment = true}));
}

ttnn::Tensor reshape_on_device(
    const Tensor& input_tensor,
    const tt::tt_metal::Shape& logical_output_shape,
    const tt::tt_metal::Shape& padded_output_shape,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    return ttnn::device_operation::launch<ReshapeDeviceOperation>(
        ReshapeOnDeviceParams{logical_output_shape, padded_output_shape, output_mem_config},
        ReshapeOnDeviceInputs{input_tensor});
}

}  // namespace ttnn::prim
