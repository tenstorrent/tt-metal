// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
#include "pad_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/full/device/full_device_operation.hpp"
#include "ttnn/operations/creation/creation.hpp"

#include "ttnn/operations/data_movement/pad/device/pad_rm_reader_writer_multi_core_program_factory.hpp"
#include "ttnn/operations/data_movement/pad/device/pad_rm_reader_writer_multi_core_default_program_factory.hpp"
#include "ttnn/operations/data_movement/pad/device/pad_rm_reader_writer_program_factory.hpp"
#include "ttnn/operations/data_movement/pad/device/pad_rm_sharded_height_only_program_factory.hpp"
#include "ttnn/operations/data_movement/pad/device/pad_rm_sharded_width_only_program_factory.hpp"
#include "ttnn/operations/data_movement/pad/device/pad_tile_multicore_program_factory.hpp"
#include "ttnn/operations/data_movement/pad/device/pad_tile_program_factory.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::tt_metal;
namespace ttnn::prim {
using ttnn::operations::data_movement::common_tm_bw_model;

namespace {
bool can_use_sharded_optimized_factory(const PadParams& operation_attributes, const Tensor& input_tensor) {
    if (!input_tensor.shard_spec().has_value()) {
        return false;
    }
    if (!input_tensor.memory_config().is_l1()) {
        return false;
    }
    if (input_tensor.memory_config().memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED) {
        return false;
    }
    if (!operation_attributes.output_mem_config.is_sharded()) {
        return false;
    }
    // Both sharded factories place dataflow buffers on the output buffer as well as the input, so the output
    // must be in L1 too.
    if (!operation_attributes.output_mem_config.is_l1()) {
        return false;
    }
    if (operation_attributes.output_mem_config.memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED) {
        return false;
    }
    if (operation_attributes.sub_core_grids.has_value()) {
        return false;
    }
    if (operation_attributes.output_padded_shape[-1] != operation_attributes.output_mem_config.shard_spec()->shape[1]) {
        return false;
    }
    if (operation_attributes.output_mem_config.shard_spec().value().shape[0] <
        input_tensor.shard_spec().value().shape[0]) {
        // Note this case causes the sharded optimized PadRmShardedWidthOnlyProgramFactory{} to hang.
        return false;
    }
    return true;
}
}  // namespace

tt::tt_metal::operation::OpPerformanceModelGeneral<std::vector<Tensor>> PadDeviceOperation::create_op_performance_model(
    const std::vector<Tensor>& input_tensors,
    const std::vector<std::optional<const Tensor>>& /*optional_input_tensors*/,
    std::vector<Tensor>& output_tensors) {
    const auto& input_tensor = input_tensors.at(0);
    const auto& output_tensor = output_tensors.at(0);
    int ideal_dev_clock_cycles = common_tm_bw_model(input_tensor, output_tensor);
    tt::tt_metal::operation::OpPerformanceModelGeneral<std::vector<Tensor>> result(
        input_tensors, output_tensors, ideal_dev_clock_cycles);
    return result;
}

// The interleaved row-major program gets the sizes at run time, so its key holds only what its kernels and
// buffers depend on: the row widths, the front pad of the last dim, the pad value, the memory configs and, when
// there are no more sticks than cores, the stick count, which decides which cores run.
ttsl::hash::hash_t PadDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto factory = select_program_factory(operation_attributes, tensor_args);
    if (!std::holds_alternative<PadRmReaderWriterMultiCoreDefaultProgramFactory>(factory) ||
        !pad_rm_default_is_shape_free(operation_attributes, tensor_args)) {
        return ttsl::hash::hash_objects_with_default_seed(
            ttsl::hash::type_hash<PadDeviceOperation>, operation_attributes, tensor_args);
    }
    using ttnn::operations::common::hash_spec_row_width;
    const auto& input = tensor_args.input;
    const auto& output_padded_shape = operation_attributes.output_padded_shape;
    const uint32_t num_sticks = output_padded_shape[2] * output_padded_shape[1] * output_padded_shape[0];
    const auto& sub_core_grids = operation_attributes.sub_core_grids;
    const auto grid = input.device()->compute_with_storage_grid_size();
    const uint32_t num_grid_cores = sub_core_grids.has_value() ? sub_core_grids->num_cores() : grid.x * grid.y;
    // The work split's core count. An empty pad uses no cores, so it gets a key of its own.
    const uint32_t cores_key = std::min(num_sticks, num_grid_cores);
    const auto& output = tensor_args.preallocated_output;
    return tt::tt_metal::operation::hash_operation<PadDeviceOperation>(
        factory.index(),
        hash_spec_row_width(input),
        output.has_value() ? hash_spec_row_width(*output) : ttsl::hash::hash_objects_with_default_seed(false),
        output_padded_shape.rank(),
        output_padded_shape[-1],
        operation_attributes.input_tensor_start[-1],
        operation_attributes.pad_value,
        operation_attributes.output_mem_config,
        sub_core_grids,
        cores_key);
}

PadDeviceOperation::program_factory_t PadDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    if (input_tensor.layout() == Layout::ROW_MAJOR) {
        if (input_tensor.is_sharded()) {
            if (can_use_sharded_optimized_factory(operation_attributes, input_tensor)) {
                uint32_t input_w = input_tensor.logical_shape()[3];
                uint32_t output_w = operation_attributes.output_logical_shape[3];
                uint32_t input_tot_h = std::accumulate(
                    input_tensor.logical_shape().view().begin(),
                    input_tensor.logical_shape().view().end() - 1,
                    1,
                    std::multiplies<uint32_t>());
                uint32_t output_tot_h = std::accumulate(
                    operation_attributes.output_logical_shape.view().begin(),
                    operation_attributes.output_logical_shape.view().end() - 1,
                    1,
                    std::multiplies<uint32_t>());

                if (input_w != output_w && input_tot_h == output_tot_h) {
                    return PadRmShardedWidthOnlyProgramFactory{};
                }
                if (input_w == output_w) {
                    return PadRmShardedHeightOnlyProgramFactory{};
                }
                // Combined width+height padding: fall through to the default factory
            }
            return PadRmReaderWriterMultiCoreDefaultProgramFactory{};
        }
        if (operation_attributes.use_multicore) {
            return PadRmReaderWriterMultiCoreDefaultProgramFactory{};
        }
        return PadRmReaderWriterProgramFactory{};
    }
    if (input_tensor.layout() == Layout::TILE) {
        if (operation_attributes.use_multicore) {
            return PadTileMulticoreProgramFactory{};
        }
        return PadTileCoreProgramFactory{};
    }
    TT_THROW("Unsupported layout for pad");
    return {};
}

void PadDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace tt::constants;
    const auto& input_tensor = tensor_args.input;
    auto logical_rank = input_tensor.logical_shape().rank();
    auto padded_rank = input_tensor.padded_shape().rank();
    TT_FATAL(logical_rank == padded_rank, "ttnn.pad: logical and padded shapes must have the same rank");
    TT_FATAL(input_tensor.logical_shape().rank() <= 4, "ttnn.pad: input tensor rank currently must be 4 or less");
    TT_FATAL(input_tensor.storage_type() == ttnn::StorageType::DEVICE, "Operand to pad needs to be on device!");
    TT_FATAL(input_tensor.is_allocated(), "Operand to pad needs to be allocated in a buffer on device!");
    TT_FATAL(
        input_tensor.layout() == tt::tt_metal::Layout::TILE || input_tensor.layout() == tt::tt_metal::Layout::ROW_MAJOR,
        "Error");
    if (input_tensor.layout() == Layout::TILE) {
        TT_FATAL(
            (operation_attributes.input_tensor_start[0] == 0 && operation_attributes.input_tensor_start[1] == 0 &&
             operation_attributes.input_tensor_start[2] == 0 && operation_attributes.input_tensor_start[3] == 0),
            "On device padding only supports padding at end of dims");
    }
    TT_FATAL(
        input_tensor.logical_shape()[0] + operation_attributes.input_tensor_start[0] <=
            operation_attributes.output_padded_shape[0],
        "Output size cannot fit input with offset");
    TT_FATAL(
        input_tensor.logical_shape()[1] + operation_attributes.input_tensor_start[1] <=
            operation_attributes.output_padded_shape[1],
        "Output size cannot fit input with offset");
    TT_FATAL(
        input_tensor.logical_shape()[2] + operation_attributes.input_tensor_start[2] <=
            operation_attributes.output_padded_shape[2],
        "Output size cannot fit input with offset");
    TT_FATAL(
        input_tensor.logical_shape()[3] + operation_attributes.input_tensor_start[3] <=
            operation_attributes.output_padded_shape[3],
        "Output size cannot fit input with offset");

    if (input_tensor.layout() == Layout::TILE) {
        TT_FATAL(
            (operation_attributes.output_padded_shape[2] % TILE_HEIGHT == 0),
            "Can only pad tilized tensor with full tiles");
        TT_FATAL(
            (operation_attributes.output_padded_shape[3] % TILE_WIDTH == 0),
            "Can only pad tilized tensor with full tiles");
        TT_FATAL(
            input_tensor.dtype() == DataType::FLOAT32 || input_tensor.dtype() == DataType::BFLOAT16 ||
                input_tensor.dtype() == DataType::INT32 || input_tensor.dtype() == DataType::UINT32 ||
                input_tensor.dtype() == DataType::UINT16 || input_tensor.dtype() == DataType::BFLOAT8_B,
            "Cannot pad tilized tensor with specified format");
    } else if (input_tensor.layout() == Layout::ROW_MAJOR) {
        TT_FATAL(
            input_tensor.dtype() == DataType::FLOAT32 || input_tensor.dtype() == DataType::BFLOAT16 ||
                input_tensor.dtype() == DataType::INT32 || input_tensor.dtype() == DataType::UINT32 ||
                input_tensor.dtype() == DataType::UINT16,
            "Cannot pad RM tensor with specified format");
    }

    // Special conditions for sub_core_grids
    if (operation_attributes.sub_core_grids.has_value()) {
        TT_FATAL(
            input_tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "ttnn.pad: Input memory layout must be interleaved when sub_core_grids argument is provided");
        TT_FATAL(
            operation_attributes.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "ttnn.pad: Output memory layout must be interleaved when sub_core_grids argument is provided");
        TT_FATAL(
            operation_attributes.use_multicore,
            "ttnn.pad: sub_core_grids is only supported when use_multicore is true");
    }

    if (input_tensor.is_sharded()) {
        uint32_t shard_width = input_tensor.shard_spec().has_value()
                                   ? input_tensor.shard_spec().value().shape[1]
                                   : input_tensor.nd_shard_spec().value().shard_shape[-1];
        const uint32_t page_size_bytes = input_tensor.mesh_buffer().page_size();
        const uint32_t alignment_requirement =
            tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment();
        TT_FATAL(
            page_size_bytes == input_tensor.mesh_buffer().aligned_page_size(),
            "Input row-major shard width {} gives page size {} bytes, which must be aligned to {} bytes",
            shard_width,
            page_size_bytes,
            alignment_requirement);
    }

    if (operation_attributes.output_mem_config.is_sharded()) {
        uint32_t output_shard_width =
            operation_attributes.output_mem_config.shard_spec().has_value()
                ? operation_attributes.output_mem_config.shard_spec().value().shape[1]
                : operation_attributes.output_mem_config.nd_shard_spec().value().shard_shape[-1];
        uint32_t output_page_size_bytes = output_shard_width * input_tensor.element_size();
        const uint32_t alignment_requirement =
            tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment();
        TT_FATAL(
            output_page_size_bytes == tt::align(output_page_size_bytes, alignment_requirement),
            "Output row-major shard width {} gives page size {} bytes, which must be aligned to {} bytes",
            output_shard_width,
            output_page_size_bytes,
            alignment_requirement);
    }
}

tt::tt_metal::TensorSpec PadDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    return tt::tt_metal::TensorSpec(
        operation_attributes.output_logical_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            input_tensor.dtype(),
            PageConfig(input_tensor.layout()),
            operation_attributes.output_mem_config,
            operation_attributes.output_logical_shape,
            operation_attributes.output_padded_shape));
}

Tensor PadDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output.value();
    }
    const auto output_spec = compute_output_specs(operation_attributes, tensor_args);
    return create_device_tensor(output_spec, tensor_args.input.device());
}

PadDeviceOperation::tensor_return_value_t pad(
    const Tensor& input,
    const ttnn::Shape& output_logical_shape,
    const ttnn::Shape& output_padded_shape,
    const ttnn::Shape& input_tensor_start,
    float pad_value,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    bool use_multicore,
    const std::optional<ttnn::Tensor>& preallocated_output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using OperationType = PadDeviceOperation;
    const auto attributes = [&](const tt::tt_metal::MemoryConfig& mem_config, bool multicore) {
        return OperationType::operation_attributes_t{
            output_logical_shape,
            output_padded_shape,
            input_tensor_start,
            pad_value,
            mem_config,
            multicore,
            sub_core_grids};
    };
    return ttnn::operations::data_movement::launch_with_aligned_shard_rows(
        input,
        output_mem_config,
        preallocated_output,
        [&] {
            return OperationType::compute_output_specs(
                attributes(output_mem_config, use_multicore), OperationType::tensor_args_t{input, preallocated_output});
        },
        [&](const Tensor& launch_input, const std::optional<tt::tt_metal::MemoryConfig>& explicit_mem_config) {
            // A sharded input always takes a multicore factory. Keep it on one when it was moved to interleaved
            // memory: the single-core factory writes each row to one page, so it cannot write a sharded output.
            const bool multicore = use_multicore || (input.is_sharded() && !launch_input.is_sharded());
            return ttnn::device_operation::launch<OperationType>(
                attributes(explicit_mem_config.value_or(output_mem_config), multicore),
                OperationType::tensor_args_t{
                    launch_input, explicit_mem_config.has_value() ? std::nullopt : preallocated_output});
        });
}
}  // namespace ttnn::prim
