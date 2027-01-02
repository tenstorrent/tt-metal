// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "copy_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"  // common_tm_bw_model
#include "ttnn/tensor/tensor_ops.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace ttnn::prim {

namespace CMAKE_UNIQUE_NAMESPACE {
bool can_use_specialized_factory(const CopyParams& operation_attributes, const CopyInputs& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    if (input_tensor.memory_config().memory_layout() == TensorMemoryLayout::ND_SHARDED ||
        operation_attributes.output_mem_config.memory_layout() == TensorMemoryLayout::ND_SHARDED) {
        return false;
    }
    if (input_tensor.memory_config() != operation_attributes.output_mem_config) {
        return false;
    }

    const bool tilized = input_tensor.layout() == Layout::TILE;
    const tt::DataFormat input_cb_data_format = datatype_to_dataformat_converter(input_tensor.dtype());
    const tt::DataFormat output_cb_data_format = datatype_to_dataformat_converter(operation_attributes.output_dtype);
    const bool convert_dtype = input_cb_data_format != output_cb_data_format;

    uint32_t input_unit_size =
        tilized ? tt::tile_size(input_cb_data_format) : input_tensor.padded_shape()[-1] * input_tensor.element_size();
    const bool sharded = input_tensor.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED;
    if (sharded && !tilized) {
        input_unit_size = input_tensor.memory_config().shard_spec()->shape[1] * input_tensor.element_size();
    }

    const uint32_t input_alignment = input_tensor.mesh_buffer().alignment();
    const uint32_t aligned_input_unit_size = tt::align(input_unit_size, input_alignment);
    constexpr uint32_t num_input_units = 2;
    uint32_t total_cb_size = num_input_units * aligned_input_unit_size;

    if (convert_dtype) {
        uint32_t output_unit_size = tilized ? tt::tile_size(output_cb_data_format)
                                            : input_tensor.padded_shape()[-1] * tt::datum_size(output_cb_data_format);
        if (sharded && !tilized) {
            output_unit_size =
                input_tensor.memory_config().shard_spec()->shape[1] * tt::datum_size(output_cb_data_format);
        }
        const uint32_t output_alignment = input_alignment;
        const uint32_t aligned_output_unit_size = tt::align(output_unit_size, output_alignment);
        constexpr uint32_t num_output_units = 2;
        total_cb_size += num_output_units * aligned_output_unit_size;
    }

    MeshDevice* device = input_tensor.device();
    const uint32_t max_l1_size =
        device->l1_size_per_core() - device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);

    return total_cb_size < max_l1_size;  // Check that the CB does not cause OOM error. Otherwise, use the default
                                         // factories which can avoid this.
}
}  // namespace CMAKE_UNIQUE_NAMESPACE

CopyDeviceOperation::program_factory_t CopyDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (CMAKE_UNIQUE_NAMESPACE::can_use_specialized_factory(operation_attributes, tensor_args)) {
        return SameMemoryConfig{};
    }
    if (tensor_args.input.layout() == Layout::ROW_MAJOR) {
        return DefaultRowMajor{};
    }
    return DefaultTilized{};
}

void CopyDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace tt::constants;

    const Tensor& input_tensor_a = tensor_args.input;
    const auto is_supported_dtype = [](DataType dtype) {
        return dtype == DataType::BFLOAT16 or dtype == DataType::BFLOAT8_B or dtype == DataType::FLOAT32 or
               dtype == DataType::BFLOAT4_B or dtype == DataType::UINT32 or dtype == DataType::INT32 or
               dtype == DataType::UINT16 or dtype == DataType::UINT8 or dtype == DataType::FP8_E4M3 or
               tt::tt_metal::is_mx(dtype);
    };
    TT_FATAL(
        is_supported_dtype(input_tensor_a.dtype()),
        "ttnn.copy only supports float, bfloat, fp8_e4m3, MX, int32, uint32, uint16 and uint8 inputs but got {}",
        input_tensor_a.dtype());
    TT_FATAL(
        is_supported_dtype(operation_attributes.output_dtype),
        "ttnn.copy only supports float, bfloat, fp8_e4m3, MX, int32, uint32, uint16 and uint8 outputs but got {}",
        operation_attributes.output_dtype);
    // An MX copy of the same dtype moves whole tiles from reader to writer. A change to or from MX would go through
    // the compute kernel, which has no MX support here.
    TT_FATAL(
        input_tensor_a.dtype() == operation_attributes.output_dtype or
            (not tt::tt_metal::is_mx(input_tensor_a.dtype()) and
             not tt::tt_metal::is_mx(operation_attributes.output_dtype)),
        "ttnn.copy cannot change the dtype to or from an MX dtype ({} -> {}); an MX tensor can only be copied into one "
        "of the same dtype. Use ttnn.typecast to convert it.",
        input_tensor_a.dtype(),
        operation_attributes.output_dtype);
    TT_FATAL(
        ttnn::operations::data_movement::is_datacopy_safe_dtype_conversion(
            input_tensor_a.dtype(), operation_attributes.output_dtype),
        "ttnn.copy: datacopy cannot convert {} -> {} (reinterprets bits); use ttnn.typecast.",
        input_tensor_a.dtype(),
        operation_attributes.output_dtype);
    TT_FATAL(input_tensor_a.storage_type() == StorageType::DEVICE, "Operands to copy need to be on device!");
    TT_FATAL(input_tensor_a.is_allocated(), "Operands to copy need to be allocated in buffers on device!");
    TT_FATAL(
        !operation_attributes.output_mem_config.is_sharded() ||
            !operations::data_movement::has_non_default_tile_padding(input_tensor_a),
        "Tiles are copied in order onto the sharded output's default tile grid, so the input's padded shape {} must be "
        "the default one for its logical shape {}; ttnn.copy and ttnn.to_memory_config rebuild it",
        input_tensor_a.padded_shape(),
        input_tensor_a.logical_shape());

    // Determine the actual output dtype based on preallocated output if present
    DataType output_dtype = operation_attributes.output_dtype;
    if (tensor_args.preallocated_output.has_value()) {
        const Tensor& out_tensor = tensor_args.preallocated_output.value();
        TT_FATAL(
            out_tensor.logical_shape() == input_tensor_a.logical_shape(),
            "Input tensor shape {} does not match output tensor shape {}",
            input_tensor_a.logical_shape(),
            out_tensor.logical_shape());
        TT_FATAL(
            input_tensor_a.layout() == out_tensor.layout(),
            "Input tensor layout ({}) must equal output tensor layout ({})",
            input_tensor_a.layout(),
            out_tensor.layout());

        TT_FATAL(
            out_tensor.memory_config() == operation_attributes.output_mem_config,
            "Mismatched output memory config. Check to see if the preallocated output tensor has a different shard "
            "spec than the one specified in the passed-in memory config.");
        TT_FATAL(
            input_tensor_a.layout() != Layout::TILE || input_tensor_a.is_sharded() || out_tensor.is_sharded() ||
                out_tensor.padded_shape() == input_tensor_a.padded_shape() ||
                (!operations::data_movement::padding_tiles_precede_data(input_tensor_a) &&
                 !operations::data_movement::has_non_default_tile_padding(out_tensor)),
            "Interleaved tiles are copied in order, so the output tensor's padded shape {} must equal the input "
            "tensor's padded shape {}",
            out_tensor.padded_shape(),
            input_tensor_a.padded_shape());
        TT_FATAL(out_tensor.dtype() == operation_attributes.output_dtype, "Mismatched output dtype");
        TT_FATAL(out_tensor.storage_type() == StorageType::DEVICE, "Output tensor needs to be on device!");
        TT_FATAL(out_tensor.is_allocated(), "Output tensor needs to be allocated in buffers on device!");
        TT_FATAL(
            out_tensor.device() == input_tensor_a.device(),
            "Output tensor needs to be on the same device as the input tensor!");
        // Use the preallocated output's dtype for subsequent validation
        output_dtype = out_tensor.dtype();
    }

    // Check if dtype conversion is supported (only on TILE layout)
    if (output_dtype != input_tensor_a.dtype()) {
        TT_FATAL(input_tensor_a.layout() == Layout::TILE, "Only tile layout supports dtype conversion");
    }

    // Check that the tile shape is the same for the input and output tensors
    if (input_tensor_a.layout() == Layout::TILE) {
        const auto output_tile = tensor_args.preallocated_output.has_value()
                                     ? tensor_args.preallocated_output.value().tensor_spec().tile()
                                     : tt::tt_metal::TensorLayout(
                                           output_dtype,
                                           tt::tt_metal::PageConfig(input_tensor_a.layout()),
                                           operation_attributes.output_mem_config)
                                           .get_tile();
        TT_FATAL(
            input_tensor_a.tensor_spec().tile().get_tile_shape() == output_tile.get_tile_shape(),
            "Input and output tensors must have the same tile shape when layout is TILE");
    }
}

ttsl::hash::hash_t CopyDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // On Quasar the row-major program picks its kernels by the L1 that is free when it is built, so two calls with
    // the same specs can need different programs. A preallocated output has the memory config and data type of
    // the attributes (validate_on_program_cache_miss), so the attributes describe the output in both cases.
    std::uint32_t whole_rows_per_batch = 0;
    if (tensor_args.input.device()->arch() == tt::ARCH::QUASAR &&
        std::holds_alternative<DefaultRowMajor>(select_program_factory(operation_attributes, tensor_args))) {
        whole_rows_per_batch =
            DefaultRowMajor::whole_row_plan(
                tensor_args.input, operation_attributes.output_mem_config, operation_attributes.output_dtype)
                .rows_per_batch;
    }
    return tt::tt_metal::operation::hash_operation<CopyDeviceOperation>(
        operation_attributes, tensor_args, whole_rows_per_batch);
}

CopyDeviceOperation::spec_return_value_t CopyDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output->tensor_spec();
    }

    const Tensor& input_tensor = tensor_args.input;

    auto output_layout = tt::tt_metal::TensorLayout(
        operation_attributes.output_dtype,
        tt::tt_metal::PageConfig(input_tensor.layout()),
        operation_attributes.output_mem_config);
    // We need to account for the fact that the output tensor may have a different padded_shape due to having a
    // different shard_spec. Interleaved tiles are copied in order, though, so between interleaved tensors the output
    // keeps the input's padded shape when a whole padding tile comes before a data tile: those would otherwise shift
    // every later tile row. When they all come last, the default padded shape's pages are already a prefix.
    const bool interleaved_tile_copy = input_tensor.layout() == Layout::TILE && !input_tensor.is_sharded() &&
                                       !operation_attributes.output_mem_config.is_sharded() &&
                                       operations::data_movement::padding_tiles_precede_data(input_tensor);
    auto output_padded_shape = interleaved_tile_copy ? input_tensor.padded_shape()
                                                     : output_layout.compute_padded_shape(input_tensor.logical_shape());
    return {tt::tt_metal::TensorSpec(
        input_tensor.logical_shape(),
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            operation_attributes.output_dtype,
            tt::tt_metal::PageConfig(input_tensor.layout()),
            operation_attributes.output_mem_config,
            input_tensor.logical_shape(),
            output_padded_shape))};
}

tt::tt_metal::operation::OpPerformanceModelGeneral<std::vector<Tensor>>
CopyDeviceOperation::create_op_performance_model(
    const std::vector<Tensor>& input_tensors,
    const std::vector<std::optional<const Tensor>>& /*optional_input_tensors*/,
    std::vector<Tensor>& output_tensors) {
    const auto& input_tensor = input_tensors.at(0);
    const auto& output_tensor = output_tensors.at(0);
    const int ideal_dev_clock_cycles = ttnn::operations::data_movement::common_tm_bw_model(input_tensor, output_tensor);
    tt::tt_metal::operation::OpPerformanceModelGeneral<std::vector<Tensor>> result(
        input_tensors, output_tensors, ideal_dev_clock_cycles);
    return result;
}

CopyDeviceOperation::tensor_return_value_t CopyDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output.value();
    }
    const Tensor& input_tensor = tensor_args.input;
    const spec_return_value_t spec = compute_output_specs(operation_attributes, tensor_args);
    return create_device_tensor(spec, input_tensor.device());
}

CopyDeviceOperation::tensor_return_value_t copy(
    const Tensor& input,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const tt::tt_metal::DataType& output_dtype,
    const std::optional<Tensor>& preallocated_output,
    bool backwards) {
    return ttnn::device_operation::launch<CopyDeviceOperation>(
        CopyParams{output_mem_config, output_dtype, backwards}, CopyInputs{input, preallocated_output});
}

}  // namespace ttnn::prim
