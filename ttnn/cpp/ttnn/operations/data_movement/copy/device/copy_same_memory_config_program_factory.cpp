// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "copy_device_operation.hpp"

#include <cmath>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/compute_hardware_config.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

namespace ttnn::prim {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace m2 = tt::tt_metal;

namespace {

constexpr const char* KERNEL_READER_UNARY_START_ID =
    "ttnn/cpp/ttnn/operations/data_movement/copy/device/kernels/reader_unary_start_id.cpp";
constexpr const char* KERNEL_READER_RM_SHARDED =
    "ttnn/cpp/ttnn/operations/data_movement/copy/device/kernels/reader_unary_stick_start_id.cpp";
constexpr const char* KERNEL_READER_RM_INTERLEAVED =
    "ttnn/cpp/ttnn/kernel/dataflow/reader_unary_stick_layout_interleaved_start_id.cpp";
constexpr const char* KERNEL_WRITER_UNARY_START_ID =
    "ttnn/cpp/ttnn/operations/data_movement/copy/device/kernels/writer_unary_start_id.cpp";
constexpr const char* KERNEL_WRITER_RM_SHARDED =
    "ttnn/cpp/ttnn/operations/data_movement/copy/device/kernels/writer_unary_stick_start_id.cpp";
constexpr const char* KERNEL_WRITER_RM_INTERLEAVED =
    "ttnn/cpp/ttnn/kernel/dataflow/writer_unary_stick_layout_interleaved_start_id_metal2.cpp";
constexpr const char* KERNEL_COMPUTE_ELTWISE_COPY =
    "ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/compute/eltwise_copy_metal2.cpp";

}  // namespace

ttnn::device_operation::ProgramArtifacts CopyDeviceOperation::SameMemoryConfig::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    const Tensor& input = tensor_args.input;
    const bool backwards = operation_attributes.backwards;

    const bool tilized = output.layout() == Layout::TILE;
    const bool sharded = input.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED;
    // Both the tilized and the row-major (stick) reader/writer kernels use the unified
    // TensorAccessor, which addresses interleaved and sharded tensors transparently.
    const tt::DataFormat input_cb_data_format = datatype_to_dataformat_converter(input.dtype());
    uint32_t input_unit_size =
        tilized ? tt::tile_size(input_cb_data_format) : input.padded_shape()[-1] * input.element_size();
    const uint32_t full_input_row = input_unit_size;
    if (sharded && !tilized) {
        input_unit_size = input.memory_config().shard_spec()->shape[1] * input.element_size();
    }
    const tt::DataFormat output_cb_data_format = datatype_to_dataformat_converter(output.dtype());
    uint32_t output_unit_size =
        tilized ? tt::tile_size(output_cb_data_format) : output.padded_shape()[-1] * output.element_size();
    const uint32_t full_output_row = output_unit_size;
    if (sharded && !tilized) {
        output_unit_size = output.memory_config().shard_spec()->shape[1] * output.element_size();
    }

    const bool convert_dtype = input_cb_data_format != output_cb_data_format;

    const uint32_t num_units =
        tilized ? output.physical_volume() / TILE_HW : output.physical_volume() / output.padded_shape()[-1];

    MeshDevice* device = output.device();

    const CoreCoord compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    const uint32_t num_cores_x = compute_with_storage_grid_size.x;
    const uint32_t num_cores_y = compute_with_storage_grid_size.y;
    const auto
        [num_cores, all_cores, core_group_1, core_group_2, num_units_per_core_group_1, num_units_per_core_group_2] =
            split_work_to_cores(compute_with_storage_grid_size, num_units);

    const m2::DFBSpecName IN{"in"};    // legacy c_0
    const m2::DFBSpecName OUT{"out"};  // legacy c_16, only when converting dtype
    const m2::TensorParamName INPUT{"input"};
    const m2::TensorParamName OUTPUT{"output"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::KernelSpecName COMPUTE{"compute"};

    const uint32_t num_input_units = 2;
    const uint32_t input_alignment = input.mesh_buffer().alignment();
    const uint32_t aligned_input_unit_size = tt::align(input_unit_size, input_alignment);
    m2::Group<m2::DataflowBufferSpec> dataflow_buffers{m2::DataflowBufferSpec{
        .unique_id = IN,
        .entry_size = aligned_input_unit_size,
        .num_entries = num_input_units,
        .data_format_metadata = input_cb_data_format,
    }};

    if (convert_dtype) {
        const uint32_t num_output_units = 2;
        const uint32_t output_alignment = output.mesh_buffer().alignment();
        const uint32_t aligned_output_unit_size = tt::align(output_unit_size, output_alignment);
        dataflow_buffers.push_back(m2::DataflowBufferSpec{
            .unique_id = OUT,
            .entry_size = aligned_output_unit_size,
            .num_entries = num_output_units,
            .data_format_metadata = output_cb_data_format,
        });
    }

    m2::KernelSpec::CompilerOptions::Defines kernel_defines;
    if (backwards) {
        kernel_defines["BACKWARDS"] = "1";
    }

    m2::Group<std::string> reader_rta_names;
    m2::Group<std::string> writer_rta_names;
    if (tilized) {
        reader_rta_names = {"num_tiles", "start_id"};
        writer_rta_names = {"num_tiles", "start_id"};
    } else if (sharded) {
        reader_rta_names = {"stick_size", "num_sticks", "start_id", "num_shards"};
        writer_rta_names = {"stick_size", "num_sticks", "start_id", "num_shards"};
    } else {
        reader_rta_names = {"stick_size", "num_sticks", "start_id"};
        writer_rta_names = {"stick_size", "num_sticks", "start_id"};
    }

    m2::KernelSpec reader{
        .unique_id = READER,
        .source = tilized ? KERNEL_READER_UNARY_START_ID
                          : (sharded ? KERNEL_READER_RM_SHARDED : KERNEL_READER_RM_INTERLEAVED),
        .compiler_options = {.defines = kernel_defines},
        .dfb_bindings =
            {
                m2::DFBBinding{
                    .dfb_spec_name = IN, .accessor_name = "in0", .endpoint_type = m2::DFBEndpointType::PRODUCER},
            },
        .tensor_bindings = {m2::TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
        .runtime_arg_schema = {.runtime_arg_names = std::move(reader_rta_names)},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    m2::KernelSpec writer{
        .unique_id = WRITER,
        .source = tilized ? KERNEL_WRITER_UNARY_START_ID
                          : (sharded ? KERNEL_WRITER_RM_SHARDED : KERNEL_WRITER_RM_INTERLEAVED),
        .compiler_options = {.defines = kernel_defines},
        .dfb_bindings =
            {
                m2::DFBBinding{
                    .dfb_spec_name = convert_dtype ? OUT : IN,
                    .accessor_name = "out0",
                    .endpoint_type = m2::DFBEndpointType::CONSUMER},
            },
        .tensor_bindings = {m2::TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .runtime_arg_schema = {.runtime_arg_names = std::move(writer_rta_names)},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    m2::KernelRunArgs reader_run_args{.kernel = READER};
    m2::KernelRunArgs writer_run_args{.kernel = WRITER};
    m2::KernelRunArgs compute_run_args{.kernel = COMPUTE};

    uint32_t start_id = backwards ? num_units - 1 : 0;

    const uint32_t g1_numcores = core_group_1.num_cores();
    const std::vector<CoreCoord> cores = grid_to_cores(num_cores, num_cores_x, num_cores_y, false);

    for (uint32_t i = 0; i < cores.size(); ++i) {
        const CoreCoord& core = cores.at(i);
        const uint32_t num_units_per_core = i < g1_numcores ? num_units_per_core_group_1 : num_units_per_core_group_2;

        if (tilized) {
            m2::AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values, core, {{"num_tiles", num_units_per_core}, {"start_id", start_id}});
            m2::AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values, core, {{"num_tiles", num_units_per_core}, {"start_id", start_id}});
        } else {
            m2::AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"stick_size", input_unit_size}, {"num_sticks", num_units_per_core}, {"start_id", start_id}});
            m2::AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"stick_size", output_unit_size}, {"num_sticks", num_units_per_core}, {"start_id", start_id}});
            if (sharded) {
                reader_run_args.runtime_arg_values["num_shards"][core] = full_input_row / input_unit_size;
                writer_run_args.runtime_arg_values["num_shards"][core] = full_output_row / output_unit_size;
            }
        }
        if (convert_dtype) {
            compute_run_args.runtime_arg_values["per_core_tile_cnt"][core] = num_units_per_core;
        }
        if (backwards) {
            start_id -= num_units_per_core;
        } else {
            start_id += num_units_per_core;
        }
    }

    m2::Group<m2::KernelSpec> kernels{std::move(reader), std::move(writer)};
    m2::Group<m2::KernelSpecName> work_unit_kernels{READER, WRITER};
    if (convert_dtype) {
        // ComputeHardwareConfig's defaults match the legacy ComputeConfigDescriptor{}; legacy compute builds at O3.
        // fp32 -> bf16 (the predicate excludes Quasar) keeps full fp32 in a 32-bit DEST so the SFPU typecast
        // rounds ties to even.
        m2::ComputeHardwareConfig compute_hw{};
        const bool round_fp32_to_bf16 = ttnn::operations::data_movement::datacopy_rounds_fp32_to_bf16(
            input.device()->arch(), input_cb_data_format, output_cb_data_format);
        if (round_fp32_to_bf16) {
            // UnpackToDest keeps full fp32 in DEST (UnpackToSrc truncates it to tf32); the ROUND_FP32_TO_BF16
            // kernel then rounds to bf16 with the SFPU typecast.
            compute_hw.enable_32_bit_dest = true;
            compute_hw.unpack_modes = m2::ComputeHardwareConfig::ComputeUnpackModes{{IN, m2::UnpackMode::UnpackToDest}};
        }
        kernels.push_back(m2::KernelSpec{
            .unique_id = COMPUTE,
            .source = KERNEL_COMPUTE_ELTWISE_COPY,
            .compiler_options =
                {.defines = round_fp32_to_bf16 ? m2::KernelSpec::CompilerOptions::Defines{{"ROUND_FP32_TO_BF16", "1"}}
                                               : m2::KernelSpec::CompilerOptions::Defines{},
                 .opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {
                    m2::DFBBinding{
                        .dfb_spec_name = IN, .accessor_name = "in", .endpoint_type = m2::DFBEndpointType::CONSUMER},
                    m2::DFBBinding{
                        .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::PRODUCER},
                },
            .runtime_arg_schema = {.runtime_arg_names = {"per_core_tile_cnt"}},
            .hw_config = std::move(compute_hw),
        });
        work_unit_kernels.push_back(COMPUTE);
    }

    m2::ProgramSpec spec{
        .name = "copy_same_memory_config",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                m2::TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()},
                m2::TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units = {m2::WorkUnitSpec{
            .name = "main", .kernels = std::move(work_unit_kernels), .target_nodes = all_cores}},
    };

    m2::ProgramRunArgs run_params;
    run_params.kernel_run_args.push_back(std::move(reader_run_args));
    run_params.kernel_run_args.push_back(std::move(writer_run_args));
    if (convert_dtype) {
        run_params.kernel_run_args.push_back(std::move(compute_run_args));
    }
    run_params.tensor_args.emplace(INPUT, m2::TensorArgument{input.mesh_tensor()});
    run_params.tensor_args.emplace(OUTPUT, m2::TensorArgument{output.mesh_tensor()});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_params)};
}

}  // namespace ttnn::prim
