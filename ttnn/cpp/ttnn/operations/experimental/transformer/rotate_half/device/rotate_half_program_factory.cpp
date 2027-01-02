// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "rotate_half_device_operation.hpp"

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

ttnn::device_operation::ProgramArtifacts RotateHalfDeviceOperation::RotateHalfProgramFactory::create_program_artifacts(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& input,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt::constants;

    const CoreCoord core({0, 0});
    const CoreRangeSet core_range(CoreRange(core, core));

    Tensor& output = tensor_return_value;

    // The Metal 2.0 binding layer works with the Metalium tensor type; extract once.
    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& output_mesh_tensor = output.mesh_tensor();

    const tt::DataFormat dfb_data_format = datatype_to_dataformat_converter(input.dtype());
    const uint32_t single_tile_size = tt::tile_size(dfb_data_format);

    const uint32_t num_tiles = input.physical_volume() / TILE_HW;
    const uint32_t num_rows = input.physical_volume() / input.padded_shape()[-1] / TILE_HEIGHT;
    const uint32_t half_row_size = input.padded_shape()[-1] / TILE_WIDTH / 2;

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    // Used for half of tensor that is negated
    const DFBSpecName SRC_MUL{"src_mul"};
    // Used for half of tensor that is not negated: the reader fills it and the writer drains it directly
    const DFBSpecName NO_MUL{"no_mul"};
    const DFBSpecName OUTPUT_MUL{"output_mul"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    const uint32_t num_input_tiles = 2;
    DataflowBufferSpec src_mul_dfb{
        .unique_id = SRC_MUL,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = dfb_data_format,
    };

    DataflowBufferSpec no_mul_dfb{
        .unique_id = NO_MUL,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = dfb_data_format,
    };

    const uint32_t num_output_tiles = 2;
    DataflowBufferSpec output_mul_dfb{
        .unique_id = OUTPUT_MUL,
        .entry_size = single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = dfb_data_format,
    };

    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotate_half/device/kernels/dataflow/"
            "reader_rotate_half_interleaved_start_id.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = NO_MUL,
                    .accessor_name = "in_no_mul",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = SRC_MUL,
                    .accessor_name = "in_mul",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = INPUT,
                    .accessor_name = "src",
                },
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_rows", "half_row_size", "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotate_half/device/kernels/dataflow/"
            "writer_rotate_half_interleaved_start_id.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = NO_MUL,
                    .accessor_name = "out_no_mul",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_MUL,
                    .accessor_name = "out_mul",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = OUTPUT,
                    .accessor_name = "dst",
                },
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_rows", "half_row_width", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Float32 keeps its full precision only when it is unpacked straight to a 32-bit Dest; SrcA would truncate it.
    const bool is_float32 = dfb_data_format == tt::DataFormat::Float32;
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    if (is_float32) {
        unpack_modes.emplace(SRC_MUL, UnpackMode::UnpackToDest);
    }

    KernelSpec compute{
        .unique_id = COMPUTE,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotate_half/device/kernels/compute/"
            "rotate_half_negate.cpp",
        // The legacy compute descriptor resolved to O3; Metal 2.0 defaults every kernel to O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = SRC_MUL,
                    .accessor_name = "in",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_MUL,
                    .accessor_name = "out",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = is_float32, .unpack_modes = std::move(unpack_modes)},
    };

    KernelRunArgs reader_run_args{
        .kernel = READER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            core, {{"num_rows", num_rows}, {"half_row_size", half_row_size}, {"start_id", 0u}}),
    };
    KernelRunArgs writer_run_args{
        .kernel = WRITER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            core, {{"num_rows", num_rows}, {"half_row_width", half_row_size}, {"start_id", 0u}}),
    };
    KernelRunArgs compute_run_args{
        .kernel = COMPUTE,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(core, {{"num_tiles", num_tiles / 2}}),
    };

    ProgramSpec spec{
        .name = "rotate_half",
        .kernels = {reader, writer, compute},
        .dataflow_buffers = {src_mul_dfb, no_mul_dfb, output_mul_dfb},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_mesh_tensor.tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "rotate_half",
                    .kernels = {READER, WRITER, COMPUTE},
                    .target_nodes = core_range,
                },
            },
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args = {
        {INPUT, input_mesh_tensor},
        {OUTPUT, output_mesh_tensor},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::experimental::prim
