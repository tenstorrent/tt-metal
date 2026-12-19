// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "hc_sum_reduce_device_operation.hpp"

#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt::constants;
using namespace tt::tt_metal;

ttnn::device_operation::ProgramArtifacts HCSumReduceProgramFactory::create_program_artifacts(
    const HcSumReduceParams& operation_attributes, const HcSumReduceInputs& tensor_args, Tensor& output) {
    constexpr uint32_t TILE_WIDTH = 32;
    constexpr uint32_t LATENT_DIM = TILE_WIDTH;

    TT_ASSERT(output.is_allocated(), "Output buffer should be allocated on device!");

    const auto& input_tensor = tensor_args.input.mesh_tensor();
    const auto& output_tensor = output.mesh_tensor();

    const auto& ashape = tensor_args.input.padded_shape();
    auto num_output_blocks_total = tensor_args.input.padded_shape()[-1] / (TILE_WIDTH * TILE_WIDTH);

    const bool row_major = false;
    auto device_compute_with_storage_grid_size = tensor_args.input.device()->compute_with_storage_grid_size();
    const auto
        [num_cores, all_cores, core_group_1, core_group_2, num_blocks_per_core_group_1, num_blocks_per_core_group_2] =
            tt::tt_metal::split_work_to_cores(
                device_compute_with_storage_grid_size, num_output_blocks_total, row_major);

    const tt::DataFormat input_format = tt::tt_metal::datatype_to_dataformat_converter(tensor_args.input.dtype());
    const uint32_t input_tile_size = tt::tile_size(input_format);

    const tt::DataFormat output_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    const uint32_t output_tile_size = tt::tile_size(output_format);

    const tt::DataFormat intermediary_format =
        (input_format == tt::DataFormat::Float32) ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const uint32_t intermediary_tile_size = tt::tile_size(intermediary_format);

    const uint32_t dfb_num_entries = 2;

    const KernelSpecName READER{"hc_sum_reduce_reader"};
    const KernelSpecName WRITER{"hc_sum_reduce_writer"};
    const KernelSpecName COMPUTE{"hc_sum_reduce_compute"};

    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName SCALAR{"scalar"};
    const DFBSpecName INTERMED0{"intermed0"};
    const DFBSpecName INTERMED1{"intermed1"};
    const DFBSpecName INTERMED2{"intermed2"};
    const DFBSpecName OUTPUT_DFB{"output"};

    const TensorParamName INPUT{"hc_sum_reduce_input"};
    const TensorParamName OUTPUT{"hc_sum_reduce_output"};

    uint32_t g1_numcores = core_group_1.num_cores();
    std::vector<CoreCoord> cores = grid_to_cores(
        num_cores, device_compute_with_storage_grid_size.x, device_compute_with_storage_grid_size.y, row_major);

    Group<DataflowBufferSpec> dataflow_buffers = {
        // Reader writes input tiles to this
        DataflowBufferSpec{
            .unique_id = INPUT_DFB,
            .entry_size = input_tile_size,
            .num_entries = dfb_num_entries,
            .data_format_metadata = input_format,
        },
        // Reader writes scaling tile to this. We need it because the reduce LLK requires a scaling factor tile.
        DataflowBufferSpec{
            .unique_id = SCALAR,
            .entry_size = intermediary_tile_size,
            .num_entries = dfb_num_entries,
            .data_format_metadata = intermediary_format,
        },
        // Compute writes transposed tile (loopback)
        DataflowBufferSpec{
            .unique_id = INTERMED0,
            .entry_size = intermediary_tile_size,
            .num_entries = dfb_num_entries,
            .data_format_metadata = intermediary_format,
        },
        // Compute writes reduced tile for writer
        DataflowBufferSpec{
            .unique_id = INTERMED1,
            .entry_size = intermediary_tile_size,
            .num_entries = dfb_num_entries,
            .data_format_metadata = intermediary_format,
        },
        // Writer concats and writes back to compute
        DataflowBufferSpec{
            .unique_id = INTERMED2,
            .entry_size = intermediary_tile_size,
            .num_entries = dfb_num_entries,
            .data_format_metadata = intermediary_format,
        },
        // Compute transposes and writes back to writer
        DataflowBufferSpec{
            .unique_id = OUTPUT_DFB,
            .entry_size = output_tile_size,
            .num_entries = dfb_num_entries,
            .data_format_metadata = output_format,
        },
    };

    KernelSpec reader{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/experimental/ssm/hc_sum_reduce/device/kernels/reader_ssm_1d_sum_reduce.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = SCALAR,
                    .accessor_name = "scalar",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"input_num_blocks_w_per_core", "start_id", "input_num_blocks_h", "input_total_blocks_w"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/experimental/ssm/hc_sum_reduce/device/kernels/writer_ssm_1d_sum_reduce.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INTERMED1,
                    .accessor_name = "intermed1",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = INTERMED2,
                    .accessor_name = "intermed2",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB,
                    .accessor_name = "output",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"num_output_blocks_w_per_core", "start_id", "out_num_blocks_h", "out_num_blocks_w"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/experimental/ssm/hc_sum_reduce/device/kernels/ssm_1d_sum_reduce.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = SCALAR,
                    .accessor_name = "scalar",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = INTERMED0,
                    .accessor_name = "intermed0",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = INTERMED0,
                    .accessor_name = "intermed0",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = INTERMED1,
                    .accessor_name = "intermed1",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = INTERMED2,
                    .accessor_name = "intermed2",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB,
                    .accessor_name = "output",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_blocks", "input_num_blocks_h"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = operation_attributes.math_fidelity,
                .sfpu_precision_mode = Precision::Precise,
                .enable_32_bit_dest = false,
            },
    };

    ProgramSpec spec{
        .name = "hc_sum_reduce",
        .kernels = {reader, writer, compute},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
            },
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}},
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    uint32_t num_blocks_per_core = 0;
    for (uint32_t i = 0, num_blocks_written = 0; i < num_cores; i++) {
        if (i < g1_numcores) {
            num_blocks_per_core = num_blocks_per_core_group_1;
        } else {
            num_blocks_per_core = num_blocks_per_core_group_2;
        }

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            cores[i],
            {{"input_num_blocks_w_per_core", num_blocks_per_core * LATENT_DIM},
             {"start_id", num_blocks_written * LATENT_DIM},
             {"input_num_blocks_h", static_cast<uint32_t>(ashape[2] / TILE_HEIGHT)},
             {"input_total_blocks_w", static_cast<uint32_t>(ashape[-1] / TILE_WIDTH)}});

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            cores[i],
            {{"num_output_blocks_w_per_core", num_blocks_per_core},
             {"start_id", num_blocks_written},
             {"out_num_blocks_h", static_cast<uint32_t>(ashape[2] / TILE_HEIGHT)},
             {"out_num_blocks_w", static_cast<uint32_t>(ashape[-1] / (LATENT_DIM * TILE_WIDTH))}});

        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values,
            cores[i],
            {{"num_blocks", num_blocks_per_core},
             {"input_num_blocks_h", static_cast<uint32_t>(ashape[2] / TILE_HEIGHT)}});

        num_blocks_written += num_blocks_per_core;
    }

    ProgramRunArgs run_args{
        .kernel_run_args = {reader_run_args, writer_run_args, compute_run_args},
        .tensor_args = {{INPUT, input_tensor}, {OUTPUT, output_tensor}},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim
