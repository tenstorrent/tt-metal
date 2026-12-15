// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fused_rmsnorm_pre_all_gather_device_operation.hpp"

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt_stl/fmt.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

ttnn::device_operation::ProgramArtifacts FusedRMSNormPreAllGatherProgramFactory::create_program_artifacts(
    const FusedRmsnormPreAllGatherParams& operation_attributes,
    const FusedRmsnormPreAllGatherInputs& tensor_args,
    Tensor& output_tensor) {
    using namespace tt::constants;
    using namespace tt::tt_metal;

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName REDUCE_SCALAR_DFB{"reduce_scalar"};
    const DFBSpecName INTERMEDIATE_DFB{"intermediate"};
    const DFBSpecName OUTPUT_DFB{"output"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    const auto& input_tensor = tensor_args.input_tensor;
    const auto& compute_kernel_config = operation_attributes.compute_kernel_config;

    const auto& input_shape = input_tensor.padded_shape();
    const uint32_t W = input_shape[-1];
    const uint32_t folded_H = input_tensor.physical_volume() / W;

    const uint32_t num_tile_cols = W / TILE_WIDTH;
    const uint32_t num_tile_rows = folded_H / TILE_HEIGHT;
    log_debug(tt::LogOp, "W: {}", W);
    log_debug(tt::LogOp, "folded_H: {}", folded_H);
    log_debug(tt::LogOp, "num_tile_rows: {}", num_tile_rows);
    log_debug(tt::LogOp, "num_tile_cols: {}", num_tile_cols);

    ////////////////////////////////////////////////////////////////////////////
    //                       Device Setup
    //////////////////////////////////////////////////////////////////////////
    MeshDevice* device = input_tensor.device();
    const auto grid_size = device->compute_with_storage_grid_size();
    const auto core_grid = CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    const CoreRangeSet core_grid_set(core_grid);
    const uint32_t num_cores = core_grid.size();

    ////////////////////////////////////////////////////////////////////////////
    //                Dataflow Buffer Data Format Setup
    //////////////////////////////////////////////////////////////////////////
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), compute_kernel_config);

    const uint32_t dst_reg_count = get_dest_reg_count(compute_kernel_config);

    tt::DataFormat input_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    tt::DataFormat output_data_format = tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());
    tt::DataFormat reduce_scalar_data_format =
        (input_tensor.dtype() == DataType::FLOAT32) ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    tt::DataFormat intermediate_data_format = tt::DataFormat::Float32;
    uint32_t input_tile_size = tt::tile_size(input_data_format);
    uint32_t output_tile_size = tt::tile_size(output_data_format);
    uint32_t intermediate_tile_size = tt::tile_size(intermediate_data_format);
    uint32_t reduce_scalar_tile_size = tt::tile_size(reduce_scalar_data_format);

    log_debug(tt::LogOp, "input_data_format: {}", input_data_format);
    log_debug(tt::LogOp, "output_data_format: {}", output_data_format);
    log_debug(tt::LogOp, "intermediate_data_format: {}", intermediate_data_format);
    log_debug(tt::LogOp, "math_fidelity: {}", math_fidelity);
    log_debug(tt::LogOp, "math_approx_mode: {}", math_approx_mode);
    log_debug(tt::LogOp, "fp32_dest_acc_en: {}", fp32_dest_acc_en);
    log_debug(tt::LogOp, "dst_reg_count: {}", dst_reg_count);

    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////

    /*
    DFB input: input
    DFB reduce_scalar: reduce scalar
    DFB intermediate: partial sum
    DFB output: output
    */
    const uint32_t output_tiles_per_row = 1;

    const uint32_t double_buffer_constant = 2;
    const uint32_t input_dfb_num_tiles = dst_reg_count * double_buffer_constant;
    const uint32_t reduce_scalar_dfb_num_tiles = 1;
    const uint32_t intermediate_dfb_num_tiles = 1;
    const uint32_t output_dfb_num_tiles = output_tiles_per_row * double_buffer_constant;

    const uint32_t num_tile_rows_per_core = tt::div_up(num_tile_rows, num_cores);

    log_debug(tt::LogOp, "num_cores: {}", num_cores);
    log_debug(tt::LogOp, "grid_size: {}", grid_size);
    log_debug(tt::LogOp, "core_grid: {}", core_grid);
    log_debug(tt::LogOp, "num_tile_rows_per_core: {}", num_tile_rows_per_core);

    const auto* compute_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/transformer/fused_distributed_rmsnorm/device/kernels/compute/"
        "rmsnorm_pre_allgather.cpp";

    const auto cores = corerange_to_cores(core_grid, num_cores, true);

    ////////////////////////////////////////////////////////////////////////////
    //                      Build ProgramSpec
    ////////////////////////////////////////////////////////////////////////////
    // Reader kernel
    KernelSpec reader_spec{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/fused_distributed_rmsnorm/device/kernels/dataflow/"
            "rms_pre_allgather_reader.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = REDUCE_SCALAR_DFB,
                    .accessor_name = "reduce_scalar",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = INPUT,
                    .accessor_name = "input",
                },
            },
        .compile_time_args =
            {
                {"num_tile_cols", num_tile_cols},
                {"block_size", dst_reg_count},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"tile_row_start", "tile_row_end"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    // Writer kernel
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/fused_distributed_rmsnorm/device/kernels/dataflow/"
            "rms_pre_allgather_writer.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB,
                    .accessor_name = "output",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = OUTPUT,
                    .accessor_name = "output",
                },
            },
        .compile_time_args =
            {
                {"output_tiles_per_row", output_tiles_per_row},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"tile_row_start", "tile_row_end"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Compute kernel
    auto compute_hw_config = ttnn::to_compute_hardware_config(compute_kernel_config);
    if (fp32_dest_acc_en) {
        // The partial sum is Float32; it unpacks to SrcA/B as before.
        compute_hw_config.unpack_modes.emplace(INTERMEDIATE_DFB, UnpackMode::UnpackToSrc);
    }
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = compute_kernel_file,
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = REDUCE_SCALAR_DFB,
                    .accessor_name = "reduce_scalar",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = INTERMEDIATE_DFB,
                    .accessor_name = "intermediate",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = INTERMEDIATE_DFB,
                    .accessor_name = "intermediate",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB,
                    .accessor_name = "output",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .compile_time_args =
            {
                {"num_tile_cols", num_tile_cols},
                {"block_size", dst_reg_count},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_tile_rows_to_process"}},
        .hw_config = compute_hw_config,
    };

    // Build runtime args per core
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
        CoreCoord core = cores.at(core_id);

        const uint32_t tile_row_start = std::min(core_id * num_tile_rows_per_core, num_tile_rows);
        const uint32_t tile_row_end = std::min(tile_row_start + num_tile_rows_per_core, num_tile_rows);
        const uint32_t num_tile_rows_to_process = tile_row_end - tile_row_start;

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"tile_row_start", tile_row_start}, {"tile_row_end", tile_row_end}});

        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values, core, {{"num_tile_rows_to_process", num_tile_rows_to_process}});

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"tile_row_start", tile_row_start}, {"tile_row_end", tile_row_end}});
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Build DataflowBufferSpecs
    ////////////////////////////////////////////////////////////////////////////
    Group<DataflowBufferSpec> dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = INPUT_DFB,
            .entry_size = input_tile_size,
            .num_entries = input_dfb_num_tiles,
            .data_format_metadata = input_data_format,
        },
        DataflowBufferSpec{
            .unique_id = REDUCE_SCALAR_DFB,
            .entry_size = reduce_scalar_tile_size,
            .num_entries = reduce_scalar_dfb_num_tiles,
            .data_format_metadata = reduce_scalar_data_format,
        },
        DataflowBufferSpec{
            .unique_id = INTERMEDIATE_DFB,
            .entry_size = intermediate_tile_size,
            .num_entries = intermediate_dfb_num_tiles,
            .data_format_metadata = intermediate_data_format,
        },
        DataflowBufferSpec{
            .unique_id = OUTPUT_DFB,
            .entry_size = output_tile_size,
            .num_entries = output_dfb_num_tiles,
            .data_format_metadata = output_data_format,
        },
    };

    ProgramSpec spec{
        .name = "fused_rmsnorm_pre_all_gather",
        .kernels = {std::move(reader_spec), std::move(writer_spec), std::move(compute_spec)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_tensor.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.mesh_tensor().tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, WRITER, COMPUTE},
                    .target_nodes = core_grid_set,
                },
            },
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.reserve(3);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.kernel_run_args.push_back(std::move(compute_run_args));
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::experimental::prim
