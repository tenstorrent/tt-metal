// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <optional>
#include <vector>

#include <string>
#include <utility>

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/reduction/deepseek_moe_fast_reduce_nc/device/deepseek_moe_fast_reduce_nc_program_factory.hpp"

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

ttnn::device_operation::ProgramArtifacts DeepseekMoEFastReduceNCProgramFactory::create_program_artifacts(
    const DeepseekMoEFastReduceNCParams& operation_attributes,
    const DeepseekMoEFastReduceNCInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value) {
    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////
    auto* device = tensor_args.input_tensor.device();

    // Resource names. Function-local so the unity build cannot collide them with another op's.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_GROUP_1{"compute_group_1"};
    const KernelSpecName COMPUTE_GROUP_2{"compute_group_2"};
    const DFBSpecName INPUT_DFB{"in"};
    const DFBSpecName ZERO_DFB{"zero"};
    const DFBSpecName OUTPUT_DFB{"out"};
    const TensorParamName INPUT{"input"};

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    const ttnn::Tensor& input_tensor = tensor_args.input_tensor;
    const auto& input_shape = input_tensor.padded_shape();
    const uint32_t input_rank = input_shape.rank();

    const std::vector<ttnn::Tensor>& output_tensors = tensor_return_value;

    const uint32_t reduction_dim = operation_attributes.dim;

    const uint32_t num_tile_elements = tt::constants::TILE_HEIGHT * tt::constants::TILE_WIDTH;
    const uint32_t input_tensor_Wt = input_shape[-1] / tt::constants::TILE_WIDTH;
    const uint32_t slice_Wt = input_tensor_Wt / output_tensors.size();

    uint32_t inner_dims_product = 1;
    for (uint32_t dim = reduction_dim + 1; dim < input_rank; ++dim) {
        inner_dims_product *= input_shape[dim];
    }

    const uint32_t reduction_dim_size = input_shape[reduction_dim];
    const uint32_t inner_num_tiles = inner_dims_product / num_tile_elements;
    const uint32_t reduction_num_tiles = inner_num_tiles * reduction_dim_size;

    // Choose granularity as the largest factor of num_reduce_input_tile that is less than or equal to 8.
    // Helps with locality and increases work unit for better performance.
    uint32_t input_granularity;
    for (input_granularity = 8; input_granularity > 1; --input_granularity) {
        if (reduction_dim_size % input_granularity == 0) {
            break;
        }
    }

    ////////////////////////////////////////////////////////////////////////////
    //                         Core Setup
    ////////////////////////////////////////////////////////////////////////////
    const uint32_t num_output_tiles = input_tensor.physical_volume() / num_tile_elements / reduction_dim_size;

    auto grid = device->compute_with_storage_grid_size();
    const auto num_cores_x = grid.x;
    const auto
        [num_cores_to_be_used,
         all_cores,
         core_group_1,
         core_group_2,
         num_cols_per_core_group_1,
         num_cols_per_core_group_2] = tt::tt_metal::split_work_to_cores(grid, num_output_tiles, /*row_wise=*/true);

    ////////////////////////////////////////////////////////////////////////////
    //                         DataflowBuffer Setup
    ////////////////////////////////////////////////////////////////////////////
    const auto input_data_format = datatype_to_dataformat_converter(input_tensor.dtype());
    const auto output_data_format = datatype_to_dataformat_converter(output_tensors.at(0).dtype());
    const auto compute_data_format = datatype_to_dataformat_converter(DataType::BFLOAT16);

    const uint32_t input_page_size = input_tensor.mesh_buffer().page_size();
    const uint32_t output_page_size = output_tensors.at(0).mesh_buffer().page_size();
    const uint32_t compute_page_size = tt::tile_size(compute_data_format);

    const uint32_t input_tensor_buffer_factor = input_granularity * 2;
    const uint32_t compute_buffer_factor = 1;
    const uint32_t output_tensor_buffer_factor = 2;

    Group<DataflowBufferSpec> dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = INPUT_DFB,
            .entry_size = input_page_size,
            .num_entries = input_tensor_buffer_factor,
            .data_format_metadata = input_data_format,
        },
        DataflowBufferSpec{
            .unique_id = ZERO_DFB,
            .entry_size = compute_page_size,
            .num_entries = compute_buffer_factor,
            .data_format_metadata = compute_data_format,
        },
        DataflowBufferSpec{
            .unique_id = OUTPUT_DFB,
            .entry_size = output_page_size,
            .num_entries = output_tensor_buffer_factor,
            .data_format_metadata = output_data_format,
        },
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    // One tensor binding per output, plus a sequence over them: the writer picks the output of each tile at
    // run time.
    std::vector<TensorParamName> OUTPUTS;
    Group<TensorBinding> writer_tensor_bindings;
    std::vector<std::string> output_accessor_names;
    for (uint32_t i = 0; i < output_tensors.size(); ++i) {
        OUTPUTS.emplace_back("output_" + std::to_string(i));
        output_accessor_names.push_back("out" + std::to_string(i));
        writer_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = OUTPUTS.back(), .accessor_name = output_accessor_names.back()});
    }

    const auto* const reader_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/reduction/deepseek_moe_fast_reduce_nc/device/kernels/"
        "deepseek_moe_fast_reduce_nc_reader.cpp";
    const auto* const writer_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/reduction/deepseek_moe_fast_reduce_nc/device/kernels/"
        "deepseek_moe_fast_reduce_nc_writer.cpp";

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = reader_kernel_file,
        .dfb_bindings =
            {
                ProducerOf(INPUT_DFB, "in"),
                ProducerOf(ZERO_DFB, "zero"),
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {
                {"page_size", input_page_size},
                {"num_cores_to_be_used", num_cores_to_be_used},
                {"input_granularity", input_granularity},
                {"reduction_dim", reduction_dim},
                {"reduction_dim_size", reduction_dim_size},
                {"inner_num_tiles", inner_num_tiles},
                {"reduction_num_tiles", reduction_num_tiles},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_tiles_read", "start_tiles_to_read"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = writer_kernel_file,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "out")},
        .tensor_bindings = std::move(writer_tensor_bindings),
        .compile_time_args =
            {
                {"page_size", output_page_size},
                {"num_cores_to_be_used", num_cores_to_be_used},
                {"input_tensor_Wt", input_tensor_Wt},
                {"slice_Wt", slice_Wt},
            },
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"start_tiles_read", "start_tiles_to_read", "start_slice_row_offset", "start_pages_read_in_row"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
        .advanced_options =
            {.tensor_binding_sequences = {tt::tt_metal::experimental::KernelAdvancedOptions::TensorBindingSequence{
                 .sequence_name = "outputs", .members = std::move(output_accessor_names)}}},
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      ComputeKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(input_tensor.device()->arch(), operation_attributes.compute_kernel_config);

    KernelSpec::CompilerOptions::Defines compute_defines;
    if (fp32_dest_acc_en) {
        compute_defines.emplace("FP32_DEST_ACC_EN", "1");
    }
    const auto* const compute_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/reduction/deepseek_moe_fast_reduce_nc/device/kernels/"
        "deepseek_moe_fast_reduce_nc_reduce.cpp";

    // dst_full_sync_en is not propagated (double-buffered DEST), as before the port.
    const ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = true,
    };

    const auto make_compute_spec = [&](const KernelSpecName& unique_id, uint32_t num_output_tiles_to_process) {
        return KernelSpec{
            .unique_id = unique_id,
            .source = compute_kernel_file,
            .compiler_options = {.defines = compute_defines, .opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {
                    ConsumerOf(INPUT_DFB, "in"),
                    ConsumerOf(ZERO_DFB, "zero"),
                    ProducerOf(OUTPUT_DFB, "out"),
                },
            .compile_time_args =
                {
                    {"num_output_tiles_to_process", num_output_tiles_to_process},
                    {"reduction_dim_size", reduction_dim_size},
                    {"input_granularity", input_granularity},
                },
            .hw_config = compute_hw_config,
        };
    };

    Group<KernelSpec> kernels = {
        std::move(reader_spec), std::move(writer_spec), make_compute_spec(COMPUTE_GROUP_1, num_cols_per_core_group_1)};
    Group<WorkUnitSpec> work_units = {
        WorkUnitSpec{
            .name = "core_group_1", .kernels = {READER, WRITER, COMPUTE_GROUP_1}, .target_nodes = core_group_1},
    };
    if (!core_group_2.ranges().empty()) {
        kernels.push_back(make_compute_spec(COMPUTE_GROUP_2, num_cols_per_core_group_2));
        work_units.push_back(WorkUnitSpec{
            .name = "core_group_2", .kernels = {READER, WRITER, COMPUTE_GROUP_2}, .target_nodes = core_group_2});
    }

    Group<TensorParameter> tensor_parameters = {
        TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()}};
    for (uint32_t i = 0; i < output_tensors.size(); ++i) {
        tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUTS[i], .spec = output_tensors[i].tensor_spec()});
    }

    ProgramSpec spec{
        .name = "deepseek_moe_fast_reduce_nc",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    // Each core is assigned an output work unit in a row wise round robin
    // fashion. For a given core, the first index is i, and all subsequent
    // indices are increments of num_cores_to_be_used. The total number of
    // units is num_tiles_per_group times num_cores_to_be_used.
    // For example, with 130 output tiles to be processed on an 8x8 grid
    // - the increment is 64
    // - the first 2 cores will have num_tiles_per_core 3 and the rest 2
    // - core x=0,y=0 will process output tiles 0, 64, and 128
    // - core x=1,y=0 will process output tiles 1, 65, and 129
    // - core x=2,y=0 will process output tiles 2 and 66
    // - core x=3,y=0 will process output tiles 3 and 67
    // - etc
    // The first tile that needs to be reduced has the same as the output tile.
    // That is the starting point for the reader, which then processes all
    // subsequent tiles to be reduced. The increment for the input indices is
    // the size of the inner dimensions in tiles (inner_num_tiles). The number
    // of tiles to process is the size of the reduce dimension in tiles
    // (reduction_num_tiles).
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (uint32_t i = 0; i < num_cores_to_be_used; ++i) {
        CoreCoord core = {i % num_cores_x, i / num_cores_x};

        uint32_t num_tiles_per_core;
        if (core_group_1.contains(core)) {
            num_tiles_per_core = num_cols_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_per_core = num_cols_per_core_group_2;
        } else {
            TT_THROW("Core not in specified core ranges.");
        }
        uint32_t page_id_range_length = num_tiles_per_core * num_cores_to_be_used;

        uint32_t start_tiles_read = i;
        uint32_t start_tiles_to_read = start_tiles_read + page_id_range_length;

        uint32_t start_slice_row_offset = (start_tiles_read / input_tensor_Wt) * slice_Wt;
        uint32_t start_pages_read_in_row = start_tiles_read % input_tensor_Wt;

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"start_tiles_read", start_tiles_read}, {"start_tiles_to_read", start_tiles_to_read}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"start_tiles_read", start_tiles_read},
             {"start_tiles_to_read", start_tiles_to_read},
             {"start_slice_row_offset", start_slice_row_offset},
             {"start_pages_read_in_row", start_pages_read_in_row}});
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.tensor_args.emplace(INPUT, input_tensor.mesh_tensor());
    for (uint32_t i = 0; i < output_tensors.size(); ++i) {
        run_args.tensor_args.emplace(OUTPUTS[i], output_tensors[i].mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim
