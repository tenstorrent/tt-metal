// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <string>
#include <vector>

#include "moreh_clip_grad_norm_step3_device_operation.hpp"
#include <tt_stl/assert.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::moreh::moreh_clip_grad_norm_step3 {

using namespace tt::tt_metal;

static constexpr const char* READER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step3/device/kernels/"
    "reader_moreh_clip_grad_norm_step3.cpp";
static constexpr const char* WRITER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step3/device/kernels/"
    "writer_moreh_clip_grad_norm_step3.cpp";
static constexpr const char* COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step3/device/kernels/"
    "moreh_clip_grad_norm_step3_kernel.cpp";

ttnn::device_operation::ProgramArtifacts
MorehClipGradNormStep3Operation::MorehClipGradNormStep3ProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& inputs) {
    const auto& clip_coef_clamped = tensor_args.clip_coef_clamped;

    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////
    auto* device = inputs.at(0).device();
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    const auto num_inputs = static_cast<uint32_t>(inputs.size());

    ////////////////////////////////////////////////////////////////////////////
    //                         Core Setup
    ////////////////////////////////////////////////////////////////////////////
    auto grid = device->compute_with_storage_grid_size();
    const auto num_cores_x = grid.x;
    const auto num_cores_y = grid.y;

    const auto
        [num_cores_to_be_used,
         all_cores,
         core_group_1,
         core_group_2,
         num_inputs_per_core_group_1,
         num_inputs_per_core_group_2] = split_work_to_cores(grid, num_inputs);
    TT_FATAL(core_group_2.ranges().empty(), "core_group_2 must be empty");
    TT_FATAL(num_inputs_per_core_group_1 == 1, "num_inputs_per_core_group_1 must be 1");
    TT_FATAL(num_inputs_per_core_group_2 == 0, "num_inputs_per_core_group_2 must be 0");

    ////////////////////////////////////////////////////////////////////////////
    //                         DataflowBuffer Setup
    ////////////////////////////////////////////////////////////////////////////
    const uint32_t in0_t = 1;   // input(inplace)
    const uint32_t in1_t = 1;   // clip_coef_clamped
    const uint32_t out0_t = 1;  // output(inplace)

    const auto cb_data_format = datatype_to_dataformat_converter(inputs.at(0).dtype());
    const uint32_t cb_tile_size = tile_size(cb_data_format);

    const DFBSpecName INPUT_DFB{"input"};                          // c_0
    const DFBSpecName CLIP_COEF_CLAMPED_DFB{"clip_coef_clamped"};  // c_1
    const DFBSpecName OUTPUT_DFB{"output"};                        // c_16

    const TensorParamName CLIP_COEF_CLAMPED{"clip_coef_clamped"};

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    Group<DataflowBufferSpec> dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = INPUT_DFB,
            .entry_size = cb_tile_size,
            .num_entries = in0_t,
            .data_format_metadata = cb_data_format},  // input(inplace)
        DataflowBufferSpec{
            .unique_id = CLIP_COEF_CLAMPED_DFB,
            .entry_size = cb_tile_size,
            .num_entries = in1_t,
            .data_format_metadata = cb_data_format},  // clip_coef_clamped
        DataflowBufferSpec{
            .unique_id = OUTPUT_DFB,
            .entry_size = cb_tile_size,
            .num_entries = out0_t,
            .data_format_metadata = cb_data_format},  // output(inplace)
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    // Each core scales a different gradient in place. The reader and the writer bind all of them as one
    // TensorBindingSequence and pick their own by index; validate_inputs makes every gradient interleaved in
    // inputs.at(0)'s buffer type, so all of them share one accessor layout.
    Group<TensorParameter> tensor_parameters;
    tensor_parameters.reserve(num_inputs + 1);
    Group<TensorBinding> input_tensor_bindings;
    input_tensor_bindings.reserve(num_inputs);
    std::vector<std::string> input_names;
    input_names.reserve(num_inputs);
    for (uint32_t j = 0; j < num_inputs; ++j) {
        const TensorParamName name{"input_" + std::to_string(j)};
        tensor_parameters.push_back(TensorParameter{.unique_id = name, .spec = inputs.at(j).tensor_spec()});
        input_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = name, .accessor_name = name.get()});
        input_names.push_back(name.get());
    }
    tensor_parameters.push_back(
        TensorParameter{.unique_id = CLIP_COEF_CLAMPED, .spec = clip_coef_clamped.tensor_spec()});
    const tt::tt_metal::experimental::KernelAdvancedOptions::TensorBindingSequence inputs_sequence{
        .sequence_name = "inputs", .members = std::move(input_names)};

    Group<TensorBinding> reader_tensor_bindings = input_tensor_bindings;
    reader_tensor_bindings.push_back(
        TensorBinding{.tensor_parameter_name = CLIP_COEF_CLAMPED, .accessor_name = "clip_coef_clamped"});

    KernelSpec reader{
        .unique_id = READER,
        .source = READER_KERNEL_PATH,
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB, .accessor_name = "input", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = CLIP_COEF_CLAMPED_DFB,
                    .accessor_name = "clip_coef_clamped",
                    .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .tensor_bindings = std::move(reader_tensor_bindings),
        .runtime_arg_schema = {.runtime_arg_names = {"input_index", "num_tiles"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    reader.advanced_options.tensor_binding_sequences = {inputs_sequence};

    KernelSpec writer{
        .unique_id = WRITER,
        .source = WRITER_KERNEL_PATH,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUTPUT_DFB, .accessor_name = "output", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = std::move(input_tensor_bindings),
        .runtime_arg_schema = {.runtime_arg_names = {"input_index", "num_tiles"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    writer.advanced_options.tensor_binding_sequences = {inputs_sequence};

    ////////////////////////////////////////////////////////////////////////////
    //                      ComputeKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    ComputeHardwareConfig compute_hw{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = !dst_full_sync_en,
    };

    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = COMPUTE_KERNEL_PATH,
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB, .accessor_name = "x", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = CLIP_COEF_CLAMPED_DFB,
                    .accessor_name = "clip_coef_clamped",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB, .accessor_name = "y", .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = compute_hw,
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    KernelRunArgs reader_run{.kernel = READER};
    KernelRunArgs writer_run{.kernel = WRITER};
    KernelRunArgs compute_run{.kernel = COMPUTE};

    auto cores = grid_to_cores(num_cores_to_be_used, num_cores_x, num_cores_y, false);

    for (uint32_t i = 0; i < cores.size(); ++i) {
        const CoreCoord& core = cores.at(i);

        const auto& input = inputs.at(i);
        const auto num_tiles = static_cast<uint32_t>(input.physical_volume()) / tt::constants::TILE_HW;

        // reader
        AddRuntimeArgsForNode(reader_run.runtime_arg_values, core, {{"input_index", i}, {"num_tiles", num_tiles}});

        // writer
        AddRuntimeArgsForNode(writer_run.runtime_arg_values, core, {{"input_index", i}, {"num_tiles", num_tiles}});

        // compute
        AddRuntimeArgsForNode(compute_run.runtime_arg_values, core, {{"num_tiles", num_tiles}});
    }

    ProgramSpec spec{
        .name = "moreh_clip_grad_norm_step3",
        .kernels = {reader, writer, compute},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {WorkUnitSpec{
            .name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = core_group_1}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run), std::move(writer_run), std::move(compute_run)};
    for (uint32_t j = 0; j < num_inputs; ++j) {
        run_args.tensor_args.emplace(
            TensorParamName{"input_" + std::to_string(j)}, TensorArgument{inputs.at(j).mesh_tensor()});
    }
    run_args.tensor_args.emplace(CLIP_COEF_CLAMPED, TensorArgument{clip_coef_clamped.mesh_tensor()});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::moreh::moreh_clip_grad_norm_step3
