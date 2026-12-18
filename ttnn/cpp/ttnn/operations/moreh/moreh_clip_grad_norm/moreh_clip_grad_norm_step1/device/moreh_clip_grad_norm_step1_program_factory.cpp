// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <string>
#include <vector>

#include "moreh_clip_grad_norm_step1_device_operation.hpp"
#include <tt_stl/assert.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::moreh::moreh_clip_grad_norm_step1 {

using namespace tt::tt_metal;

std::tuple<uint32_t, float, bool> get_p_decimal_p_is_negative(float ord) {
    auto p = std::floor(ord);
    auto fractional_part = ord - p;
    const bool p_is_negative = p < 0.0f;
    uint32_t integer_part = static_cast<uint32_t>(std::abs(p));
    return std::make_tuple(integer_part, fractional_part, p_is_negative);
}

static constexpr const char* READER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step1/device/kernels/"
    "reader_moreh_clip_grad_norm_step1.cpp";
static constexpr const char* WRITER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step1/device/kernels/"
    "writer_moreh_clip_grad_norm_step1.cpp";
static constexpr const char* COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step1/device/kernels/"
    "moreh_clip_grad_norm_step1_kernel.cpp";

ttnn::device_operation::ProgramArtifacts
MorehClipGradNormStep1Operation::MorehClipGradNormStep1ProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tmp_pow_sum) {
    const auto& inputs = tensor_args.inputs;
    auto norm_type = operation_attributes.norm_type;
    auto tile_offset_of_tmp_pow_sum = operation_attributes.tile_offset_of_tmp_pow_sum;

    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////
    auto* device = tmp_pow_sum.device();
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    const auto num_inputs = static_cast<uint32_t>(inputs.size());

    std::vector<std::pair<uint32_t, uint32_t>> origin_hw_vec;
    origin_hw_vec.reserve(num_inputs);

    for (uint32_t j = 0; j < num_inputs; ++j) {
        const auto& input_shape_without_padding = inputs.at(j).logical_shape();
        origin_hw_vec.emplace_back(input_shape_without_padding[-2], input_shape_without_padding[-1]);
    }

    auto [p, decimal, p_is_negative] = get_p_decimal_p_is_negative(norm_type);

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
    const uint32_t in0_t = 1;  // input(==x)
    const uint32_t in1_t = 1;  // one
    const uint32_t in2_t = 1;  // decimal
    const uint32_t in3_t = 2;  // mask_h_w

    const uint32_t out0_t = 1;  // output(==y)

    const uint32_t im0_t = 1;  // |x|
    const uint32_t im1_t = 1;  // |x|^p
    const uint32_t im2_t = 1;  // Add[|x|^p * exp(log(|x|) * decimal)]
    const uint32_t im3_t = 1;  // log(|x|)
    const uint32_t im4_t = 1;  // exp(log(|x|) * decimal)
    const uint32_t im5_t = 1;  // |x|^p * exp(log(|x|) * decimal)

    // The reader copies gradient tiles as they are and the writer copies the result tile to tmp_pow_sum, so those
    // DFBs take the tensors' formats. With fp32 dest accumulation everything in between is fp32, the per-lane sum
    // of |x|^p included. The reader writes the masks as bf16.
    const auto input_data_format = datatype_to_dataformat_converter(inputs.at(0).dtype());
    const auto output_data_format = datatype_to_dataformat_converter(tmp_pow_sum.dtype());
    const auto intermed_data_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : input_data_format;
    const auto mask_data_format = tt::DataFormat::Float16_b;

    const DFBSpecName INPUT_DFB{"input"};                // c_0
    const DFBSpecName ONE_DFB{"one"};                    // c_1
    const DFBSpecName DECIMAL_DFB{"decimal"};            // c_2
    const DFBSpecName MASK_H_W_DFB{"mask_h_w"};          // c_3
    const DFBSpecName OUTPUT_DFB{"output"};              // c_16
    const DFBSpecName XABS_DFB{"xabs"};                  // c_24
    const DFBSpecName XPOW_DFB{"xpow"};                  // c_25
    const DFBSpecName XPOWADD_DFB{"xpowadd"};            // c_26
    const DFBSpecName LOGX_DFB{"logx"};                  // c_27
    const DFBSpecName EXP_LXMD_DFB{"exp_lxmd"};          // c_28
    const DFBSpecName CORRECT_XPOW_DFB{"correct_xpow"};  // c_29

    const TensorParamName TMP_POW_SUM{"tmp_pow_sum"};

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    Group<DataflowBufferSpec> dataflow_buffers;
    auto add_dfb = [&](const DFBSpecName& name, uint32_t num_entries, tt::DataFormat data_format) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tile_size(data_format),
            .num_entries = num_entries,
            .data_format_metadata = data_format,
        });
    };

    add_dfb(INPUT_DFB, in0_t, input_data_format);            // input(==x)
    add_dfb(ONE_DFB, in1_t, intermed_data_format);           // one
    add_dfb(DECIMAL_DFB, in2_t, intermed_data_format);       // decimal
    add_dfb(MASK_H_W_DFB, in3_t, mask_data_format);          // mask_h_w
    add_dfb(OUTPUT_DFB, out0_t, output_data_format);         // output(==y)
    add_dfb(XABS_DFB, im0_t, intermed_data_format);          // |x|
    add_dfb(XPOW_DFB, im1_t, intermed_data_format);          // |x|^p
    add_dfb(XPOWADD_DFB, im2_t, intermed_data_format);       // Add[|x|^p * exp(log(|x|) * decimal)]
    add_dfb(LOGX_DFB, im3_t, intermed_data_format);          // log(|x|)
    add_dfb(EXP_LXMD_DFB, im4_t, intermed_data_format);      // exp(log(|x|) * decimal)
    add_dfb(CORRECT_XPOW_DFB, im5_t, intermed_data_format);  // |x|^p * exp(log(|x|) * decimal)

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    // Each core reads a different gradient. The reader binds all of them as one TensorBindingSequence and picks its
    // own by index; validate_inputs makes every gradient interleaved in inputs.at(0)'s buffer type, so all of them
    // share one accessor layout.
    Group<TensorParameter> tensor_parameters;
    tensor_parameters.reserve(num_inputs + 1);
    Group<TensorBinding> reader_tensor_bindings;
    reader_tensor_bindings.reserve(num_inputs);
    std::vector<std::string> input_names;
    input_names.reserve(num_inputs);
    for (uint32_t j = 0; j < num_inputs; ++j) {
        const TensorParamName name{"input_" + std::to_string(j)};
        tensor_parameters.push_back(TensorParameter{.unique_id = name, .spec = inputs.at(j).tensor_spec()});
        reader_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = name, .accessor_name = name.get()});
        input_names.push_back(name.get());
    }
    tensor_parameters.push_back(TensorParameter{.unique_id = TMP_POW_SUM, .spec = tmp_pow_sum.tensor_spec()});

    KernelSpec reader{
        .unique_id = READER,
        .source = READER_KERNEL_PATH,
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB, .accessor_name = "input", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = ONE_DFB, .accessor_name = "one", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = DECIMAL_DFB,
                    .accessor_name = "decimal",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = MASK_H_W_DFB,
                    .accessor_name = "mask_h_w",
                    .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .tensor_bindings = std::move(reader_tensor_bindings),
        .runtime_arg_schema = {.runtime_arg_names = {"input_index", "num_tiles", "decimal", "origin_h", "origin_w"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    reader.advanced_options.tensor_binding_sequences = {
        tt::tt_metal::experimental::KernelAdvancedOptions::TensorBindingSequence{
            .sequence_name = "inputs", .members = std::move(input_names)},
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = WRITER_KERNEL_PATH,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUTPUT_DFB, .accessor_name = "output", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = TMP_POW_SUM, .accessor_name = "output"}},
        .runtime_arg_schema = {.runtime_arg_names = {"tile_offset"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      ComputeKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    KernelSpec::CompilerOptions::Defines compute_defines;
    compute_defines["REDUCE_OP"] = "PoolType::SUM";
    compute_defines["REDUCE_DIM"] = "ReduceDim::REDUCE_SCALAR";
    if (fp32_dest_acc_en) {
        compute_defines["FP32_DEST_ACC_EN"] = "1";
    }
    ComputeHardwareConfig compute_hw{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = !dst_full_sync_en,
    };
    // With fp32 dest every fp32 DFB the compute kernel reads needs an explicit unpack mode; legacy unpacked them all
    // to SrcA/SrcB.
    if (fp32_dest_acc_en) {
        for (const auto& name :
             {ONE_DFB, DECIMAL_DFB, XABS_DFB, XPOW_DFB, XPOWADD_DFB, LOGX_DFB, EXP_LXMD_DFB, CORRECT_XPOW_DFB}) {
            compute_hw.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
        }
    }

    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = COMPUTE_KERNEL_PATH,
        .compiler_options = {.defines = std::move(compute_defines), .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB, .accessor_name = "x", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = ONE_DFB, .accessor_name = "one", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = DECIMAL_DFB,
                    .accessor_name = "decimal",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = MASK_H_W_DFB,
                    .accessor_name = "mask_h_w",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB, .accessor_name = "y", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = XABS_DFB, .accessor_name = "xabs", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = XABS_DFB, .accessor_name = "xabs", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = XPOW_DFB, .accessor_name = "xpow", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = XPOW_DFB, .accessor_name = "xpow", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = XPOWADD_DFB,
                    .accessor_name = "xpowadd",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = XPOWADD_DFB,
                    .accessor_name = "xpowadd",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = LOGX_DFB, .accessor_name = "logx", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = LOGX_DFB, .accessor_name = "logx", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = EXP_LXMD_DFB,
                    .accessor_name = "exp_lxmd",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = EXP_LXMD_DFB,
                    .accessor_name = "exp_lxmd",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = CORRECT_XPOW_DFB,
                    .accessor_name = "correct_xpow",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = CORRECT_XPOW_DFB,
                    .accessor_name = "correct_xpow",
                    .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "p", "p_is_negative", "origin_h", "origin_w"}},
        .hw_config = compute_hw,
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    KernelRunArgs reader_run{.kernel = READER};
    KernelRunArgs writer_run{.kernel = WRITER};
    KernelRunArgs compute_run{.kernel = COMPUTE};

    auto cores = grid_to_cores(num_cores_to_be_used, num_cores_x, num_cores_y, false);

    uint32_t tile_offset = tile_offset_of_tmp_pow_sum;
    for (uint32_t i = 0; i < cores.size(); ++i) {
        const CoreCoord& core = cores.at(i);

        const auto& input = inputs.at(i);
        const auto num_tiles = static_cast<uint32_t>(input.physical_volume()) / tt::constants::TILE_HW;
        const auto [origin_h, origin_w] = origin_hw_vec.at(i);

        // reader
        AddRuntimeArgsForNode(
            reader_run.runtime_arg_values,
            core,
            {{"input_index", i},
             {"num_tiles", num_tiles},
             {"decimal", std::bit_cast<uint32_t>(decimal)},
             {"origin_h", origin_h},
             {"origin_w", origin_w}});

        // writer
        AddRuntimeArgsForNode(writer_run.runtime_arg_values, core, {{"tile_offset", tile_offset}});

        // compute
        AddRuntimeArgsForNode(
            compute_run.runtime_arg_values,
            core,
            {{"num_tiles", num_tiles},
             {"p", p},
             {"p_is_negative", static_cast<uint32_t>(p_is_negative)},
             {"origin_h", origin_h},
             {"origin_w", origin_w}});

        tile_offset++;
    }

    ProgramSpec spec{
        .name = "moreh_clip_grad_norm_step1",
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
    run_args.tensor_args.emplace(TMP_POW_SUM, TensorArgument{tmp_pow_sum.mesh_tensor()});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::moreh::moreh_clip_grad_norm_step1
