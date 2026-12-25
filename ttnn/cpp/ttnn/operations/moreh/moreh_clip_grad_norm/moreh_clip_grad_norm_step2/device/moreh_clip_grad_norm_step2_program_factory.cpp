// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <vector>

#include "moreh_clip_grad_norm_step2_device_operation.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::moreh::moreh_clip_grad_norm_step2 {

using namespace tt::tt_metal;

std::tuple<uint32_t, float, bool> get_p_decimal_p_is_negative(float ord) {
    auto p = std::floor(ord);
    auto fractional_part = ord - p;
    const bool p_is_negative = p < 0.0f;
    uint32_t integer_part = static_cast<uint32_t>(std::abs(p));
    return std::make_tuple(integer_part, fractional_part, p_is_negative);
}

static constexpr const char* READER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step2/device/kernels/"
    "reader_moreh_clip_grad_norm_step2.cpp";
static constexpr const char* WRITER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step2/device/kernels/"
    "writer_moreh_clip_grad_norm_step2.cpp";
static constexpr const char* COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step2/device/kernels/"
    "moreh_clip_grad_norm_step2_kernel.cpp";

ttnn::device_operation::ProgramArtifacts
MorehClipGradNormStep2Operation::MorehClipGradNormStep2ProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& total_norm) {
    const auto& tmp_pow_sum = tensor_args.tmp_pow_sum;
    auto norm_type = operation_attributes.norm_type;

    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////
    auto* device = tmp_pow_sum.device();
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    const auto num_tiles = tmp_pow_sum.physical_volume() / tt::constants::TILE_HW;

    auto [p, decimal, p_is_negative] = get_p_decimal_p_is_negative(1.0f / norm_type);
    const auto recip_p = std::bit_cast<uint32_t>(1.0f / norm_type);

    ////////////////////////////////////////////////////////////////////////////
    //                         Core Setup
    ////////////////////////////////////////////////////////////////////////////
    CoreCoord single_core = {0, 0};
    CoreRangeSet core_set(CoreRange(single_core, single_core));

    ////////////////////////////////////////////////////////////////////////////
    //                         DataflowBuffer Setup
    ////////////////////////////////////////////////////////////////////////////
    const uint32_t in0_t = 1;  // input(==tmp_pow_sum)
    const uint32_t in1_t = 1;  // decimal

    // x^p * exp(log(x) * decimal)
    const uint32_t out0_t = 1;  // output(==total_norm)

    const uint32_t im0_t = 1;  // Sum[tmp_pow_sum](==x)
    const uint32_t im1_t = 1;  // x^p
    const uint32_t im2_t = 1;  // log(x)
    const uint32_t im3_t = 1;  // exp(log(x) * decimal)

    // The reader copies tmp_pow_sum tiles as they are and the writer copies the result tile to total_norm, so those
    // DFBs take the tensors' formats. With fp32 dest accumulation the kernel sums into an fp32 x and takes the root
    // with the SFPU, so the norm is rounded to total_norm's dtype only when packed; the decimal, x^p, log and exp DFBs
    // serve the bf16 dest path.
    const auto input_data_format = datatype_to_dataformat_converter(tmp_pow_sum.dtype());
    const auto output_data_format = datatype_to_dataformat_converter(total_norm.dtype());
    const auto intermed_data_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : output_data_format;

    const DFBSpecName INPUT_DFB{"input"};        // c_0
    const DFBSpecName DECIMAL_DFB{"decimal"};    // c_1
    const DFBSpecName OUTPUT_DFB{"output"};      // c_16
    const DFBSpecName X_DFB{"x"};                // c_24
    const DFBSpecName XPOW_DFB{"xpow"};          // c_25
    const DFBSpecName LOGX_DFB{"logx"};          // c_26
    const DFBSpecName EXP_LXMD_DFB{"exp_lxmd"};  // c_27

    const TensorParamName TMP_POW_SUM{"tmp_pow_sum"};
    const TensorParamName TOTAL_NORM{"total_norm"};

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

    add_dfb(INPUT_DFB, in0_t, input_data_format);        // input(==tmp_pow_sum)
    add_dfb(DECIMAL_DFB, in1_t, intermed_data_format);   // decimal
    add_dfb(OUTPUT_DFB, out0_t, output_data_format);     // output(==total_norm)
    add_dfb(X_DFB, im0_t, intermed_data_format);         // Sum[tmp_pow_sum](==x)
    add_dfb(XPOW_DFB, im1_t, intermed_data_format);      // x^p
    add_dfb(LOGX_DFB, im2_t, intermed_data_format);      // log(x)
    add_dfb(EXP_LXMD_DFB, im3_t, intermed_data_format);  // exp(log(x) * decimal)

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    KernelSpec reader{
        .unique_id = READER,
        .source = READER_KERNEL_PATH,
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB, .accessor_name = "input", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = DECIMAL_DFB,
                    .accessor_name = "decimal",
                    .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = TMP_POW_SUM, .accessor_name = "input"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "decimal"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = WRITER_KERNEL_PATH,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUTPUT_DFB, .accessor_name = "output", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = TOTAL_NORM, .accessor_name = "output"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      ComputeKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    // Compute kernel reads num_tiles via runtime args; no compile-time args needed.
    KernelSpec::CompilerOptions::Defines compute_defines;
    if (fp32_dest_acc_en) {
        compute_defines["FP32_DEST_ACC_EN"] = "1";
    }
    ComputeHardwareConfig compute_hw{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = !dst_full_sync_en,
    };
    // With fp32 dest accumulation the kernel only copies input and x to dest, so they are unpacked straight to it
    // in fp32 instead of through a 19-bit source register. The other fp32 DFBs it reads keep the source registers.
    if (fp32_dest_acc_en) {
        compute_hw.unpack_modes.emplace(INPUT_DFB, UnpackMode::UnpackToDest);
        compute_hw.unpack_modes.emplace(X_DFB, UnpackMode::UnpackToDest);
        for (const auto& name : {DECIMAL_DFB, XPOW_DFB, LOGX_DFB, EXP_LXMD_DFB}) {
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
                    .dfb_spec_name = INPUT_DFB, .accessor_name = "input", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = DECIMAL_DFB,
                    .accessor_name = "decimal",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB, .accessor_name = "y", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = X_DFB, .accessor_name = "x", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = X_DFB, .accessor_name = "x", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = XPOW_DFB, .accessor_name = "xpow", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = XPOW_DFB, .accessor_name = "xpow", .endpoint_type = DFBEndpointType::CONSUMER},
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
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "p", "p_is_negative", "recip_p"}},
        .hw_config = compute_hw,
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    KernelRunArgs reader_run{
        .kernel = READER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            single_core,
            {{"num_tiles", static_cast<uint32_t>(num_tiles)}, {"decimal", std::bit_cast<uint32_t>(decimal)}}),
    };
    KernelRunArgs writer_run{.kernel = WRITER};
    KernelRunArgs compute_run{
        .kernel = COMPUTE,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            single_core,
            {{"num_tiles", static_cast<uint32_t>(num_tiles)},
             {"p", p},
             {"p_is_negative", static_cast<uint32_t>(p_is_negative)},
             {"recip_p", recip_p}}),
    };

    ProgramSpec spec{
        .name = "moreh_clip_grad_norm_step2",
        .kernels = {reader, writer, compute},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = TMP_POW_SUM, .spec = tmp_pow_sum.tensor_spec()},
                TensorParameter{.unique_id = TOTAL_NORM, .spec = total_norm.tensor_spec()},
            },
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = core_set}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run), std::move(writer_run), std::move(compute_run)};
    run_args.tensor_args = {
        {TMP_POW_SUM, TensorArgument{tmp_pow_sum.mesh_tensor()}},
        {TOTAL_NORM, TensorArgument{total_norm.mesh_tensor()}},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::moreh::moreh_clip_grad_norm_step2
