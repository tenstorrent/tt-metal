// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>
#include <filesystem>
#include <optional>
#include <vector>

#include "moreh_adamw_device_operation.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"

namespace ttnn::operations::moreh::moreh_adamw {

using namespace tt;
using namespace tt::tt_metal;

static constexpr const char* READER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_adamw/device/kernels/reader_moreh_adamw.cpp";
static constexpr const char* WRITER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_adamw/device/kernels/writer_moreh_adamw.cpp";
static constexpr const char* COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_adamw/device/kernels/moreh_adamw.cpp";

namespace {

// Work split used by create_program_artifacts to derive the core list and group membership.
struct AdamwWorkSplit {
    uint32_t num_cores = 0;
    uint32_t num_cores_y = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1;
    CoreRangeSet core_group_2;
    uint32_t num_units_per_core_group_1 = 0;
    uint32_t num_units_per_core_group_2 = 0;
};

AdamwWorkSplit compute_adamw_work_split(const Tensor& param_in) {
    auto grid = param_in.device()->compute_with_storage_grid_size();
    uint32_t num_units = param_in.physical_volume() / tt::constants::TILE_HW;
    auto [num_cores, all_cores, core_group_1, core_group_2, num_units_per_core_group_1, num_units_per_core_group_2] =
        split_work_to_cores(grid, num_units);
    return {
        num_cores,
        grid.y,
        all_cores,
        core_group_1,
        core_group_2,
        num_units_per_core_group_1,
        num_units_per_core_group_2};
}

}  // namespace

const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE_G1{"compute_g1"};
const KernelSpecName COMPUTE_G2{"compute_g2"};

const DFBSpecName PARAM_IN_DFB{"param_in"};                      // c_0
const DFBSpecName GRAD_DFB{"grad"};                              // c_1
const DFBSpecName EXP_AVG_IN_DFB{"exp_avg_in"};                  // c_2
const DFBSpecName EXP_AVG_SQ_IN_DFB{"exp_avg_sq_in"};            // c_3
const DFBSpecName MAX_EXP_AVG_SQ_IN_DFB{"max_exp_avg_sq_in"};    // c_4 (amsgrad)
const DFBSpecName SCALAR_ARGS_DFB{"scalar_args"};                // c_5
const DFBSpecName ONE_DFB{"one"};                                // c_6
const DFBSpecName TMP_PARAM_DFB{"tmp_param"};                    // c_24
const DFBSpecName TMP_EXP_AVG_DFB{"tmp_exp_avg"};                // c_25
const DFBSpecName TMP_EXP_AVG_SQ_DFB{"tmp_exp_avg_sq"};          // c_26
const DFBSpecName TMP_MAX_EXP_AVG_SQ_DFB{"tmp_max_exp_avg_sq"};  // c_27 (amsgrad)
const DFBSpecName BETA1_EXPONENT_DFB{"beta1_exponent"};          // c_28
const DFBSpecName BETA2_EXPONENT_DFB{"beta2_exponent"};          // c_29
const DFBSpecName TMP1_DFB{"tmp1"};                              // c_30
const DFBSpecName TMP2_DFB{"tmp2"};                              // c_31
const DFBSpecName PARAM_OUT_DFB{"param_out"};                    // c_16
const DFBSpecName EXP_AVG_OUT_DFB{"exp_avg_out"};                // c_17
const DFBSpecName EXP_AVG_SQ_OUT_DFB{"exp_avg_sq_out"};          // c_18
const DFBSpecName MAX_EXP_AVG_SQ_OUT_DFB{"max_exp_avg_sq_out"};  // c_19 (amsgrad)

const TensorParamName PARAM_IN_TENSOR{"param_in"};
const TensorParamName GRAD_TENSOR{"grad"};
const TensorParamName EXP_AVG_IN_TENSOR{"exp_avg_in"};
const TensorParamName EXP_AVG_SQ_IN_TENSOR{"exp_avg_sq_in"};
const TensorParamName MAX_EXP_AVG_SQ_IN_TENSOR{"max_exp_avg_sq_in"};
const TensorParamName PARAM_OUT_TENSOR{"param_out"};
const TensorParamName EXP_AVG_OUT_TENSOR{"exp_avg_out"};
const TensorParamName EXP_AVG_SQ_OUT_TENSOR{"exp_avg_sq_out"};
const TensorParamName MAX_EXP_AVG_SQ_OUT_TENSOR{"max_exp_avg_sq_out"};

ttnn::device_operation::ProgramArtifacts MorehAdamWDeviceOperation::MorehAdamWProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const Tensor& param_in = tensor_args.param_in;
    const Tensor& grad = tensor_args.grad;
    const Tensor& exp_avg_in = tensor_args.exp_avg_in;
    const Tensor& exp_avg_sq_in = tensor_args.exp_avg_sq_in;

    float lr = operation_attributes.lr;
    float beta1 = operation_attributes.beta1;
    float beta2 = operation_attributes.beta2;
    float eps = operation_attributes.eps;
    float weight_decay = operation_attributes.weight_decay;
    uint32_t step = operation_attributes.step;
    bool amsgrad = operation_attributes.amsgrad;

    const std::optional<Tensor>& max_exp_avg_sq_in = tensor_args.max_exp_avg_sq_in;

    // It's guarantee that param_out, exp_avg_out, exp_avg_sq_out are created.
    const Tensor& param_out = tensor_return_value.at(0).value();
    const Tensor& exp_avg_out = tensor_return_value.at(1).value();
    const Tensor& exp_avg_sq_out = tensor_return_value.at(2).value();
    const std::optional<Tensor> max_exp_avg_sq_out = amsgrad ? tensor_return_value.at(3) : std::nullopt;

    DeviceComputeKernelConfig compute_kernel_config = operation_attributes.compute_kernel_config;

    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////
    const auto
        [num_cores,
         num_cores_y,
         all_cores,
         core_group_1,
         core_group_2,
         num_units_per_core_group_1,
         num_units_per_core_group_2] = compute_adamw_work_split(param_in);

    auto arch = param_in.device()->arch();
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(arch, compute_kernel_config);

    ////////////////////////////////////////////////////////////////////////////
    //                         DataflowBuffer Setup
    ////////////////////////////////////////////////////////////////////////////
    auto data_format = datatype_to_dataformat_converter(param_in.dtype());
    auto intermed_cb_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : data_format;
    const uint32_t data_tile_size = tile_size(data_format);
    const uint32_t intermed_tile_size = tile_size(intermed_cb_format);

    auto data_dfb = [&](const DFBSpecName& unique_id) {
        return DataflowBufferSpec{
            .unique_id = unique_id,
            .entry_size = data_tile_size,
            .num_entries = 1,
            .data_format_metadata = data_format};
    };
    auto intermed_dfb = [&](const DFBSpecName& unique_id, uint32_t num_entries) {
        return DataflowBufferSpec{
            .unique_id = unique_id,
            .entry_size = intermed_tile_size,
            .num_entries = num_entries,
            .data_format_metadata = intermed_cb_format};
    };
    Group<DataflowBufferSpec> dataflow_buffers = {
        data_dfb(PARAM_IN_DFB),
        data_dfb(GRAD_DFB),
        data_dfb(EXP_AVG_IN_DFB),
        data_dfb(EXP_AVG_SQ_IN_DFB),
        intermed_dfb(SCALAR_ARGS_DFB, 5),  // lr, beta1, beta2, eps, weight_decay
        intermed_dfb(ONE_DFB, 1),          // 1.0f
        intermed_dfb(TMP_PARAM_DFB, 1),
        intermed_dfb(TMP_EXP_AVG_DFB, 1),
        intermed_dfb(TMP_EXP_AVG_SQ_DFB, 1),
        intermed_dfb(BETA1_EXPONENT_DFB, 1),
        intermed_dfb(BETA2_EXPONENT_DFB, 1),
        intermed_dfb(TMP1_DFB, 1),
        intermed_dfb(TMP2_DFB, 1),
        data_dfb(PARAM_OUT_DFB),
        data_dfb(EXP_AVG_OUT_DFB),
        data_dfb(EXP_AVG_SQ_OUT_DFB),
    };
    if (amsgrad) {
        dataflow_buffers.push_back(data_dfb(MAX_EXP_AVG_SQ_IN_DFB));
        dataflow_buffers.push_back(intermed_dfb(TMP_MAX_EXP_AVG_SQ_DFB, 1));
        dataflow_buffers.push_back(data_dfb(MAX_EXP_AVG_SQ_OUT_DFB));
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    KernelSpec::CompilerOptions::Defines data_movement_defines;
    KernelSpec::CompilerOptions::Defines compute_defines;
    if (amsgrad) {
        data_movement_defines.emplace("AMSGRAD", "1");
        compute_defines.emplace("AMSGRAD", "1");
    }
    if (fp32_dest_acc_en) {
        data_movement_defines.emplace("FP32_DEST_ACC_EN", "1");
        compute_defines.emplace("FP32_DEST_ACC_EN", "1");
    }

    KernelSpec reader{
        .unique_id = READER,
        .source = std::filesystem::path(READER_KERNEL_PATH),
        .compiler_options = {.defines = data_movement_defines},
        .dfb_bindings =
            {
                {.dfb_spec_name = PARAM_IN_DFB,
                 .accessor_name = "param_in",
                 .endpoint_type = DFBEndpointType::PRODUCER},
                {.dfb_spec_name = GRAD_DFB, .accessor_name = "grad", .endpoint_type = DFBEndpointType::PRODUCER},
                {.dfb_spec_name = EXP_AVG_IN_DFB,
                 .accessor_name = "exp_avg_in",
                 .endpoint_type = DFBEndpointType::PRODUCER},
                {.dfb_spec_name = EXP_AVG_SQ_IN_DFB,
                 .accessor_name = "exp_avg_sq_in",
                 .endpoint_type = DFBEndpointType::PRODUCER},
                {.dfb_spec_name = SCALAR_ARGS_DFB,
                 .accessor_name = "scalar_args",
                 .endpoint_type = DFBEndpointType::PRODUCER},
                {.dfb_spec_name = ONE_DFB, .accessor_name = "one", .endpoint_type = DFBEndpointType::PRODUCER},
                {.dfb_spec_name = BETA1_EXPONENT_DFB,
                 .accessor_name = "beta1_exponent",
                 .endpoint_type = DFBEndpointType::PRODUCER},
                {.dfb_spec_name = BETA2_EXPONENT_DFB,
                 .accessor_name = "beta2_exponent",
                 .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .tensor_bindings =
            {
                {.tensor_parameter_name = PARAM_IN_TENSOR, .accessor_name = "param_in"},
                {.tensor_parameter_name = GRAD_TENSOR, .accessor_name = "grad"},
                {.tensor_parameter_name = EXP_AVG_IN_TENSOR, .accessor_name = "exp_avg_in"},
                {.tensor_parameter_name = EXP_AVG_SQ_IN_TENSOR, .accessor_name = "exp_avg_sq_in"},
            },
        .runtime_arg_schema =
            {.runtime_arg_names = {"num_tiles_per_core", "start_id"},
             .common_runtime_arg_names =
                 {"lr",
                  "beta1",
                  "beta2",
                  "eps",
                  "weight_decay",
                  "beta1_exponent",
                  "beta2_exponent",
                  "step",
                  "amsgrad"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = std::filesystem::path(WRITER_KERNEL_PATH),
        .compiler_options = {.defines = data_movement_defines},
        .dfb_bindings =
            {
                {.dfb_spec_name = PARAM_OUT_DFB,
                 .accessor_name = "param_out",
                 .endpoint_type = DFBEndpointType::CONSUMER},
                {.dfb_spec_name = EXP_AVG_OUT_DFB,
                 .accessor_name = "exp_avg_out",
                 .endpoint_type = DFBEndpointType::CONSUMER},
                {.dfb_spec_name = EXP_AVG_SQ_OUT_DFB,
                 .accessor_name = "exp_avg_sq_out",
                 .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .tensor_bindings =
            {
                {.tensor_parameter_name = PARAM_OUT_TENSOR, .accessor_name = "param_out"},
                {.tensor_parameter_name = EXP_AVG_OUT_TENSOR, .accessor_name = "exp_avg_out"},
                {.tensor_parameter_name = EXP_AVG_SQ_OUT_TENSOR, .accessor_name = "exp_avg_sq_out"},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles_per_core", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    if (amsgrad) {
        reader.dfb_bindings.push_back(
            {.dfb_spec_name = MAX_EXP_AVG_SQ_IN_DFB,
             .accessor_name = "max_exp_avg_sq_in",
             .endpoint_type = DFBEndpointType::PRODUCER});
        writer.dfb_bindings.push_back(
            {.dfb_spec_name = MAX_EXP_AVG_SQ_OUT_DFB,
             .accessor_name = "max_exp_avg_sq_out",
             .endpoint_type = DFBEndpointType::CONSUMER});
    }
    if (max_exp_avg_sq_in.has_value()) {
        reader.tensor_bindings.push_back(
            {.tensor_parameter_name = MAX_EXP_AVG_SQ_IN_TENSOR, .accessor_name = "max_exp_avg_sq_in"});
    }
    if (max_exp_avg_sq_out.has_value()) {
        writer.tensor_bindings.push_back(
            {.tensor_parameter_name = MAX_EXP_AVG_SQ_OUT_TENSOR, .accessor_name = "max_exp_avg_sq_out"});
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      ComputeKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    ComputeHardwareConfig compute_config{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
    };

    Group<DFBBinding> compute_dfb_bindings = {
        {.dfb_spec_name = PARAM_IN_DFB, .accessor_name = "param_in", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = GRAD_DFB, .accessor_name = "grad", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = EXP_AVG_IN_DFB, .accessor_name = "exp_avg_in", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = EXP_AVG_SQ_IN_DFB,
         .accessor_name = "exp_avg_sq_in",
         .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = SCALAR_ARGS_DFB, .accessor_name = "scalar_args", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = ONE_DFB, .accessor_name = "one", .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = BETA1_EXPONENT_DFB,
         .accessor_name = "beta1_exponent",
         .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = BETA2_EXPONENT_DFB,
         .accessor_name = "beta2_exponent",
         .endpoint_type = DFBEndpointType::CONSUMER},
        {.dfb_spec_name = PARAM_OUT_DFB, .accessor_name = "param_out", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = EXP_AVG_OUT_DFB, .accessor_name = "exp_avg_out", .endpoint_type = DFBEndpointType::PRODUCER},
        {.dfb_spec_name = EXP_AVG_SQ_OUT_DFB,
         .accessor_name = "exp_avg_sq_out",
         .endpoint_type = DFBEndpointType::PRODUCER},
    };
    std::vector<DFBSpecName> compute_self_loop_dfbs = {
        TMP_PARAM_DFB, TMP_EXP_AVG_DFB, TMP_EXP_AVG_SQ_DFB, TMP1_DFB, TMP2_DFB};
    if (amsgrad) {
        compute_dfb_bindings.push_back(
            {.dfb_spec_name = MAX_EXP_AVG_SQ_IN_DFB,
             .accessor_name = "max_exp_avg_sq_in",
             .endpoint_type = DFBEndpointType::CONSUMER});
        compute_dfb_bindings.push_back(
            {.dfb_spec_name = MAX_EXP_AVG_SQ_OUT_DFB,
             .accessor_name = "max_exp_avg_sq_out",
             .endpoint_type = DFBEndpointType::PRODUCER});
        compute_self_loop_dfbs.push_back(TMP_MAX_EXP_AVG_SQ_DFB);
    }
    for (const auto& dfb : compute_self_loop_dfbs) {
        compute_dfb_bindings.push_back(
            {.dfb_spec_name = dfb, .accessor_name = *dfb, .endpoint_type = DFBEndpointType::PRODUCER});
        compute_dfb_bindings.push_back(
            {.dfb_spec_name = dfb, .accessor_name = *dfb, .endpoint_type = DFBEndpointType::CONSUMER});
    }
    // A consumed Float32 DFB needs an explicit mode; UnpackToSrc is the legacy default.
    if (fp32_dest_acc_en) {
        for (const auto& dfb : {SCALAR_ARGS_DFB, ONE_DFB, BETA1_EXPONENT_DFB, BETA2_EXPONENT_DFB}) {
            compute_config.unpack_modes[dfb] = UnpackMode::UnpackToSrc;
        }
        for (const auto& dfb : compute_self_loop_dfbs) {
            compute_config.unpack_modes[dfb] = UnpackMode::UnpackToSrc;
        }
    }

    auto make_compute = [&](const KernelSpecName& unique_id, uint32_t num_units_per_core_group) {
        return KernelSpec{
            .unique_id = unique_id,
            .source = std::filesystem::path(COMPUTE_KERNEL_PATH),
            .compiler_options = {.defines = compute_defines, .opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings = compute_dfb_bindings,
            .compile_time_args = {{"per_core_tile_cnt", num_units_per_core_group}},
            .runtime_arg_schema = {.common_runtime_arg_names = {"step"}},
            .hw_config = compute_config,
        };
    };
    bool has_core_group_2 = !core_group_2.ranges().empty();

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    float beta1_exponent = std::pow(beta1, step);
    float beta2_exponent = std::pow(beta2, step);

    const uint32_t f2u_lr = std::bit_cast<uint32_t>(lr);
    const uint32_t f2u_beta1 = std::bit_cast<uint32_t>(beta1);
    const uint32_t f2u_beta2 = std::bit_cast<uint32_t>(beta2);
    const uint32_t f2u_eps = std::bit_cast<uint32_t>(eps);
    const uint32_t f2u_weight_decay = std::bit_cast<uint32_t>(weight_decay);
    const uint32_t f2u_beta1_exponent = std::bit_cast<uint32_t>(beta1_exponent);
    const uint32_t f2u_beta2_exponent = std::bit_cast<uint32_t>(beta2_exponent);

    KernelRunArgs reader_run{
        .kernel = READER,
        .common_runtime_arg_values = {
            {"lr", f2u_lr},
            {"beta1", f2u_beta1},
            {"beta2", f2u_beta2},
            {"eps", f2u_eps},
            {"weight_decay", f2u_weight_decay},
            {"beta1_exponent", f2u_beta1_exponent},
            {"beta2_exponent", f2u_beta2_exponent},
            {"step", step},
            {"amsgrad", static_cast<uint32_t>(amsgrad)}}};
    KernelRunArgs writer_run{.kernel = WRITER};

    for (uint32_t i = 0, tile_offset = 0; i < num_cores; ++i) {
        CoreCoord core = {i / num_cores_y, i % num_cores_y};

        uint32_t num_tiles_per_core = 0;
        if (core_group_1.contains(core)) {
            num_tiles_per_core = num_units_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_per_core = num_units_per_core_group_2;
        } else {
            TT_THROW("Core not in specified core ranges.");
        }

        AddRuntimeArgsForNode(
            reader_run.runtime_arg_values,
            core,
            {{"num_tiles_per_core", num_tiles_per_core}, {"start_id", tile_offset}});
        AddRuntimeArgsForNode(
            writer_run.runtime_arg_values,
            core,
            {{"num_tiles_per_core", num_tiles_per_core}, {"start_id", tile_offset}});

        tile_offset += num_tiles_per_core;
    }

    Group<KernelSpec> kernels = {
        std::move(reader), std::move(writer), make_compute(COMPUTE_G1, num_units_per_core_group_1)};
    Group<WorkUnitSpec> work_units = {
        {.name = "core_group_1", .kernels = {READER, WRITER, COMPUTE_G1}, .target_nodes = core_group_1}};
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(reader_run),
        std::move(writer_run),
        KernelRunArgs{.kernel = COMPUTE_G1, .common_runtime_arg_values = {{"step", step}}}};
    if (has_core_group_2) {
        kernels.push_back(make_compute(COMPUTE_G2, num_units_per_core_group_2));
        work_units.push_back(
            {.name = "core_group_2", .kernels = {READER, WRITER, COMPUTE_G2}, .target_nodes = core_group_2});
        run_args.kernel_run_args.push_back(
            KernelRunArgs{.kernel = COMPUTE_G2, .common_runtime_arg_values = {{"step", step}}});
    }

    ProgramSpec spec{
        .name = "moreh_adamw",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                {.unique_id = PARAM_IN_TENSOR, .spec = param_in.tensor_spec()},
                {.unique_id = GRAD_TENSOR, .spec = grad.tensor_spec()},
                {.unique_id = EXP_AVG_IN_TENSOR, .spec = exp_avg_in.tensor_spec()},
                {.unique_id = EXP_AVG_SQ_IN_TENSOR, .spec = exp_avg_sq_in.tensor_spec()},
                {.unique_id = PARAM_OUT_TENSOR, .spec = param_out.tensor_spec()},
                {.unique_id = EXP_AVG_OUT_TENSOR, .spec = exp_avg_out.tensor_spec()},
                {.unique_id = EXP_AVG_SQ_OUT_TENSOR, .spec = exp_avg_sq_out.tensor_spec()},
            },
        .work_units = std::move(work_units),
    };
    run_args.tensor_args.emplace(PARAM_IN_TENSOR, param_in.mesh_tensor());
    run_args.tensor_args.emplace(GRAD_TENSOR, grad.mesh_tensor());
    run_args.tensor_args.emplace(EXP_AVG_IN_TENSOR, exp_avg_in.mesh_tensor());
    run_args.tensor_args.emplace(EXP_AVG_SQ_IN_TENSOR, exp_avg_sq_in.mesh_tensor());
    run_args.tensor_args.emplace(PARAM_OUT_TENSOR, param_out.mesh_tensor());
    run_args.tensor_args.emplace(EXP_AVG_OUT_TENSOR, exp_avg_out.mesh_tensor());
    run_args.tensor_args.emplace(EXP_AVG_SQ_OUT_TENSOR, exp_avg_sq_out.mesh_tensor());
    if (max_exp_avg_sq_in.has_value()) {
        spec.tensor_parameters.push_back(
            {.unique_id = MAX_EXP_AVG_SQ_IN_TENSOR, .spec = max_exp_avg_sq_in->tensor_spec()});
        run_args.tensor_args.emplace(MAX_EXP_AVG_SQ_IN_TENSOR, max_exp_avg_sq_in->mesh_tensor());
    }
    if (max_exp_avg_sq_out.has_value()) {
        spec.tensor_parameters.push_back(
            {.unique_id = MAX_EXP_AVG_SQ_OUT_TENSOR, .spec = max_exp_avg_sq_out->tensor_spec()});
        run_args.tensor_args.emplace(MAX_EXP_AVG_SQ_OUT_TENSOR, max_exp_avg_sq_out->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs MorehAdamWDeviceOperation::MorehAdamWProgramFactory::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // attribute_names excludes lr and step, so those two plus the beta exponents derived from step and
    // the tensor bindings are all that vary per dispatch; the work split is keyed by the shapes.
    const auto& param_in = tensor_args.param_in;
    const auto& max_exp_avg_sq_in = tensor_args.max_exp_avg_sq_in;
    // create_program_artifacts drops this output when amsgrad is off; the hit path has to match.
    const std::optional<Tensor> max_exp_avg_sq_out =
        operation_attributes.amsgrad ? tensor_return_value.at(3) : std::nullopt;

    const uint32_t step = operation_attributes.step;
    const uint32_t f2u_lr = std::bit_cast<uint32_t>(operation_attributes.lr);
    const uint32_t f2u_beta1_exponent =
        std::bit_cast<uint32_t>(static_cast<float>(std::pow(operation_attributes.beta1, step)));
    const uint32_t f2u_beta2_exponent =
        std::bit_cast<uint32_t>(static_cast<float>(std::pow(operation_attributes.beta2, step)));

    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(PARAM_IN_TENSOR, param_in.mesh_tensor());
    run_args.tensor_args.emplace(GRAD_TENSOR, tensor_args.grad.mesh_tensor());
    run_args.tensor_args.emplace(EXP_AVG_IN_TENSOR, tensor_args.exp_avg_in.mesh_tensor());
    run_args.tensor_args.emplace(EXP_AVG_SQ_IN_TENSOR, tensor_args.exp_avg_sq_in.mesh_tensor());
    run_args.tensor_args.emplace(PARAM_OUT_TENSOR, tensor_return_value.at(0)->mesh_tensor());
    run_args.tensor_args.emplace(EXP_AVG_OUT_TENSOR, tensor_return_value.at(1)->mesh_tensor());
    run_args.tensor_args.emplace(EXP_AVG_SQ_OUT_TENSOR, tensor_return_value.at(2)->mesh_tensor());
    if (max_exp_avg_sq_in.has_value()) {
        run_args.tensor_args.emplace(MAX_EXP_AVG_SQ_IN_TENSOR, max_exp_avg_sq_in->mesh_tensor());
    }
    if (max_exp_avg_sq_out.has_value()) {
        run_args.tensor_args.emplace(MAX_EXP_AVG_SQ_OUT_TENSOR, max_exp_avg_sq_out->mesh_tensor());
    }

    run_args.kernel_run_args = {
        KernelRunArgs{
            .kernel = READER,
            .common_runtime_arg_values =
                {{"lr", f2u_lr},
                 {"beta1_exponent", f2u_beta1_exponent},
                 {"beta2_exponent", f2u_beta2_exponent},
                 {"step", step}}},
        KernelRunArgs{.kernel = COMPUTE_G1, .common_runtime_arg_values = {{"step", step}}}};
    // step also feeds the compute kernel(s); the second one exists only when the split has a remainder
    // group, so reuse create_program_artifacts' own work-split helper rather than rebuilding the spec.
    const auto split = compute_adamw_work_split(param_in);
    if (!split.core_group_2.ranges().empty()) {
        run_args.kernel_run_args.push_back(
            KernelRunArgs{.kernel = COMPUTE_G2, .common_runtime_arg_values = {{"step", step}}});
    }
    return run_args;
}

}  // namespace ttnn::operations::moreh::moreh_adamw
