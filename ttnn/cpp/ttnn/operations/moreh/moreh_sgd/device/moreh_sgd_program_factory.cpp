// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <filesystem>

#include "moreh_sgd_device_operation.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::moreh::moreh_sgd {

using namespace tt::tt_metal;

static constexpr const char* READER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_sgd/device/kernels/reader_moreh_sgd.cpp";
static constexpr const char* WRITER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_sgd/device/kernels/writer_moreh_sgd.cpp";
static constexpr const char* COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/moreh/moreh_sgd/device/kernels/moreh_sgd.cpp";

const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE_G1{"compute_g1"};
const KernelSpecName COMPUTE_G2{"compute_g2"};

const DFBSpecName PARAM_IN_DFB{"param_in"};          // c_0
const DFBSpecName GRAD_DFB{"grad"};                  // c_1
const DFBSpecName MOMENTUM_IN_DFB{"momentum_in"};    // c_2
const DFBSpecName PARAM_OUT_DFB{"param_out"};        // c_16
const DFBSpecName MOMENTUM_OUT_DFB{"momentum_out"};  // c_17
const DFBSpecName SCALAR_ARGS_DFB{"scalar_args"};    // c_24
const DFBSpecName TMP1_DFB{"tmp1"};                  // c_25
const DFBSpecName TMP2_DFB{"tmp2"};                  // c_26
const DFBSpecName TMP3_DFB{"tmp3"};                  // c_27
const DFBSpecName TMP4_DFB{"tmp4"};                  // c_28

const TensorParamName PARAM_IN_TENSOR{"param_in"};
const TensorParamName GRAD_TENSOR{"grad"};
const TensorParamName MOMENTUM_IN_TENSOR{"momentum_in"};
const TensorParamName PARAM_OUT_TENSOR{"param_out"};
const TensorParamName MOMENTUM_OUT_TENSOR{"momentum_out"};

ttnn::device_operation::ProgramArtifacts MorehSgdOperation::MorehSgdProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output_tensor) {
    const auto& param_in = tensor_args.param_in;
    const auto& grad = tensor_args.grad;
    const std::optional<Tensor>& momentum_buffer_in = tensor_args.momentum_buffer_in;

    auto& output_tensors = output_tensor;
    auto& param_out = output_tensors.at(0).value();
    auto& momentum_buffer_out = output_tensors.at(1);

    auto lr = operation_attributes.lr;
    auto momentum = operation_attributes.momentum;
    auto dampening = operation_attributes.dampening;
    auto weight_decay = operation_attributes.weight_decay;
    auto nesterov = operation_attributes.nesterov;
    auto momentum_initialized = operation_attributes.momentum_initialized;

    auto compute_kernel_config = operation_attributes.compute_kernel_config;

    auto shape = param_in.padded_shape();
    auto H = shape[-2];
    auto W = shape[-1];
    auto num = param_in.physical_volume() / H / W;
    auto Ht = H / tt::constants::TILE_HEIGHT;
    auto Wt = W / tt::constants::TILE_WIDTH;

    bool has_momentum_buffer_out = momentum_buffer_out.has_value();

    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////
    MeshDevice* device = param_in.device();
    auto grid = device->compute_with_storage_grid_size();
    uint32_t units_to_divide = num * Ht * Wt;
    uint32_t core_h = grid.y;

    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        split_work_to_cores(grid, units_to_divide);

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

    Group<DataflowBufferSpec> dataflow_buffers = {
        {.unique_id = PARAM_IN_DFB,
         .entry_size = data_tile_size,
         .num_entries = 2,
         .data_format_metadata = data_format},
        {.unique_id = GRAD_DFB, .entry_size = data_tile_size, .num_entries = 2, .data_format_metadata = data_format},
        {.unique_id = MOMENTUM_IN_DFB,
         .entry_size = data_tile_size,
         .num_entries = 2,
         .data_format_metadata = data_format},
        {.unique_id = PARAM_OUT_DFB,
         .entry_size = data_tile_size,
         .num_entries = 2,
         .data_format_metadata = data_format},
        {.unique_id = MOMENTUM_OUT_DFB,
         .entry_size = data_tile_size,
         .num_entries = 2,
         .data_format_metadata = data_format},
        // lr, momentum, dampening, weight_decay, one
        {.unique_id = SCALAR_ARGS_DFB,
         .entry_size = intermed_tile_size,
         .num_entries = 5,
         .data_format_metadata = intermed_cb_format},
        {.unique_id = TMP1_DFB,
         .entry_size = intermed_tile_size,
         .num_entries = 1,
         .data_format_metadata = intermed_cb_format},
        {.unique_id = TMP2_DFB,
         .entry_size = intermed_tile_size,
         .num_entries = 1,
         .data_format_metadata = intermed_cb_format},
        {.unique_id = TMP3_DFB,
         .entry_size = intermed_tile_size,
         .num_entries = 1,
         .data_format_metadata = intermed_cb_format},
        {.unique_id = TMP4_DFB,
         .entry_size = intermed_tile_size,
         .num_entries = 1,
         .data_format_metadata = intermed_cb_format},
    };

    ////////////////////////////////////////////////////////////////////////////
    //                         Kernels defines
    ////////////////////////////////////////////////////////////////////////////
    KernelSpec::CompilerOptions::Defines reader_defines;
    KernelSpec::CompilerOptions::Defines writer_defines;
    KernelSpec::CompilerOptions::Defines compute_defines;

    if (weight_decay != 0) {
        reader_defines.emplace("WEIGHT_DECAY", "1");
        compute_defines.emplace("WEIGHT_DECAY", "1");
    }

    if (momentum != 0) {
        reader_defines.emplace("MOMENTUM", "1");
        compute_defines.emplace("MOMENTUM", "1");
        writer_defines.emplace("MOMENTUM", "1");
    }

    if (momentum_initialized) {
        reader_defines.emplace("MOMENTUM_INITIALIZED", "1");
        compute_defines.emplace("MOMENTUM_INITIALIZED", "1");
    }

    if (nesterov) {
        reader_defines.emplace("NESTEROV", "1");
        compute_defines.emplace("NESTEROV", "1");
    }

    if (fp32_dest_acc_en) {
        reader_defines.emplace("FP32_DEST_ACC_EN", "1");
        compute_defines.emplace("FP32_DEST_ACC_EN", "1");
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    KernelSpec reader{
        .unique_id = READER,
        .source = std::filesystem::path(READER_KERNEL_PATH),
        .compiler_options = {.defines = std::move(reader_defines)},
        .dfb_bindings =
            {
                {.dfb_spec_name = PARAM_IN_DFB,
                 .accessor_name = "param_in",
                 .endpoint_type = DFBEndpointType::PRODUCER},
                {.dfb_spec_name = GRAD_DFB, .accessor_name = "grad", .endpoint_type = DFBEndpointType::PRODUCER},
                {.dfb_spec_name = MOMENTUM_IN_DFB,
                 .accessor_name = "momentum_in",
                 .endpoint_type = DFBEndpointType::PRODUCER},
                {.dfb_spec_name = SCALAR_ARGS_DFB,
                 .accessor_name = "scalar_args",
                 .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .tensor_bindings =
            {
                {.tensor_parameter_name = PARAM_IN_TENSOR, .accessor_name = "param_in"},
                {.tensor_parameter_name = GRAD_TENSOR, .accessor_name = "grad"},
            },
        .runtime_arg_schema =
            {.runtime_arg_names = {"num_tiles", "tile_offset"},
             .common_runtime_arg_names = {"lr", "momentum", "dampening", "weight_decay", "one"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    if (momentum_buffer_in.has_value()) {
        reader.tensor_bindings.push_back({.tensor_parameter_name = MOMENTUM_IN_TENSOR, .accessor_name = "momentum_in"});
    }

    KernelSpec writer{
        .unique_id = WRITER,
        .source = std::filesystem::path(WRITER_KERNEL_PATH),
        .compiler_options = {.defines = std::move(writer_defines)},
        .dfb_bindings =
            {
                {.dfb_spec_name = PARAM_OUT_DFB,
                 .accessor_name = "param_out",
                 .endpoint_type = DFBEndpointType::CONSUMER},
                {.dfb_spec_name = MOMENTUM_OUT_DFB,
                 .accessor_name = "momentum_out",
                 .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .tensor_bindings = {{.tensor_parameter_name = PARAM_OUT_TENSOR, .accessor_name = "param_out"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "tile_offset"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    if (has_momentum_buffer_out) {
        writer.tensor_bindings.push_back(
            {.tensor_parameter_name = MOMENTUM_OUT_TENSOR, .accessor_name = "momentum_out"});
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      ComputeKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    ComputeHardwareConfig compute_config{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = !dst_full_sync_en,
    };
    // A consumed Float32 DFB needs an explicit mode; UnpackToSrc is the legacy default.
    if (fp32_dest_acc_en) {
        for (const auto& dfb : {SCALAR_ARGS_DFB, TMP1_DFB, TMP2_DFB, TMP3_DFB, TMP4_DFB}) {
            compute_config.unpack_modes[dfb] = UnpackMode::UnpackToSrc;
        }
    }

    // Compute kernel for core_group_1, and for core_group_2 (may be empty)
    auto make_compute = [&](const KernelSpecName& unique_id, uint32_t num_tiles_per_core_group) {
        return KernelSpec{
            .unique_id = unique_id,
            .source = std::filesystem::path(COMPUTE_KERNEL_PATH),
            .compiler_options = {.defines = compute_defines, .opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {
                    {.dfb_spec_name = PARAM_IN_DFB,
                     .accessor_name = "param_in",
                     .endpoint_type = DFBEndpointType::CONSUMER},
                    {.dfb_spec_name = GRAD_DFB, .accessor_name = "grad", .endpoint_type = DFBEndpointType::CONSUMER},
                    {.dfb_spec_name = MOMENTUM_IN_DFB,
                     .accessor_name = "momentum_in",
                     .endpoint_type = DFBEndpointType::CONSUMER},
                    {.dfb_spec_name = PARAM_OUT_DFB,
                     .accessor_name = "param_out",
                     .endpoint_type = DFBEndpointType::PRODUCER},
                    {.dfb_spec_name = MOMENTUM_OUT_DFB,
                     .accessor_name = "momentum_out",
                     .endpoint_type = DFBEndpointType::PRODUCER},
                    {.dfb_spec_name = SCALAR_ARGS_DFB,
                     .accessor_name = "scalar_args",
                     .endpoint_type = DFBEndpointType::CONSUMER},
                    {.dfb_spec_name = TMP1_DFB, .accessor_name = "tmp1", .endpoint_type = DFBEndpointType::PRODUCER},
                    {.dfb_spec_name = TMP1_DFB, .accessor_name = "tmp1", .endpoint_type = DFBEndpointType::CONSUMER},
                    {.dfb_spec_name = TMP2_DFB, .accessor_name = "tmp2", .endpoint_type = DFBEndpointType::PRODUCER},
                    {.dfb_spec_name = TMP2_DFB, .accessor_name = "tmp2", .endpoint_type = DFBEndpointType::CONSUMER},
                    {.dfb_spec_name = TMP3_DFB, .accessor_name = "tmp3", .endpoint_type = DFBEndpointType::PRODUCER},
                    {.dfb_spec_name = TMP3_DFB, .accessor_name = "tmp3", .endpoint_type = DFBEndpointType::CONSUMER},
                    {.dfb_spec_name = TMP4_DFB, .accessor_name = "tmp4", .endpoint_type = DFBEndpointType::PRODUCER},
                    {.dfb_spec_name = TMP4_DFB, .accessor_name = "tmp4", .endpoint_type = DFBEndpointType::CONSUMER},
                },
            .compile_time_args = {{"num_tiles", num_tiles_per_core_group}},
            .hw_config = compute_config,
        };
    };
    bool has_core_group_2 = !core_group_2.ranges().empty();

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    const uint32_t u_lr = std::bit_cast<uint32_t>(lr);
    const uint32_t u_momentum = std::bit_cast<uint32_t>(momentum);
    const uint32_t u_dampening = std::bit_cast<uint32_t>(dampening);
    const uint32_t u_weight_decay = std::bit_cast<uint32_t>(weight_decay);
    const uint32_t u_one = std::bit_cast<uint32_t>(1.0f);

    KernelRunArgs reader_run{
        .kernel = READER,
        .common_runtime_arg_values = {
            {"lr", u_lr},
            {"momentum", u_momentum},
            {"dampening", u_dampening},
            {"weight_decay", u_weight_decay},
            {"one", u_one}}};
    KernelRunArgs writer_run{.kernel = WRITER};

    for (uint32_t i = 0, tile_offset = 0; i < num_cores; i++) {
        CoreCoord core = {i / core_h, i % core_h};
        uint32_t num_tiles_per_core;
        if (core_group_1.contains(core)) {
            num_tiles_per_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_per_core = num_tiles_per_core_group_2;
        } else {
            TT_FATAL(false, "Core not in specified core ranges");
        }

        AddRuntimeArgsForNode(
            reader_run.runtime_arg_values, core, {{"num_tiles", num_tiles_per_core}, {"tile_offset", tile_offset}});
        AddRuntimeArgsForNode(
            writer_run.runtime_arg_values, core, {{"num_tiles", num_tiles_per_core}, {"tile_offset", tile_offset}});

        tile_offset += num_tiles_per_core;
    }

    Group<KernelSpec> kernels = {
        std::move(reader), std::move(writer), make_compute(COMPUTE_G1, num_tiles_per_core_group_1)};
    Group<WorkUnitSpec> work_units = {
        {.name = "core_group_1", .kernels = {READER, WRITER, COMPUTE_G1}, .target_nodes = core_group_1}};
    if (has_core_group_2) {
        kernels.push_back(make_compute(COMPUTE_G2, num_tiles_per_core_group_2));
        work_units.push_back(
            {.name = "core_group_2", .kernels = {READER, WRITER, COMPUTE_G2}, .target_nodes = core_group_2});
    }

    ProgramSpec spec{
        .name = "moreh_sgd",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                {.unique_id = PARAM_IN_TENSOR, .spec = param_in.tensor_spec()},
                {.unique_id = GRAD_TENSOR, .spec = grad.tensor_spec()},
                {.unique_id = PARAM_OUT_TENSOR, .spec = param_out.tensor_spec()},
            },
        .work_units = std::move(work_units),
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run), std::move(writer_run)};
    run_args.tensor_args.emplace(PARAM_IN_TENSOR, param_in.mesh_tensor());
    run_args.tensor_args.emplace(GRAD_TENSOR, grad.mesh_tensor());
    run_args.tensor_args.emplace(PARAM_OUT_TENSOR, param_out.mesh_tensor());
    if (momentum_buffer_in.has_value()) {
        spec.tensor_parameters.push_back({.unique_id = MOMENTUM_IN_TENSOR, .spec = momentum_buffer_in->tensor_spec()});
        run_args.tensor_args.emplace(MOMENTUM_IN_TENSOR, momentum_buffer_in->mesh_tensor());
    }
    if (has_momentum_buffer_out) {
        spec.tensor_parameters.push_back(
            {.unique_id = MOMENTUM_OUT_TENSOR, .spec = momentum_buffer_out->tensor_spec()});
        run_args.tensor_args.emplace(MOMENTUM_OUT_TENSOR, momentum_buffer_out->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs MorehSgdOperation::MorehSgdProgramFactory::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output_tensor,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Since lr is not part of the program hash, a cache hit can come from a call with a different lr.
    // This hook re-supplies every tensor binding and the current lr.
    const auto& momentum_buffer_in = tensor_args.momentum_buffer_in;
    const auto& momentum_buffer_out = output_tensor.at(1);

    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(PARAM_IN_TENSOR, tensor_args.param_in.mesh_tensor());
    run_args.tensor_args.emplace(GRAD_TENSOR, tensor_args.grad.mesh_tensor());
    run_args.tensor_args.emplace(PARAM_OUT_TENSOR, output_tensor.at(0)->mesh_tensor());
    if (momentum_buffer_in.has_value()) {
        run_args.tensor_args.emplace(MOMENTUM_IN_TENSOR, momentum_buffer_in->mesh_tensor());
    }
    if (momentum_buffer_out.has_value()) {
        run_args.tensor_args.emplace(MOMENTUM_OUT_TENSOR, momentum_buffer_out->mesh_tensor());
    }
    run_args.kernel_run_args = {KernelRunArgs{
        .kernel = READER, .common_runtime_arg_values = {{"lr", std::bit_cast<uint32_t>(operation_attributes.lr)}}}};
    return run_args;
}

}  // namespace ttnn::operations::moreh::moreh_sgd
