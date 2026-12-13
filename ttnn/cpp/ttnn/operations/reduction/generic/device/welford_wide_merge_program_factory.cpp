// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>
#include <cstdint>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/reduction/generic/device/reduce_op.hpp"
#include "welford_reduce_device_operation.hpp"
#include <tt-metalium/utils/work_split.hpp>

namespace ttnn::prim {

// Merge half of the wide-tensor std/var path. WelfordReduceProgramFactory with WelfordStage::WideLeaf wrote, for every
// row of tiles, `num_leaves` triples of FP32 tiles (mean_hi, population variance, mean_lo); this program merges the
// leaves of one row at a time on one core (one work unit per row of tiles) with Chan's formula, in leaf order.

WelfordWideMergePlan WelfordReduceDeviceOperation::WelfordWideMergeProgramFactory::select_plan(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_arg) {
    using namespace tt;
    using namespace tt::tt_metal;

    WelfordWideMergePlan plan;
    const Shape& padded_shape = tensor_arg.padded_shape();
    const std::uint32_t tile_height = tensor_arg.tensor_spec().tile().get_height();
    plan.tile_width = tensor_arg.tensor_spec().tile().get_width();
    TT_FATAL(plan.tile_width > 0 && tile_height > 0, "Tile dimensions must be non-zero");

    const std::uint32_t input_tiles_per_row = padded_shape[-1] / plan.tile_width;
    TT_FATAL(input_tiles_per_row >= 6 && input_tiles_per_row % 3 == 0, "Expected three statistics tiles per leaf");
    plan.num_leaves = input_tiles_per_row / 3;
    plan.leaf_tiles = operation_attributes.leaf_tiles;
    plan.W_total = plan.num_leaves * plan.leaf_tiles * plan.tile_width;
    plan.Ht = padded_shape[-2] / tile_height;
    plan.NC = tensor_arg.physical_volume() / (padded_shape[-2] * padded_shape[-1]);
    plan.num_work_units = plan.NC * plan.Ht;
    TT_FATAL(plan.num_work_units > 0, "Reduction must contain at least one work unit");

    plan.output_format = datatype_to_dataformat_converter(operation_attributes.output_dtype);
    std::tie(std::ignore, std::ignore, plan.fp32_dest_acc_en, std::ignore, std::ignore) =
        get_compute_kernel_config_args(tensor_arg.device()->arch(), operation_attributes.compute_kernel_config);
    TT_FATAL(plan.fp32_dest_acc_en, "The wide std/var merge requires fp32_dest_acc_en=true in the compute kernel config");

    plan.is_std = operation_attributes.math_op == ReduceOpMath::STD;
    const float post_mul_scaler =
        plan.is_std ? std::abs(operation_attributes.scalar) : operation_attributes.scalar * operation_attributes.scalar;
    plan.post_mul_scaler_bits = std::bit_cast<std::uint32_t>(post_mul_scaler);

    // Bessel's correction: var_unbiased = var_population * n / (n - 1), applied once to the merged result.
    if (operation_attributes.correction) {
        TT_FATAL(plan.W_total >= 2, "Bessel's correction requires at least 2 elements, got {}", plan.W_total);
        plan.variance_scale_bits = std::bit_cast<std::uint32_t>(
            static_cast<float>(static_cast<double>(plan.W_total) / static_cast<double>(plan.W_total - 1)));
    } else {
        plan.variance_scale_bits = std::bit_cast<std::uint32_t>(1.0f);
    }

    // Pages are read a batch at a time (one leaf triple, or a few); the input buffer holds two batches, so the batch
    // must divide a row.
    plan.reader_batch = 3 * (plan.num_leaves % 4 == 0 ? 4 : (plan.num_leaves % 2 == 0 ? 2 : 1));

    if (operation_attributes.sub_core_grids.has_value()) {
        std::tie(
            plan.num_cores,
            plan.all_cores,
            plan.core_group_1,
            plan.core_group_2,
            plan.work_group_1,
            plan.work_group_2) = split_work_to_cores(*operation_attributes.sub_core_grids, plan.num_work_units);
    } else {
        std::tie(
            plan.num_cores,
            plan.all_cores,
            plan.core_group_1,
            plan.core_group_2,
            plan.work_group_1,
            plan.work_group_2) =
            split_work_to_cores(tensor_arg.device()->compute_with_storage_grid_size(), plan.num_work_units);
    }
    return plan;
}

ttnn::device_operation::ProgramArtifacts
WelfordReduceDeviceOperation::WelfordWideMergeProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_arg,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& input = tensor_arg.mesh_tensor();
    const auto& output = tensor_return_value.mesh_tensor();
    const auto plan = select_plan(operation_attributes, tensor_arg);
    const tt_metal::distributed::MeshDevice& device = input.device();

    const auto fp32_tile_size = tile_size(DataFormat::Float32);
    const auto output_tile_size = tile_size(plan.output_format);
    const std::uint32_t input_tiles_per_row = 3 * plan.num_leaves;

    // Program-scope resource names (see WelfordReduceProgramFactory for why they are function-local).
    const DFBSpecName IN_DFB{"in"};
    const DFBSpecName OUT_DFB{"out"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_G1{"compute_g1"};
    const KernelSpecName COMPUTE_G2{"compute_g2"};
    const TensorParamName INPUT_TENSOR{"input"};
    const TensorParamName OUTPUT_TENSOR{"output"};

    ProgramSpec spec;
    spec.name = "welford_wide_merge_w";

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = IN_DFB,
        .entry_size = fp32_tile_size,
        .num_entries = 2 * plan.reader_batch,
        .data_format_metadata = DataFormat::Float32,
    });
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_DFB,
        .entry_size = output_tile_size,
        .num_entries = 2,
        .data_format_metadata = plan.output_format,
    });

    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT_TENSOR, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT_TENSOR, .spec = output.tensor_spec()});

    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/dataflow/reader_welford_leaf_stats.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "src"}},
        .compile_time_args = {{"batch", plan.reader_batch}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
            "writer_unary_interleaved_start_id_metal2.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_DFB,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT_TENSOR, .accessor_name = "dst"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    // The merge keeps the running statistics, the leaf being merged and two temporaries in DEST: eight FP32 tiles,
    // which needs the full DEST rather than half of it.
    auto compute_hw = ttnn::to_compute_hardware_config(operation_attributes.compute_kernel_config);
    compute_hw.sfpu_precision_mode = Precision::Precise;
    compute_hw.double_buffer_dest = false;
    compute_hw.unpack_modes.emplace(IN_DFB, UnpackMode::UnpackToDest);

    std::map<std::string, std::string> defines;
    defines["ENABLE_FP32_DEST_ACC"] = "1";
    defines["DST_SYNC_FULL"] = "1";

    const Group<std::string> compute_common_rta_names = {"post_mul_scaler_bits"};
    auto make_compute = [&](const KernelSpecName& unique_id) {
        return KernelSpec{
            .unique_id = unique_id,
            .source = "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/welford_merge_w.cpp",
            .compiler_options =
                {.defines = KernelSpec::CompilerOptions::Defines(defines),
                 .opt_level = tt::tt_metal::KernelBuildOptLevel::O3},
            .dfb_bindings =
                {DFBBinding{
                     .dfb_spec_name = IN_DFB,
                     .accessor_name = "in",
                     .endpoint_type = DFBEndpointType::CONSUMER,
                 },
                 DFBBinding{
                     .dfb_spec_name = OUT_DFB,
                     .accessor_name = "out",
                     .endpoint_type = DFBEndpointType::PRODUCER,
                 }},
            .compile_time_args =
                {{"num_leaves", plan.num_leaves},
                 {"is_std", static_cast<std::uint32_t>(plan.is_std)},
                 {"variance_scale_bits", plan.variance_scale_bits}},
            .runtime_arg_schema = {.runtime_arg_names = {"NCHt"}, .common_runtime_arg_names = compute_common_rta_names},
            .hw_config = compute_hw,
        };
    };
    spec.kernels.push_back(make_compute(COMPUTE_G1));
    const bool has_core_group_2 = !plan.core_group_2.ranges().empty();
    if (has_core_group_2) {
        spec.kernels.push_back(make_compute(COMPUTE_G2));
    }

    spec.work_units.push_back(
        WorkUnitSpec{.name = "wu_g1", .kernels = {READER, WRITER, COMPUTE_G1}, .target_nodes = plan.core_group_1});
    if (has_core_group_2) {
        spec.work_units.push_back(
            WorkUnitSpec{.name = "wu_g2", .kernels = {READER, WRITER, COMPUTE_G2}, .target_nodes = plan.core_group_2});
    }

    // Runtime args: work units (rows of tiles) are dealt to cores in order, as in the W reduce.
    std::vector<CoreCoord> cores;
    if (operation_attributes.sub_core_grids.has_value()) {
        for (const auto& range : plan.all_cores.ranges()) {
            for (int y = range.start_coord.y; y <= range.end_coord.y; ++y) {
                for (int x = range.start_coord.x; x <= range.end_coord.x; ++x) {
                    cores.emplace_back(x, y);
                }
            }
        }
    } else {
        const auto compute_grid = device.compute_with_storage_grid_size();
        cores = grid_to_cores(plan.num_cores, compute_grid.x, compute_grid.y, false);
    }

    ProgramRunArgs run_args;
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_g1_run_args{.kernel = COMPUTE_G1};
    KernelRunArgs compute_g2_run_args{.kernel = COMPUTE_G2};

    std::uint32_t row_offset = 0;
    for (std::uint32_t i = 0; i < plan.num_cores; ++i) {
        const CoreCoord& core = cores[i];
        const bool in_g1 = plan.core_group_1.contains(core);
        std::uint32_t rows = 0;
        if (in_g1) {
            rows = plan.work_group_1;
        } else if (plan.core_group_2.contains(core)) {
            rows = plan.work_group_2;
        } else {
            TT_THROW("Core not in specified core ranges");
        }
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"num_tiles", rows * input_tiles_per_row}, {"start_id", row_offset * input_tiles_per_row}});
        AddRuntimeArgsForNode(
            (in_g1 ? compute_g1_run_args : compute_g2_run_args).runtime_arg_values, core, {{"NCHt", rows}});
        AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"num_pages", rows}, {"start_id", row_offset}});
        row_offset += rows;
    }

    const KernelRunArgs::CommonRuntimeArgValues compute_common_args{{"post_mul_scaler_bits", plan.post_mul_scaler_bits}};
    compute_g1_run_args.common_runtime_arg_values = compute_common_args;
    compute_g2_run_args.common_runtime_arg_values = compute_common_args;

    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.kernel_run_args.push_back(std::move(compute_g1_run_args));
    if (has_core_group_2) {
        run_args.kernel_run_args.push_back(std::move(compute_g2_run_args));
    }
    run_args.tensor_args.emplace(INPUT_TENSOR, TensorArgument{input});
    run_args.tensor_args.emplace(OUTPUT_TENSOR, TensorArgument{output});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

tt::tt_metal::ProgramRunArgs WelfordReduceDeviceOperation::WelfordWideMergeProgramFactory::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_arg,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    using namespace tt::tt_metal;
    const auto& input = tensor_arg.mesh_tensor();
    const auto& output = tensor_return_value.mesh_tensor();

    // Names must match create_program_artifacts.
    const KernelSpecName COMPUTE_G1{"compute_g1"};
    const KernelSpecName COMPUTE_G2{"compute_g2"};
    const TensorParamName INPUT_TENSOR{"input"};
    const TensorParamName OUTPUT_TENSOR{"output"};

    // compute_program_hash excludes the scalar, so a cache hit must re-apply it.
    ProgramRunArgs params;
    const auto plan = select_plan(operation_attributes, tensor_arg);
    const KernelRunArgs::CommonRuntimeArgValues compute_common_args{{"post_mul_scaler_bits", plan.post_mul_scaler_bits}};
    params.kernel_run_args.push_back(
        KernelRunArgs{.kernel = COMPUTE_G1, .common_runtime_arg_values = compute_common_args});
    if (!plan.core_group_2.ranges().empty()) {
        params.kernel_run_args.push_back(
            KernelRunArgs{.kernel = COMPUTE_G2, .common_runtime_arg_values = compute_common_args});
    }
    params.tensor_args.emplace(INPUT_TENSOR, TensorArgument{input});
    params.tensor_args.emplace(OUTPUT_TENSOR, TensorArgument{output});
    return params;
}

}  // namespace ttnn::prim
