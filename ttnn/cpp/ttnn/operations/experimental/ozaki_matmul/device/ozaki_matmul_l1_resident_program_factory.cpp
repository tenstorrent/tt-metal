// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_matmul_l1_resident_program_factory.hpp"

#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ozaki_common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::constants;
using namespace tt::tt_metal;

ttnn::device_operation::ProgramArtifacts OzakiMatmulL1ResidentProgramFactory::create_program_artifacts(
    const OzakiMatmulParams& operation_attributes, const OzakiMatmulInputs& tensor_args, Tensor& output_tensor) {
    const auto& input = tensor_args.input_tensor;
    const auto& weight = tensor_args.weight_sliced_tensor;
    const bool has_bias = tensor_args.bias_tensor.has_value();
    const bool has_residual = tensor_args.residual_tensor.has_value();
    const bool has_gelu = (operation_attributes.activation == OzakiActivation::GELU);

    bool bias_is_single_row = false;
    if (has_bias) {
        const auto& bias_shape = tensor_args.bias_tensor->logical_shape();
        bias_is_single_row = (bias_shape.rank() == 1 || bias_shape[-2] == 1);
    }

    const auto batch_info = compute_broadcast_batch_info(input.logical_shape(), weight.logical_shape());
    std::array<uint32_t, kMaxBatchDims> bias_strides = {0, 0, 0, 0};
    bool bias_has_batch = false;
    if (has_bias) {
        bias_strides = compute_bias_broadcast_strides(tensor_args.bias_tensor->logical_shape(), batch_info);
        for (uint32_t stride : bias_strides) {
            if (stride != 0) {
                bias_has_batch = true;
                break;
            }
        }
    }

    const uint32_t m_tiles = tt::div_up(input.logical_shape()[-2], TILE_HEIGHT);
    const uint32_t k_tiles = tt::div_up(input.logical_shape()[-1], TILE_WIDTH);
    const uint32_t n_tiles = tt::div_up(weight.logical_shape()[-1], TILE_WIDTH);
    const uint32_t k_tail = input.logical_shape()[-1] % TILE_WIDTH;
    const uint32_t total_m_tiles = batch_info.total_batches * m_tiles;
    const bool per_batch_partition =
        (batch_info.b_batches > 1) || bias_has_batch || (batch_info.a_batches != batch_info.total_batches);

    const uint32_t num_slices_a = operation_attributes.num_slices_a;
    const uint32_t num_slices_b = operation_attributes.num_slices_b;
    const auto pairs = make_ozaki_pairs(
        num_slices_a, num_slices_b, operation_attributes.max_bit_sum, kDefaultBitsA, kDefaultBitsB);
    const uint32_t num_pairs = static_cast<uint32_t>(pairs.size());

    const auto all_cores = corerange_to_cores(operation_attributes.worker_core_grid, std::nullopt, true);
    const auto plan = plan_l1_resident_grid(
        batch_info.total_batches,
        m_tiles,
        k_tiles,
        n_tiles,
        num_slices_a,
        num_slices_b,
        num_pairs,
        has_bias,
        bias_is_single_row,
        has_gelu,
        has_residual,
        per_batch_partition,
        static_cast<uint32_t>(all_cores.size()),
        operation_attributes.l1_budget_bytes);

    TT_FATAL(plan.feasible, "OzakiMatmulL1ResidentProgramFactory selected for infeasible L1 plan");

    const uint32_t num_active_cores = plan.row_groups * plan.col_groups;
    std::vector<CoreCoord> active_cores(all_cores.begin(), all_cores.begin() + num_active_cores);
    std::vector<CoreRange> active_ranges;
    active_ranges.reserve(active_cores.size());
    for (const auto& core : active_cores) {
        active_ranges.emplace_back(core, core);
    }
    CoreRangeSet active_core_set(active_ranges);

    // Dataflow buffers, the same on every active core so a_slices_all sits at the same L1 address on all peers.
    const uint32_t fp32_tile_bytes = tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tile_size(tt::DataFormat::Float16_b);
    const uint32_t bfp8_tile_bytes = tile_size(tt::DataFormat::Bfp8_b);

    ProgramSpec spec;
    const DFBSpecName input_a_dfb{"input_a"};
    const DFBSpecName weight_slices_dfb{"weight_slices"};
    const DFBSpecName a_slices_all_dfb{"a_slices_all"};
    const DFBSpecName bias_raw_dfb{"bias_raw"};
    const DFBSpecName bias_broadcast_dfb{"bias_broadcast"};
    const DFBSpecName residual_dfb{"residual"};
    const DFBSpecName a_slices_local_dfb{"a_slices_local"};
    const DFBSpecName quantized_slice_tmp_dfb{"quantized_slice_tmp"};
    const DFBSpecName output_dfb{"output"};
    auto push_dfb = [&](const DFBSpecName& name, uint32_t num_entries, uint32_t entry_size, tt::DataFormat format) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = entry_size,
            .num_entries = num_entries,
            .data_format_metadata = format,
        });
    };

    uint32_t a_slices_buffers = 1u;
    if (plan.use_ksplit) {
        a_slices_buffers = 2u;
    }

    push_dfb(input_a_dfb, 2 * plan.a_read_rows * plan.k_tiles_per_core, fp32_tile_bytes, tt::DataFormat::Float32);
    push_dfb(
        weight_slices_dfb, num_slices_b * k_tiles * plan.max_cols_per_core, bf16_tile_bytes, tt::DataFormat::Float16_b);
    push_dfb(
        a_slices_all_dfb,
        a_slices_buffers * num_slices_a * plan.m_block_tiles * k_tiles,
        bfp8_tile_bytes,
        tt::DataFormat::Bfp8_b);
    push_dfb(quantized_slice_tmp_dfb, 4, bfp8_tile_bytes, tt::DataFormat::Bfp8_b);
    push_dfb(output_dfb, 2 * plan.m_block_tiles * plan.max_cols_per_core, fp32_tile_bytes, tt::DataFormat::Float32);

    const SemaphoreSpecName free_sem{"free_sem"};
    const SemaphoreSpecName data_sem{"data_sem"};
    if (plan.use_ksplit) {
        push_dfb(
            a_slices_local_dfb,
            num_slices_a * plan.m_block_tiles * plan.k_tiles_per_core,
            bfp8_tile_bytes,
            tt::DataFormat::Bfp8_b);
        // The writer binds a_slices_all too, for its base address: it writes its K-segment into every peer's
        // a_slices_all, which the peer's reader reserves and pushes.
        for (auto& dfb : spec.dataflow_buffers) {
            if (dfb.unique_id == a_slices_all_dfb) {
                dfb.advanced_options.allow_instance_multi_binding = true;
            }
        }
        spec.semaphores = {
            SemaphoreSpec{.unique_id = free_sem, .target_nodes = active_core_set},
            SemaphoreSpec{.unique_id = data_sem, .target_nodes = active_core_set},
        };
    }

    if (has_bias) {
        push_dfb(bias_raw_dfb, plan.max_cols_per_core, fp32_tile_bytes, tt::DataFormat::Float32);
        if (bias_is_single_row) {
            push_dfb(bias_broadcast_dfb, plan.max_cols_per_core, fp32_tile_bytes, tt::DataFormat::Float32);
        }
    }

    if (has_residual) {
        push_dfb(
            residual_dfb, 2 * plan.m_block_tiles * plan.max_cols_per_core, fp32_tile_bytes, tt::DataFormat::Float32);
    }

    const TensorParamName input_param{"input"};
    const TensorParamName weight_param{"weight"};
    const TensorParamName bias_param{"bias"};
    const TensorParamName residual_param{"residual"};
    const TensorParamName output_param{"output"};
    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& weight_mesh_tensor = weight.mesh_tensor();
    const auto& output_mesh_tensor = output_tensor.mesh_tensor();
    spec.tensor_parameters = {
        TensorParameter{.unique_id = input_param, .spec = input_mesh_tensor.tensor_spec()},
        TensorParameter{.unique_id = weight_param, .spec = weight_mesh_tensor.tensor_spec()},
        TensorParameter{.unique_id = output_param, .spec = output_mesh_tensor.tensor_spec()},
    };
    if (has_bias) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = bias_param, .spec = tensor_args.bias_tensor->mesh_tensor().tensor_spec()});
    }
    if (has_residual) {
        spec.tensor_parameters.push_back(TensorParameter{
            .unique_id = residual_param, .spec = tensor_args.residual_tensor->mesh_tensor().tensor_spec()});
    }

    auto flag_str = [](bool enabled) -> std::string {
        if (enabled) {
            return "1";
        }
        return "0";
    };

    const KernelSpec::CompilerOptions::Defines defines = {
        {"HAS_BIAS", flag_str(has_bias)},
        {"BIAS_IS_1ROW", flag_str(bias_is_single_row)},
        {"HAS_GELU", flag_str(has_gelu)},
        {"HAS_RESID", flag_str(has_residual)},
        {"USE_KSPLIT", flag_str(plan.use_ksplit)},
        {"USE_LINOVL", flag_str(plan.use_pack_gelu_overlap)},
        {"LINOVL_NCH", std::to_string(plan.overlap_chunk_cols)},
    };
    const uint32_t peer_xy_size = 2 * plan.col_groups;

    const KernelSpecName reader_name{"reader"};
    const KernelSpecName writer_name{"writer"};
    const KernelSpecName compute_name{"compute"};
    KernelSpec reader{
        .unique_id = reader_name,
        .source = std::string(kKernelDir) + "dataflow/ozaki_mm_l1_reader.cpp",
        .compiler_options = {.defines = defines},
        .dfb_bindings = {ProducerOf(input_a_dfb, "input_a"), ProducerOf(weight_slices_dfb, "weight_slices")},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = input_param, .accessor_name = "input"},
                TensorBinding{.tensor_parameter_name = weight_param, .accessor_name = "weight"},
            },
        .compile_time_args =
            {
                {"k_tiles_total", k_tiles},
                {"n_tiles_total", n_tiles},
                {"num_slices_a", num_slices_a},
                {"num_slices_b", num_slices_b},
                {"k_tiles_to_slice", plan.k_tiles_per_core},
                {"max_col_tiles", plan.max_cols_per_core},
                {"m_block_tiles", plan.m_block_tiles},
                {"a_read_rows", plan.a_read_rows},
                {"k_tail", k_tail},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"input_row_start",
                     "num_row_tiles",
                     "col_start",
                     "num_col_tiles",
                     "col_group_idx",
                     "num_col_groups",
                     "output_row_start",
                     "weight_batch_tile_base",
                     "bias_batch_tile_base"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    KernelSpec writer{
        .unique_id = writer_name,
        .source = std::string(kKernelDir) + "dataflow/ozaki_mm_l1_writer.cpp",
        .compiler_options = {.defines = defines},
        .dfb_bindings = {ConsumerOf(output_dfb, "output")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = output_param, .accessor_name = "output"}},
        .compile_time_args =
            {
                {"k_tiles_total", k_tiles},
                {"n_tiles_total", n_tiles},
                {"num_slices_a", num_slices_a},
                {"k_tiles_to_slice", plan.k_tiles_per_core},
                {"max_col_tiles", plan.max_cols_per_core},
                {"m_block_tiles", plan.m_block_tiles},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"row_start", "num_row_tiles", "col_start", "num_col_tiles", "col_group_idx", "num_col_groups"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Ordered (A slice, B slice) pairs, zero-padded to kMaxPairs.
    std::vector<uint32_t> pair_a_slice_idx(kMaxPairs, 0u);
    std::vector<uint32_t> pair_b_slice_idx(kMaxPairs, 0u);
    for (uint32_t pair_idx = 0; pair_idx < num_pairs; ++pair_idx) {
        pair_a_slice_idx[pair_idx] = pairs[pair_idx].a_idx;
        pair_b_slice_idx[pair_idx] = pairs[pair_idx].b_idx;
    }

    KernelSpec compute{
        .unique_id = compute_name,
        .source = std::string(kKernelDir) + "compute/ozaki_mm_l1_compute.cpp",
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.defines = defines, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                ConsumerOf(input_a_dfb, "input_a"),
                ConsumerOf(weight_slices_dfb, "weight_slices"),
                ConsumerOf(a_slices_all_dfb, "a_slices_all"),
                ProducerOf(quantized_slice_tmp_dfb, "quantized_slice_tmp"),
                ConsumerOf(quantized_slice_tmp_dfb, "quantized_slice_tmp"),
                ProducerOf(output_dfb, "output"),
            },
        .compile_time_args =
            {
                {"k_tiles_total", k_tiles},
                {"num_slice_pairs", num_pairs},
                {"num_slices_a", num_slices_a},
                {"k_tiles_to_slice", plan.k_tiles_per_core},
                {"max_col_tiles", plan.max_cols_per_core},
                {"m_block_tiles", plan.m_block_tiles},
                {"a_read_rows", plan.a_read_rows},
            },
        .compile_time_array_args =
            {
                {"pair_a_slice_idx", std::move(pair_a_slice_idx)},
                {"pair_b_slice_idx", std::move(pair_b_slice_idx)},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_row_tiles", "num_col_tiles"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::LoFi,
                .sfpu_precision_mode = Precision::Precise,
                .enable_32_bit_dest = true,
                .double_buffer_dest = false,
                .unpack_modes = {{input_a_dfb, UnpackMode::UnpackToDest}},
            },
    };
    auto& compute_hw = std::get<ComputeHardwareConfig>(compute.hw_config);

    if (plan.use_ksplit) {
        reader.dfb_bindings.push_back(ProducerOf(a_slices_all_dfb, "a_slices_all"));
        writer.dfb_bindings.push_back(ProducerOf(a_slices_all_dfb, "a_slices_all"));
        writer.dfb_bindings.push_back(ConsumerOf(a_slices_local_dfb, "a_slices_local"));
        compute.dfb_bindings.push_back(ProducerOf(a_slices_local_dfb, "a_slices_local"));
        for (auto* kernel : {&reader, &writer}) {
            kernel->semaphore_bindings = {
                SemaphoreBinding{.semaphore_spec_name = free_sem, .accessor_name = "free_sem"},
                SemaphoreBinding{.semaphore_spec_name = data_sem, .accessor_name = "data_sem"},
            };
            kernel->runtime_arg_schema.runtime_array_args = {ArrayArgDecl{.name = "peer_xy", .size = peer_xy_size}};
        }
    } else {
        // Without the K split each core slices whole A rows straight into a_slices_all.
        compute.dfb_bindings.push_back(ProducerOf(a_slices_all_dfb, "a_slices_all"));
    }
    if (has_bias) {
        reader.dfb_bindings.push_back(ProducerOf(bias_raw_dfb, "bias_raw"));
        reader.tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = bias_param, .accessor_name = "bias"});
        compute.dfb_bindings.push_back(ConsumerOf(bias_raw_dfb, "bias_raw"));
        compute_hw.unpack_modes.emplace(bias_raw_dfb, UnpackMode::UnpackToDest);
        if (bias_is_single_row) {
            compute.dfb_bindings.push_back(ProducerOf(bias_broadcast_dfb, "bias_broadcast"));
            compute.dfb_bindings.push_back(ConsumerOf(bias_broadcast_dfb, "bias_broadcast"));
            compute_hw.unpack_modes.emplace(bias_broadcast_dfb, UnpackMode::UnpackToDest);
        }
    }
    if (has_residual) {
        reader.dfb_bindings.push_back(ProducerOf(residual_dfb, "residual"));
        reader.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = residual_param, .accessor_name = "residual"});
        compute.dfb_bindings.push_back(ConsumerOf(residual_dfb, "residual"));
        compute_hw.unpack_modes.emplace(residual_dfb, UnpackMode::UnpackToDest);
    }

    spec.kernels = {std::move(reader), std::move(writer), std::move(compute)};
    spec.work_units = {WorkUnitSpec{
        .name = "ozaki_mm_l1_resident",
        .kernels = {reader_name, writer_name, compute_name},
        .target_nodes = active_core_set,
    }};

    auto* device = input.device();

    struct RowGroupAssignment {
        uint32_t input_row_start = 0;
        uint32_t output_row_start = 0;
        uint32_t row_tiles = 0;
        uint32_t weight_batch_tile_base = 0;
        uint32_t bias_batch_tile_base = 0;
    };

    std::vector<RowGroupAssignment> row_assignments;
    row_assignments.reserve(plan.row_groups);
    if (plan.per_batch_partition) {
        const uint32_t max_row_groups = static_cast<uint32_t>(all_cores.size()) / plan.col_groups;
        const uint32_t base_rg_per_batch = max_row_groups / batch_info.total_batches;
        const uint32_t extra_rg = max_row_groups % batch_info.total_batches;
        const uint32_t weight_tiles_per_batch = num_slices_b * k_tiles * n_tiles;

        for (uint32_t batch_idx = 0; batch_idx < batch_info.total_batches; ++batch_idx) {
            uint32_t rem = batch_idx;
            const uint32_t c3 = rem % batch_info.out_dims[3];
            rem /= batch_info.out_dims[3];
            const uint32_t c2 = rem % batch_info.out_dims[2];
            rem /= batch_info.out_dims[2];
            const uint32_t c1 = rem % batch_info.out_dims[1];
            const uint32_t c0 = rem / batch_info.out_dims[1];

            const uint32_t a_batch_idx =
                c0 * batch_info.a_strides[0] + c1 * batch_info.a_strides[1] +
                c2 * batch_info.a_strides[2] + c3 * batch_info.a_strides[3];
            const uint32_t b_batch_idx =
                c0 * batch_info.b_strides[0] + c1 * batch_info.b_strides[1] +
                c2 * batch_info.b_strides[2] + c3 * batch_info.b_strides[3];
            const uint32_t bias_batch_idx =
                c0 * bias_strides[0] + c1 * bias_strides[1] + c2 * bias_strides[2] + c3 * bias_strides[3];

            const uint32_t rg_b = std::min(m_tiles, base_rg_per_batch + (batch_idx < extra_rg ? 1u : 0u));
            const uint32_t base_rows = m_tiles / rg_b;
            const uint32_t extra_rows = m_tiles % rg_b;
            uint32_t local_row_cursor = 0;
            for (uint32_t r = 0; r < rg_b; ++r) {
                const uint32_t row_tiles = base_rows + (r < extra_rows ? 1u : 0u);
                row_assignments.push_back(RowGroupAssignment{
                    .input_row_start = a_batch_idx * m_tiles + local_row_cursor,
                    .output_row_start = batch_idx * m_tiles + local_row_cursor,
                    .row_tiles = row_tiles,
                    .weight_batch_tile_base = b_batch_idx * weight_tiles_per_batch,
                    .bias_batch_tile_base = bias_batch_idx * n_tiles,
                });
                local_row_cursor += row_tiles;
            }
        }
    } else {
        uint32_t row_cursor = 0;
        const uint32_t base_rows = total_m_tiles / plan.row_groups;
        const uint32_t extra_rows = total_m_tiles % plan.row_groups;
        for (uint32_t row_group = 0; row_group < plan.row_groups; ++row_group) {
            const uint32_t row_tiles = base_rows + (row_group < extra_rows ? 1u : 0u);
            row_assignments.push_back(RowGroupAssignment{
                .input_row_start = row_cursor,
                .output_row_start = row_cursor,
                .row_tiles = row_tiles,
                .weight_batch_tile_base = 0u,
                .bias_batch_tile_base = 0u,
            });
            row_cursor += row_tiles;
        }
    }
    TT_FATAL(
        row_assignments.size() == plan.row_groups,
        "OzakiMatmulL1ResidentProgramFactory row-group assignment mismatch ({} vs {})",
        row_assignments.size(),
        plan.row_groups);

    const uint32_t base_cols = n_tiles / plan.col_groups;
    const uint32_t extra_cols = n_tiles % plan.col_groups;

    KernelRunArgs reader_run_args{.kernel = reader_name};
    KernelRunArgs writer_run_args{.kernel = writer_name};
    KernelRunArgs compute_run_args{.kernel = compute_name};
    for (uint32_t row_group = 0; row_group < plan.row_groups; ++row_group) {
        const auto& assign = row_assignments[row_group];

        // NoC coordinates of the row-group's `col_groups` cores, for the K-split all-gather.
        std::vector<uint32_t> group_phys_xy;
        group_phys_xy.reserve(peer_xy_size);
        for (uint32_t col_group = 0; col_group < plan.col_groups; ++col_group) {
            const auto phys =
                device->worker_core_from_logical_core(active_cores[row_group * plan.col_groups + col_group]);
            group_phys_xy.push_back(phys.x);
            group_phys_xy.push_back(phys.y);
        }

        uint32_t col_cursor = 0;
        for (uint32_t col_group = 0; col_group < plan.col_groups; ++col_group) {
            uint32_t col_tiles = base_cols;
            if (col_group < extra_cols) {
                col_tiles += 1u;
            }
            const uint32_t col_start = col_cursor;
            col_cursor += col_tiles;

            const auto& core = active_cores[row_group * plan.col_groups + col_group];
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"input_row_start", assign.input_row_start},
                 {"num_row_tiles", assign.row_tiles},
                 {"col_start", col_start},
                 {"num_col_tiles", col_tiles},
                 {"col_group_idx", col_group},
                 {"num_col_groups", plan.col_groups},
                 {"output_row_start", assign.output_row_start},
                 {"weight_batch_tile_base", assign.weight_batch_tile_base},
                 {"bias_batch_tile_base", assign.bias_batch_tile_base}});
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"row_start", assign.output_row_start},
                 {"num_row_tiles", assign.row_tiles},
                 {"col_start", col_start},
                 {"num_col_tiles", col_tiles},
                 {"col_group_idx", col_group},
                 {"num_col_groups", plan.col_groups}});
            if (plan.use_ksplit) {
                reader_run_args.runtime_array_arg_values["peer_xy"][core] = group_phys_xy;
                writer_run_args.runtime_array_arg_values["peer_xy"][core] = group_phys_xy;
            }
            AddRuntimeArgsForNode(
                compute_run_args.runtime_arg_values,
                core,
                {{"num_row_tiles", assign.row_tiles}, {"num_col_tiles", col_tiles}});
        }
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args.emplace(input_param, input_mesh_tensor);
    run_args.tensor_args.emplace(weight_param, weight_mesh_tensor);
    run_args.tensor_args.emplace(output_param, output_mesh_tensor);
    if (has_bias) {
        run_args.tensor_args.emplace(bias_param, tensor_args.bias_tensor->mesh_tensor());
    }
    if (has_residual) {
        run_args.tensor_args.emplace(residual_param, tensor_args.residual_tensor->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
