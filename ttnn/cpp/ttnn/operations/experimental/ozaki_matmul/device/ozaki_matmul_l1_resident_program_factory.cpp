// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_matmul_l1_resident_program_factory.hpp"

#include <map>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "ozaki_common.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::constants;
using namespace tt::tt_metal;

OzakiMatmulL1ResidentProgramFactory::cached_program_t OzakiMatmulL1ResidentProgramFactory::create(
    const OzakiMatmulParams& operation_attributes,
    const OzakiMatmulInputs& tensor_args,
    Tensor& output_tensor) {
    Program program = CreateProgram();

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

    // Circular buffers (same sizes on all active cores so cb_a_slices_all has identical L1 address across peers).
    const uint32_t fp32_tile_bytes = tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tile_size(tt::DataFormat::Float16_b);
    const uint32_t bfp8_tile_bytes = tile_size(tt::DataFormat::Bfp8_b);

    auto make_cb = [&](uint32_t cb_index, uint32_t num_pages, uint32_t page_bytes, tt::DataFormat data_format) {
        CircularBufferConfig config(num_pages * page_bytes, {{cb_index, data_format}});
        config.set_page_size(cb_index, page_bytes);
        CreateCircularBuffer(program, active_core_set, config);
    };

    uint32_t a_slices_buffers = 1u;
    if (plan.use_ksplit) {
        a_slices_buffers = 2u;
    }

    make_cb(0, 2 * plan.a_read_rows * plan.k_tiles_per_core, fp32_tile_bytes, tt::DataFormat::Float32);
    make_cb(1, num_slices_b * k_tiles * plan.max_cols_per_core, bf16_tile_bytes, tt::DataFormat::Float16_b);
    make_cb(2, a_slices_buffers * num_slices_a * plan.m_block_tiles * k_tiles, bfp8_tile_bytes, tt::DataFormat::Bfp8_b);
    make_cb(12, 4, bfp8_tile_bytes, tt::DataFormat::Bfp8_b);
    make_cb(16, 2 * plan.m_block_tiles * plan.max_cols_per_core, fp32_tile_bytes, tt::DataFormat::Float32);

    if (plan.use_ksplit) {
        make_cb(11, num_slices_a * plan.m_block_tiles * plan.k_tiles_per_core, bfp8_tile_bytes, tt::DataFormat::Bfp8_b);
        CreateSemaphore(program, active_core_set, 0);  // sem 0: free_sem
        CreateSemaphore(program, active_core_set, 0);  // sem 1: data_sem
    }

    if (has_bias) {
        make_cb(3, plan.max_cols_per_core, fp32_tile_bytes, tt::DataFormat::Float32);
        if (bias_is_single_row) {
            make_cb(4, plan.max_cols_per_core, fp32_tile_bytes, tt::DataFormat::Float32);
        }
    }

    if (has_residual) {
        make_cb(10, 2 * plan.m_block_tiles * plan.max_cols_per_core, fp32_tile_bytes, tt::DataFormat::Float32);
    }

    auto flag_str = [](bool enabled) -> std::string {
        if (enabled) {
            return "1";
        }
        return "0";
    };

    std::map<std::string, std::string> defines = {
        {"HAS_BIAS", flag_str(has_bias)},
        {"BIAS_IS_1ROW", flag_str(bias_is_single_row)},
        {"HAS_GELU", flag_str(has_gelu)},
        {"HAS_RESID", flag_str(has_residual)},
        {"USE_KSPLIT", flag_str(plan.use_ksplit)},
        {"USE_LINOVL", flag_str(plan.use_pack_gelu_overlap)},
        {"LINOVL_NCH", std::to_string(plan.overlap_chunk_cols)},
    };

    // Reader kernel
    std::vector<uint32_t> reader_compile_args = {
        k_tiles,
        n_tiles,
        num_slices_a,
        num_slices_b,
        plan.k_tiles_per_core,
        plan.max_cols_per_core,
        plan.m_block_tiles,
        plan.a_read_rows,
        k_tail};
    TensorAccessorArgs(*input.buffer()).append_to(reader_compile_args);
    TensorAccessorArgs(*weight.buffer()).append_to(reader_compile_args);
    if (has_bias) {
        TensorAccessorArgs(*tensor_args.bias_tensor->buffer()).append_to(reader_compile_args);
    }
    if (has_residual) {
        TensorAccessorArgs(*tensor_args.residual_tensor->buffer()).append_to(reader_compile_args);
    }

    auto reader_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_mm_l1_reader.cpp",
        active_core_set,
        ReaderDataMovementConfig(reader_compile_args, defines));

    // Writer kernel
    std::vector<uint32_t> writer_compile_args = {
        k_tiles, n_tiles, num_slices_a, plan.k_tiles_per_core, plan.max_cols_per_core, plan.m_block_tiles};
    TensorAccessorArgs(*output_tensor.buffer()).append_to(writer_compile_args);

    auto writer_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_mm_l1_writer.cpp",
        active_core_set,
        WriterDataMovementConfig(writer_compile_args, defines));

    // Compute kernel
    std::vector<uint32_t> compute_compile_args;
    compute_compile_args.reserve(7 + 2 * kMaxPairs);
    compute_compile_args.push_back(k_tiles);
    compute_compile_args.push_back(num_pairs);
    compute_compile_args.push_back(num_slices_a);
    compute_compile_args.push_back(plan.k_tiles_per_core);

    for (uint32_t pair_idx = 0; pair_idx < kMaxPairs; ++pair_idx) {
        if (pair_idx < num_pairs) {
            compute_compile_args.push_back(pairs[pair_idx].a_idx);
        } else {
            compute_compile_args.push_back(0u);
        }
    }
    for (uint32_t pair_idx = 0; pair_idx < kMaxPairs; ++pair_idx) {
        if (pair_idx < num_pairs) {
            compute_compile_args.push_back(pairs[pair_idx].b_idx);
        } else {
            compute_compile_args.push_back(0u);
        }
    }
    compute_compile_args.push_back(plan.max_cols_per_core);
    compute_compile_args.push_back(plan.m_block_tiles);
    compute_compile_args.push_back(plan.a_read_rows);

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest_mode[3] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest_mode[4] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest_mode[10] = UnpackToDestMode::UnpackToDestFp32;

    auto compute_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/compute/ozaki_mm_l1_compute.cpp",
        active_core_set,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .math_approx_mode = false,
            .compile_args = compute_compile_args,
            .defines = defines,
        });

    // Runtime arguments per core: group cores into `row_groups` groups of `col_groups` cores.
    const uint32_t input_addr = input.buffer()->address();
    const uint32_t weight_addr = weight.buffer()->address();
    const uint32_t output_addr = output_tensor.buffer()->address();

    uint32_t bias_addr = 0u;
    if (has_bias) {
        bias_addr = tensor_args.bias_tensor->buffer()->address();
    }

    uint32_t residual_addr = 0u;
    if (has_residual) {
        residual_addr = tensor_args.residual_tensor->buffer()->address();
    }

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

    for (uint32_t row_group = 0; row_group < plan.row_groups; ++row_group) {
        const auto& assign = row_assignments[row_group];

        // Precompute NoC physical coordinates of all `col_groups` cores in this row-group for KSPLIT.
        std::vector<uint32_t> group_phys_xy;
        group_phys_xy.reserve(2 * plan.col_groups);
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

            std::vector<uint32_t> reader_args;
            reader_args.reserve(13 + group_phys_xy.size());
            reader_args.insert(
                reader_args.end(),
                {input_addr,
                 weight_addr,
                 bias_addr,
                 residual_addr,
                 assign.input_row_start,
                 assign.row_tiles,
                 col_start,
                 col_tiles,
                 col_group,
                 plan.col_groups,
                 assign.output_row_start,
                 assign.weight_batch_tile_base,
                 assign.bias_batch_tile_base});
            reader_args.insert(reader_args.end(), group_phys_xy.begin(), group_phys_xy.end());
            SetRuntimeArgs(program, reader_kernel_id, core, reader_args);

            std::vector<uint32_t> writer_args;
            writer_args.reserve(7 + group_phys_xy.size());
            writer_args.insert(
                writer_args.end(),
                {output_addr,
                 assign.output_row_start,
                 assign.row_tiles,
                 col_start,
                 col_tiles,
                 col_group,
                 plan.col_groups});
            writer_args.insert(writer_args.end(), group_phys_xy.begin(), group_phys_xy.end());
            SetRuntimeArgs(program, writer_kernel_id, core, writer_args);

            SetRuntimeArgs(program, compute_kernel_id, core, {assign.row_tiles, col_tiles});
        }
    }

    return cached_program_t{
        std::move(program),
        shared_variables_t{
            .reader_kernel_id = reader_kernel_id,
            .writer_kernel_id = writer_kernel_id,
            .active_cores = std::move(active_cores),
        }};
}

void OzakiMatmulL1ResidentProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const OzakiMatmulParams& /*operation_attributes*/,
    const OzakiMatmulInputs& tensor_args,
    Tensor& output_tensor) {
    auto& program = cached_program.program;
    const auto& shared = cached_program.shared_variables;

    const uint32_t input_addr = tensor_args.input_tensor.buffer()->address();
    const uint32_t weight_addr = tensor_args.weight_sliced_tensor.buffer()->address();
    const uint32_t output_addr = output_tensor.buffer()->address();

    uint32_t bias_addr = 0u;
    if (tensor_args.bias_tensor.has_value()) {
        bias_addr = tensor_args.bias_tensor->buffer()->address();
    }

    uint32_t residual_addr = 0u;
    if (tensor_args.residual_tensor.has_value()) {
        residual_addr = tensor_args.residual_tensor->buffer()->address();
    }

    auto& reader_args_by_core = GetRuntimeArgs(program, shared.reader_kernel_id);
    auto& writer_args_by_core = GetRuntimeArgs(program, shared.writer_kernel_id);

    for (const auto& core : shared.active_cores) {
        auto& core_reader_args = reader_args_by_core[core.x][core.y];
        core_reader_args[0] = input_addr;
        core_reader_args[1] = weight_addr;
        core_reader_args[2] = bias_addr;
        core_reader_args[3] = residual_addr;
        writer_args_by_core[core.x][core.y][0] = output_addr;
    }
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
