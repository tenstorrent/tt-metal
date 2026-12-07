// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_slice_b_program_factory.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <string>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

CoreRangeSet make_core_range_set(const std::vector<CoreCoord>& cores) {
    std::set<CoreRange> ranges;
    for (const auto& c : cores) {
        ranges.insert(CoreRange(c, c));
    }
    return CoreRangeSet(ranges).merge_ranges();
}

}  // namespace

OzakiSliceBProgramFactory::cached_program_t OzakiSliceBProgramFactory::create(
    const OzakiSliceBParams& attrs, const OzakiSliceBInputs& tensor_args, Tensor& output_tensor) {
    Program program = CreateProgram();

    const auto& weight = tensor_args.weight_tensor;
    const auto& weight_padded_shape = weight.padded_shape();
    const uint32_t k_tiles =
        (attrs.transpose_b ? weight_padded_shape[-1] : weight_padded_shape[-2]) / TILE_HEIGHT;
    const uint32_t n_tiles =
        (attrs.transpose_b ? weight_padded_shape[-2] : weight_padded_shape[-1]) / TILE_WIDTH;
    const uint32_t total_batches =
        static_cast<uint32_t>(weight.physical_volume() / (weight_padded_shape[-2] * weight_padded_shape[-1]));
    const uint32_t total_cols = total_batches * n_tiles;
    const uint32_t num_slices = attrs.num_slices_b;
    const uint32_t bits_per_slice = attrs.bits_b;

    const auto worker_cores = corerange_to_cores(attrs.worker_core_grid, std::nullopt, true);
    const uint32_t num_cores = static_cast<uint32_t>(worker_cores.size());

    // Split tall K across idle cores when total_cols under-utilizes the grid (e.g. [1, 8, 200k, 32]).
    uint32_t k_splits = 1u;
    if (total_cols < num_cores && k_tiles >= 64u) {
        const uint32_t max_splits_by_cores = num_cores / total_cols;
        const uint32_t max_splits_by_k = k_tiles / 32u;
        k_splits = std::min({max_splits_by_cores, max_splits_by_k, 32u});
    }
    const bool use_split_k = (k_splits >= 2u);

    const uint32_t num_active_cores = use_split_k ? (total_cols * k_splits) : std::min(total_cols, num_cores);
    std::vector<CoreCoord> active_cores(worker_cores.begin(), worker_cores.begin() + num_active_cores);
    const CoreRangeSet active_core_set = make_core_range_set(active_cores);

    // Cache the full local K-strip in L1 when <= 128 tiles (<= 512 KB) so DRAM is read only once.
    const uint32_t max_k_per_core = use_split_k ? tt::div_up(k_tiles, k_splits) : k_tiles;
    const bool cache_col_in_l1 = (max_k_per_core <= 128u);
    const uint32_t cb_in_pages = cache_col_in_l1 ? max_k_per_core : 8u;
    const uint32_t cb_out_pages = 2u * num_slices;

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_colmax_local = 1;
    constexpr uint32_t cb_colmax_gather = 2;
    constexpr uint32_t cb_colmax_global = 3;
    constexpr uint32_t cb_out = 16;
    const uint32_t fp32_tile_bytes = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);

    CreateCircularBuffer(
        program,
        active_core_set,
        CircularBufferConfig(cb_in_pages * fp32_tile_bytes, {{cb_in, tt::DataFormat::Float32}})
            .set_page_size(cb_in, fp32_tile_bytes));
    CreateCircularBuffer(
        program,
        active_core_set,
        CircularBufferConfig(cb_out_pages * bf16_tile_bytes, {{cb_out, tt::DataFormat::Float16_b}})
            .set_page_size(cb_out, bf16_tile_bytes));

    if (use_split_k) {
        CreateCircularBuffer(
            program,
            active_core_set,
            CircularBufferConfig(fp32_tile_bytes, {{cb_colmax_local, tt::DataFormat::Float32}})
                .set_page_size(cb_colmax_local, fp32_tile_bytes));
        CreateCircularBuffer(
            program,
            active_core_set,
            CircularBufferConfig((k_splits - 1u) * fp32_tile_bytes, {{cb_colmax_gather, tt::DataFormat::Float32}})
                .set_page_size(cb_colmax_gather, fp32_tile_bytes));
        CreateCircularBuffer(
            program,
            active_core_set,
            CircularBufferConfig(fp32_tile_bytes, {{cb_colmax_global, tt::DataFormat::Float32}})
                .set_page_size(cb_colmax_global, fp32_tile_bytes));

        CreateSemaphore(program, active_core_set, 0);  // sem 0: gather ready (workers -> leader)
        CreateSemaphore(program, active_core_set, 0);  // sem 1: global colmax broadcast (leader -> workers)
    }

    std::map<std::string, std::string> defines = {
        {"TRANSPOSE_B", attrs.transpose_b ? "1" : "0"},
        {"SPLIT_K", use_split_k ? "1" : "0"},
    };

    std::vector<uint32_t> reader_compile_args = {k_tiles, n_tiles, cache_col_in_l1 ? 1u : 0u};
    TensorAccessorArgs(*weight.buffer()).append_to(reader_compile_args);

    std::vector<uint32_t> writer_compile_args = {k_tiles, n_tiles, num_slices, k_splits};
    TensorAccessorArgs(*output_tensor.buffer()).append_to(writer_compile_args);

    std::vector<uint32_t> compute_compile_args = {
        k_tiles, num_slices, bits_per_slice, cache_col_in_l1 ? 1u : 0u, k_splits};

    auto reader_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_slice_b_reader.cpp",
        active_core_set,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .compile_args = reader_compile_args,
            .defines = defines});

    auto writer_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_slice_b_writer.cpp",
        active_core_set,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = writer_compile_args,
            .defines = defines});

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest_mode[cb_in] = UnpackToDestMode::UnpackToDestFp32;
    if (use_split_k) {
        unpack_to_dest_mode[cb_colmax_local] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest_mode[cb_colmax_gather] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest_mode[cb_colmax_global] = UnpackToDestMode::UnpackToDestFp32;
    }

    auto compute_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/compute/ozaki_slice_b_compute.cpp",
        active_core_set,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .compile_args = compute_compile_args,
            .defines = defines});

    const uint32_t weight_addr = weight.buffer()->address();
    const uint32_t output_addr = output_tensor.buffer()->address();

    if (use_split_k) {
        auto* device = weight.device();
        const uint32_t k_per_split = k_tiles / k_splits;
        const uint32_t k_extra = k_tiles % k_splits;

        for (uint32_t flat_col = 0; flat_col < total_cols; ++flat_col) {
            const uint32_t group_base = flat_col * k_splits;
            const auto leader_phys = device->worker_core_from_logical_core(active_cores[group_base]);

            uint32_t k_cursor = 0;
            for (uint32_t split_idx = 0; split_idx < k_splits; ++split_idx) {
                const uint32_t local_k_tiles = k_per_split + (split_idx < k_extra ? 1u : 0u);
                const CoreCoord core = active_cores[group_base + split_idx];

                SetRuntimeArgs(
                    program, reader_kernel_id, core, {weight_addr, flat_col, k_cursor, local_k_tiles});
                SetRuntimeArgs(program, compute_kernel_id, core, {local_k_tiles, split_idx});

                std::vector<uint32_t> writer_rt_args = {output_addr, flat_col, k_cursor, local_k_tiles, split_idx};
                if (split_idx == 0) {
                    for (uint32_t peer = 1; peer < k_splits; ++peer) {
                        const auto peer_phys =
                            device->worker_core_from_logical_core(active_cores[group_base + peer]);
                        writer_rt_args.push_back(static_cast<uint32_t>(peer_phys.x));
                        writer_rt_args.push_back(static_cast<uint32_t>(peer_phys.y));
                    }
                } else {
                    writer_rt_args.push_back(static_cast<uint32_t>(leader_phys.x));
                    writer_rt_args.push_back(static_cast<uint32_t>(leader_phys.y));
                }
                SetRuntimeArgs(program, writer_kernel_id, core, writer_rt_args);

                k_cursor += local_k_tiles;
            }
        }
    } else {
        const uint32_t cols_per_core = total_cols / num_active_cores;
        const uint32_t extra_cols = total_cols % num_active_cores;

        uint32_t col_cursor = 0;
        for (uint32_t core_idx = 0; core_idx < num_active_cores; ++core_idx) {
            const uint32_t core_cols = cols_per_core + (core_idx < extra_cols ? 1u : 0u);
            SetRuntimeArgs(program, reader_kernel_id, active_cores[core_idx], {weight_addr, col_cursor, core_cols});
            SetRuntimeArgs(program, writer_kernel_id, active_cores[core_idx], {output_addr, col_cursor, core_cols});
            SetRuntimeArgs(program, compute_kernel_id, active_cores[core_idx], {core_cols});
            col_cursor += core_cols;
        }
    }

    return cached_program_t(
        std::move(program),
        OzakiSliceBSharedVariables{
            .reader_kernel_id = reader_kernel_id,
            .writer_kernel_id = writer_kernel_id,
            .cores = std::move(active_cores)});
}

void OzakiSliceBProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const OzakiSliceBParams& /*operation_attributes*/,
    const OzakiSliceBInputs& tensor_args,
    Tensor& output_tensor) {
    auto& program = cached_program.program;
    const auto& shared = cached_program.shared_variables;
    const uint32_t weight_addr = tensor_args.weight_tensor.buffer()->address();
    const uint32_t output_addr = output_tensor.buffer()->address();

    auto& reader_args = GetRuntimeArgs(program, shared.reader_kernel_id);
    auto& writer_args = GetRuntimeArgs(program, shared.writer_kernel_id);
    for (const auto& core : shared.cores) {
        reader_args[core.x][core.y][0] = weight_addr;
        writer_args[core.x][core.y][0] = output_addr;
    }
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
