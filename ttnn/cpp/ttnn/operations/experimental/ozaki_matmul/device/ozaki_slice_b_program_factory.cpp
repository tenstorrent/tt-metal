// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_slice_b_program_factory.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::constants;
using namespace tt::tt_metal;

OzakiSliceBProgramFactory::cached_program_t OzakiSliceBProgramFactory::create(
    const OzakiSliceBParams& attrs, const OzakiSliceBInputs& tensor_args, Tensor& output_tensor) {
    Program program = CreateProgram();

    const auto& weight = tensor_args.weight_tensor;
    const auto& weight_padded_shape = weight.padded_shape();
    const uint32_t k_tiles = weight_padded_shape[-2] / TILE_HEIGHT;
    const uint32_t n_tiles = weight_padded_shape[-1] / TILE_WIDTH;
    const uint32_t total_batches =
        static_cast<uint32_t>(weight.physical_volume() / (weight_padded_shape[-2] * weight_padded_shape[-1]));
    const uint32_t total_cols = total_batches * n_tiles;
    const uint32_t num_slices = attrs.num_slices_b;
    const uint32_t bits_per_slice = attrs.bits_b;

    // Cache the full column strip in L1 when k_tiles <= 128 (<= 512 KB) so DRAM is read only once.
    const bool cache_col_in_l1 = (k_tiles <= 128);
    const uint32_t cb_in_pages = cache_col_in_l1 ? k_tiles : 4u;
    const uint32_t cb_out_pages = 2u * num_slices;

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    const uint32_t fp32_tile_bytes = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);

    const auto worker_core_grid = attrs.worker_core_grid;
    const auto worker_cores = corerange_to_cores(worker_core_grid, std::nullopt, true);
    const uint32_t num_cores = static_cast<uint32_t>(worker_cores.size());

    CreateCircularBuffer(
        program,
        worker_core_grid,
        CircularBufferConfig(cb_in_pages * fp32_tile_bytes, {{cb_in, tt::DataFormat::Float32}})
            .set_page_size(cb_in, fp32_tile_bytes));
    CreateCircularBuffer(
        program,
        worker_core_grid,
        CircularBufferConfig(cb_out_pages * bf16_tile_bytes, {{cb_out, tt::DataFormat::Float16_b}})
            .set_page_size(cb_out, bf16_tile_bytes));

    std::vector<uint32_t> reader_compile_args = {k_tiles, n_tiles, cache_col_in_l1 ? 1u : 0u};
    TensorAccessorArgs(*weight.buffer()).append_to(reader_compile_args);

    std::vector<uint32_t> writer_compile_args = {k_tiles, n_tiles, num_slices};
    TensorAccessorArgs(*output_tensor.buffer()).append_to(writer_compile_args);

    std::vector<uint32_t> compute_compile_args = {k_tiles, num_slices, bits_per_slice, cache_col_in_l1 ? 1u : 0u};

    auto reader_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_slice_b_reader.cpp",
        worker_core_grid,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .compile_args = reader_compile_args});

    auto writer_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_slice_b_writer.cpp",
        worker_core_grid,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = writer_compile_args});

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest_mode[cb_in] = UnpackToDestMode::UnpackToDestFp32;

    auto compute_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/compute/ozaki_slice_b_compute.cpp",
        worker_core_grid,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .compile_args = compute_compile_args});

    const uint32_t cols_per_core = total_cols / num_cores;
    const uint32_t extra_cols = total_cols % num_cores;
    const uint32_t weight_addr = weight.buffer()->address();
    const uint32_t output_addr = output_tensor.buffer()->address();

    uint32_t col_cursor = 0;
    for (uint32_t core_idx = 0; core_idx < num_cores; ++core_idx) {
        const uint32_t core_cols = cols_per_core + (core_idx < extra_cols ? 1u : 0u);
        SetRuntimeArgs(program, reader_kernel_id, worker_cores[core_idx], {weight_addr, col_cursor, core_cols});
        SetRuntimeArgs(program, writer_kernel_id, worker_cores[core_idx], {output_addr, col_cursor, core_cols});
        SetRuntimeArgs(program, compute_kernel_id, worker_cores[core_idx], {core_cols});
        col_cursor += core_cols;
    }

    return cached_program_t(
        std::move(program),
        OzakiSliceBSharedVariables{
            .reader_kernel_id = reader_kernel_id,
            .writer_kernel_id = writer_kernel_id,
            .cores = worker_cores});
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
