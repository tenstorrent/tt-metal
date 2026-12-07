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

    const auto& b = tensor_args.weight_tensor;
    const auto& b_padded = b.padded_shape();
    const uint32_t Kt = b_padded[-2] / TILE_HEIGHT;
    const uint32_t Nt = b_padded[-1] / TILE_WIDTH;
    const uint32_t total_batches = static_cast<uint32_t>(b.physical_volume() / (b_padded[-2] * b_padded[-1]));
    const uint32_t total_cols = total_batches * Nt;
    const uint32_t NS = attrs.num_slices_b;
    const uint32_t BITS = attrs.bits_b;

    // Cache the full column strip in L1 when Kt <= 128 (<= 512 KB) so DRAM is read only once.
    const bool cache_col_in_l1 = (Kt <= 128);
    const uint32_t cb_in_pages = cache_col_in_l1 ? Kt : 4u;
    const uint32_t cb_out_pages = 2u * NS;

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    const uint32_t fp32_tile_bytes = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);

    const auto all_cores = attrs.worker_core_grid;
    const auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    const uint32_t ncores = static_cast<uint32_t>(cores.size());

    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(cb_in_pages * fp32_tile_bytes, {{cb_in, tt::DataFormat::Float32}})
            .set_page_size(cb_in, fp32_tile_bytes));
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(cb_out_pages * bf16_tile_bytes, {{cb_out, tt::DataFormat::Float16_b}})
            .set_page_size(cb_out, bf16_tile_bytes));

    std::vector<uint32_t> reader_ct_args = {Kt, Nt, cache_col_in_l1 ? 1u : 0u};
    TensorAccessorArgs(*b.buffer()).append_to(reader_ct_args);

    std::vector<uint32_t> writer_ct_args = {Kt, Nt, NS};
    TensorAccessorArgs(*output_tensor.buffer()).append_to(writer_ct_args);

    std::vector<uint32_t> compute_ct_args = {Kt, NS, BITS, cache_col_in_l1 ? 1u : 0u};

    auto reader_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_slice_b_reader.cpp",
        all_cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .compile_args = reader_ct_args});

    auto writer_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_slice_b_writer.cpp",
        all_cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = writer_ct_args});

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest_mode[cb_in] = UnpackToDestMode::UnpackToDestFp32;

    auto compute_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/compute/ozaki_slice_b_compute.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .compile_args = compute_ct_args});

    const uint32_t base_cols = total_cols / ncores;
    const uint32_t rem_cols = total_cols % ncores;
    const uint32_t b_addr = b.buffer()->address();
    const uint32_t out_addr = output_tensor.buffer()->address();

    uint32_t col_cursor = 0;
    for (uint32_t i = 0; i < ncores; ++i) {
        const uint32_t ncols = base_cols + (i < rem_cols ? 1u : 0u);
        SetRuntimeArgs(program, reader_kernel_id, cores[i], {b_addr, col_cursor, ncols});
        SetRuntimeArgs(program, writer_kernel_id, cores[i], {out_addr, col_cursor, ncols});
        SetRuntimeArgs(program, compute_kernel_id, cores[i], {ncols});
        col_cursor += ncols;
    }

    return cached_program_t(
        std::move(program),
        OzakiSliceBSharedVariables{
            .reader_kernel_id = reader_kernel_id,
            .writer_kernel_id = writer_kernel_id,
            .cores = cores});
}

void OzakiSliceBProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const OzakiSliceBParams& /*operation_attributes*/,
    const OzakiSliceBInputs& tensor_args,
    Tensor& output_tensor) {
    auto& program = cached_program.program;
    const auto& shared = cached_program.shared_variables;
    const uint32_t b_addr = tensor_args.weight_tensor.buffer()->address();
    const uint32_t out_addr = output_tensor.buffer()->address();

    auto& reader_args = GetRuntimeArgs(program, shared.reader_kernel_id);
    auto& writer_args = GetRuntimeArgs(program, shared.writer_kernel_id);
    for (const auto& core : shared.cores) {
        reader_args[core.x][core.y][0] = b_addr;
        writer_args[core.x][core.y][0] = out_addr;
    }
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
