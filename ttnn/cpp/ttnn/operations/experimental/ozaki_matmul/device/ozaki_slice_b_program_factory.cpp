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
    const uint32_t total_tiles = total_batches * k_tiles * n_tiles;
    const uint32_t num_slices = attrs.num_slices_b;
    const uint32_t bits_per_slice = attrs.bits_b;

    const auto worker_cores = corerange_to_cores(attrs.worker_core_grid, std::nullopt, true);
    const uint32_t num_cores = static_cast<uint32_t>(worker_cores.size());

    // Single-pass per-tile Ozaki slicing: every 32x32 weight tile is sliced independently using
    // its own per-column power-of-two scale, eliminating Pass 1 DRAM re-reads and inter-core sync.
    const uint32_t num_active_cores = std::min(total_tiles, num_cores);
    std::vector<CoreCoord> active_cores(worker_cores.begin(), worker_cores.begin() + num_active_cores);
    const CoreRangeSet active_core_set = make_core_range_set(active_cores);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t kInCbPages = 32u;
    constexpr uint32_t kOutCbSlots = 8u;
    const uint32_t fp32_tile_bytes = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);

    CreateCircularBuffer(
        program,
        active_core_set,
        CircularBufferConfig(kInCbPages * fp32_tile_bytes, {{cb_in, tt::DataFormat::Float32}})
            .set_page_size(cb_in, fp32_tile_bytes));
    CreateCircularBuffer(
        program,
        active_core_set,
        CircularBufferConfig(kOutCbSlots * num_slices * bf16_tile_bytes, {{cb_out, tt::DataFormat::Float16_b}})
            .set_page_size(cb_out, bf16_tile_bytes));

    std::map<std::string, std::string> defines = {
        {"TRANSPOSE_B", attrs.transpose_b ? "1" : "0"},
    };

    std::vector<uint32_t> reader_compile_args = {k_tiles, n_tiles};
    TensorAccessorArgs(*weight.buffer()).append_to(reader_compile_args);

    std::vector<uint32_t> writer_compile_args = {k_tiles, n_tiles, num_slices};
    TensorAccessorArgs(*output_tensor.buffer()).append_to(writer_compile_args);

    std::vector<uint32_t> compute_compile_args = {num_slices, bits_per_slice};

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

    const uint32_t base_tiles = total_tiles / num_active_cores;
    const uint32_t extra_tiles = total_tiles % num_active_cores;
    uint32_t tile_cursor = 0;
    for (uint32_t core_idx = 0; core_idx < num_active_cores; ++core_idx) {
        const uint32_t core_tiles = base_tiles + (core_idx < extra_tiles ? 1u : 0u);
        const CoreCoord core = active_cores[core_idx];
        SetRuntimeArgs(program, reader_kernel_id, core, {weight_addr, tile_cursor, core_tiles});
        SetRuntimeArgs(program, writer_kernel_id, core, {output_addr, tile_cursor, core_tiles});
        SetRuntimeArgs(program, compute_kernel_id, core, {core_tiles});
        tile_cursor += core_tiles;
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
