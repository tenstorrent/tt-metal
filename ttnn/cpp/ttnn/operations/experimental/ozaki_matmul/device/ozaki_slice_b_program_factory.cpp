// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_slice_b_program_factory.hpp"
#include "ozaki_common.hpp"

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

constexpr uint32_t kInputCbIndex = 0;
constexpr uint32_t kOutputCbIndex = 16;
constexpr uint32_t kInputCbPages = 32u;
constexpr uint32_t kOutputCbSlots = 8u;

CoreRangeSet make_core_range_set(const std::vector<CoreCoord>& cores) {
    std::set<CoreRange> ranges;
    for (const auto& core : cores) {
        ranges.insert(CoreRange(core, core));
    }
    return CoreRangeSet(ranges).merge_ranges();
}

}  // namespace

OzakiSliceBProgramFactory::cached_program_t OzakiSliceBProgramFactory::create(
    const OzakiSliceBParams& operation_attributes, const OzakiSliceBInputs& tensor_args, Tensor& output_tensor) {
    Program program = CreateProgram();

    const auto& weight = tensor_args.weight_tensor;
    const auto& weight_logical_shape = weight.logical_shape();
    const auto& weight_padded_shape = weight.padded_shape();
    uint32_t logical_k_dim = weight_logical_shape[-2];
    uint32_t padded_k_dim = weight_padded_shape[-2];
    uint32_t padded_n_dim = weight_padded_shape[-1];
    if (operation_attributes.transpose_b) {
        logical_k_dim = weight_logical_shape[-1];
        padded_k_dim = weight_padded_shape[-1];
        padded_n_dim = weight_padded_shape[-2];
    }
    const uint32_t k_tail = logical_k_dim % TILE_HEIGHT;
    const uint32_t k_tiles = padded_k_dim / TILE_HEIGHT;
    const uint32_t n_tiles = padded_n_dim / TILE_WIDTH;
    const uint32_t total_batches =
        static_cast<uint32_t>(weight.physical_volume() / (weight_padded_shape[-2] * weight_padded_shape[-1]));
    const uint32_t total_tiles = total_batches * k_tiles * n_tiles;
    const uint32_t num_slices = operation_attributes.num_slices_b;
    const uint32_t bits_per_slice = kDefaultBitsB;

    const auto worker_cores = corerange_to_cores(operation_attributes.worker_core_grid, std::nullopt, true);
    const uint32_t num_cores = static_cast<uint32_t>(worker_cores.size());

    // Single-pass per-tile Ozaki slicing: every 32x32 weight tile is sliced independently using
    // its own per-column power-of-two scale, eliminating Pass 1 DRAM re-reads and inter-core sync.
    const uint32_t num_active_cores = std::min(total_tiles, num_cores);
    std::vector<CoreCoord> active_cores(worker_cores.begin(), worker_cores.begin() + num_active_cores);
    const CoreRangeSet active_core_set = make_core_range_set(active_cores);

    const uint32_t fp32_tile_bytes = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);

    CreateCircularBuffer(
        program,
        active_core_set,
        CircularBufferConfig(kInputCbPages * fp32_tile_bytes, {{kInputCbIndex, tt::DataFormat::Float32}})
            .set_page_size(kInputCbIndex, fp32_tile_bytes));
    CreateCircularBuffer(
        program,
        active_core_set,
        CircularBufferConfig(
            kOutputCbSlots * num_slices * bf16_tile_bytes, {{kOutputCbIndex, tt::DataFormat::Float16_b}})
            .set_page_size(kOutputCbIndex, bf16_tile_bytes));

    std::string transpose_b_flag = "0";
    if (operation_attributes.transpose_b) {
        transpose_b_flag = "1";
    }
    std::map<std::string, std::string> defines = {
        {"TRANSPOSE_B", transpose_b_flag},
    };

    std::vector<uint32_t> reader_compile_args = {k_tiles, n_tiles, k_tail};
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
    unpack_to_dest_mode[kInputCbIndex] = UnpackToDestMode::UnpackToDestFp32;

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

    const uint32_t weight_buffer_addr = weight.buffer()->address();
    const uint32_t output_buffer_addr = output_tensor.buffer()->address();

    const uint32_t base_tiles_per_core = total_tiles / num_active_cores;
    const uint32_t extra_tiles = total_tiles % num_active_cores;
    uint32_t tile_cursor = 0;
    for (uint32_t core_idx = 0; core_idx < num_active_cores; ++core_idx) {
        uint32_t tiles_for_core = base_tiles_per_core;
        if (core_idx < extra_tiles) {
            tiles_for_core += 1u;
        }
        const CoreCoord core = active_cores[core_idx];
        SetRuntimeArgs(program, reader_kernel_id, core, {weight_buffer_addr, tile_cursor, tiles_for_core});
        SetRuntimeArgs(program, writer_kernel_id, core, {output_buffer_addr, tile_cursor, tiles_for_core});
        SetRuntimeArgs(program, compute_kernel_id, core, {tiles_for_core});
        tile_cursor += tiles_for_core;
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
    const uint32_t weight_buffer_addr = tensor_args.weight_tensor.buffer()->address();
    const uint32_t output_buffer_addr = output_tensor.buffer()->address();

    auto& reader_runtime_args = GetRuntimeArgs(program, shared.reader_kernel_id);
    auto& writer_runtime_args = GetRuntimeArgs(program, shared.writer_kernel_id);
    for (const auto& core : shared.cores) {
        reader_runtime_args[core.x][core.y][0] = weight_buffer_addr;
        writer_runtime_args[core.x][core.y][0] = output_buffer_addr;
    }
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
