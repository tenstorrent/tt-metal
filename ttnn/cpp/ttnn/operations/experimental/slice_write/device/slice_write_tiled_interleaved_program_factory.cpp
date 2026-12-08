// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "slice_write_tiled_interleaved_program_factory.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "slice_write_device_operation_types.hpp"
#include "ttnn/operations/experimental/padded_slice/device/slice_cb_descriptor.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {

constexpr uint32_t kSliceWriteTiledInterleavedReaderKernelIdx = 0;
constexpr uint32_t kSliceWriteTiledInterleavedWriterKernelIdx = 1;
constexpr uint32_t kTargetHalfBufferBytes = 32768;
constexpr uint32_t kMaxBurstTiles = 16;

uint32_t compute_tiles_per_barrier(uint32_t max_tiles_per_core, uint32_t tile_size_bytes) {
    const uint32_t max_burst_tiles =
        std::clamp<uint32_t>(kTargetHalfBufferBytes / tile_size_bytes, 1u, kMaxBurstTiles);
    return std::max<uint32_t>(1u, std::min(max_tiles_per_core, max_burst_tiles));
}

SliceWriteRuntimeArgs get_slice_write_runtime_args_tiled_interleaved(
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    const ttnn::Shape& output_tensor_start,
    uint32_t num_cores_total,
    uint32_t num_cores_y,
    const CoreRangeSet& core_group_1,
    const CoreRangeSet& core_group_2,
    uint32_t num_tiles_per_core_group_1,
    uint32_t num_tiles_per_core_group_2,
    uint32_t tiles_per_barrier) {
    const auto& input_padded = input_tensor.padded_shape();
    const auto& output_padded = output_tensor.padded_shape();
    const uint32_t num_dims = static_cast<uint32_t>(input_padded.rank());

    TT_FATAL(
        num_dims >= 2 && num_dims <= ttnn::MAX_NUM_DIMENSIONS,
        "SliceWriteTiledInterleavedProgramFactory supports rank in [2, {}], got {}",
        ttnn::MAX_NUM_DIMENSIONS,
        num_dims);

    const auto& tile = output_tensor.tensor_spec().tile();
    const uint32_t tile_h = tile.get_height();
    const uint32_t tile_w = tile.get_width();
    const tt::DataFormat cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    const uint32_t tile_size_bytes = tt::tile_size(cb_data_format);

    // Dimensions ordered innermost-first: j=0 is W (tiles), j=1 is H (tiles), j>=2 are outer dims.
    std::vector<uint32_t> in_tiles(num_dims);
    std::vector<uint32_t> out_tiles(num_dims);
    std::vector<uint32_t> start_tiles(num_dims);
    in_tiles[0] = input_padded[-1] / tile_w;
    in_tiles[1] = input_padded[-2] / tile_h;
    out_tiles[0] = output_padded[-1] / tile_w;
    out_tiles[1] = output_padded[-2] / tile_h;
    start_tiles[0] = output_tensor_start[-1] / tile_w;
    start_tiles[1] = output_tensor_start[-2] / tile_h;
    for (uint32_t j = 2; j < num_dims; ++j) {
        const uint32_t dim_idx = num_dims - 1 - j;
        in_tiles[j] = input_padded[dim_idx];
        out_tiles[j] = output_padded[dim_idx];
        start_tiles[j] = output_tensor_start[dim_idx];
    }

    std::vector<uint32_t> out_stride(num_dims);
    std::vector<uint32_t> num_padded_tiles(num_dims);
    out_stride[0] = 1;
    for (uint32_t j = 1; j < num_dims; ++j) {
        out_stride[j] = out_stride[j - 1] * out_tiles[j - 1];
    }
    for (uint32_t j = 0; j < num_dims; ++j) {
        num_padded_tiles[j] = (out_tiles[j] - in_tiles[j]) * out_stride[j];
    }

    // Common prefix for slice_write_writer_interleaved.cpp:
    //   [0]=dst_addr (bound as Buffer*), [1]=output_stick_size, [2]=input_stick_size,
    //   [3]=stick_size_offset, [4]=num_dims, [5]=start_id, [6]=num_sticks_per_core,
    //   [7]=num_sticks_per_core_read, [8]=num_read_per_barrier, [9]=dst_page_offset,
    //   [10..]=in_tiles, num_padded_tiles, id_per_dim
    std::vector<uint32_t> common_writer_args = {
        0u, tile_size_bytes, tile_size_bytes, tile_size_bytes, num_dims, 0u, 0u, 0u, tiles_per_barrier, 0u};
    common_writer_args.reserve(10 + 3 * num_dims);
    common_writer_args.insert(common_writer_args.end(), in_tiles.begin(), in_tiles.end());
    common_writer_args.insert(common_writer_args.end(), num_padded_tiles.begin(), num_padded_tiles.end());

    SliceWriteRuntimeArgs ret_val(num_cores_total);
    std::vector<uint32_t> id_per_dim(num_dims);

    uint32_t tiles_assigned = 0;
    for (uint32_t i = 0; i < num_cores_total; ++i) {
        const CoreCoord core = {i / num_cores_y, i % num_cores_y};
        uint32_t num_tiles_this_core = 0;
        if (core_group_1.contains(core)) {
            num_tiles_this_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_this_core = num_tiles_per_core_group_2;
        }

        const uint32_t num_iters = tt::div_up(num_tiles_this_core, tiles_per_barrier);
        uint32_t dst_start_tile_id = 0;
        if (num_tiles_this_core > 0) {
            uint32_t rem = tiles_assigned;
            for (uint32_t j = 0; j < num_dims; ++j) {
                id_per_dim[j] = rem % in_tiles[j];
                rem /= in_tiles[j];
                dst_start_tile_id += (start_tiles[j] + id_per_dim[j]) * out_stride[j];
            }
        } else {
            std::fill(id_per_dim.begin(), id_per_dim.end(), 0u);
        }

        ReaderKernelArgs reader_args = {
            0u,
            tile_size_bytes,
            tile_size_bytes,
            num_tiles_this_core,
            num_iters,
            tiles_per_barrier,
            tiles_assigned};

        WriterKernelArgs writer_args = common_writer_args;
        writer_args[5] = dst_start_tile_id;
        writer_args[6] = num_tiles_this_core;
        writer_args[7] = num_iters;
        writer_args.insert(writer_args.end(), id_per_dim.begin(), id_per_dim.end());

        ret_val[i] = {std::move(reader_args), std::move(writer_args)};
        tiles_assigned += num_tiles_this_core;
    }

    return ret_val;
}

}  // namespace

ProgramDescriptor SliceWriteTiledInterleavedProgramFactory::create_descriptor(
    const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_return_value;
    auto* device = input.device();

    Buffer* src_buffer = input.buffer();
    TT_FATAL(src_buffer != nullptr, "Input buffer should be allocated on device");
    Buffer* dst_buffer = output.buffer();
    TT_FATAL(dst_buffer != nullptr, "Output buffer should be allocated on device!");

    const auto& tile = output.tensor_spec().tile();
    const uint32_t total_input_tiles = static_cast<uint32_t>(input.physical_volume() / tile.get_tile_hw());

    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores_total = grid.x * grid.y;
    const CoreRangeSet total_cores(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));

    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(grid, total_input_tiles);

    const tt::DataFormat cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    const uint32_t tile_size_bytes = tt::tile_size(cb_data_format);
    const uint32_t max_tiles_per_core = std::max(num_tiles_per_core_group_1, num_tiles_per_core_group_2);
    const uint32_t tiles_per_barrier = compute_tiles_per_barrier(max_tiles_per_core, tile_size_bytes);

    ProgramDescriptor desc;
    const uint32_t cb_index = tt::CBIndex::c_0;
    desc.cbs.push_back(
        make_slice_cb_descriptor(cb_index, total_cores, tile_size_bytes, tiles_per_barrier * 2, cb_data_format));

    std::vector<uint32_t> reader_ct_args = {cb_index, 0u};
    std::vector<uint32_t> writer_ct_args = {cb_index, 0u};
    TensorAccessorArgs(src_buffer).append_to(reader_ct_args);
    TensorAccessorArgs(dst_buffer).append_to(writer_ct_args);

    KernelDescriptor reader_kernel;
    reader_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/slice_write/device/kernels/dataflow/"
        "slice_write_reader_interleaved.cpp";
    reader_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel.core_ranges = total_cores;
    reader_kernel.compile_time_args = std::move(reader_ct_args);
    reader_kernel.config = ReaderConfigDescriptor{};

    KernelDescriptor writer_kernel;
    writer_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/slice_write/device/kernels/dataflow/"
        "slice_write_writer_interleaved.cpp";
    writer_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel.core_ranges = total_cores;
    writer_kernel.compile_time_args = std::move(writer_ct_args);
    writer_kernel.config = WriterConfigDescriptor{};

    const auto all_runtime_args = get_slice_write_runtime_args_tiled_interleaved(
        input,
        output,
        operation_attributes.slice_start,
        num_cores_total,
        grid.y,
        core_group_1,
        core_group_2,
        num_tiles_per_core_group_1,
        num_tiles_per_core_group_2,
        tiles_per_barrier);

    for (uint32_t i = 0; i < num_cores_total; ++i) {
        const CoreCoord core = {i / grid.y, i % grid.y};
        emplace_slice_write_runtime_args(reader_kernel, core, all_runtime_args[i].first, src_buffer);
        emplace_slice_write_runtime_args(writer_kernel, core, all_runtime_args[i].second, dst_buffer);
    }

    const uint32_t reader_kernel_idx = static_cast<uint32_t>(desc.kernels.size());
    desc.kernels.push_back(std::move(reader_kernel));
    const uint32_t writer_kernel_idx = static_cast<uint32_t>(desc.kernels.size());
    desc.kernels.push_back(std::move(writer_kernel));
    TT_FATAL(
        reader_kernel_idx == kSliceWriteTiledInterleavedReaderKernelIdx &&
            writer_kernel_idx == kSliceWriteTiledInterleavedWriterKernelIdx,
        "Slice-write tiled interleaved reader/writer must be kernel indices {}/{}, got {}/{}",
        kSliceWriteTiledInterleavedReaderKernelIdx,
        kSliceWriteTiledInterleavedWriterKernelIdx,
        reader_kernel_idx,
        writer_kernel_idx);

    return desc;
}

void SliceWriteTiledInterleavedProgramFactory::override_runtime_arguments(
    Program& program,
    const SliceWriteParams& operation_attributes,
    const SliceWriteInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*coord*/) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_return_value;
    Buffer* src_buffer = input.buffer();
    TT_FATAL(src_buffer != nullptr, "Input buffer should be allocated on device");
    Buffer* dst_buffer = output.buffer();
    TT_FATAL(dst_buffer != nullptr, "Output buffer should be allocated on device!");

    const auto& tile = output.tensor_spec().tile();
    const uint32_t total_input_tiles = static_cast<uint32_t>(input.physical_volume() / tile.get_tile_hw());
    const auto grid = input.device()->compute_with_storage_grid_size();
    const uint32_t num_cores_total = grid.x * grid.y;

    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(grid, total_input_tiles);

    const tt::DataFormat cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    const uint32_t tile_size_bytes = tt::tile_size(cb_data_format);
    const uint32_t max_tiles_per_core = std::max(num_tiles_per_core_group_1, num_tiles_per_core_group_2);
    const uint32_t tiles_per_barrier = compute_tiles_per_barrier(max_tiles_per_core, tile_size_bytes);

    const auto all_runtime_args = get_slice_write_runtime_args_tiled_interleaved(
        input,
        output,
        operation_attributes.slice_start,
        num_cores_total,
        grid.y,
        core_group_1,
        core_group_2,
        num_tiles_per_core_group_1,
        num_tiles_per_core_group_2,
        tiles_per_barrier);

    const auto patch =
        [&](uint32_t kernel_idx, const CoreCoord& core, const std::vector<uint32_t>& expected, uint32_t address) {
            auto& args = GetRuntimeArgs(program, kernel_idx, core);
            TT_FATAL(
                args.size() == expected.size(),
                "Slice-write tiled interleaved kernel {} has {} runtime args on core {}, expected {}",
                kernel_idx,
                args.size(),
                core.str(),
                expected.size());
            for (uint32_t arg_idx = 0; arg_idx < expected.size(); ++arg_idx) {
                args[arg_idx] = (arg_idx == kSliceWriteAddressArgIdx) ? address : expected[arg_idx];
            }
        };

    for (uint32_t i = 0; i < num_cores_total; ++i) {
        const CoreCoord core = {i / grid.y, i % grid.y};
        patch(kSliceWriteTiledInterleavedReaderKernelIdx, core, all_runtime_args[i].first, src_buffer->address());
        patch(kSliceWriteTiledInterleavedWriterKernelIdx, core, all_runtime_args[i].second, dst_buffer->address());
    }
}

}  // namespace ttnn::experimental::prim
