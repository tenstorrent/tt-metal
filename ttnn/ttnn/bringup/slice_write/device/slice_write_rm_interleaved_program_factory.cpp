// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "slice_write_rm_interleaved_program_factory.hpp"

#include <algorithm>
#include <cstdint>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "slice_write_device_operation_types.hpp"
#include "ttnn/operations/experimental/padded_slice/device/slice_cb_descriptor.hpp"
#include "tt-metalium/utils/math.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_device_operation.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::bringup::prim::bringup {

namespace {

constexpr uint32_t kSliceWriteInterleavedAddressArgIdx = 0;
constexpr uint32_t kSliceWriteInterleavedReaderKernelIdx = 0;
constexpr uint32_t kSliceWriteInterleavedWriterKernelIdx = 1;
constexpr uint32_t kSliceWriteInterleavedMaxReadSize = 4096;

void emplace_slice_write_interleaved_args(
    KernelDescriptor& kernel, const CoreCoord& core, const std::vector<uint32_t>& args, Buffer* buffer) {
    KernelDescriptor::RTArgList runtime_args;
    runtime_args.reserve(args.size());
    for (uint32_t arg_idx = 0; arg_idx < args.size(); ++arg_idx) {
        if (arg_idx == kSliceWriteInterleavedAddressArgIdx) {
            runtime_args.push_back(buffer);
        } else {
            runtime_args.push_back(args[arg_idx]);
        }
    }
    kernel.emplace_runtime_args(core, runtime_args);
}

SliceWriteRuntimeArgs get_slice_write_runtime_args_rm(
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    const ttnn::Shape& output_tensor_start,
    const ttnn::Shape& stride,
    uint32_t num_cores_total,
    uint32_t num_cores_y,
    const CoreRangeSet& core_group_1,
    const CoreRangeSet& core_group_2,
    uint32_t num_sticks_per_core_group_1,
    uint32_t num_sticks_per_core_group_2,
    uint32_t max_read_size) {
    auto input_shape = input_tensor.padded_shape();
    auto output_shape = output_tensor.padded_shape();

    TT_FATAL(
        input_tensor.element_size() == output_tensor.element_size(),
        "Input & output should have the same element size");
    TT_FATAL(input_tensor.dtype() == output_tensor.dtype(), "Input & output should have the same dtype");

    uint32_t output_row_size_bytes = output_shape[-1] * input_tensor.element_size();
    uint32_t input_row_size_bytes = input_shape[-1] * input_tensor.element_size();

    std::uint32_t num_dims = static_cast<std::uint32_t>(input_shape.rank());
    TT_FATAL(
        num_dims <= ttnn::MAX_NUM_DIMENSIONS,
        "slice_write supports rank <= {}, got {}",
        ttnn::MAX_NUM_DIMENSIONS,
        num_dims);
    std::vector<uint32_t> num_input_sticks_per_dim(num_dims);
    std::vector<uint32_t> num_output_sticks_per_dim(num_dims);
    std::vector<uint32_t> id_per_dim(num_dims);
    std::vector<uint32_t> rev_stride(num_dims);

    std::vector<uint32_t> accumulated_total_per_dim(num_dims);

    // TODO: Remove first element of these arrays and update kernel accordingly
    // This currently just matches tile version where we iterate over the row as well
    num_input_sticks_per_dim[0] = 1;
    num_output_sticks_per_dim[0] = 0;
    accumulated_total_per_dim[0] = 1;
    rev_stride[0] = stride[num_dims - 1];

    for (int32_t i = 1; i < static_cast<int32_t>(num_dims); i++) {
        uint32_t num_unpadded_dim = input_shape[-(i + 1)];
        uint32_t num_total_dim = output_shape[-(i + 1)];
        rev_stride[i] = stride[num_dims - (i + 1)];
        // Residual after the kernel's rev_stride step.
        const uint32_t enclosing_stride = (i + 1 < static_cast<int32_t>(num_dims)) ? stride[num_dims - (i + 2)] : 1;
        uint32_t num_padded_dim =
            (num_total_dim * enclosing_stride - rev_stride[i] * num_unpadded_dim) * accumulated_total_per_dim[i - 1];

        num_input_sticks_per_dim[i] = num_unpadded_dim;
        num_output_sticks_per_dim[i] = num_padded_dim;
        accumulated_total_per_dim[i] = num_total_dim * accumulated_total_per_dim[i - 1];
    }

    std::string unpadded_sticks_str;
    for (auto& i : num_input_sticks_per_dim) {
        unpadded_sticks_str += std::to_string(i) + ", ";
    }
    std::string padded_sticks_str;
    for (auto& i : num_output_sticks_per_dim) {
        padded_sticks_str += std::to_string(i) + ", ";
    }
    std::string accumulated_str;
    for (auto& i : accumulated_total_per_dim) {
        accumulated_str += std::to_string(i) + ", ";
    }

    std::string rev_stride_str;
    for (auto& i : rev_stride) {
        rev_stride_str += std::to_string(i) + ", ";
    }

    using namespace tt::tt_metal::experimental;
    auto src_buffer_alignment = input_tensor.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM
                                    ? hal::get_dram_alignment()
                                    : hal::get_l1_alignment();
    uint32_t page_alignment_offset = (output_tensor_start[-1] * input_tensor.element_size()) % src_buffer_alignment;
    uint32_t input_row_size_bytes_offset =
        tt::round_up(input_row_size_bytes + page_alignment_offset, src_buffer_alignment);

    std::vector<uint32_t> common_writer_kernel_args = {
        0u, output_row_size_bytes, input_row_size_bytes, input_row_size_bytes_offset, num_dims, 0, 0, 0, 0};

    common_writer_kernel_args.insert(
        common_writer_kernel_args.end(), num_input_sticks_per_dim.begin(), num_input_sticks_per_dim.end());
    common_writer_kernel_args.insert(
        common_writer_kernel_args.end(), num_output_sticks_per_dim.begin(), num_output_sticks_per_dim.end());

    SliceWriteRuntimeArgs ret_val(num_cores_total);

    uint32_t start_offset = ttnn::operations::data_movement::get_rm_start_offset(output_tensor, output_tensor_start);

    for (uint32_t i = 0, num_sticks_read = 0; i < num_cores_total; i++) {
        CoreCoord core = {i / num_cores_y, i % num_cores_y};
        uint32_t num_sticks_per_core;
        if (core_group_1.contains(core)) {
            num_sticks_per_core = num_sticks_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_sticks_per_core = num_sticks_per_core_group_2;
        } else {
            // no-op
            num_sticks_per_core = 0;
        }

        // issue more reads before calling barrier
        uint32_t num_sticks_per_core_read = 0, num_read_per_barrier = 0;
        if (num_sticks_per_core != 0) {
            auto num_sticks_per_core_pad32 = num_sticks_per_core + ((32 - num_sticks_per_core % 32) % 32);
            num_sticks_per_core_read =
                tt::tt_metal::merge_num_sticks_to_read(num_sticks_per_core_pad32, input_row_size_bytes, max_read_size);
            num_read_per_barrier = num_sticks_per_core_pad32 / num_sticks_per_core_read;
        }
        id_per_dim[0] = num_sticks_read %
                        num_input_sticks_per_dim[0];  // if num_input_sticks_per_dim[0] is always 1, this is always 0
        uint32_t unpadded_written =
            num_sticks_read /
            num_input_sticks_per_dim[0];  // if num_input_sticks_per_dim[0] is always 1, this is always num_sticks_read?
        uint32_t start_id = id_per_dim[0] + start_offset;

        for (uint32_t j = 1; j < num_dims; j++) {
            id_per_dim[j] = unpadded_written % num_input_sticks_per_dim[j];
            unpadded_written = unpadded_written / num_input_sticks_per_dim[j];
            start_id += id_per_dim[j] * accumulated_total_per_dim[j - 1] * rev_stride[j];
        }
        std::vector<uint32_t> writer_kernel_args = common_writer_kernel_args;

        uint32_t addr_offset = 5;  // output buffer addr, output_row_size_bytes, input_row_size_bytes, num_dims
        writer_kernel_args[addr_offset++] = start_id;
        writer_kernel_args[addr_offset++] = num_sticks_per_core;
        writer_kernel_args[addr_offset++] = num_sticks_per_core_read;
        writer_kernel_args[addr_offset] = num_read_per_barrier;
        writer_kernel_args.insert(writer_kernel_args.end(), id_per_dim.begin(), id_per_dim.end());
        writer_kernel_args.insert(writer_kernel_args.end(), rev_stride.begin(), rev_stride.end());

        std::vector<uint32_t> reader_kernel_args = {
            0u,
            input_row_size_bytes,
            input_row_size_bytes_offset,
            num_sticks_per_core,
            num_sticks_per_core_read,
            num_read_per_barrier,
            num_sticks_read,
            0};
        num_sticks_read += num_sticks_per_core;
        ret_val[i] = {reader_kernel_args, writer_kernel_args};
    }

    return ret_val;
}
}  // namespace

ProgramDescriptor SliceWriteRMInterleavedProgramFactory::create_descriptor(
    const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_return_value;
    const auto& output_tensor_start = operation_attributes.slice_start;
    const auto& stride = operation_attributes.step;

    ProgramDescriptor desc;
    auto* device = input.device();
    const auto& input_padded_shape = input.padded_shape();

    uint32_t num_unpadded_sticks = input.physical_volume() / input.padded_shape()[-1];

    auto compute_with_storage_grid_size =
        slice_write_grid(device->compute_with_storage_grid_size(), operation_attributes);
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;

    const CoreRangeSet total_cores(CoreRange({0, 0}, {num_cores_x - 1, num_cores_y - 1}));
    uint32_t num_cores_total = num_cores_x * num_cores_y;
    auto [num_cores, all_cores, core_group_1, core_group_2, num_sticks_per_core_group_1, num_sticks_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_unpadded_sticks);

    tt::tt_metal::Buffer* src0_buffer = input.buffer();
    TT_FATAL(src0_buffer != nullptr, "Input buffer should be allocated on device");

    tt::DataFormat cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());

    uint32_t input_row_size_bytes = input_padded_shape[-1] * input.element_size();

    tt::tt_metal::Buffer* dst_buffer = output.buffer();
    TT_FATAL(dst_buffer != nullptr, "Output buffer should be allocated on device!");

    uint32_t max_read_size = kSliceWriteInterleavedMaxReadSize;

    auto src_buffer_alignment = src0_buffer->buffer_type() == tt::tt_metal::BufferType::DRAM ? hal::get_dram_alignment()
                                                                                             : hal::get_l1_alignment();
    auto dst_buffer_alignment = dst_buffer->buffer_type() == tt::tt_metal::BufferType::DRAM ? hal::get_dram_alignment()
                                                                                            : hal::get_l1_alignment();
    auto alignment = std::max(src_buffer_alignment, dst_buffer_alignment);

    // if begins is not aligned then we need to pad the cb size, so that we can read from the nearest aligned address
    uint32_t begins_bytes = output_tensor_start[-1] * input.element_size();
    uint32_t page_alignment_offset = begins_bytes % src_buffer_alignment;

    // reader defines
    KernelDescriptor::Defines reader_defines;
    if (page_alignment_offset != 0) {
        reader_defines.emplace_back("LAST_DIM", "1");
    }

    const uint32_t src0_cb_index = tt::CBIndex::c_0;  // cb for reading in input
    const uint32_t dst0_cb_index = tt::CBIndex::c_1;  // cb for reading in output pages for last dim striding
    uint32_t cb_page_size = tt::round_up(input_row_size_bytes + page_alignment_offset, alignment);

    uint32_t num_input_pages = num_sticks_per_core_group_1 > num_sticks_per_core_group_2 ? num_sticks_per_core_group_1
                                                                                         : num_sticks_per_core_group_2;
    uint32_t num_sticks_per_core_read = 0, num_read_per_barrier = 0;
    if (num_input_pages != 0) {
        // Round up num_input_pages so that it takes the max of both core groups.
        auto num_input_pages_pad32 = tt::round_up(num_input_pages, 32);
        num_sticks_per_core_read =
            tt::tt_metal::merge_num_sticks_to_read(num_input_pages_pad32, cb_page_size, max_read_size);
        num_read_per_barrier = num_input_pages_pad32 / num_sticks_per_core_read;
    }
    desc.cbs.push_back(::ttnn::experimental::prim::make_slice_cb_descriptor(
        src0_cb_index, total_cores, cb_page_size, num_read_per_barrier * 2, cb_data_format));

    KernelDescriptor::Defines writer_defines;
    if (stride[-1] != 1) {
        writer_defines.emplace_back("LAST_DIM_STRIDED", "1");
        uint32_t output_row_size_bytes = input_padded_shape[-1] * input.element_size();
        cb_page_size = tt::round_up(output_row_size_bytes, alignment);
        // input/output data_formats should be the same
        desc.cbs.push_back(::ttnn::experimental::prim::make_slice_cb_descriptor(
            dst0_cb_index, total_cores, cb_page_size, num_read_per_barrier * 2, cb_data_format));
    }

    std::vector<uint32_t> reader_compile_time_args_vec = {(std::uint32_t)src0_cb_index, page_alignment_offset};
    std::vector<uint32_t> writer_compile_time_args_vec = {
        (std::uint32_t)src0_cb_index,
        page_alignment_offset,
        (std::uint32_t)dst0_cb_index,
        begins_bytes,
        output.element_size()};
    tt::tt_metal::TensorAccessorArgs(src0_buffer).append_to(reader_compile_time_args_vec);
    tt::tt_metal::TensorAccessorArgs(dst_buffer).append_to(writer_compile_time_args_vec);

    KernelDescriptor reader_kernel;
    reader_kernel.kernel_source =
        "ttnn/ttnn/bringup/slice_write/device/kernels/dataflow/"
        "slice_write_reader_interleaved.cpp";
    reader_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel.core_ranges = total_cores;
    reader_kernel.compile_time_args = std::move(reader_compile_time_args_vec);
    reader_kernel.defines = std::move(reader_defines);
    reader_kernel.config = ReaderConfigDescriptor{};

    KernelDescriptor writer_kernel;
    writer_kernel.kernel_source =
        "ttnn/ttnn/bringup/slice_write/device/kernels/dataflow/"
        "slice_write_writer_interleaved_strided.cpp";
    writer_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel.core_ranges = total_cores;
    writer_kernel.compile_time_args = std::move(writer_compile_time_args_vec);
    writer_kernel.defines = std::move(writer_defines);
    writer_kernel.config = WriterConfigDescriptor{};

    auto all_runtime_args = get_slice_write_runtime_args_rm(
        input,
        output,
        output_tensor_start,
        stride,
        num_cores_total,
        num_cores_y,
        core_group_1,
        core_group_2,
        num_sticks_per_core_group_1,
        num_sticks_per_core_group_2,
        max_read_size);

    for (uint32_t i = 0; i < num_cores_total; i++) {
        CoreCoord core = {i / num_cores_y, i % num_cores_y};
        emplace_slice_write_interleaved_args(reader_kernel, core, all_runtime_args[i].first, src0_buffer);
        emplace_slice_write_interleaved_args(writer_kernel, core, all_runtime_args[i].second, dst_buffer);
    }

    // The kernel indices are the GetRuntimeArgs handles in override_runtime_arguments. Capture them
    // from the push so a reorder fails here instead of patching the wrong kernel.
    const uint32_t reader_kernel_idx = static_cast<uint32_t>(desc.kernels.size());
    desc.kernels.push_back(std::move(reader_kernel));
    const uint32_t writer_kernel_idx = static_cast<uint32_t>(desc.kernels.size());
    desc.kernels.push_back(std::move(writer_kernel));
    TT_FATAL(
        reader_kernel_idx == kSliceWriteInterleavedReaderKernelIdx &&
            writer_kernel_idx == kSliceWriteInterleavedWriterKernelIdx,
        "Slice-write RM interleaved reader/writer must be kernel indices {}/{}, got {}/{}",
        kSliceWriteInterleavedReaderKernelIdx,
        kSliceWriteInterleavedWriterKernelIdx,
        reader_kernel_idx,
        writer_kernel_idx);
    return desc;
}

void SliceWriteRMInterleavedProgramFactory::override_runtime_arguments(
    Program& program,
    const SliceWriteParams& operation_attributes,
    const SliceWriteInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*coord*/) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_return_value;
    auto* src_buffer = input.buffer();
    TT_FATAL(src_buffer != nullptr, "Input buffer should be allocated on device");
    auto* dst_buffer = output.buffer();
    TT_FATAL(dst_buffer != nullptr, "Output buffer should be allocated on device!");

    const auto grid = slice_write_grid(input.device()->compute_with_storage_grid_size(), operation_attributes);
    const uint32_t num_cores_total = grid.x * grid.y;
    const uint32_t num_unpadded_sticks = input.physical_volume() / input.padded_shape()[-1];
    auto [num_cores, all_cores, core_group_1, core_group_2, num_sticks_per_core_group_1, num_sticks_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(grid, num_unpadded_sticks);

    const auto all_runtime_args = get_slice_write_runtime_args_rm(
        input,
        output,
        operation_attributes.slice_start,
        operation_attributes.step,
        num_cores_total,
        grid.y,
        core_group_1,
        core_group_2,
        num_sticks_per_core_group_1,
        num_sticks_per_core_group_2,
        kSliceWriteInterleavedMaxReadSize);

    // With this hook present the adapter skips its own address rebinding, so both kernels' buffer
    // addresses are re-applied here along with the start-dependent writer args.
    const auto patch =
        [&](uint32_t kernel_idx, const CoreCoord& core, const std::vector<uint32_t>& expected, uint32_t address) {
            auto& args = GetRuntimeArgs(program, kernel_idx, core);
            TT_FATAL(
                args.size() == expected.size(),
                "Slice-write RM interleaved kernel {} has {} runtime args on core {}, expected {}",
                kernel_idx,
                args.size(),
                core.str(),
                expected.size());
            for (uint32_t arg_idx = 0; arg_idx < expected.size(); ++arg_idx) {
                args[arg_idx] = arg_idx == kSliceWriteInterleavedAddressArgIdx ? address : expected[arg_idx];
            }
        };
    for (uint32_t i = 0; i < num_cores_total; i++) {
        const CoreCoord core = {i / grid.y, i % grid.y};
        patch(kSliceWriteInterleavedReaderKernelIdx, core, all_runtime_args[i].first, src_buffer->address());
        patch(kSliceWriteInterleavedWriterKernelIdx, core, all_runtime_args[i].second, dst_buffer->address());
    }
}

}  // namespace ttnn::experimental::bringup::prim::bringup
