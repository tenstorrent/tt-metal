// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "isunique_program_factory.hpp"

#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt_stl/assert.hpp>

#include <algorithm>

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

namespace {

enum class IsUniqueCB : uint8_t {
    CHUNK_A = tt::CBIndex::c_0,
    CHUNK_B = tt::CBIndex::c_1,
    STAGING = tt::CBIndex::c_2,
    OUTPUT = tt::CBIndex::c_3,
};

// Flags per work unit. A multiple of 64 keeps every unit's output offset within its page aligned.
constexpr uint32_t SEGMENT = 64;
// Bytes of each of the two comparison buffers.
constexpr uint32_t CHUNK_BYTES = 64 * 1024;

CBDescriptor make_cb(
    IsUniqueCB cb, tt::DataFormat format, const CoreRangeSet& cores, uint32_t page_size, uint32_t pages) {
    return CBDescriptor{
        .total_size = page_size * pages,
        .core_ranges = cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb),
            .data_format = format,
            .page_size = page_size,
        }}},
    };
}

}  // namespace

ProgramDescriptor IsUniqueProgramFactory::create_descriptor(
    const IsUniqueParams& args, const IsUniqueInputs& tensor_args, Tensor& output_tensor) {
    const auto& input = tensor_args.input_tensor;
    const auto& in_shape = input.logical_shape();
    const auto& out_shape = output_tensor.logical_shape();
    const uint32_t rank = in_shape.rank();
    const uint32_t elem = input.element_size();
    const uint32_t align = std::max(hal::get_dram_alignment(), hal::get_l1_alignment());

    // The input is viewed as [outer, K, M, W] over rows of W values. Row mode checks K consecutive values
    // of the flattened input per flag; column mode checks, for each (outer, m, w), the K values strided M rows apart.
    const uint32_t in_w = rank == 0 ? 1 : in_shape[-1];
    const bool row_mode = !args.dim.has_value() || rank == 0 || static_cast<uint32_t>(*args.dim) == rank - 1;
    uint32_t k = 0;
    uint32_t m = 1;
    if (row_mode) {
        k = args.dim.has_value() && rank > 0 ? in_w : static_cast<uint32_t>(in_shape.volume());
    } else {
        const auto d = static_cast<uint32_t>(*args.dim);
        k = in_shape[d];
        for (uint32_t i = d + 1; i + 1 < rank; ++i) {
            m *= in_shape[i];
        }
    }

    const uint32_t out_w = out_shape.rank() == 0 ? 1 : out_shape[-1];
    const uint32_t out_rows = static_cast<uint32_t>(out_shape.volume()) / out_w;
    const uint32_t out_page_w = static_cast<uint32_t>(output_tensor.buffer()->page_size()) / sizeof(uint32_t);
    const uint32_t out_padded_w = out_shape.rank() == 0 ? 1 : output_tensor.padded_shape()[-1];
    const uint32_t out_pages_per_row = out_padded_w / out_page_w;
    const uint32_t num_units = out_rows * out_pages_per_row * tt::div_up(out_page_w, SEGMENT);

    // Row mode: chunk = values per comparison buffer. Column mode: chunk = input rows per buffer, each a slot of
    // block_stride bytes holding one segment of SEGMENT columns.
    uint32_t chunk = 0;
    uint32_t block_stride = 0;
    uint32_t chunk_buffer_bytes = 0;
    uint32_t staging_bytes = align;
    if (row_mode) {
        chunk = std::min(tt::round_up(std::max(k, 1u), SEGMENT), CHUNK_BYTES / elem);
        chunk_buffer_bytes = chunk * elem + align;
        staging_bytes = chunk * elem + 2 * align;
    } else {
        block_stride = tt::round_up(SEGMENT * elem, align);
        chunk = std::clamp(k, 1u, CHUNK_BYTES / block_stride);
        chunk_buffer_bytes = chunk * block_stride + align;
        staging_bytes = SEGMENT * elem + 2 * align;
    }
    const uint32_t output_page_bytes = SEGMENT * sizeof(uint32_t) + align;

    auto* input_buffer = input.buffer();
    auto* output_buffer = output_tensor.buffer();

    // A row-major page holds one row, or one shard width of a row; the padded row is a whole number of pages.
    const uint32_t in_page_w = static_cast<uint32_t>(input_buffer->page_size()) / elem;
    const uint32_t in_padded_w = rank == 0 ? 1 : input.padded_shape()[-1];
    const uint32_t in_pages_per_row = in_padded_w / in_page_w;

    auto* device = input.device();
    const auto grid = device->compute_with_storage_grid_size();
    const auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_1, units_per_core_2] =
        split_work_to_cores(grid, num_units);

    const auto in_format = datatype_to_dataformat_converter(args.value_dtype);
    ProgramDescriptor desc;
    desc.cbs.push_back(make_cb(IsUniqueCB::CHUNK_A, in_format, all_cores, chunk_buffer_bytes, 1));
    desc.cbs.push_back(make_cb(IsUniqueCB::CHUNK_B, in_format, all_cores, chunk_buffer_bytes, 1));
    desc.cbs.push_back(make_cb(IsUniqueCB::STAGING, in_format, all_cores, staging_bytes, 1));
    desc.cbs.push_back(make_cb(IsUniqueCB::OUTPUT, tt::DataFormat::UInt32, all_cores, output_page_bytes, 2));

    std::vector<uint32_t> compile_time_args{
        static_cast<uint32_t>(IsUniqueCB::CHUNK_A),
        static_cast<uint32_t>(IsUniqueCB::CHUNK_B),
        static_cast<uint32_t>(IsUniqueCB::STAGING),
        static_cast<uint32_t>(IsUniqueCB::OUTPUT),
        static_cast<uint32_t>(row_mode),
        k,
        std::max(in_w, 1u),  // divisor in the kernel; no values are read when in_w is 0
        m,
        out_w,
        SEGMENT,
        chunk,
        block_stride,
        align,
        in_page_w,
        in_pages_per_row,
        out_page_w,
        out_pages_per_row};
    TensorAccessorArgs(*input_buffer).append_to(compile_time_args);
    TensorAccessorArgs(*output_buffer).append_to(compile_time_args);

    KernelDescriptor reader;
    reader.kernel_source = "ttnn/cpp/ttnn/operations/experimental/isunique/device/kernels/dataflow/isunique_reader.cpp";
    reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader.core_ranges = all_cores;
    reader.compile_time_args = compile_time_args;
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = "ttnn/cpp/ttnn/operations/experimental/isunique/device/kernels/dataflow/isunique_writer.cpp";
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = all_cores;
    writer.compile_time_args = std::move(compile_time_args);
    writer.config = WriterConfigDescriptor{};

    uint32_t unit_start = 0;
    for (const auto& core : grid_to_cores(num_cores, grid.x, grid.y)) {
        uint32_t units = 0;
        if (core_group_1.contains(core)) {
            units = units_per_core_1;
        } else if (core_group_2.contains(core)) {
            units = units_per_core_2;
        } else {
            TT_THROW("isunique: core {} is not in any work group", core.str());
        }
        reader.emplace_runtime_args(core, {input_buffer, unit_start, units});
        writer.emplace_runtime_args(core, {output_buffer, unit_start, units});
        unit_start += units;
    }

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    return desc;
}

}  // namespace ttnn::experimental::prim
