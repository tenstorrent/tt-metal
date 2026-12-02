// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "slice_write_rm_interleaved_program_factory.hpp"

#include <algorithm>
#include <cstdint>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

#include "slice_write_device_operation_types.hpp"
#include "tt-metalium/utils/math.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_device_operation.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {

constexpr uint32_t kSliceWriteInterleavedMaxReadSize = 4096;
// First slot of the writer's per-dim block (4 * num_dims words) in get_slice_write_runtime_args_rm's vectors.
constexpr uint32_t kSliceWriteInterleavedWriterPerDimArgsIdx = 9;

// Names shared by the spec and the run args; the cache-hit override rebuilds the run args.
const DFBSpecName IN_DFB{"in"};
const DFBSpecName OUT_DFB{"out"};
const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};
const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};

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

// The writer's per-dim block: unpadded and padded stick counts, this core's starting index, and the stride, per dim.
uint32_t slice_write_rm_per_dim_args_size(const Tensor& input_tensor) {
    return 4 * static_cast<uint32_t>(input_tensor.padded_shape().rank());
}

// Every reader and writer runtime arg on every core of the grid, plus both tensors: a cache hit keeps whatever the
// override leaves out. compute_program_hash keys this factory on the last-dim start only, so the start-dependent
// writer args have to be re-derived from the current slice start on every hit.
ProgramRunArgs make_slice_write_rm_run_args(
    const Tensor& input, const Tensor& output, const ttnn::Shape& output_tensor_start, const ttnn::Shape& stride) {
    const auto grid = input.device()->compute_with_storage_grid_size();
    const uint32_t num_cores_total = grid.x * grid.y;
    const uint32_t num_unpadded_sticks = input.physical_volume() / input.padded_shape()[-1];
    auto [num_cores, all_cores, core_group_1, core_group_2, num_sticks_per_core_group_1, num_sticks_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(grid, num_unpadded_sticks);

    const auto all_runtime_args = get_slice_write_runtime_args_rm(
        input,
        output,
        output_tensor_start,
        stride,
        num_cores_total,
        grid.y,
        core_group_1,
        core_group_2,
        num_sticks_per_core_group_1,
        num_sticks_per_core_group_2,
        kSliceWriteInterleavedMaxReadSize);

    // Slot 0 of each vector is unused (the tensor bindings supply the addresses); reader slot 7 is never read.
    const uint32_t expected_writer_args =
        kSliceWriteInterleavedWriterPerDimArgsIdx + slice_write_rm_per_dim_args_size(input);
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (uint32_t i = 0; i < num_cores_total; i++) {
        const CoreCoord core = {i / grid.y, i % grid.y};
        const auto& r = all_runtime_args[i].first;
        const auto& w = all_runtime_args[i].second;
        TT_FATAL(
            w.size() == expected_writer_args,
            "Slice-write RM interleaved writer has {} runtime args on core {}, expected {}",
            w.size(),
            core.str(),
            expected_writer_args);
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"stick_size", r[1]},
             {"stick_size_offset", r[2]},
             {"num_sticks_per_core", r[3]},
             {"num_sticks_per_core_read", r[4]},
             {"num_read_per_barrier", r[5]},
             {"start_id", r[6]}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"output_stick_size", w[1]},
             {"input_stick_size", w[2]},
             {"stick_size_offset", w[3]},
             {"num_dims", w[4]},
             {"start_id", w[5]},
             {"num_sticks_per_core", w[6]},
             {"num_sticks_per_core_read", w[7]},
             {"num_read_per_barrier", w[8]}});
        writer_run_args.runtime_array_arg_values["per_dim_args"][core] =
            std::vector<uint32_t>(w.begin() + kSliceWriteInterleavedWriterPerDimArgsIdx, w.end());
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {{INPUT, input.mesh_tensor()}, {OUTPUT, output.mesh_tensor()}};
    return run_args;
}
}  // namespace

ttnn::device_operation::ProgramArtifacts SliceWriteRMInterleavedProgramFactory::create_program_artifacts(
    const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_return_value;
    const auto& output_tensor_start = operation_attributes.slice_start;
    const auto& stride = operation_attributes.step;

    auto* device = input.device();
    const auto& input_padded_shape = input.padded_shape();

    uint32_t num_unpadded_sticks = input.physical_volume() / input.padded_shape()[-1];

    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;

    const CoreRangeSet total_cores(CoreRange({0, 0}, {num_cores_x - 1, num_cores_y - 1}));
    auto [num_cores, all_cores, core_group_1, core_group_2, num_sticks_per_core_group_1, num_sticks_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_unpadded_sticks);

    tt::tt_metal::Buffer* src0_buffer = input.buffer();
    TT_FATAL(src0_buffer != nullptr, "Input buffer should be allocated on device");

    tt::DataFormat data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());

    uint32_t input_row_size_bytes = input_padded_shape[-1] * input.element_size();

    tt::tt_metal::Buffer* dst_buffer = output.buffer();
    TT_FATAL(dst_buffer != nullptr, "Output buffer should be allocated on device!");

    uint32_t max_read_size = kSliceWriteInterleavedMaxReadSize;

    auto src_buffer_alignment = src0_buffer->buffer_type() == tt::tt_metal::BufferType::DRAM ? hal::get_dram_alignment()
                                                                                             : hal::get_l1_alignment();
    auto dst_buffer_alignment = dst_buffer->buffer_type() == tt::tt_metal::BufferType::DRAM ? hal::get_dram_alignment()
                                                                                            : hal::get_l1_alignment();
    auto alignment = std::max(src_buffer_alignment, dst_buffer_alignment);

    // if begins is not aligned then we need to pad the dfb size, so that we can read from the nearest aligned address
    uint32_t begins_bytes = output_tensor_start[-1] * input.element_size();
    uint32_t page_alignment_offset = begins_bytes % src_buffer_alignment;

    KernelSpec reader_kernel{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/slice_write/device/kernels/dataflow/"
            "slice_write_reader_interleaved_metal2.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB,
            .accessor_name = "in0",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
        .compile_time_args = {{"page_offset", page_alignment_offset}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"stick_size",
                  "stick_size_offset",
                  "num_sticks_per_core",
                  "num_sticks_per_core_read",
                  "num_read_per_barrier",
                  "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    // reader defines
    if (page_alignment_offset != 0) {
        reader_kernel.compiler_options.defines["LAST_DIM"] = "1";
    }

    // "in" carries the input rows from the reader to the writer.
    uint32_t dfb_entry_size = tt::round_up(input_row_size_bytes + page_alignment_offset, alignment);

    uint32_t num_input_pages = num_sticks_per_core_group_1 > num_sticks_per_core_group_2 ? num_sticks_per_core_group_1
                                                                                         : num_sticks_per_core_group_2;
    uint32_t num_sticks_per_core_read = 0, num_read_per_barrier = 0;
    if (num_input_pages != 0) {
        // Round up num_input_pages so that it takes the max of both core groups.
        auto num_input_pages_pad32 = tt::round_up(num_input_pages, 32);
        num_sticks_per_core_read =
            tt::tt_metal::merge_num_sticks_to_read(num_input_pages_pad32, dfb_entry_size, max_read_size);
        num_read_per_barrier = num_input_pages_pad32 / num_sticks_per_core_read;
    }
    Group<DataflowBufferSpec> dataflow_buffers;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = IN_DFB,
        .entry_size = dfb_entry_size,
        .num_entries = num_read_per_barrier * 2,
        .data_format_metadata = data_format,
    });

    KernelSpec writer_kernel{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/slice_write/device/kernels/dataflow/"
            "slice_write_writer_interleaved_strided_metal2.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .compile_time_args =
            {{"alignment_offset", page_alignment_offset},
             {"page_begins_offset", begins_bytes},
             {"element_size", output.element_size()}},
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"output_stick_size",
                     "input_stick_size",
                     "stick_size_offset",
                     "num_dims",
                     "start_id",
                     "num_sticks_per_core",
                     "num_sticks_per_core_read",
                     "num_read_per_barrier"},
                .runtime_array_args = {{.name = "per_dim_args", .size = slice_write_rm_per_dim_args_size(input)}},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    if (stride[-1] != 1) {
        writer_kernel.compiler_options.defines["LAST_DIM_STRIDED"] = "1";
        uint32_t output_row_size_bytes = output.padded_shape()[-1] * output.element_size();
        dfb_entry_size = tt::round_up(output_row_size_bytes, alignment);
        // "out" holds the output pages for last dim striding: the writer reads them back, fills in the strided
        // input, and writes them out again, so it is both ends of the buffer.
        // input/output data_formats should be the same
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = OUT_DFB,
            .entry_size = dfb_entry_size,
            .num_entries = num_read_per_barrier * 2,
            .data_format_metadata = data_format,
        });
        writer_kernel.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = OUT_DFB,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
        writer_kernel.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = OUT_DFB,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
    }

    Group<KernelSpec> kernels;
    kernels.push_back(std::move(reader_kernel));
    kernels.push_back(std::move(writer_kernel));

    ProgramSpec spec{
        .name = "slice_write_rm_interleaved",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units = {WorkUnitSpec{
            .name = "slice_write_rm_interleaved",
            .kernels = {READER, WRITER},
            .target_nodes = total_cores,
        }},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = make_slice_write_rm_run_args(input, output, output_tensor_start, stride)};
}

ProgramRunArgs SliceWriteRMInterleavedProgramFactory::override_runtime_arguments(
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

    return make_slice_write_rm_run_args(input, output, operation_attributes.slice_start, operation_attributes.step);
}

}  // namespace ttnn::experimental::prim
