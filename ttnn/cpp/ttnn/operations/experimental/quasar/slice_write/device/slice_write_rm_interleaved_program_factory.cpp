// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "slice_write_rm_interleaved_program_factory.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "slice_write_device_operation_types.hpp"
#include "tt-metalium/utils/math.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_device_operation.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim::qsr {

namespace {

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
    uint32_t num_read_per_barrier) {
    const auto* input_buffer = &input_tensor.mesh_buffer();
    const auto* output_buffer = &output_tensor.mesh_buffer();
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
    const auto props = tt::tt_metal::experimental::get_device_properties(*input_tensor.device());
    auto src_buffer_alignment = input_tensor.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM
                                    ? props.dram_alignment()
                                    : props.node_local_mem_alignment();
    uint32_t page_alignment_offset = (output_tensor_start[-1] * input_tensor.element_size()) % src_buffer_alignment;
    uint32_t input_row_size_bytes_offset =
        tt::round_up(input_row_size_bytes + page_alignment_offset, src_buffer_alignment);

    std::vector<uint32_t> common_writer_kernel_args = {
        output_buffer->address(),
        output_row_size_bytes,
        input_row_size_bytes,
        input_row_size_bytes_offset,
        num_dims,
        0,
        0,
        0,
        0};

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

        // Every core reads in batches of the program-wide num_read_per_barrier, the size the input dataflow
        // buffer and the row scratchpad are built for. (The shared op works out a per-core batch size here, which
        // can be larger than the buffer.)
        const uint32_t num_sticks_per_core_read =
            num_read_per_barrier == 0 ? 0 : tt::div_up(num_sticks_per_core, num_read_per_barrier);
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
            input_buffer->address(),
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

namespace {
const TensorParamName SWI_IN{"slice_write_in"};
const TensorParamName SWI_OUT{"slice_write_out"};
const DFBSpecName SWI_IN_DFB{"slice_write_in_dfb"};
const ScratchpadSpecName SWI_ROWS{"slice_write_rows"};
const KernelSpecName SWI_READER{"slice_write_reader"};
const KernelSpecName SWI_WRITER{"slice_write_writer"};
// The writer's per-core argument vector ends with four num_dims-long blocks, which become these runtime
// array args, in order.
constexpr uint32_t kSwiWriterArraysBase = 9;
const std::array<std::string, 4> kSwiWriterArrayNames = {
    "num_unpadded_sticks", "num_padded_sticks", "id_per_dim", "rev_stride"};
}  // namespace

ttnn::device_operation::ProgramArtifacts SliceWriteRMInterleavedProgramFactory::create_program_artifacts(
    const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_return_value;
    const auto& output_tensor_start = operation_attributes.slice_start;
    const auto& stride = operation_attributes.step;

    tt::tt_metal::distributed::MeshDevice* device = input.device();
    const auto& input_padded_shape = input.padded_shape();

    uint32_t num_unpadded_sticks = input.physical_volume() / input.padded_shape()[-1];

    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;

    CoreRange total_cores({0, 0}, {num_cores_x - 1, num_cores_y - 1});
    uint32_t num_cores_total = num_cores_x * num_cores_y;
    auto [num_cores, all_cores, core_group_1, core_group_2, num_sticks_per_core_group_1, num_sticks_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_unpadded_sticks);

    tt::DataFormat data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());

    uint32_t input_row_size_bytes = input_padded_shape[-1] * input.element_size();
    const uint32_t output_row_size_bytes = output.padded_shape()[-1] * output.element_size();

    const uint32_t max_read_size = 4096;

    const auto props = tt::tt_metal::experimental::get_device_properties(*input.device());
    auto src_buffer_alignment = input.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM
                                    ? props.dram_alignment()
                                    : props.node_local_mem_alignment();
    auto dst_buffer_alignment = output.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM
                                    ? props.dram_alignment()
                                    : props.node_local_mem_alignment();
    auto alignment = std::max(src_buffer_alignment, dst_buffer_alignment);

    // If begins is not aligned, the DFB entries are padded so each stick can be shifted to the destination's
    // alignment after it is read.
    uint32_t begins_bytes = output_tensor_start[-1] * input.element_size();
    uint32_t page_alignment_offset = begins_bytes % src_buffer_alignment;

    uint32_t dfb_entry_size = tt::round_up(input_row_size_bytes + page_alignment_offset, alignment);

    uint32_t num_input_pages = std::max(num_sticks_per_core_group_1, num_sticks_per_core_group_2);
    uint32_t num_read_per_barrier = 0;
    if (num_input_pages != 0) {
        // Round up num_input_pages so that it takes the max of both core groups.
        auto num_input_pages_pad32 = tt::round_up(num_input_pages, 32);
        const uint32_t num_sticks_per_core_read =
            tt::tt_metal::merge_num_sticks_to_read(num_input_pages_pad32, dfb_entry_size, max_read_size);
        num_read_per_barrier = num_input_pages_pad32 / num_sticks_per_core_read;
    }

    const bool last_dim_strided = stride[-1] != 1;
    const uint32_t num_dims = static_cast<uint32_t>(input_padded_shape.rank());
    const uint32_t row_scratch_stride = tt::round_up(output_row_size_bytes, alignment);

    // ---- ProgramSpec ----
    ProgramSpec spec;
    spec.name = "slice_write_rm_interleaved";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = SWI_IN, .spec = input.tensor_spec()},
        TensorParameter{.unique_id = SWI_OUT, .spec = output.tensor_spec()},
    };

    // Input sticks: reader produces, writer drains (double-buffered worth of one barrier's reads).
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SWI_IN_DFB,
        .entry_size = dfb_entry_size,
        .num_entries = std::max(num_read_per_barrier * 2, 1u),
        .data_format_metadata = data_format,
    });

    // Output rows read back for a strided last dim. The writer both fills and drains them, so they live in a
    // scratchpad rather than a dataflow buffer. Declared unconditionally because the kernel names
    // `scratch::rows` in both `if constexpr` branches; tiny when the last dim isn't strided.
    spec.scratchpads.push_back(ScratchpadSpec{
        .unique_id = SWI_ROWS,
        .size_per_node = last_dim_strided ? std::max(num_read_per_barrier, 1u) * row_scratch_stride
                                          : static_cast<uint32_t>(alignment)});

    KernelSpec reader{
        .unique_id = SWI_READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/slice_write/device/kernels/dataflow/"
            "slice_write_reader_interleaved.cpp"};
    reader.tensor_bindings = {TensorBinding{.tensor_parameter_name = SWI_IN, .accessor_name = "src"}};
    reader.dfb_bindings = {
        DFBBinding{.dfb_spec_name = SWI_IN_DFB, .accessor_name = "in0", .endpoint_type = DFBEndpointType::PRODUCER}};
    reader.compile_time_args = {{"page_offset", page_alignment_offset}};
    reader.runtime_arg_schema = {
        .runtime_arg_names = {
            "stick_size",
            "stick_size_offset",
            "num_sticks_per_core",
            "num_sticks_per_core_read",
            "num_read_per_barrier",
            "start_id"}};
    // Implicit sync stays off: the reader moves one stick (sub-tile) per NoC read, which stalls implicit
    // credit accounting on Quasar (see create_reader_datamovement_config).
    reader.hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true);

    KernelSpec writer{
        .unique_id = SWI_WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/slice_write/device/kernels/dataflow/"
            "slice_write_writer_interleaved_strided.cpp"};
    writer.tensor_bindings = {TensorBinding{.tensor_parameter_name = SWI_OUT, .accessor_name = "dst"}};
    writer.dfb_bindings = {
        DFBBinding{.dfb_spec_name = SWI_IN_DFB, .accessor_name = "in0", .endpoint_type = DFBEndpointType::CONSUMER}};
    writer.scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = SWI_ROWS, .accessor_name = "rows"}};
    writer.compile_time_args = {
        {"alignment_offset", page_alignment_offset},
        {"page_begins_offset", begins_bytes},
        {"element_size", static_cast<uint32_t>(output.element_size())},
        {"last_dim_strided", last_dim_strided ? 1u : 0u},
        {"row_scratch_stride", row_scratch_stride}};
    writer.runtime_arg_schema = {
        .runtime_arg_names =
            {"output_stick_size",
             "input_stick_size",
             "stick_size_offset",
             "num_dims",
             "start_id",
             "num_sticks_per_core",
             "num_sticks_per_core_read",
             "num_read_per_barrier"},
        .runtime_array_args = {
            {.name = kSwiWriterArrayNames[0], .size = num_dims},
            {.name = kSwiWriterArrayNames[1], .size = num_dims},
            {.name = kSwiWriterArrayNames[2], .size = num_dims},
            {.name = kSwiWriterArrayNames[3], .size = num_dims}}};
    // Implicit sync stays off for the same reason as the reader: the writer moves sticks, not tiles.
    writer.hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true);

    spec.kernels = {reader, writer};
    spec.work_units = {
        WorkUnitSpec{.name = "main", .kernels = {SWI_READER, SWI_WRITER}, .target_nodes = CoreRangeSet(total_cores)}};

    // ---- Per-core runtime args ----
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
        num_read_per_barrier);

    ProgramRunArgs run_args;
    KernelRunArgs reader_run{.kernel = SWI_READER};
    KernelRunArgs writer_run{.kernel = SWI_WRITER};
    for (uint32_t i = 0; i < num_cores_total; i++) {
        CoreCoord core = {i / num_cores_y, i % num_cores_y};
        // Reader vector: {src_addr, stick_size, stick_size_offset, num_sticks, num_sticks_read, num_per_barrier,
        //   start_id, 0}.
        const auto& r = all_runtime_args[i].first;
        // Writer vector: {dst_addr, output_stick_size, input_stick_size, stick_size_offset, num_dims, start_id,
        //   num_sticks, num_sticks_read, num_per_barrier, <4 * num_dims per-dim values>}.
        const auto& w = all_runtime_args[i].second;
        AddRuntimeArgsForNode(
            reader_run.runtime_arg_values,
            core,
            {{"stick_size", r[1]},
             {"stick_size_offset", r[2]},
             {"num_sticks_per_core", r[3]},
             {"num_sticks_per_core_read", r[4]},
             {"num_read_per_barrier", r[5]},
             {"start_id", r[6]}});
        AddRuntimeArgsForNode(
            writer_run.runtime_arg_values,
            core,
            {{"output_stick_size", w[1]},
             {"input_stick_size", w[2]},
             {"stick_size_offset", w[3]},
             {"num_dims", w[4]},
             {"start_id", w[5]},
             {"num_sticks_per_core", w[6]},
             {"num_sticks_per_core_read", w[7]},
             {"num_read_per_barrier", w[8]}});
        for (uint32_t k = 0; k < kSwiWriterArrayNames.size(); ++k) {
            const auto first = w.begin() + kSwiWriterArraysBase + (k * num_dims);
            writer_run.runtime_array_arg_values[kSwiWriterArrayNames[k]][core] =
                std::vector<uint32_t>(first, first + num_dims);
        }
    }
    run_args.kernel_run_args.push_back(reader_run);
    run_args.kernel_run_args.push_back(writer_run);
    run_args.tensor_args.emplace(SWI_IN, TensorArgument{input.mesh_tensor()});
    run_args.tensor_args.emplace(SWI_OUT, TensorArgument{output.mesh_tensor()});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim::qsr
