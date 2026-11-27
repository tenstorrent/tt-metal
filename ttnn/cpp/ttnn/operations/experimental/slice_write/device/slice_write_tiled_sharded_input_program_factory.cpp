// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "slice_write_tiled_sharded_input_program_factory.hpp"

#include <cstdint>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

#include "slice_write_device_operation_types.hpp"
#include "tt-metalium/utils/math.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_device_operation.hpp"
#include "ttnn/operations/experimental/padded_slice/device/padded_slice_utils.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;
using namespace ttnn::operations::experimental::detail;

namespace ttnn::experimental::prim {

namespace {
// Writer slots: 1-9 are named fields, then the per-dim block (3 * num_dims words), then padding_width_ntiles,
// then with clip valid_w_tiles and valid_h.
constexpr uint32_t kSliceWriteTiledShardedWriterPerDimArgsIdx = 10;

SliceWriteRuntimeArgs get_slice_write_runtime_args_tiled_sharded_input(
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    const ttnn::Shape& output_tensor_start,
    const ttnn::Shape& output_tensor_end,
    const std::vector<CoreCoord>& cores,
    bool clip = false) {
    auto* output_buffer = output_tensor.buffer();
    auto input_shape = input_tensor.padded_shape();
    auto actual_input_shape = input_tensor.logical_shape();
    for (uint32_t i = 0; i < actual_input_shape.rank(); i++) {
        actual_input_shape[i] = output_tensor_end[i] - output_tensor_start[i];
    }
    auto output_shape = output_tensor.padded_shape();
    log_debug(tt::LogOp, "Slice Write Output Shape: {}", output_shape);

    tt::DataFormat input_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    uint32_t input_single_tile_size = tt::tile_size(input_data_format);

    auto shard_spec = input_tensor.shard_spec().value();
    auto input_cores = shard_spec.grid;

    bool rm_orientation = shard_spec.orientation == ShardOrientation::ROW_MAJOR;
    bool is_block_sharded = input_tensor.memory_config().memory_layout() == TensorMemoryLayout::BLOCK_SHARDED;
    bool is_width_sharded = input_tensor.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;

    uint32_t num_cores_channels = get_num_cores_channels_from_sharded_tensor(input_tensor);

    std::uint32_t num_dims = static_cast<std::uint32_t>(actual_input_shape.rank());
    std::vector<uint32_t> num_output_tiles_per_dim(num_dims);
    std::vector<uint32_t> num_input_tiles_per_dim(num_dims);

    std::vector<uint32_t> accumulated_total_tiles_per_dim(num_dims);
    std::vector<uint32_t> accumulated_input_total_tiles_per_dim(num_dims);
    std::vector<uint32_t> id_per_dim(num_dims);
    std::vector<uint32_t> size_till_end(num_dims);

    num_input_tiles_per_dim[0] = tt::div_up(actual_input_shape[-1], (TILE_WIDTH * num_cores_channels));
    num_input_tiles_per_dim[1] = tt::div_up(actual_input_shape[-2], TILE_HEIGHT);

    num_output_tiles_per_dim[0] = tt::div_up(output_shape[-1], TILE_WIDTH) - num_input_tiles_per_dim[0];
    num_output_tiles_per_dim[1] = tt::div_up(output_shape[-2], TILE_HEIGHT) - num_input_tiles_per_dim[1];
    num_output_tiles_per_dim[1] *= tt::div_up(output_shape[-1], TILE_WIDTH);

    uint32_t num_tiles_per_channel = num_input_tiles_per_dim[0];

    log_debug(
        tt::LogOp,
        "Output Start : {}, Output End : {}, Actual Input Shape : {}, \n Input Shape : {}, Output Shape : {}",
        output_tensor_start,
        output_tensor_end,
        actual_input_shape,
        input_shape,
        output_shape);

    accumulated_total_tiles_per_dim[0] = tt::div_up(output_shape[-1], TILE_WIDTH);
    accumulated_total_tiles_per_dim[1] = tt::div_up(output_shape[-2], TILE_HEIGHT) * accumulated_total_tiles_per_dim[0];

    uint32_t output_channel_tiles = accumulated_total_tiles_per_dim[0];
    accumulated_input_total_tiles_per_dim[0] = num_input_tiles_per_dim[0];
    accumulated_input_total_tiles_per_dim[1] = num_input_tiles_per_dim[1] * accumulated_input_total_tiles_per_dim[0];
    for (int32_t i = 2; i < num_dims; i++) {
        uint32_t num_unpadded_dim = actual_input_shape[-(i + 1)];
        uint32_t num_total_dim = output_shape[-(i + 1)];
        uint32_t num_padded_dim = (num_total_dim - num_unpadded_dim) * accumulated_total_tiles_per_dim[i - 1];
        num_input_tiles_per_dim[i] = num_unpadded_dim;
        num_output_tiles_per_dim[i] = num_padded_dim;
        accumulated_total_tiles_per_dim[i] = num_total_dim * accumulated_total_tiles_per_dim[i - 1];
        accumulated_input_total_tiles_per_dim[i] = num_unpadded_dim * accumulated_input_total_tiles_per_dim[i - 1];
    }

    log_debug(
        tt::LogOp,
        "Slice Write Input Tiles {}, Output Tiles {}, Acc Output Tiles {}, Acc Input Tiles {}",
        num_input_tiles_per_dim,
        num_output_tiles_per_dim,
        accumulated_total_tiles_per_dim,
        accumulated_input_total_tiles_per_dim);

    using namespace tt::tt_metal::experimental;
    TT_FATAL(
        output_tensor_start[-1] == 0,
        "slice_write expects output start for the last dimension to be 0. Got {}",
        output_tensor_start[-1]);

    log_debug(tt::LogOp, "Output Buffer address: {}", output_buffer->address());
    // RTA 9 is the writer's per-page byte offset; this factory folds its width offset into start_id instead.
    std::vector<uint32_t> common_writer_kernel_args = {
        0u, input_single_tile_size, input_single_tile_size, input_single_tile_size, num_dims, 0, 0, 0, 0, 0u};

    common_writer_kernel_args.insert(
        common_writer_kernel_args.end(), num_input_tiles_per_dim.begin(), num_input_tiles_per_dim.end());
    common_writer_kernel_args.insert(
        common_writer_kernel_args.end(), num_output_tiles_per_dim.begin(), num_output_tiles_per_dim.end());

    auto num_cores_total = cores.size();

    TT_FATAL(
        shard_spec.shape[0] % TILE_HEIGHT == 0,
        "Shard Height {} should be a multiple of tile height",
        shard_spec.shape[0]);
    const auto num_tiles_nhw_per_core = shard_spec.shape[0] / TILE_HEIGHT;

    SliceWriteRuntimeArgs ret_val(num_cores_total);

    uint32_t start_offset = ttnn::operations::data_movement::get_tiled_start_offset(output_tensor, output_tensor_start);
    // With clip, the writer args count the slice's tile columns and rows inside
    // the output, and the writer skips the others.
    const auto inside = [](uint32_t start, uint32_t extent, uint32_t size) -> uint32_t {
        return start < size ? std::min(extent, size - start) : 0;
    };
    const uint32_t valid_w_tiles = inside(
        output_tensor_start[-2] / TILE_HEIGHT, num_input_tiles_per_dim[1], tt::div_up(output_shape[-2], TILE_HEIGHT));
    const uint32_t valid_h = inside(output_tensor_start[-3], actual_input_shape[-3], output_shape[-3]);
    uint32_t core_index = 0;
    for (const auto& core : cores) {
        uint32_t core_w_index = 0;
        uint32_t core_h_index = core_index;
        if (is_block_sharded) {
            core_w_index = rm_orientation ? core.x : core.y;
            core_h_index = rm_orientation ? core.y : core.x;
        } else if (is_width_sharded) {
            core_h_index = 0;
            core_w_index = core_index;
        }

        const uint32_t num_sticks_read = core_h_index * num_tiles_nhw_per_core;
        const uint32_t width_offset = core_w_index * num_tiles_per_channel;

        const uint32_t channels_tiles_this_core = std::min(output_channel_tiles - width_offset, num_tiles_per_channel);
        id_per_dim[0] = 0;
        uint32_t unpadded_written = num_sticks_read;
        uint32_t start_id = id_per_dim[0] + start_offset + width_offset;
        int max_num_tiles_this_core = 0;

        for (uint32_t j = 1; j < num_dims; j++) {
            id_per_dim[j] = unpadded_written % num_input_tiles_per_dim[j];
            if (j == num_dims - 1 && unpadded_written == num_input_tiles_per_dim[j]) {
                // Handle edge case where last dimension is completely written
                id_per_dim[j] = num_input_tiles_per_dim[j];
            }
            unpadded_written = unpadded_written / num_input_tiles_per_dim[j];
            start_id += id_per_dim[j] * accumulated_total_tiles_per_dim[j - 1];
            size_till_end[j] = num_input_tiles_per_dim[j] - id_per_dim[j] - ((j == 1) ? 0 : 1);
            max_num_tiles_this_core += size_till_end[j] * accumulated_input_total_tiles_per_dim[j - 1];
        }
        WriterKernelArgs writer_kernel_args = common_writer_kernel_args;

        uint32_t num_tiles_this_core = std::min<uint32_t>(
            num_tiles_nhw_per_core * num_tiles_per_channel, std::max<int>(max_num_tiles_this_core, 0));

        log_trace(
            tt::LogOp,
            "Start ID: {}, Start ID per dim : {} , Size till end : {}, Channel Tiles : {}, Max Tiles: {}, Num Tiles: "
            "{} for Core: {}",
            start_id,
            id_per_dim,
            size_till_end,
            channels_tiles_this_core,
            max_num_tiles_this_core,
            num_tiles_this_core,
            core);
        uint32_t addr_offset = 5;  // output buffer addr, output_row_size_bytes, input_row_size_bytes, num_dims
        writer_kernel_args[addr_offset++] = start_id;
        writer_kernel_args[addr_offset++] = num_tiles_this_core;
        writer_kernel_args[addr_offset++] = num_tiles_this_core;
        writer_kernel_args[addr_offset] = 1;
        writer_kernel_args.insert(writer_kernel_args.end(), id_per_dim.begin(), id_per_dim.end());
        writer_kernel_args.push_back(num_tiles_per_channel - channels_tiles_this_core);
        if (clip) {
            writer_kernel_args.push_back(valid_w_tiles);
            writer_kernel_args.push_back(valid_h);
        }

        ReaderKernelArgs reader_kernel_args = {num_tiles_this_core};
        ret_val[core_index] = {reader_kernel_args, writer_kernel_args};
        core_index++;
    }

    return ret_val;
}

const TensorParamName TILED_INPUT{"input"};
const TensorParamName TILED_OUTPUT{"output"};
const KernelSpecName TILED_READER{"reader"};
const KernelSpecName TILED_WRITER{"writer"};

// The per-core args and the tensors, for a new program and, with clip, for a
// hit at another start or output size.
ProgramRunArgs slice_write_tiled_sharded_input_run_args(
    const SliceWriteParams& operation_attributes, const Tensor& input, const Tensor& output, bool clip) {
    const auto shard_spec = input.shard_spec().value();
    const auto iter_cores =
        corerange_to_cores(shard_spec.grid, std::nullopt, shard_spec.orientation == ShardOrientation::ROW_MAJOR);
    const uint32_t num_dims = static_cast<uint32_t>(input.logical_shape().rank());
    const auto all_runtime_args = get_slice_write_runtime_args_tiled_sharded_input(
        input, output, operation_attributes.slice_start, operation_attributes.slice_end, iter_cores, clip);

    KernelRunArgs reader_run_args{.kernel = TILED_READER};
    KernelRunArgs writer_run_args{.kernel = TILED_WRITER};
    uint32_t i = 0;
    for (const auto& core : iter_cores) {
        const auto& r = all_runtime_args[i].first;
        const auto& w = all_runtime_args[i].second;
        const auto per_dim_end = w.begin() + kSliceWriteTiledShardedWriterPerDimArgsIdx + 3 * num_dims;
        AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"num_tiles_per_core", r[0]}});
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
             {"num_read_per_barrier", w[8]},
             {"dst_page_offset", w[9]},
             {"padding_width_ntiles", *per_dim_end}});
        if (clip) {
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"valid_w_tiles", *(per_dim_end + 1)}, {"valid_h", *(per_dim_end + 2)}});
        }
        writer_run_args.runtime_array_arg_values["per_dim_args"][core] =
            std::vector<uint32_t>(w.begin() + kSliceWriteTiledShardedWriterPerDimArgsIdx, per_dim_end);
        i++;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {{TILED_INPUT, input.mesh_tensor()}, {TILED_OUTPUT, output.mesh_tensor()}};
    return run_args;
}

// With clip, the writer skips the slice's tiles past the output's rows and tile
// columns (CLIP_SLICE), and the output's shape is left to the run args.
ttnn::device_operation::ProgramArtifacts slice_write_tiled_sharded_input_artifacts(
    const SliceWriteParams& operation_attributes,
    const SliceWriteInputs& tensor_args,
    Tensor& tensor_return_value,
    bool clip) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_return_value;
    const auto& output_tensor_start = operation_attributes.slice_start;
    const auto& output_tensor_end = operation_attributes.slice_end;

    const auto& input_padded_shape = input.padded_shape();

    auto input_shape = input.logical_shape();
    auto output_shape = output.logical_shape();
    auto actual_input_shape = input_shape;
    for (int index = 0; index < input_shape.rank(); index++) {
        actual_input_shape[index] = output_tensor_end[index] - output_tensor_start[index];
    }

    tt::DataFormat input_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    uint32_t input_single_tile_size = tt::tile_size(input_data_format);
    tt::DataFormat output_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());

    log_debug(tt::LogOp, "Slice Write Input Shape : {} ,Actual Input Shape: {}", input_shape, input_shape);
    TT_FATAL(input.dtype() == output.dtype(), "Input & output should have the same dtype");
    TT_FATAL(output_tensor_start[-1] == 0, "Slice write expects output start for the last dimension to be 0");
    TT_FATAL(
        output_tensor_start[-2] % TILE_HEIGHT == 0,
        "Slice write expects output start for the second last dimension to be a multiple of tile height");

    TT_FATAL(
        input_padded_shape[-2] % TILE_HEIGHT == 0,
        "Slice write expects input shape for the second last dimension to be a multiple of tile height");

    TT_FATAL(
        input.layout() == Layout::TILE,
        "Slice write expects input tensor to be in TILE layout, got {}",
        input.layout());
    TT_FATAL(
        output.layout() == Layout::TILE,
        "Slice write expects output tensor to be in TILE layout, got {}",
        output.layout());

    TT_FATAL(input.shard_spec().has_value(), "Input tensor should be sharded");

    auto shard_spec = input.shard_spec().value();
    auto input_cores = shard_spec.grid;

    log_debug(tt::LogOp, "Input cores = {}", input_cores);
    log_debug(tt::LogOp, "Input shard spec = {}", shard_spec);

    TT_FATAL(
        shard_spec.shape[0] % TILE_HEIGHT == 0,
        "Slice write needs tiled inputs, where the shard height {} is a multiple of tile height {}",
        shard_spec.shape[0],
        TILE_HEIGHT);

    tt::tt_metal::Buffer* dst_buffer = output.buffer();
    TT_FATAL(dst_buffer != nullptr, "Output buffer should be allocated on device!");
    auto* input_buffer = input.buffer();
    TT_FATAL(input_buffer != nullptr, "Input buffer should be allocated on device");

    uint32_t num_tiles_height_per_core = shard_spec.shape[0] / TILE_HEIGHT;
    uint32_t num_tiles_channel_per_core = shard_spec.shape[1] / TILE_HEIGHT;

    uint32_t num_cores_channels = get_num_cores_channels_from_sharded_tensor(input);

    TT_FATAL(
        input_data_format == output_data_format,
        "Input & output should have the same data format, {} , {}",
        input_data_format,
        output_data_format);

    const DFBSpecName IN_DFB{"in"};

    // The input shard's own L1 buffer backs the DFB (borrowed memory), so the tiles are already resident: the
    // reader only marks them ready and the writer drains them to the output.
    Group<DataflowBufferSpec> dataflow_buffers;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = IN_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_tiles_height_per_core * num_tiles_channel_per_core,
        .data_format_metadata = input_data_format,
        .borrowed_from = TILED_INPUT,
    });

    const uint32_t num_dims = static_cast<uint32_t>(input_shape.rank());
    KernelSpec reader_kernel{
        .unique_id = TILED_READER,
        .source = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_sharded_metal2.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles_per_core"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_kernel{
        .unique_id = TILED_WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/slice_write/device/kernels/dataflow/"
            "slice_write_writer_interleaved.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB,
            .accessor_name = "out0",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = TILED_OUTPUT, .accessor_name = "dst"}},
        .compile_time_args = {{"page_offset", 0u}},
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
                     "num_read_per_barrier",
                     "dst_page_offset",
                     "padding_width_ntiles"},
                .runtime_array_args = {{.name = "per_dim_args", .size = 3 * num_dims}},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    if (num_tiles_channel_per_core * TILE_WIDTH * num_cores_channels > output_shape[-1]) {
        writer_kernel.compiler_options.defines["UNPAD_INPUT_WIDTH"] = "1";
    }
    if (clip) {
        writer_kernel.compiler_options.defines["CLIP_SLICE"] = "1";
        writer_kernel.runtime_arg_schema.runtime_arg_names.push_back("valid_w_tiles");
        writer_kernel.runtime_arg_schema.runtime_arg_names.push_back("valid_h");
    }

    Group<KernelSpec> kernels;
    kernels.push_back(std::move(reader_kernel));
    kernels.push_back(std::move(writer_kernel));

    ProgramSpec spec{
        .name = "slice_write_tiled_sharded_input",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = TILED_INPUT, .spec = input.tensor_spec()},
                TensorParameter{
                    .unique_id = TILED_OUTPUT,
                    .spec = output.tensor_spec(),
                    .relaxations = {.dynamic_tensor_shape = clip}},
            },
        .work_units = {WorkUnitSpec{
            .name = "slice_write_tiled_sharded_input",
            .kernels = {TILED_READER, TILED_WRITER},
            .target_nodes = input_cores,
        }},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = slice_write_tiled_sharded_input_run_args(operation_attributes, input, output, clip)};
}
}  // namespace

ttnn::device_operation::ProgramArtifacts SliceWriteTiledShardedInputProgramFactory::create_program_artifacts(
    const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value) {
    return slice_write_tiled_sharded_input_artifacts(operation_attributes, tensor_args, tensor_return_value, false);
}

ttnn::device_operation::ProgramArtifacts
SliceWriteTiledShardedInputRuntimeShapesProgramFactory::create_program_artifacts(
    const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value) {
    return slice_write_tiled_sharded_input_artifacts(operation_attributes, tensor_args, tensor_return_value, true);
}

ProgramRunArgs SliceWriteTiledShardedInputRuntimeShapesProgramFactory::override_runtime_arguments(
    const SliceWriteParams& operation_attributes,
    const SliceWriteInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    return slice_write_tiled_sharded_input_run_args(operation_attributes, tensor_args.input, tensor_return_value, true);
}

}  // namespace ttnn::experimental::prim
