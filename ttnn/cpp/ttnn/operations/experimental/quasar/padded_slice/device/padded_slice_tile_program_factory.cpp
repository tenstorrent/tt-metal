// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "padded_slice_tile_program_factory.hpp"
#include "padded_slice_utils.hpp"

#include "hostdevcommon/kernel_structs.h"
#include "optional"
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tt-metalium/utils/math.hpp"
#include "ttnn/common/constants.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_device_operation.hpp"
#include "ttnn/operations/math.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <ranges>
#include <string>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include <vector>

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim::qsr {

// Depth of the input and untilized DFBs, in rows of tiles.
const uint32_t dfb_depth_rows = 4;

static std::vector<std::tuple<std::vector<uint32_t>, std::vector<uint32_t>, std::vector<uint32_t>>>
get_padded_slice_runtime_args_tile_sharded_output(
    const Tensor& input_tensor,
    Tensor& output_tensor,
    const ttnn::Shape& output_tensor_start,
    const ttnn::Shape& actual_output_shape,
    const std::vector<CoreCoord>& cores,
    uint32_t max_num_tiles_per_row,
    bool is_non_aligned) {
    auto input_padded_shape = input_tensor.padded_shape();
    auto input_shape = input_tensor.logical_shape();
    auto output_shard_spec = output_tensor.shard_spec().value();
    auto output_shard_shape = output_shard_spec.shape;

    auto num_cores_total = cores.size();

    bool rm_orientation = output_shard_spec.orientation == ShardOrientation::ROW_MAJOR;
    bool is_block_sharded = output_tensor.memory_config().memory_layout() == TensorMemoryLayout::BLOCK_SHARDED;
    bool is_width_sharded = output_tensor.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;

    uint32_t num_cores_channels =
        ttnn::operations::experimental::quasar::detail::get_num_cores_channels_from_sharded_tensor(output_tensor);
    const uint32_t input_num_tiles_per_channel = tt::div_up(input_padded_shape[3], tt::constants::TILE_WIDTH);

    uint32_t num_tiles_per_channel = tt::div_up(input_num_tiles_per_channel, num_cores_channels);
    TT_FATAL(
        num_tiles_per_channel == tt::div_up(output_shard_shape[1], tt::constants::TILE_WIDTH),
        "Number of tiles per channel {} should be equal to number of output shard width in tiles {}",
        num_tiles_per_channel,
        tt::div_up(output_shard_shape[1], tt::constants::TILE_WIDTH));

    [[maybe_unused]] uint32_t output_row_size_bytes = output_shard_shape[1] * output_tensor.element_size();
    uint32_t output_row_size_elems = output_shard_shape[1];

    uint32_t input_channels_num_elems = input_padded_shape[3];

    std::uint32_t num_dims = static_cast<std::uint32_t>(input_shape.rank());

    std::vector<uint32_t> num_output_tiles_per_dim(num_dims);
    std::vector<uint32_t> num_input_tiles_per_dim(num_dims);
    std::vector<uint32_t> num_output_sticks_per_dim(num_dims);
    std::vector<uint32_t> num_input_sticks_per_dim(num_dims);

    std::vector<uint32_t> accumulated_total_tiles_per_dim(num_dims);
    std::vector<uint32_t> accumulated_total_sticks_per_dim(num_dims);

    num_output_tiles_per_dim[0] = num_tiles_per_channel;
    num_output_tiles_per_dim[1] = (tt::round_up(output_tensor_start[-2] + actual_output_shape[-2], TILE_HEIGHT) -
                                   tt::round_down(output_tensor_start[-2], TILE_HEIGHT)) /
                                  TILE_HEIGHT;

    log_debug(tt::LogOp, "Output Start : {}, Output Shape : {}", output_tensor_start, actual_output_shape);

    accumulated_total_tiles_per_dim[0] = tt::div_up(actual_output_shape[-1], TILE_WIDTH);
    accumulated_total_tiles_per_dim[1] = tt::div_up(input_shape[-2], TILE_HEIGHT) * accumulated_total_tiles_per_dim[0];

    num_input_tiles_per_dim[0] = tt::div_up(input_padded_shape[-1], TILE_WIDTH) - num_output_tiles_per_dim[0];
    num_input_tiles_per_dim[1] =
        (tt::div_up(input_shape[-2], TILE_HEIGHT) - num_output_tiles_per_dim[1]) * accumulated_total_tiles_per_dim[0];

    num_output_sticks_per_dim[0] = 1;
    num_input_sticks_per_dim[0] = 0;
    accumulated_total_sticks_per_dim[0] = 1;

    for (int32_t i = 2; i < num_dims; i++) {
        uint32_t num_output_dim = actual_output_shape[-(i + 1)];
        uint32_t num_total_dim = input_shape[-(i + 1)];
        log_debug(tt::LogOp, "i = {}, num_output_dim: {}, num_total_dim: {}", i, num_output_dim, num_total_dim);
        uint32_t num_input_dim = (num_total_dim - num_output_dim) * accumulated_total_tiles_per_dim[i - 1];
        num_output_tiles_per_dim[i] = num_output_dim;
        num_input_tiles_per_dim[i] = num_input_dim;
        accumulated_total_tiles_per_dim[i] = num_total_dim * accumulated_total_tiles_per_dim[i - 1];
    }

    for (int32_t i = 1; i < num_dims; i++) {
        uint32_t num_output_dim = actual_output_shape[-(i + 1)];
        uint32_t num_total_dim = input_shape[-(i + 1)];
        uint32_t num_input_dim = (num_total_dim - num_output_dim) * accumulated_total_sticks_per_dim[i - 1];
        num_output_sticks_per_dim[i] = num_output_dim;
        num_input_sticks_per_dim[i] = num_input_dim;
        accumulated_total_sticks_per_dim[i] = num_total_dim * accumulated_total_sticks_per_dim[i - 1];
    }

    for (int i = 0; i < num_dims; i++) {
        log_debug(
            tt::LogOp,
            "i = {}, num_output_tiles_per_dim: {}, num_input_tiles_per_dim: {}, accumulated_total_tiles_per_dim: {}",
            i,
            num_output_tiles_per_dim[i],
            num_input_tiles_per_dim[i],
            accumulated_total_tiles_per_dim[i]);
    }

    for (int i = 0; i < num_dims; i++) {
        log_debug(
            tt::LogOp,
            "i = {}, num_output_sticks_per_dim: {}, num_input_sticks_per_dim: {}, accumulated_total_per_dim: {}",
            i,
            num_output_sticks_per_dim[i],
            num_input_sticks_per_dim[i],
            accumulated_total_sticks_per_dim[i]);
    }
    const auto num_tiles_per_full_row = num_output_tiles_per_dim[1] * max_num_tiles_per_row;

    uint32_t start_addr = input_tensor.mesh_buffer().address();
    std::vector<uint32_t> common_reader_kernel_args = {
        start_addr,  // read from nearest aligned address
        num_dims,
        0,  // input_start_id
        0,  // num_tiles_per_core
        max_num_tiles_per_row,
        0  // num_tiles_per_row_this_core
    };

    common_reader_kernel_args.insert(
        common_reader_kernel_args.end(), num_output_tiles_per_dim.begin(), num_output_tiles_per_dim.end());
    common_reader_kernel_args.insert(
        common_reader_kernel_args.end(), num_input_tiles_per_dim.begin(), num_input_tiles_per_dim.end());

    std::vector<std::tuple<std::vector<uint32_t>, std::vector<uint32_t>, std::vector<uint32_t>>> ret_val(
        num_cores_total);

    const auto num_sticks_per_core = output_shard_spec.shape[0];
    [[maybe_unused]] uint32_t start_offset =
        ttnn::operations::data_movement::get_tiled_start_offset(input_tensor, output_tensor_start);
    log_debug(tt::LogOp, "Start Offset: {}", start_offset);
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
        std::vector<uint32_t> reader_kernel_args = common_reader_kernel_args;

        const uint32_t num_sticks_written_start = core_h_index * num_sticks_per_core;
        const uint32_t num_sticks_written_end = (core_h_index + 1) * num_sticks_per_core;

        const uint32_t width_offset_elems = core_w_index * output_row_size_elems;
        int this_core_output_channels_end_elem = width_offset_elems + output_row_size_elems;

        uint32_t output_channels_padding_elems =
            std::max<int>(this_core_output_channels_end_elem - input_channels_num_elems, 0);

        const uint32_t width_offset_start_tile = width_offset_elems / TILE_WIDTH;
        const uint32_t width_offset_end_tile = std::min(
            tt::div_up(std::min(width_offset_elems + output_row_size_elems, input_channels_num_elems), TILE_WIDTH),
            input_num_tiles_per_channel);
        const uint32_t this_core_num_tiles_per_channel = width_offset_end_tile - width_offset_start_tile;
        const uint32_t misalignment_bytes = width_offset_elems % TILE_WIDTH * output_tensor.element_size();

        if (!is_non_aligned && output_channels_padding_elems == 0) {
            TT_FATAL(
                this_core_num_tiles_per_channel == max_num_tiles_per_row,
                "If padded_slice uses aligned reads, then all cores must read the same number of tiles per row. Core "
                "{} reads {} tiles, expected {}",
                core,
                this_core_num_tiles_per_channel,
                max_num_tiles_per_row);
        }
        reader_kernel_args[5] = this_core_num_tiles_per_channel;
        reader_kernel_args[6] = max_num_tiles_per_row;
        reader_kernel_args[10] = tt::div_up(input_padded_shape[-1], TILE_WIDTH) - max_num_tiles_per_row;

        std::vector<uint32_t> start_index_per_dim(num_dims);
        std::vector<uint32_t> end_index_per_dim(num_dims);

        uint32_t output_written_start = num_sticks_written_start / num_output_sticks_per_dim[0];
        uint32_t output_written_end = num_sticks_written_end / num_output_sticks_per_dim[0];

        for (uint32_t j = 0; j < num_dims; j++) {
            start_index_per_dim[j] =
                (j == num_dims - 1) ? output_written_start : output_written_start % num_output_sticks_per_dim[j];
            output_written_start = output_written_start / num_output_sticks_per_dim[j];

            end_index_per_dim[j] =
                (j == num_dims - 1) ? output_written_end : output_written_end % num_output_sticks_per_dim[j];
            output_written_end = output_written_end / num_output_sticks_per_dim[j];
        }

        // If this core's start location is beyond the output tensor's end, we need to clamp it to the end.
        if (start_index_per_dim[num_dims - 1] >= actual_output_shape[0]) {
            start_index_per_dim[num_dims - 1] = actual_output_shape[0];
            for (uint32_t j = 1; j < num_dims - 1; j++) {
                start_index_per_dim[j] = 0;
            }
        }

        // If this core's end location is beyond the output tensor's end, we need to clamp it to the end.
        if (end_index_per_dim[num_dims - 1] >= actual_output_shape[0]) {
            end_index_per_dim[num_dims - 1] = actual_output_shape[0];
            for (uint32_t j = 1; j < num_dims - 1; j++) {
                end_index_per_dim[j] = 0;
            }
        }
        std::vector<uint32_t> start_index_in_input_per_dim(num_dims);
        std::vector<uint32_t> end_index_in_input_per_dim(num_dims);

        for (uint32_t index = 0; index < num_dims; index++) {
            start_index_in_input_per_dim[index] =
                start_index_per_dim[num_dims - index - 1] + output_tensor_start[index];
            end_index_in_input_per_dim[index] = end_index_per_dim[num_dims - index - 1] + output_tensor_start[index];
        }
        std::ranges::reverse(end_index_per_dim);
        std::ranges::reverse(start_index_per_dim);
        uint32_t input_start_id = ttnn::operations::data_movement::get_tiled_start_offset(
            input_tensor, ttnn::Shape(start_index_in_input_per_dim));
        [[maybe_unused]] uint32_t input_end_id = ttnn::operations::data_movement::get_tiled_start_offset(
            input_tensor, ttnn::Shape(end_index_in_input_per_dim), true);
        ttnn::operations::data_movement::get_tiled_start_offset(actual_output_shape, ttnn::Shape(start_index_per_dim));
        ttnn::operations::data_movement::get_tiled_start_offset(
            actual_output_shape, ttnn::Shape(end_index_per_dim), true);

        int32_t num_full_rows = ((end_index_per_dim[0] - start_index_per_dim[0]) * actual_output_shape[1]) +
                                end_index_per_dim[1] - start_index_per_dim[1];

        if (start_index_per_dim[2] != 0) {
            num_full_rows--;
        }
        uint32_t num_tiles_this_core = num_full_rows * num_tiles_per_full_row;

        num_tiles_this_core += ((tt::round_up(end_index_in_input_per_dim[num_dims - 2], TILE_HEIGHT) -
                                 tt::round_down(output_tensor_start[num_dims - 2], TILE_HEIGHT)) /
                                TILE_HEIGHT) *
                               max_num_tiles_per_row;

        if (start_index_per_dim[2] != 0) {
            num_tiles_this_core += ((tt::round_up(output_tensor_start[-2] + actual_output_shape[-2], TILE_HEIGHT) -
                                     tt::round_down(start_index_in_input_per_dim[num_dims - 2], TILE_HEIGHT)) /
                                    TILE_HEIGHT) *
                                   max_num_tiles_per_row;
        }
        num_full_rows = std::max(num_full_rows, 0);
        log_trace(
            tt::LogOp,
            "For Core {}, Input Start ID {}, End ID {}, Output Start Coord: {}, End Coord : {}, Input Start Coord: {}, "
            "End Coord "
            ": {}, Num Full Rows "
            ": {}, Num Tiles : {}"
            " This Core Num Tiles Per Channel: {}",
            core,
            input_start_id,
            input_end_id,
            start_index_per_dim,
            end_index_per_dim,
            start_index_in_input_per_dim,
            end_index_in_input_per_dim,
            num_full_rows,
            num_tiles_this_core,
            this_core_num_tiles_per_channel);

        uint32_t addr_offset = 2;
        reader_kernel_args[addr_offset++] = input_start_id + width_offset_start_tile;
        reader_kernel_args[addr_offset++] = num_tiles_this_core;
        auto reversed_start_index = start_index_per_dim;
        std::ranges::reverse(reversed_start_index);
        auto reversed_tile_start_index = reversed_start_index;
        reversed_tile_start_index[0] /= TILE_WIDTH;
        reversed_tile_start_index[1] =
            tt::round_down(reversed_tile_start_index[1] + output_tensor_start[2], TILE_HEIGHT) -
            tt::round_down(output_tensor_start[-2], TILE_HEIGHT);
        reversed_tile_start_index[1] /= TILE_HEIGHT;
        std::vector<uint32_t> reversed_output_start_in_input(num_dims);
        std::vector<uint32_t> reversed_output_end(num_dims);

        for (uint32_t index = 0; index < num_dims; index++) {
            reversed_output_start_in_input[index] = output_tensor_start[num_dims - index - 1];
            reversed_output_end[index] = actual_output_shape[num_dims - index - 1];
        }

        reader_kernel_args.insert(
            reader_kernel_args.end(), reversed_tile_start_index.begin(), reversed_tile_start_index.end());

        std::vector<uint32_t> compute_kernel_args = {
            num_tiles_this_core / max_num_tiles_per_row,  // number of tiles to read
        };

        log_trace(
            tt::LogOp,
            "Core = {}, width_offset elems = {} to {}, tiles = {} to {}, input_channels_num_elems = {}, "
            "output_channels_padding = {}",
            core,
            core_w_index * output_row_size_elems,
            (core_w_index + 1) * output_row_size_elems,
            width_offset_start_tile,
            width_offset_end_tile,
            input_channels_num_elems,
            output_channels_padding_elems);

        std::vector<uint32_t> writer_kernel_args = {
            num_tiles_this_core,
            max_num_tiles_per_row,
            num_sticks_per_core,
            output_channels_padding_elems,
            misalignment_bytes};
        writer_kernel_args.insert(writer_kernel_args.end(), reversed_start_index.begin(), reversed_start_index.end());
        writer_kernel_args.insert(
            writer_kernel_args.end(), reversed_output_start_in_input.begin(), reversed_output_start_in_input.end());
        writer_kernel_args.insert(writer_kernel_args.end(), reversed_output_end.begin(), reversed_output_end.end());
        ret_val[core_index] = {reader_kernel_args, compute_kernel_args, writer_kernel_args};
        core_index++;
    }
    return ret_val;
}

namespace {
const KernelSpecName PST_READER{"padded_slice_tile_reader"};
const KernelSpecName PST_WRITER{"padded_slice_tile_writer"};
const KernelSpecName PST_COMPUTE{"padded_slice_tile_compute"};
const DFBSpecName PST_IN{"padded_slice_tile_in"};
const DFBSpecName PST_UNTILIZED{"padded_slice_tile_untilized"};
const ScratchpadSpecName PST_ZERO{"padded_slice_tile_zero"};
const TensorParamName PST_INPUT{"padded_slice_tile_input"};
const TensorParamName PST_OUTPUT{"padded_slice_tile_output"};
// Layout of the legacy per-core argument vectors built above (the reader's first entry is the source
// address, which the Metal-2 kernel takes from its tensor binding instead). Each vector ends with three
// num_dims-long blocks, which become the runtime array args named below, in order.
constexpr uint32_t kPstReaderArraysBase = 6;
constexpr uint32_t kPstWriterArraysBase = 5;
const std::array<std::string, 3> kPstReaderArrayNames = {"num_unpadded_sticks", "num_padded_sticks", "id_per_dim"};
const std::array<std::string, 3> kPstWriterArrayNames = {"output_coord", "output_start_in_input", "output_end"};

// Copies the per-dim blocks that start at `base` in `args` into the node's runtime array args.
void add_pst_array_args_for_node(
    KernelRunArgs& run,
    const CoreCoord& core,
    const std::vector<uint32_t>& args,
    uint32_t base,
    uint32_t num_dims,
    const std::array<std::string, 3>& names) {
    for (uint32_t k = 0; k < names.size(); ++k) {
        const auto first = args.begin() + base + (k * num_dims);
        run.runtime_array_arg_values[names[k]][core] = std::vector<uint32_t>(first, first + num_dims);
    }
}
}  // namespace

ttnn::device_operation::ProgramArtifacts PaddedSliceTileProgramFactory::create_program_artifacts(
    const PaddedSliceParams& operation_attributes, const PaddedSliceInputs& tensor_args, Tensor& output) {
    const auto& a = tensor_args.input;
    const auto& output_tensor_start = operation_attributes.padded_slice_start;
    const auto& output_tensor_end = operation_attributes.padded_slice_end;

    const ttnn::Shape output_shape = output.logical_shape();
    ttnn::Shape actual_output_shape = output_tensor_end;
    for (int i = 0; i < output_shape.rank(); i++) {
        actual_output_shape[i] = output_tensor_end[i] - output_tensor_start[i];
    }

    const ttnn::Shape& input_padded_shape = a.padded_shape();
    TT_FATAL(
        input_padded_shape.rank() == 4, "Input tensor must be rank 4 for padded_slice operation with tiled inputs");
    tt::DataFormat input_data_format = tt::tt_metal::datatype_to_dataformat_converter(a.dtype());
    uint32_t input_single_tile_size = tt::tile_size(input_data_format);
    tt::DataFormat output_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    uint32_t output_single_tile_size = tt::tile_size(output_data_format);

    TT_FATAL(
        input_padded_shape[3] % tt::constants::TILE_WIDTH == 0,
        "Input tensor channel dimension must be divisible by TILE_WIDTH for padded_slice operation with tiled inputs");

    TT_FATAL(output.is_sharded(), "Output Tensor must be sharded.");
    auto output_shard_spec = output.shard_spec().value();

    uint32_t output_row_size_bytes = output_shard_spec.shape[1] * output.element_size();
    uint32_t output_row_size_elems = output_shard_spec.shape[1];

    CoreRangeSet total_cores = output_shard_spec.grid;
    bool rm_orientation = output_shard_spec.orientation == ShardOrientation::ROW_MAJOR;

    std::vector<CoreCoord> iter_cores = corerange_to_cores(total_cores, std::nullopt, rm_orientation);

    uint32_t num_cores_channels =
        ttnn::operations::experimental::quasar::detail::get_num_cores_channels_from_sharded_tensor(output);
    uint32_t max_num_tiles_per_row = 0;
    for (uint32_t channel_index = 0; channel_index < num_cores_channels; channel_index++) {
        const uint32_t width_offset_elems = channel_index * output_row_size_elems;
        const uint32_t width_offset_start_tile = width_offset_elems / TILE_WIDTH;
        const uint32_t width_offset_end_tile = tt::div_up(width_offset_elems + output_row_size_elems, TILE_WIDTH);
        const uint32_t this_core_num_tiles_per_channel = width_offset_end_tile - width_offset_start_tile;
        max_num_tiles_per_row = std::max(max_num_tiles_per_row, this_core_num_tiles_per_channel);
    }

    TT_FATAL(
        output.memory_config().buffer_type() == tt::tt_metal::BufferType::L1,
        "Output buffer should be L1 for padded_slice operation with tiled inputs");

    // The output is L1 (asserted above), so its alignment is the node local mem alignment of the op's device.
    const auto props = tt::tt_metal::experimental::get_device_properties(*a.device());
    const uint32_t l1_alignment = props.node_local_mem_alignment();
    TT_FATAL(
        output_row_size_bytes % l1_alignment == 0,
        "Output row size {} must be aligned to the destination buffer {} alignment {}",
        output_row_size_bytes,
        output.memory_config().buffer_type(),
        l1_alignment);
    // Input is tiled, and so channels would always be aligned to TILE_WIDTH.
    // So the non aligned copy is needed if the output alignment is less than TILE_WIDTH * element_size.
    const bool is_non_aligned = (output_row_size_bytes % (TILE_WIDTH * output.element_size())) != 0;
    const uint32_t num_dims = static_cast<uint32_t>(input_padded_shape.rank());

    // ---- ProgramSpec ----
    ProgramSpec spec;
    spec.name = "padded_slice_tile";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = PST_INPUT, .spec = a.tensor_spec()},
        TensorParameter{.unique_id = PST_OUTPUT, .spec = output.tensor_spec()},
    };
    spec.dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = PST_IN,
            .entry_size = input_single_tile_size,
            .num_entries = dfb_depth_rows * max_num_tiles_per_row,
            .data_format_metadata = input_data_format,
        },
        DataflowBufferSpec{
            .unique_id = PST_UNTILIZED,
            .entry_size = output_single_tile_size,
            .num_entries = dfb_depth_rows * max_num_tiles_per_row,
            .data_format_metadata = output_data_format,
        },
    };
    // Zero source for the channel padding at the end of each output row: one row plus room to match the
    // tail's L1 misalignment.
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = PST_ZERO, .size_per_node = tt::align(output_row_size_bytes + l1_alignment, l1_alignment)}};

    // The Metal 2.0 fork of sliding_window/halo's pack_untilize kernel. Without its SEPARATE_OUT1 define,
    // both of its output names are the one untilized DFB.
    KernelSpec compute{
        .unique_id = PST_COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/sliding_window/halo/device/kernels/compute/pack_untilize_metal2.cpp",
        // The old ComputeConfig built at O3, while a KernelSpec defaults to O2, so the level is stated explicitly.
        .compiler_options = {.opt_level = tt::tt_metal::KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{.dfb_spec_name = PST_IN, .accessor_name = "src", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = PST_UNTILIZED, .accessor_name = "out0", .endpoint_type = DFBEndpointType::PRODUCER}},
        .compile_time_args = {{"tiles_per_row", max_num_tiles_per_row}, {"block_size", 1u}},
        .runtime_arg_schema = {.runtime_arg_names = {"total_blocks"}},
        .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = false, .double_buffer_dest = true},
    };

    KernelSpec reader{
        .unique_id = PST_READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/padded_slice/device/kernels/dataflow/"
            "padded_slice_reader_tiled_interleaved_start_id.cpp"};
    reader.dfb_bindings = {
        DFBBinding{.dfb_spec_name = PST_IN, .accessor_name = "in", .endpoint_type = DFBEndpointType::PRODUCER}};
    reader.tensor_bindings = {TensorBinding{.tensor_parameter_name = PST_INPUT, .accessor_name = "src"}};
    reader.compile_time_args = {{"num_tiles_per_row", max_num_tiles_per_row}};
    reader.runtime_arg_schema = {
        .runtime_arg_names =
            {"num_dims", "start_id", "num_tiles_per_core", "num_tiles_per_barrier", "num_tiles_per_row_this_core"},
        .runtime_array_args = {
            {.name = kPstReaderArrayNames[0], .size = num_dims},
            {.name = kPstReaderArrayNames[1], .size = num_dims},
            {.name = kPstReaderArrayNames[2], .size = num_dims}}};
    reader.hw_config = ttnn::create_reader_datamovement_config();

    KernelSpec writer{
        .unique_id = PST_WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/padded_slice/device/kernels/dataflow/"
            "writer_unary_sharded_padded_tiled.cpp"};
    writer.dfb_bindings = {DFBBinding{
        .dfb_spec_name = PST_UNTILIZED, .accessor_name = "untilized", .endpoint_type = DFBEndpointType::CONSUMER}};
    writer.tensor_bindings = {TensorBinding{.tensor_parameter_name = PST_OUTPUT, .accessor_name = "out"}};
    writer.scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = PST_ZERO, .accessor_name = "zero"}};
    writer.compile_time_args = {
        {"is_non_aligned", is_non_aligned ? 1u : 0u},
        {"num_dims", num_dims /* == 4 */},
        {"output_elem_size", static_cast<uint32_t>(output.element_size())},
        {"output_row_size_bytes", output_row_size_bytes},
        {"l1_alignment", l1_alignment}};
    writer.runtime_arg_schema = {
        .runtime_arg_names =
            {"total_num_tiles", "num_tiles_per_read", "num_sticks_this_core", "padded_channels_elems", "misalignment"},
        .runtime_array_args = {
            {.name = kPstWriterArrayNames[0], .size = num_dims},
            {.name = kPstWriterArrayNames[1], .size = num_dims},
            {.name = kPstWriterArrayNames[2], .size = num_dims}}};
    // The writer only reads the untilized DFB's address and never hands the DFB to the NoC, so implicit sync
    // has nothing to count.
    writer.hw_config = ttnn::create_writer_datamovement_config();

    spec.kernels = {compute, reader, writer};
    spec.work_units = {
        WorkUnitSpec{.name = "main", .kernels = {PST_COMPUTE, PST_READER, PST_WRITER}, .target_nodes = total_cores}};

    // ---- Per-core runtime args ----
    auto all_runtime_args = get_padded_slice_runtime_args_tile_sharded_output(
        a, output, output_tensor_start, actual_output_shape, iter_cores, max_num_tiles_per_row, is_non_aligned);

    KernelRunArgs compute_run{.kernel = PST_COMPUTE};
    KernelRunArgs reader_run{.kernel = PST_READER};
    KernelRunArgs writer_run{.kernel = PST_WRITER};
    uint32_t i = 0;
    for (const auto& core : iter_cores) {
        // Reader vector: {src_addr, num_dims, start_id, num_tiles, num_tiles_per_barrier,
        //   num_tiles_per_row_this_core, <3 * num_dims per-dim values>}.
        const auto& r = std::get<0>(all_runtime_args[i]);
        const auto& c = std::get<1>(all_runtime_args[i]);
        // Writer vector: {num_tiles, num_tiles_per_read, num_sticks, padded_channels_elems, misalignment,
        //   <3 * num_dims per-dim values>}.
        const auto& w = std::get<2>(all_runtime_args[i]);
        AddRuntimeArgsForNode(
            reader_run.runtime_arg_values,
            core,
            {{"num_dims", r[1]},
             {"start_id", r[2]},
             {"num_tiles_per_core", r[3]},
             {"num_tiles_per_barrier", r[4]},
             {"num_tiles_per_row_this_core", r[5]}});
        add_pst_array_args_for_node(reader_run, core, r, kPstReaderArraysBase, num_dims, kPstReaderArrayNames);

        AddRuntimeArgsForNode(compute_run.runtime_arg_values, core, {{"total_blocks", c[0]}});

        AddRuntimeArgsForNode(
            writer_run.runtime_arg_values,
            core,
            {{"total_num_tiles", w[0]},
             {"num_tiles_per_read", w[1]},
             {"num_sticks_this_core", w[2]},
             {"padded_channels_elems", w[3]},
             {"misalignment", w[4]}});
        add_pst_array_args_for_node(writer_run, core, w, kPstWriterArraysBase, num_dims, kPstWriterArrayNames);
        i++;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(compute_run), std::move(reader_run), std::move(writer_run)};
    run_args.tensor_args.emplace(PST_INPUT, TensorArgument{a.mesh_tensor()});
    run_args.tensor_args.emplace(PST_OUTPUT, TensorArgument{output.mesh_tensor()});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim::qsr
