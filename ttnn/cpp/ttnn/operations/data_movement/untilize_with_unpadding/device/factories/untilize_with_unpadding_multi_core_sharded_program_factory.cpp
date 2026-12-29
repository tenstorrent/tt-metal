// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "untilize_with_unpadding_multi_core_sharded_program_factory.hpp"
#include "ttnn/operations/data_movement/untilize_with_unpadding/device/untilize_with_unpadding_device_operation.hpp"

#include <cmath>

#include "ttnn/operations/math.hpp"
#include "ttnn/operations/core/work_split/work_split_tilize.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/common/constants.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/common/shard_extents.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

// Spec names are prefixed per factory: all five factory .cpp files land in one unity-build
// translation unit, where every anonymous namespace merges into a single scope.
const KernelSpecName SH_READER{"sh_reader"};
const KernelSpecName SH_WRITER{"sh_writer"};
const KernelSpecName SH_COMPUTE{"sh_compute"};
const DFBSpecName SH_IN{"sh_in"};
const DFBSpecName SH_OUT{"sh_out"};
const TensorParamName SH_INPUT{"sh_input"};
const TensorParamName SH_OUTPUT{"sh_output"};

}  // namespace

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// The writer kernel that moves a core's untilized rows into the output tensor.
enum class ShardedUntilizeWriter {
    RowsByPageId,
    RowsInOwnShard,
    Width16InOwnShard,
    HeightShardedToInterleaved,
    ToInterleaved,
};

// Returns whether every core's output shard holds the output rows and columns that come from its own input shard.
// precondition: the input and output are sharded with the same 2D layout on the same grid.
// precondition: batch is the number of matrices the program factory untilizes per input shard.
bool output_shards_follow_input_shards(
    TensorMemoryLayout layout,
    const ShardSpec& input_shard_spec,
    const ShardSpec& output_shard_spec,
    uint32_t batch,
    uint32_t padded_matrix_height,
    uint32_t output_matrix_height) {
    if (layout == TensorMemoryLayout::HEIGHT_SHARDED) {
        // A shard of whole padded matrices gives an output shard of the same matrices without their pad rows.
        return output_shard_spec.shape[0] == input_shard_spec.shape[0] ||
               (input_shard_spec.shape[0] == batch * padded_matrix_height &&
                output_shard_spec.shape[0] == batch * output_matrix_height);
    }
    if (layout == TensorMemoryLayout::BLOCK_SHARDED) {
        return output_shard_spec.shape == input_shard_spec.shape;
    }
    // WIDTH_SHARDED: the output shard is as wide as the input shard, and every core holds every row.
    return true;
}

// Returns the writer the sharded program factory uses to write `output` from the sharded `input`.
// precondition: batch is the number of whole padded matrices the program factory puts in one input shard.
ShardedUntilizeWriter select_sharded_untilize_writer(const Tensor& input, const Tensor& output, uint32_t batch) {
    const TensorMemoryLayout input_layout = input.memory_config().memory_layout();
    if (output.memory_config().is_sharded()) {
        const ShardSpec& input_shard_spec = input.shard_spec().value();
        const ShardSpec& output_shard_spec = output.shard_spec().value();
        // WIDTH_SHARDED <-> BLOCK_SHARDED with a matching column shard width (enforced in validate()), or an
        // output of the same layout whose shards do not hold the rows and columns of the core's own input shard.
        // Unlike the in-own-shard writers below (a same-core SRAM-to-SRAM copy into the output shard through
        // a LocalTensorAccessor), the executing core here may not be the physically-owning core of the output
        // shard, so a dedicated writer addresses the destination via TensorAccessor page-id routing instead.
        if (output.memory_config().memory_layout() != input_layout || !output_shards_follow_input_shards(
                                                                          input_layout,
                                                                          input_shard_spec,
                                                                          output_shard_spec,
                                                                          batch,
                                                                          input.padded_shape()[-2],
                                                                          output.logical_shape()[-2])) {
            return ShardedUntilizeWriter::RowsByPageId;
        }
        // Special handling for tensors of W=16 and H%32==0
        // In this case skip untilizing on compute and in writer kernel just copy face0 and face2,
        // and skip face1 and face3. Only writer_unary_unpad_width_16_sharded.cpp knows how to extract
        // faces 0 and 2 from the tiled output emitted by eltwise_copy.cpp; that writer is only reached
        // for a sharded output. The interleaved-output writers
        // (writer_unary_unpad_sharded_to_interleaved.cpp and
        // writer_unary_stick_layout_interleaved_blocks_metal2.cpp) expect the normal untilized row-major
        // rows produced by untilize.cpp and cannot consume the tiled data, so the fast path must be gated
        // on a sharded output in addition to a matching shard type.
        // The writer takes each input tile as 32 output rows of 16 values in its own output shard, so the
        // input shard must be one tile wide and the output shard as tall as the input shard.
        if (output_shard_spec.shape[1] == 16 && input_shard_spec.shape[1] == TILE_WIDTH &&
            output_shard_spec.shape[0] == input_shard_spec.shape[0] && output.padded_shape()[-2] % TILE_HEIGHT == 0) {
            return ShardedUntilizeWriter::Width16InOwnShard;
        }
        return ShardedUntilizeWriter::RowsInOwnShard;
    }
    if (input_layout == TensorMemoryLayout::HEIGHT_SHARDED) {
        return ShardedUntilizeWriter::HeightShardedToInterleaved;
    }
    return ShardedUntilizeWriter::ToInterleaved;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::ProgramArtifacts UntilizeWithUnpaddingMultiCoreShardedProgramFactory::create_program_artifacts(
    const UntilizeWithUnpaddingParams& operation_attributes, const Tensor& input, Tensor& output) {
    const auto& a = input;
    bool fp32_dest_acc_en = operation_attributes.fp32_dest_acc_en;

    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& output_mesh_tensor = output.mesh_tensor();

    bool src_sharded = a.memory_config().is_sharded();
    bool out_sharded = output.memory_config().is_sharded();
    tt::DataFormat input_dfb_data_format = get_untilize_with_unpadding_dfb_data_format(a.dtype(), a.device()->arch());
    uint32_t input_single_tile_size = tt::tile_size(input_dfb_data_format);
    tt::DataFormat output_dfb_data_format =
        get_untilize_with_unpadding_dfb_data_format(output.dtype(), a.device()->arch());
    uint32_t output_single_tile_size = tt::tile_size(output_dfb_data_format);

    uint32_t num_rows_block = 0, block_row_size = 0, last_block_row_size_unpadded = 0, num_output_rows_unpadded = 0;
    CoreCoord end_core;
    uint32_t last_idx = 0;
    auto shard_spec = a.shard_spec().value();

    // I am not sure it is correct to ever use the shard_spec here.
    auto out_shard_spec = output.shard_spec().has_value() ? output.shard_spec().value() : shard_spec;

    bool row_major = shard_spec.orientation == ShardOrientation::ROW_MAJOR;
    auto all_cores = shard_spec.grid;
    uint32_t ntiles_per_block = shard_spec.shape[1] / TILE_WIDTH;
    uint32_t nblocks_per_core = shard_spec.shape[0] / TILE_HEIGHT;
    uint32_t global_batch = a.physical_volume() / (a.padded_shape()[-2] * a.padded_shape()[-1]);
    uint32_t batch =
        a.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED
            ? std::max(1u, (shard_spec.shape[0] * shard_spec.shape[1]) / (a.padded_shape()[-2] * a.padded_shape()[-1]))
            : global_batch;
    uint32_t ntiles_per_batch = ntiles_per_block * nblocks_per_core / batch;
    using CMAKE_UNIQUE_NAMESPACE::ShardedUntilizeWriter;
    const ShardedUntilizeWriter writer_kind = CMAKE_UNIQUE_NAMESPACE::select_sharded_untilize_writer(a, output, batch);
    const bool unpad_tensor_w_16 = writer_kind == ShardedUntilizeWriter::Width16InOwnShard;

    num_rows_block = out_shard_spec.shape[0];
    block_row_size = out_shard_spec.shape[1] * output.element_size();  // in0_block_w * TILE_WIDTH * dtype_nbytes
    last_block_row_size_unpadded = block_row_size - (tt::round_up(output.padded_shape()[-1], out_shard_spec.shape[1]) -
                                                     output.padded_shape()[-1]) *
                                                        output.element_size();
    uint32_t num_output_rows = output.physical_volume() / output.padded_shape()[-1];
    num_output_rows_unpadded =
        num_rows_block - (tt::round_up(num_output_rows, out_shard_spec.shape[0]) - num_output_rows);
    if (a.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
        last_idx = tt::div_up(output.padded_shape()[-1], out_shard_spec.shape[1]) - 1;
    } else if (a.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
        last_idx = tt::div_up(num_output_rows, out_shard_spec.shape[0]) - 1;
    } else {
        end_core = {
            tt::div_up(output.padded_shape()[-1], out_shard_spec.shape[1]) - 1,
            tt::div_up(num_output_rows, out_shard_spec.shape[0]) - 1};
    }
    if (!row_major) {
        std::swap(end_core.x, end_core.y);
    }

    // Per-core output rows and columns that each input shard holds, derived from the INPUT's grid
    // geometry independently of the output's (their grids may differ in shape/orientation between
    // WIDTH_SHARDED's 1xKW grid and BLOCK_SHARDED's KHxKW grid, and their shards may differ in size).
    // The page-id writer sends them to their global output pages.
    using ttnn::operations::data_movement::common::ShardExtent;
    std::vector<ShardExtent> input_core_extents;
    if (writer_kind == ShardedUntilizeWriter::RowsByPageId) {
        input_core_extents = ttnn::operations::data_movement::common::shard_extents(
            a.memory_config().memory_layout(),
            shard_spec.grid,
            shard_spec.orientation,
            shard_spec.shape,
            {num_output_rows, output.padded_shape()[-1]});
    }
    // Per-core output rows and columns that each core's own output shard holds. The in-own-shard writers
    // write only these, so partial and empty output shards get no writes past their tensor data.
    std::vector<ShardExtent> output_core_extents;
    if (writer_kind == ShardedUntilizeWriter::RowsInOwnShard ||
        writer_kind == ShardedUntilizeWriter::Width16InOwnShard) {
        TT_ASSERT(out_shard_spec.grid == shard_spec.grid, "In-own-shard writers need the output on the input's grid");
        output_core_extents = ttnn::operations::data_movement::common::shard_extents(
            output.memory_config().memory_layout(),
            out_shard_spec.grid,
            out_shard_spec.orientation,
            out_shard_spec.shape,
            {num_output_rows, output.padded_shape()[-1]});
    }

    uint32_t num_input_tiles = ntiles_per_block * nblocks_per_core;
    // Input buffer: sharded → borrowed onto the input tensor's own L1 allocation; the backing
    // address resolves at runtime from the corresponding TensorArgument, on every dispatch.
    DataflowBufferSpec in_dfb{
        .unique_id = SH_IN,
        .entry_size = input_single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = input_dfb_data_format,
        .borrowed_from = src_sharded ? std::optional<TensorParamName>{SH_INPUT} : std::nullopt,
    };

    TT_ASSERT(output.is_allocated(), "Output buffer should be allocated on device!");

    uint32_t num_output_tiles = out_sharded ? (unpad_tensor_w_16 ? 16 : ntiles_per_batch * 2) : ntiles_per_block * 2;
    uint32_t aligned_page_size = static_cast<uint32_t>(output.mesh_buffer().aligned_page_size());
    DataflowBufferSpec out_dfb{
        .unique_id = SH_OUT,
        .entry_size = output_single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = output_dfb_data_format,
    };

    Group<DataflowBufferSpec> dataflow_buffers = {std::move(in_dfb), std::move(out_dfb)};

    /** reader
     */
    KernelSpec reader{
        .unique_id = SH_READER,
        .source = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_sharded_metal2.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = SH_IN,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles_per_core"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    /** writer
     */
    KernelSpec writer{
        .unique_id = SH_WRITER,
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    if (writer_kind == ShardedUntilizeWriter::RowsByPageId) {
        writer.source =
            "ttnn/cpp/ttnn/operations/data_movement/untilize_with_unpadding/device/kernels/dataflow/"
            "writer_unary_unpad_cross_sharded.cpp";
        writer.dfb_bindings = {DFBBinding{
            .dfb_spec_name = SH_OUT,
            .accessor_name = "untilize_out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }};
        writer.tensor_bindings = {TensorBinding{
            .tensor_parameter_name = SH_OUTPUT,
            .accessor_name = "dst",
        }};
        writer.runtime_arg_schema = {
            .runtime_arg_names = {
                "num_padded_tiles_per_batch",
                "num_unpadded_rows_per_batch",
                "padded_block_row_size_bytes",
                "unpadded_block_row_size_bytes",
                "batch",
                "col_byte_offset",
                "row_start_id"}};
    } else if (
        writer_kind == ShardedUntilizeWriter::RowsInOwnShard ||
        writer_kind == ShardedUntilizeWriter::Width16InOwnShard) {
        writer.source = unpad_tensor_w_16
                            ? "ttnn/cpp/ttnn/operations/data_movement/untilize_with_unpadding/device/kernels/dataflow/"
                              "writer_unary_unpad_width_16_sharded.cpp"
                            : "ttnn/cpp/ttnn/operations/data_movement/untilize_with_unpadding/device/kernels/dataflow/"
                              "writer_unary_unpad_batch_rows_sharded.cpp";
        // The output shard lives on this same core, and only this writer accesses it: it writes the
        // shard in place through a LocalTensorAccessor. A DFB borrowed onto the shard would need the
        // writer bound as both its producer and consumer (a data-movement self-loop), which Gen2
        // does not support.
        writer.dfb_bindings = {DFBBinding{
            .dfb_spec_name = SH_OUT,
            .accessor_name = "untilize_out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }};
        writer.tensor_bindings = {TensorBinding{
            .tensor_parameter_name = SH_OUTPUT,
            .accessor_name = "out",
        }};
        if (unpad_tensor_w_16) {
            writer.runtime_arg_schema = {
                .runtime_arg_names = {"num_padded_tiles_per_core", "num_unpadded_tiles_per_core"}};
        } else {
            // The writer steps through the output shard by aligned_page_size per row, which may be
            // larger than block_row_size due to buffer alignment padding.
            writer.compile_time_args = {{"aligned_page_size", aligned_page_size}};
            writer.runtime_arg_schema = {
                .runtime_arg_names = {
                    "num_padded_tiles_per_batch",
                    "num_unpadded_rows_per_batch",
                    "padded_block_row_size_bytes",
                    "unpadded_block_row_size_bytes",
                    "batch",
                    "num_unpadded_rows_per_core"}};
        }
    } else if (writer_kind == ShardedUntilizeWriter::HeightShardedToInterleaved) {
        // Height-sharded -> interleaved uses a dedicated writer that walks each core's absolute rows
        // and drops both interior (row) and column padding per matrix. It handles any alignment of
        // matrices to core boundaries (whole matrices per core, a single matrix split across cores,
        // or a batch whose matrices straddle cores), so there is no unbatched restriction.
        writer.source =
            "ttnn/cpp/ttnn/operations/data_movement/untilize_with_unpadding/device/kernels/dataflow/"
            "writer_unary_unpad_sharded_to_interleaved.cpp";
        writer.dfb_bindings = {DFBBinding{
            .dfb_spec_name = SH_OUT,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }};
        writer.tensor_bindings = {TensorBinding{
            .tensor_parameter_name = SH_OUTPUT,
            .accessor_name = "dst",
        }};
        writer.runtime_arg_schema = {
            .runtime_arg_names = {
                "start_padded_row",
                "num_rows",
                "matrix_h_padded",
                "matrix_h_logical",
                "num_matrices",
                "block_row_size",
                "row_size_unpadded",
                "ntiles_per_row"}};
    } else {
        writer.source = "ttnn/cpp/ttnn/kernel/dataflow/writer_unary_stick_layout_interleaved_blocks_metal2.cpp";
        writer.dfb_bindings = {DFBBinding{
            .dfb_spec_name = SH_OUT,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }};
        writer.tensor_bindings = {TensorBinding{
            .tensor_parameter_name = SH_OUTPUT,
            .accessor_name = "dst",
        }};
        writer.compile_time_args = {
            {"float32_dtype",
             (uint32_t)(input_dfb_data_format == tt::DataFormat::Float32 or
                        input_dfb_data_format == tt::DataFormat::UInt32 or
                        input_dfb_data_format == tt::DataFormat::Int32)},
            {"one_byte_dtype",
             (uint32_t)(input_dfb_data_format == tt::DataFormat::UInt8 ||
                        input_dfb_data_format == tt::DataFormat::Int8)}};
        writer.runtime_arg_schema = {
            .runtime_arg_names = {
                "num_rows_block",
                "block_row_size",
                "batch",
                "num_blocks_h",
                "num_blocks_w",
                "last_block_row_size_unpadded",
                "num_output_rows_unpadded",
                "block_start_row_id",
                "block_start_row_offset"}};
    }

    /** compute
     */
    KernelSpec::CompilerOptions::Defines compute_kernel_defines;
    ComputeHardwareConfig compute_hw_config{.enable_32_bit_dest = fp32_dest_acc_en};
    if (operations::data_movement::needs_fp32_unpack_to_dest(fp32_dest_acc_en, a.dtype())) {
        compute_hw_config.unpack_modes = {{SH_IN, UnpackMode::UnpackToDest}};
    }

    KernelSpec compute{
        .unique_id = SH_COMPUTE,
        .compiler_options =
            {
                .defines = std::move(compute_kernel_defines),
                .opt_level = KernelBuildOptLevel::O3,
            },
        .dfb_bindings =
            {DFBBinding{
                 .dfb_spec_name = SH_IN,
                 // The copy kernel names its input `in`; the untilize kernels name theirs `src`.
                 .accessor_name = unpad_tensor_w_16 ? "in" : "src",
                 .endpoint_type = DFBEndpointType::CONSUMER,
             },
             DFBBinding{
                 .dfb_spec_name = SH_OUT,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
             }},
        .hw_config = compute_hw_config,
    };
    if (unpad_tensor_w_16) {
        // Use copy compute kernel just for a potential data type conversion.
        compute.source = "ttnn/cpp/ttnn/kernel/compute/eltwise_copy_metal2.cpp";
        compute.compile_time_args = {{"per_core_tile_cnt", num_input_tiles}};
    } else {
        compute.source = "ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_metal2.cpp";
        compute.compile_time_args = {
            {"per_core_block_cnt", (uint32_t)nblocks_per_core},
            {"per_core_block_tile_cnt", (uint32_t)ntiles_per_block}};
    }

    // Runtime args: legacy code uses SetRuntimeArgs(program, kernel, all_cores, args) which broadcasts
    // the same args to every core. Metal 2.0 named RTAs are per node; enumerate cores and emit one
    // entry per core, as the descriptor form already did.
    const std::vector<CoreCoord> all_core_coords = corerange_to_cores(all_cores, std::nullopt, row_major);

    KernelRunArgs reader_run_args{.kernel = SH_READER};
    for (const auto& core : all_core_coords) {
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"num_tiles_per_core", ntiles_per_block * nblocks_per_core}});
    }

    KernelRunArgs writer_run_args{.kernel = SH_WRITER};
    if (writer_kind == ShardedUntilizeWriter::RowsByPageId) {
        // Per-core rows and columns come from the input shard the core holds (see input_core_extents
        // above), independently of where their output shard lives.
        // The writer drains the whole input shard as one batch, and its rows are output rows in order.
        TT_FATAL(
            batch == 1,
            "Sharded untilize_with_unpadding of {} matrices per input shard needs each output shard to hold the "
            "matrices of its own input shard; use an interleaved output",
            batch);
        TT_ASSERT(ntiles_per_batch == num_input_tiles, "The page-id writer waits for the whole input shard");
        TT_ASSERT(
            !operations::data_movement::has_subaligned_shard_row(output, output.memory_config(), output.element_size()),
            "The page-id writer needs output shard rows that are a multiple of the buffer alignment");
        for (const ShardExtent& extent : input_core_extents) {
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                extent.core,
                {{"num_padded_tiles_per_batch", ntiles_per_batch},
                 {"num_unpadded_rows_per_batch", extent.num_rows},
                 // row stride of the untilized input shard
                 {"padded_block_row_size_bytes", shard_spec.shape[1] * output.element_size()},
                 // only the input shard's columns that hold output data
                 {"unpadded_block_row_size_bytes", extent.num_cols * output.element_size()},
                 {"batch", 1u},
                 // row->page split done by TensorAccessor
                 {"col_byte_offset", extent.first_col * output.element_size()},
                 {"row_start_id", extent.first_row}});
        }
    } else if (writer_kind == ShardedUntilizeWriter::Width16InOwnShard) {
        for (const ShardExtent& extent : output_core_extents) {
            TT_ASSERT(extent.num_rows % TILE_HEIGHT == 0, "Width-16 output shards hold whole tiles of rows");
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                extent.core,
                {{"num_padded_tiles_per_core", num_input_tiles},
                 {"num_unpadded_tiles_per_core", extent.num_rows / TILE_HEIGHT}});
        }
    } else if (writer_kind == ShardedUntilizeWriter::RowsInOwnShard) {
        for (const ShardExtent& extent : output_core_extents) {
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                extent.core,
                {{"num_padded_tiles_per_batch", ntiles_per_batch},
                 {"num_unpadded_rows_per_batch", out_shard_spec.shape[0] / batch},
                 {"padded_block_row_size_bytes", shard_spec.shape[1] * output.element_size()},
                 {"unpadded_block_row_size_bytes", block_row_size},
                 {"batch", batch},
                 {"num_unpadded_rows_per_core", extent.num_rows}});
        }
    } else if (writer_kind == ShardedUntilizeWriter::HeightShardedToInterleaved) {
        // General height-sharded -> interleaved. Each core owns the absolute padded rows
        // [i * shard_h, (i + 1) * shard_h) of the flattened [global_batch * H_padded, W_padded] row
        // space (enumerated in shard/core order). The kernel maps every row to its (matrix,
        // row-in-matrix) and writes the real rows to their logical interleaved page, dropping both
        // interior (row) and column padding. This is correct for any alignment of matrices to core
        // boundaries, so there is no unbatched restriction.
        const uint32_t matrix_h_padded = a.padded_shape()[-2];
        const uint32_t matrix_h_logical = output.logical_shape()[-2];
        const uint32_t num_matrices = a.physical_volume() / (uint64_t{matrix_h_padded} * a.padded_shape()[-1]);
        const uint32_t shard_height = shard_spec.shape[0];
        const uint32_t buffer_row_size = shard_spec.shape[1] * output.element_size();  // row stride (padded width)
        const uint32_t row_size_unpadded =
            output.logical_shape()[-1] * output.element_size();  // bytes written per row (logical width)

        for (uint32_t i = 0; i < all_core_coords.size(); ++i) {
            const CoreCoord& core = all_core_coords[i];
            const uint32_t start_padded_row = i * shard_height;
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"start_padded_row", start_padded_row},
                 {"num_rows", shard_height},
                 {"matrix_h_padded", matrix_h_padded},
                 {"matrix_h_logical", matrix_h_logical},
                 {"num_matrices", num_matrices},
                 {"block_row_size", buffer_row_size},
                 {"row_size_unpadded", row_size_unpadded},
                 {"ntiles_per_row", ntiles_per_block}});
        }
    } else {
        // Shard indices count from the shard grid's origin, which need not be (0, 0).
        const CoreCoord grid_origin = all_cores.bounding_box().start_coord;
        for (uint32_t i = 0; i < all_core_coords.size(); ++i) {
            CoreCoord core = all_core_coords[i];

            // writer runtime args
            uint32_t block_start_row_offset;
            uint32_t block_start_row_id_offset;
            uint32_t row_size_unpadded = block_row_size;
            uint32_t num_rows_unpadded = num_rows_block;
            if (a.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
                block_start_row_offset = i * block_row_size;
                block_start_row_id_offset = 0;
                if (i > last_idx) {
                    row_size_unpadded = 0;
                    num_rows_unpadded = 0;
                } else {
                    num_rows_unpadded = num_output_rows_unpadded;
                    if (i == last_idx) {
                        row_size_unpadded = last_block_row_size_unpadded;
                    }
                }
            } else {
                // Shard position relative to the grid origin; runtime args below still use the absolute core.
                const CoreCoord core = {all_core_coords[i].x - grid_origin.x, all_core_coords[i].y - grid_origin.y};
                if (row_major) {
                    block_start_row_offset = core.x * block_row_size;
                    block_start_row_id_offset = core.y * num_rows_block;
                    if (core.x == end_core.x) {
                        row_size_unpadded = last_block_row_size_unpadded;
                    }
                    if (core.y == end_core.y) {
                        num_rows_unpadded = num_output_rows_unpadded;
                    }
                } else {
                    block_start_row_offset = core.y * block_row_size;
                    block_start_row_id_offset = core.x * num_rows_block;
                    if (core.y == end_core.y) {
                        row_size_unpadded = last_block_row_size_unpadded;
                    }
                    if (core.x == end_core.x) {
                        num_rows_unpadded = num_output_rows_unpadded;
                    }
                }
                if (core.x > end_core.x || core.y > end_core.y) {
                    row_size_unpadded = 0;
                    num_rows_unpadded = 0;
                }
            }

            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"num_rows_block", num_rows_block},
                 {"block_row_size", block_row_size},
                 {"batch", 1u},
                 {"num_blocks_h", 1u},
                 {"num_blocks_w", 1u},
                 {"last_block_row_size_unpadded", row_size_unpadded},
                 {"num_output_rows_unpadded", num_rows_unpadded},
                 {"block_start_row_id", block_start_row_id_offset},
                 {"block_start_row_offset", block_start_row_offset}});
        }
    }

    Group<TensorParameter> tensor_parameters;
    ProgramRunArgs run_args;
    if (src_sharded) {
        // Declared for the borrowed input buffer above; no kernel binds it directly.
        tensor_parameters.push_back(TensorParameter{.unique_id = SH_INPUT, .spec = input_mesh_tensor.tensor_spec()});
        run_args.tensor_args.emplace(SH_INPUT, input_mesh_tensor);
    }
    tensor_parameters.push_back(TensorParameter{.unique_id = SH_OUTPUT, .spec = output_mesh_tensor.tensor_spec()});
    run_args.tensor_args.emplace(SH_OUTPUT, output_mesh_tensor);

    ProgramSpec spec{
        .name = "untilize_with_unpadding_multi_core_sharded",
        .kernels = {std::move(reader), std::move(writer), std::move(compute)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {SH_READER, SH_WRITER, SH_COMPUTE},
            .target_nodes = all_cores,
        }},
    };

    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim
