// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Program factory for topk_route_prep (fused untilize + halve + lowest-finite-bf16 clamp).
//
// Work split (split_blocks_for_tilize-style, over blocks instead of single tiles):
// the padded input is a grid of 32x32 tiles, total_tile_rows x width_tiles. Each
// tile-row is cut into blocks of bw_full = min(8, width_tiles) tiles (8 = the
// bf16 half-sync DEST capacity AND the pack_untilize max block width) plus one
// bw_last remainder block; blocks never cross a tile-row. The flat block list
// (tile-row-major, so each core's blocks cover a CONTIGUOUS tile range — the
// stock reader_unary_interleaved_start_id reader works unchanged) is split
// across the full worker grid with a single cliff core, exactly like the
// untilize parallelize-column factory's split.
//
// Per block, compute copy_tile's the tiles into DEST, floors each at the lowest
// finite bf16 (unary_max_tile), and pack_untilize's DEST into one output-DFB entry;
// the writer scatters that entry's logical sticks into the ROW_MAJOR output.

#include "topk_route_prep_device_operation.hpp"

#include "ttnn/operations/core/work_split/work_split_tilize.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <algorithm>
#include <bit>
#include <string>

using namespace tt::constants;

namespace ttnn::operations::reduction::topk_route_prep::program {

namespace {

// 8 = bf16 half-sync DEST tile capacity (fp32_dest_acc_en=false, dst_full_sync_en=false —
// the ComputeConfig below) and simultaneously pack_untilize's max block width in that mode.
// The compute kernel static_asserts this against DEST_AUTO_LIMIT.
constexpr uint32_t max_block_width_tiles = 8;

// The clamp constant, as the fp32 bit pattern unary_max_tile takes (SFPU scalar params are
// bit-cast floats). The lowest finite bf16 is 0xFF7F (sign=1, exp=0xFE, mantissa=0x7F, value
// -3.3895313892515355e38); widened to fp32 by appending 16 zero mantissa bits: 0xFF7F0000.
// Must stay bit-identical to what run_topk_large_indices_route documents (topk.cpp) — the
// routed pipeline's -inf index parity depends on the op's input being floored exactly here.
// The kernel halves before the floor, so -inf (-> 0xFF7F) stays strictly below the lowest
// finite value (-> -1.69e38).
constexpr float lowest_finite_bf16 = -3.3895313892515355e38f;
constexpr uint32_t clamp_bits = std::bit_cast<uint32_t>(lowest_finite_bf16);
static_assert(clamp_bits == 0xFF7F0000u, "clamp constant must be the lowest finite bf16 widened to fp32");

struct PrepWorkSplit {
    uint32_t width_tiles = 0;      // W_p / 32
    uint32_t total_tile_rows = 0;  // padded volume / W_p / 32 (all batches)
    uint32_t bw_full = 0;          // full block width in tiles
    uint32_t bw_last = 0;          // last (remainder) block width in tiles, in [1, bw_full]
    uint32_t nblocks_per_row = 0;
    uint32_t nblocks = 0;
};

PrepWorkSplit compute_work_split(const Tensor& input) {
    PrepWorkSplit split;
    const auto& padded = input.padded_shape();
    split.width_tiles = padded[-1] / TILE_WIDTH;
    split.total_tile_rows = (input.physical_volume() / padded[-1]) / TILE_HEIGHT;
    split.bw_full = std::min(max_block_width_tiles, split.width_tiles);
    split.nblocks_per_row = tt::div_up(split.width_tiles, split.bw_full);
    split.bw_last = split.width_tiles - (split.nblocks_per_row - 1) * split.bw_full;
    split.nblocks = split.total_tile_rows * split.nblocks_per_row;
    return split;
}

// Tile index of the first tile of block `b` (blocks are tile-row-major, so a contiguous block
// range maps to a contiguous tile range).
uint32_t first_tile_of_block(const PrepWorkSplit& split, uint32_t b) {
    return (b / split.nblocks_per_row) * split.width_tiles + (b % split.nblocks_per_row) * split.bw_full;
}

const tt::tt_metal::TensorParamName INPUT{"input"};
const tt::tt_metal::TensorParamName OUTPUT{"output"};
const tt::tt_metal::KernelSpecName READER{"reader"};
const tt::tt_metal::KernelSpecName COMPUTE{"compute"};
const tt::tt_metal::KernelSpecName WRITER{"writer"};

// Every runtime arg, from the tensors. Used by create_program_artifacts and, on cache hits, by
// override_runtime_arguments; the program hash pins every structural input (core partition, block
// widths, stick size), so only addresses and the logical R/W clamps can differ on a hit.
tt::tt_metal::ProgramRunArgs make_run_args(const Tensor& input, const Tensor& output) {
    const auto split = compute_work_split(input);
    const auto grid = input.device()->compute_with_storage_grid_size();
    const auto block_split = ttnn::split_blocks_for_tilize(CoreCoord(grid.x, grid.y), split.nblocks);

    const uint32_t tile_rows_per_batch = input.padded_shape()[-2] / TILE_HEIGHT;
    const uint32_t logical_rows = input.logical_shape()[-2];
    const uint32_t logical_width = input.logical_shape()[-1];

    tt::tt_metal::KernelRunArgs reader_run_args{.kernel = READER};
    tt::tt_metal::KernelRunArgs compute_run_args{.kernel = COMPUTE};
    tt::tt_metal::KernelRunArgs writer_run_args{.kernel = WRITER};

    // split_blocks_for_tilize(CoreCoord, ...) places core i at (i % grid.x, i / grid.x), cliff
    // last; enumerate in that exact order so the contiguous block partition lines up.
    uint32_t start_block = 0;
    for (uint32_t i = 0; i < block_split.ncores; ++i) {
        const CoreCoord core{i % grid.x, i / grid.x};
        const bool is_cliff = block_split.nblocks_per_core_cliff > 0 && i + 1 == block_split.ncores;
        const uint32_t nblocks_this_core = is_cliff ? block_split.nblocks_per_core_cliff : block_split.nblocks_per_core;
        const uint32_t ntiles_this_core =
            first_tile_of_block(split, start_block + nblocks_this_core) - first_tile_of_block(split, start_block);

        tt::tt_metal::AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"num_pages", ntiles_this_core}, {"start_id", first_tile_of_block(split, start_block)}});
        tt::tt_metal::AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values,
            core,
            {{"nblocks", nblocks_this_core}, {"start_block", start_block}, {"nblocks_per_row", split.nblocks_per_row}});
        tt::tt_metal::AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"nblocks", nblocks_this_core},
             {"start_block", start_block},
             {"nblocks_per_row", split.nblocks_per_row},
             {"tile_rows_per_batch", tile_rows_per_batch},
             {"logical_rows", logical_rows},
             {"logical_width", logical_width}});

        start_block += nblocks_this_core;
    }

    tt::tt_metal::ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(compute_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {{INPUT, input.mesh_tensor()}, {OUTPUT, output.mesh_tensor()}};
    return run_args;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts TopkRoutePrepProgramFactory::create_program_artifacts(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt::tt_metal;

    const auto& input = tensor_args.input_tensor;
    const Tensor& output = tensor_return_value;

    const auto split = compute_work_split(input);
    const auto grid = input.device()->compute_with_storage_grid_size();
    const auto block_split = ttnn::split_blocks_for_tilize(CoreCoord(grid.x, grid.y), split.nblocks);
    const auto& all_cores = block_split.all_cores;

    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);

    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName OUTPUT_DFB{"output"};

    // Input DFB: tile entries, double-buffered against one full block.
    const DataflowBufferSpec input_dfb{
        .unique_id = INPUT_DFB,
        .entry_size = tile_bytes,
        .num_entries = 2 * split.bw_full,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // Output DFB: one entry per BLOCK (uniform bw_full-sized entries so pack_untilize's contiguous
    // block write can never straddle the DFB wrap; a bw_last block simply leaves the entry tail
    // unused), double-buffered. Each entry holds the untilized block: 32 sticks of bw*32 elements.
    const uint32_t output_entry_bytes = split.bw_full * tile_bytes;
    const DataflowBufferSpec output_dfb{
        .unique_id = OUTPUT_DFB,
        .entry_size = output_entry_bytes,
        .num_entries = 2,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // Reader: the shared Metal 2.0 fork of reader_unary_interleaved_start_id (its page size is the
    // input DFB's entry size); binding names are its interface.
    const KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
            "reader_unary_interleaved_start_id_metal2.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = INPUT_DFB, .accessor_name = "in", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    // Compute: fused halve + clamp + pack_untilize. CLAMP_BITS is the fp32 bit pattern documented above.
    // bf16 half-sync: DEST holds 8 tiles == max_block_width_tiles above.
    const KernelSpec compute{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/compute/topk_route_prep_untilize_clamp.cpp",
        .compiler_options =
            {.defines = {{"CLAMP_BITS", std::to_string(clamp_bits) + "u"}}, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{.dfb_spec_name = INPUT_DFB, .accessor_name = "in", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = OUTPUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
        .compile_time_args = {{"bw_full", split.bw_full}, {"bw_last", split.bw_last}},
        .runtime_arg_schema = {.runtime_arg_names = {"nblocks", "start_block", "nblocks_per_row"}},
        .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = false, .double_buffer_dest = true},
    };

    const KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/dataflow/writer_topk_route_prep_stick_layout.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUTPUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .compile_time_args = {{"bw_full", split.bw_full}, {"bw_last", split.bw_last}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"nblocks", "start_block", "nblocks_per_row", "tile_rows_per_batch", "logical_rows", "logical_width"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    // Logical R (and how the padded rows split into batches) is hash-free, like the runtime args that
    // carry it, so the tensors bind with a dynamic shape; the hash keys them under the same relaxation.
    ProgramSpec spec{
        .name = "topk_route_prep",
        .kernels = {reader, compute, writer},
        .dataflow_buffers = {input_dfb, output_dfb},
        .tensor_parameters =
            {TensorParameter{
                 .unique_id = INPUT, .spec = input.tensor_spec(), .relaxations = {.dynamic_tensor_shape = true}},
             TensorParameter{
                 .unique_id = OUTPUT,
                 .spec = output.tensor_spec(),
                 .relaxations = {.dynamic_tensor_shape = true, .match_page_size = true}}},
        .work_units = {WorkUnitSpec{
            .name = "topk_route_prep", .kernels = {READER, COMPUTE, WRITER}, .target_nodes = all_cores}},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec), .run_params = make_run_args(input, output)};
}

tt::tt_metal::ProgramRunArgs TopkRoutePrepProgramFactory::override_runtime_arguments(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    return make_run_args(tensor_args.input_tensor, tensor_return_value);
}

}  // namespace ttnn::operations::reduction::topk_route_prep::program
