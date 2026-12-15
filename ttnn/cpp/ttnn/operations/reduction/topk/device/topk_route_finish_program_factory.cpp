// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Program factory for topk_route_finish (fused TILE-source gather + tile assembly + dtype emit).
//
// Work unit = HALF of one output tile (a 16-row face-pair): unit(row_tile, kt, half) covers
// output rows [row_tile*32 + half*16, +16) x output cols [kt*32, +32), where row_tile is
// GLOBAL (all batches, tile-row-major) and kt indexes the k_rounded axis in 32-column tiles.
// Total units = total_tile_rows x K_t x 2, flat-listed unit-major and split across the full
// worker grid with a single cliff core (split_blocks_for_tilize, like topk_route_prep).
// Halves whose 16 rows are ALL tile-height padding (r >= logical R) are kept, not dropped:
// freshly allocated output pages hold garbage, and the contract promises zero-filled tile
// padding, so those units exist purely to write zeros.
//
// Per unit the gather load is SPLIT ACROSS BOTH RISCs: the reader (BRISC) owns unit rows
// [0, 8) and the writer (NCRISC) rows [8, 16). Each side reads its own <=8 RM u32
// index-stick segments into private scratch, zero-fills ITS row ranges of the two staging
// halves (one DFB entry each; the two row ranges touch disjoint 32 B face rows, so both RISCs
// may fill the same entry concurrently — see topk_route_finish_gather_common.hpp), and
// gathers each selected bf16 element with a 64 B NoC read from the source tile's face-row
// into a rotating bounce slot. Gather reads are issued in 32-deep waves tagged with
// alternating NoC transaction ids (trids 1/2); each wave is retired with a per-trid barrier
// while the next wave's reads are in flight, so extraction overlaps flight instead of every
// wave paying a full-drain stall. The writer computes unit u's staging address from its own
// (never-blocking) read pointer BEFORE wait_front — safe because its own pop of unit u-2
// freed that entry — gathers its rows, THEN wait_fronts (reader's rows done) and blasts each
// staged half contiguously into the output tile page at offset half * (page_size/2).
// Handshake = the two staging DFBs themselves (2 entries each): the reader's push means
// "rows [0,8) + their zero fill done", the writer's pop means "entry drained". The RISC
// split adds no blocking edge beyond that single producer/consumer pair (the full
// protocol + termination argument lives at the top of the writer kernel). No compute
// kernel: values are copied bit-exact from the TILE source (see the canonicalization note
// at the composite call site in topk.cpp).

#include "topk_route_finish_device_operation.hpp"
#include "topk_utils.hpp"

#include "ttnn/operations/core/work_split/work_split_tilize.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <limits>

using namespace tt::constants;

namespace ttnn::operations::reduction::topk_route_finish::program {

namespace {

// The sizing constants below must mirror topk_route_finish_gather_common.hpp — keep the
// two files in sync.
//
// Gather bounce buffers (one per RISC — each is that RISC's private scratch): 64 slots of
// 64 B. 64 B slot size (not the elements' 2 B) because Blackhole's NoC requires 64 B
// alignment on BOTH ends of a DRAM read (NOC_DRAM_READ_ALIGNMENT_BYTES); the gatherer
// aligns each source face-row read down to a 64 B boundary within the 2048 B tile page and
// extracts the bf16 at (byte & 63). The 64 slots hold the trid pipeline's two in-flight
// 32-read waves.
constexpr uint32_t bounce_slots = 64;
constexpr uint32_t bounce_slot_bytes = 64;

// Index-stick staging (one per RISC): one 128 B segment (32 u32 indices = one output tile
// width) per owned unit row, 8 rows per RISC (reader rows [0,8), writer rows [8,16)).
// kt*128 source offsets and 128 B row strides keep DRAM-read alignment.
constexpr uint32_t stick_segment_bytes = TILE_WIDTH * sizeof(uint32_t);
constexpr uint32_t stick_rows_per_risc = TILE_HEIGHT / 4;  // 8

struct FinishWorkSplit {
    uint32_t width_tiles = 0;          // logits W_p / 32
    uint32_t total_tile_rows = 0;      // logits padded volume / W_p / 32 (all batches)
    uint32_t row_tiles_per_batch = 0;  // logits R_p / 32
    uint32_t k_tiles = 0;              // div_up(k_rounded, 32)
    uint32_t k_rounded = 0;
    uint32_t total_units = 0;  // total_tile_rows * k_tiles * 2 (two face-pair halves per tile)
    bool index_is_u32 = false;
};

FinishWorkSplit compute_work_split(const Tensor& input, const Tensor& indices) {
    FinishWorkSplit split;
    const auto& padded = input.padded_shape();
    split.width_tiles = padded[-1] / TILE_WIDTH;
    split.total_tile_rows = (input.physical_volume() / padded[-1]) / TILE_HEIGHT;
    split.row_tiles_per_batch = padded[-2] / TILE_HEIGHT;
    split.k_rounded = indices.logical_shape()[-1];
    split.k_tiles = tt::div_up(split.k_rounded, TILE_WIDTH);
    split.total_units = split.total_tile_rows * split.k_tiles * 2;
    split.index_is_u32 = ttnn::prim::padded_width_needs_uint32_indices(padded[-1]);
    return split;
}

const tt::tt_metal::TensorParamName INPUT{"input"};
const tt::tt_metal::TensorParamName INDICES{"indices"};
const tt::tt_metal::TensorParamName VALUES_OUT{"values_out"};
const tt::tt_metal::TensorParamName INDICES_OUT{"indices_out"};
const tt::tt_metal::KernelSpecName READER{"reader"};
const tt::tt_metal::KernelSpecName WRITER{"writer"};

// Every runtime arg, from the tensors. Used by create_program_artifacts and, on cache hits, by
// override_runtime_arguments; the program hash pins every structural input (core partition,
// K_t/W_t, page sizes, index dtype), so only addresses and the logical-R clamp can differ on a hit.
tt::tt_metal::ProgramRunArgs make_run_args(
    const Tensor& input, const Tensor& indices, const Tensor& values_out, const Tensor& indices_out) {
    const auto split = compute_work_split(input, indices);
    const auto grid = input.device()->compute_with_storage_grid_size();
    const auto unit_split = ttnn::split_blocks_for_tilize(CoreCoord(grid.x, grid.y), split.total_units);

    const uint32_t logical_rows = input.logical_shape()[-2];

    tt::tt_metal::KernelRunArgs reader_run_args{.kernel = READER};
    tt::tt_metal::KernelRunArgs writer_run_args{.kernel = WRITER};

    // split_blocks_for_tilize(CoreCoord, ...) places core i at (i % grid.x, i / grid.x), cliff
    // last; enumerate in that exact order so the contiguous unit partition lines up.
    uint32_t start_unit = 0;
    for (uint32_t i = 0; i < unit_split.ncores; ++i) {
        const CoreCoord core{i % grid.x, i / grid.x};
        const bool is_cliff = unit_split.nblocks_per_core_cliff > 0 && i + 1 == unit_split.ncores;
        const uint32_t nunits_this_core = is_cliff ? unit_split.nblocks_per_core_cliff : unit_split.nblocks_per_core;

        // Both RISCs gather: the reader rows [0, 8) of each unit, the writer rows [8, 16).
        for (auto* kernel_run_args : {&reader_run_args, &writer_run_args}) {
            tt::tt_metal::AddRuntimeArgsForNode(
                kernel_run_args->runtime_arg_values,
                core,
                {{"start_unit", start_unit},
                 {"num_units", nunits_this_core},
                 {"logical_rows", logical_rows},                      // R (per-unit valid-row clamp)
                 {"row_tiles_per_batch", split.row_tiles_per_batch},  // R_p / 32 (unit -> batch decomposition)
                 {"k_rounded", split.k_rounded}});                    // per-unit valid-column clamp
        }

        start_unit += nunits_this_core;
    }

    tt::tt_metal::ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {INPUT, input.mesh_tensor()},
        {INDICES, indices.mesh_tensor()},
        {VALUES_OUT, values_out.mesh_tensor()},
        {INDICES_OUT, indices_out.mesh_tensor()}};
    return run_args;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts TopkRouteFinishProgramFactory::create_program_artifacts(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt::tt_metal;

    const auto& input = tensor_args.input_tensor;
    const auto& indices = tensor_args.indices_tensor;
    const Tensor& values_out = std::get<0>(tensor_return_value);
    const Tensor& indices_out = std::get<1>(tensor_return_value);

    const auto split = compute_work_split(input, indices);
    const auto grid = input.device()->compute_with_storage_grid_size();
    const auto unit_split = ttnn::split_blocks_for_tilize(CoreCoord(grid.x, grid.y), split.total_units);
    const auto& all_cores = unit_split.all_cores;

    const uint32_t value_tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);  // 2048
    const uint32_t value_half_bytes = value_tile_bytes / 2;                      // one face-pair
    const uint32_t idx_elem_bytes = split.index_is_u32 ? 4 : 2;
    const uint32_t idx_half_bytes = (TILE_HW / 2) * idx_elem_bytes;  // 512 elements per face-pair
    const tt::DataFormat idx_format = split.index_is_u32 ? tt::DataFormat::UInt32 : tt::DataFormat::UInt16;

    // Per-RISC private scratch (a stick-stage + bounce pair for EACH data-movement RISC).
    // Scratchpad bases are aligned to the DRAM alignment (64 B), which the 64 B bounce slots
    // and 128 B stick rows rely on.
    const ScratchpadSpecName READER_STICKS{"reader_sticks"};
    const ScratchpadSpecName READER_BOUNCE{"reader_bounce"};
    const ScratchpadSpecName WRITER_STICKS{"writer_sticks"};
    const ScratchpadSpecName WRITER_BOUNCE{"writer_bounce"};
    constexpr uint32_t stick_scratch_bytes = stick_rows_per_risc * stick_segment_bytes;
    constexpr uint32_t bounce_scratch_bytes = bounce_slots * bounce_slot_bytes;

    // Reader -> writer staging: one entry per face-pair half, double-buffered. The entry byte
    // layout is EXACTLY the output tile's face-pair range, so the writer issues one
    // contiguous write per entry.
    const DFBSpecName VALUES_DFB{"values"};
    const DFBSpecName INDICES_DFB{"indices"};
    const DataflowBufferSpec values_dfb{
        .unique_id = VALUES_DFB,
        .entry_size = value_half_bytes,
        .num_entries = 2,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    const DataflowBufferSpec indices_dfb{
        .unique_id = INDICES_DFB,
        .entry_size = idx_half_bytes,
        .num_entries = 2,
        .data_format_metadata = idx_format,
    };

    const KernelSpec reader{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/dataflow/reader_topk_route_finish_gather.cpp",
        .dfb_bindings =
            {DFBBinding{
                 .dfb_spec_name = VALUES_DFB, .accessor_name = "values", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = INDICES_DFB, .accessor_name = "indices", .endpoint_type = DFBEndpointType::PRODUCER}},
        .scratchpad_bindings =
            {ScratchpadBinding{.scratchpad_spec_name = READER_STICKS, .accessor_name = "sticks"},
             ScratchpadBinding{.scratchpad_spec_name = READER_BOUNCE, .accessor_name = "bounce"}},
        .tensor_bindings =
            {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"},
             TensorBinding{.tensor_parameter_name = INDICES, .accessor_name = "idx"}},
        .compile_time_args =
            {{"k_tiles", split.k_tiles},
             {"width_tiles", split.width_tiles},
             {"index_is_u32", split.index_is_u32 ? 1u : 0u}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"start_unit", "num_units", "logical_rows", "row_tiles_per_batch", "k_rounded"}},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    const KernelSpec writer{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/dataflow/writer_topk_route_finish_tiles.cpp",
        .dfb_bindings =
            {DFBBinding{
                 .dfb_spec_name = VALUES_DFB, .accessor_name = "values", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = INDICES_DFB, .accessor_name = "indices", .endpoint_type = DFBEndpointType::CONSUMER}},
        .scratchpad_bindings =
            {ScratchpadBinding{.scratchpad_spec_name = WRITER_STICKS, .accessor_name = "sticks"},
             ScratchpadBinding{.scratchpad_spec_name = WRITER_BOUNCE, .accessor_name = "bounce"}},
        .tensor_bindings =
            {TensorBinding{.tensor_parameter_name = VALUES_OUT, .accessor_name = "values_out"},
             TensorBinding{.tensor_parameter_name = INDICES_OUT, .accessor_name = "indices_out"},
             TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"},
             TensorBinding{.tensor_parameter_name = INDICES, .accessor_name = "idx"}},
        .compile_time_args =
            {{"k_tiles", split.k_tiles},
             {"width_tiles", split.width_tiles},
             {"value_half_bytes", value_half_bytes},
             {"index_half_bytes", idx_half_bytes},
             {"index_is_u32", split.index_is_u32 ? 1u : 0u}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"start_unit", "num_units", "logical_rows", "row_tiles_per_batch", "k_rounded"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    // Logical R (and how the padded rows split into batches) is hash-free, like the runtime args that
    // carry it, so the tensors bind with a dynamic shape; the hash keys the inputs under the same relaxation.
    ProgramSpec spec{
        .name = "topk_route_finish",
        .kernels = {reader, writer},
        .dataflow_buffers = {values_dfb, indices_dfb},
        .scratchpads =
            {ScratchpadSpec{.unique_id = READER_STICKS, .size_per_node = stick_scratch_bytes},
             ScratchpadSpec{.unique_id = READER_BOUNCE, .size_per_node = bounce_scratch_bytes},
             ScratchpadSpec{.unique_id = WRITER_STICKS, .size_per_node = stick_scratch_bytes},
             ScratchpadSpec{.unique_id = WRITER_BOUNCE, .size_per_node = bounce_scratch_bytes}},
        .tensor_parameters =
            {TensorParameter{
                 .unique_id = INPUT, .spec = input.tensor_spec(), .relaxations = {.dynamic_tensor_shape = true}},
             TensorParameter{
                 .unique_id = INDICES,
                 .spec = indices.tensor_spec(),
                 .relaxations = {.dynamic_tensor_shape = true, .match_page_size = true}},
             TensorParameter{
                 .unique_id = VALUES_OUT,
                 .spec = values_out.tensor_spec(),
                 .relaxations = {.dynamic_tensor_shape = true}},
             TensorParameter{
                 .unique_id = INDICES_OUT,
                 .spec = indices_out.tensor_spec(),
                 .relaxations = {.dynamic_tensor_shape = true}}},
        .work_units = {WorkUnitSpec{
            .name = "topk_route_finish", .kernels = {READER, WRITER}, .target_nodes = all_cores}},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec), .run_params = make_run_args(input, indices, values_out, indices_out)};
}

tt::tt_metal::ProgramRunArgs TopkRouteFinishProgramFactory::override_runtime_arguments(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    return make_run_args(
        tensor_args.input_tensor,
        tensor_args.indices_tensor,
        std::get<0>(tensor_return_value),
        std::get<1>(tensor_return_value));
}

}  // namespace ttnn::operations::reduction::topk_route_finish::program
