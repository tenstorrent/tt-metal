// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tile_hash_program_factory.hpp"

#include <algorithm>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/compute_hardware_config.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;
namespace m2 = tt::tt_metal;

namespace {
constexpr const char* KERNEL_DIR = "ttnn/cpp/ttnn/operations/experimental/diagnostics/tile_hash/device/kernels/";
// Input tiles in flight per core between the reader and the compute kernel.
constexpr uint32_t NUM_INPUT_ENTRIES = 4;
// Packed lane-hash tiles in flight between the compute kernel and the writer.
constexpr uint32_t NUM_OUTPUT_ENTRIES = 2;
}  // namespace

// reader: each tile's raw page into a 4 KB UInt32 tile slot, zero-padded
// compute: unpack the slot to a 32-bit Dest, hash each SFPU lane's 32 words, pack the 32 lane hashes
// writer: fold the 32 lane hashes into one uint32 per tile, write each work unit's results to its output row
ttnn::device_operation::ProgramArtifacts TileHashProgramFactory::create_program_artifacts(
    const TileHashParams& /*operation_attributes*/, const Tensor& input, Tensor& output) {
    const auto& padded = input.padded_shape();
    const uint32_t Wt = padded[-1] / tt::constants::TILE_WIDTH;
    const uint32_t num_rows = input.physical_volume() / (uint64_t{padded[-1]} * tt::constants::TILE_HEIGHT);
    const CoreCoord grid = output.device()->compute_with_storage_grid_size();

    // A work unit is up to C consecutive tiles of one tile row, and writes their C results into that row's output
    // page (kernels/tile_hash_units.hpp decodes it). When whole rows would leave cores idle, a row is cut into chunks
    // whose results each start on an output-alignment boundary of the page (16 tiles for DRAM's 64 bytes), so no two
    // cores write into the same aligned word.
    const uint32_t tiles_per_aligned_word = output.mesh_buffer().alignment() / sizeof(uint32_t);
    const uint32_t per_core = tt::div_up(num_rows * Wt, grid.x * grid.y);
    const uint32_t C = std::min(Wt, tt::round_up(std::max(per_core, tiles_per_aligned_word), tiles_per_aligned_word));
    const uint32_t chunks_per_row = tt::div_up(Wt, C);
    const uint32_t num_units = num_rows * chunks_per_row;
    const auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_1, units_per_core_2] =
        split_work_to_cores(grid, num_units);

    const uint32_t tile_bytes = tt::tile_size(datatype_to_dataformat_converter(input.dtype()));
    const uint32_t slot_bytes = tt::tile_size(tt::DataFormat::UInt32);
    const uint32_t hashes_scratch_size = tt::align(C * sizeof(uint32_t), output.mesh_buffer().alignment());

    const m2::DFBSpecName IN{"in"};
    const m2::DFBSpecName OUT{"out"};
    const m2::ScratchpadSpecName HASHES{"hashes"};
    const m2::TensorParamName INPUT{"input"};
    const m2::TensorParamName OUTPUT{"output"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::KernelSpec::CompileTimeArgs reader_compile_time_args = {
        {"Wt", Wt},
        {"C", C},
        {"chunks_per_row", chunks_per_row},
        {"tile_bytes", tile_bytes},
        {"num_input_entries", NUM_INPUT_ENTRIES}};
    const m2::KernelSpec::CompileTimeArgs writer_compile_time_args = {
        {"Wt", Wt}, {"C", C}, {"chunks_per_row", chunks_per_row}};

    // 32-bit Dest, with the input unpacked straight to it, so the hash sees every bit of the raw words.
    m2::ComputeHardwareConfig compute_hw{
        .fpu_math_fidelity = MathFidelity::HiFi4,
        .sfpu_precision_mode = Precision::Precise,
        .enable_32_bit_dest = true,
    };
    compute_hw.unpack_modes.emplace(IN, UnpackMode::UnpackToDest);

    m2::Group<m2::KernelSpec> kernels{
        m2::KernelSpec{
            .unique_id = READER,
            .source = std::string(KERNEL_DIR) + "reader_tile_hash.cpp",
            .dfb_bindings = {m2::DFBBinding{
                .dfb_spec_name = IN, .accessor_name = "in", .endpoint_type = m2::DFBEndpointType::PRODUCER}},
            .tensor_bindings = {m2::TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
            .compile_time_args = reader_compile_time_args,
            .runtime_arg_schema = {.runtime_arg_names = {"start_unit", "num_units"}},
            .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
        },
        m2::KernelSpec{
            .unique_id = COMPUTE,
            .source = std::string(KERNEL_DIR) + "compute_tile_hash.cpp",
            .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {m2::DFBBinding{
                     .dfb_spec_name = IN, .accessor_name = "in", .endpoint_type = m2::DFBEndpointType::CONSUMER},
                 m2::DFBBinding{
                     .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::PRODUCER}},
            .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
            .hw_config = std::move(compute_hw),
        },
        m2::KernelSpec{
            .unique_id = WRITER,
            .source = std::string(KERNEL_DIR) + "writer_tile_hash.cpp",
            .dfb_bindings = {m2::DFBBinding{
                .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::CONSUMER}},
            .scratchpad_bindings = {m2::ScratchpadBinding{.scratchpad_spec_name = HASHES, .accessor_name = "hashes"}},
            .tensor_bindings = {m2::TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
            .compile_time_args = writer_compile_time_args,
            .runtime_arg_schema = {.runtime_arg_names = {"start_unit", "num_units"}},
            .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
        },
    };

    m2::KernelRunArgs reader_run_args{.kernel = READER};
    m2::KernelRunArgs compute_run_args{.kernel = COMPUTE};
    m2::KernelRunArgs writer_run_args{.kernel = WRITER};
    const uint32_t group_1_cores = core_group_1.num_cores();
    const std::vector<CoreCoord> cores = grid_to_cores(num_cores, grid.x, grid.y, false);
    uint32_t start_unit = 0;
    for (uint32_t i = 0; i < cores.size(); ++i) {
        const uint32_t units = i < group_1_cores ? units_per_core_1 : units_per_core_2;
        uint32_t tiles = 0;  // the units' tiles, as tile_hash_unit() counts them
        for (uint32_t u = start_unit; u < start_unit + units; ++u) {
            tiles += std::min(C, Wt - (u % chunks_per_row) * C);
        }
        m2::AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, cores[i], {{"start_unit", start_unit}, {"num_units", units}});
        m2::AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, cores[i], {{"num_tiles", tiles}});
        m2::AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, cores[i], {{"start_unit", start_unit}, {"num_units", units}});
        start_unit += units;
    }

    m2::ProgramSpec spec{
        .name = "tile_hash",
        .kernels = std::move(kernels),
        .dataflow_buffers =
            {m2::DataflowBufferSpec{
                 .unique_id = IN,
                 .entry_size = slot_bytes,
                 .num_entries = NUM_INPUT_ENTRIES,
                 .data_format_metadata = tt::DataFormat::UInt32,
             },
             m2::DataflowBufferSpec{
                 .unique_id = OUT,
                 .entry_size = slot_bytes,
                 .num_entries = NUM_OUTPUT_ENTRIES,
                 .data_format_metadata = tt::DataFormat::UInt32,
             }},
        .scratchpads = {m2::ScratchpadSpec{.unique_id = HASHES, .size_per_node = hashes_scratch_size}},
        .tensor_parameters =
            {
                m2::TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()},
                m2::TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units = {m2::WorkUnitSpec{
            .name = "main", .kernels = {READER, COMPUTE, WRITER}, .target_nodes = all_cores}},
    };

    m2::ProgramRunArgs run_params;
    run_params.kernel_run_args.push_back(std::move(reader_run_args));
    run_params.kernel_run_args.push_back(std::move(compute_run_args));
    run_params.kernel_run_args.push_back(std::move(writer_run_args));
    run_params.tensor_args.emplace(INPUT, m2::TensorArgument{input.mesh_tensor()});
    run_params.tensor_args.emplace(OUTPUT, m2::TensorArgument{output.mesh_tensor()});
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_params)};
}

}  // namespace ttnn::experimental::prim
