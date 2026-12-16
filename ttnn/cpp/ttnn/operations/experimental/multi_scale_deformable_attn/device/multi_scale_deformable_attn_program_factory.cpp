// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <vector>

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "multi_scale_deformable_attn_device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::multi_scale_deformable_attn {

using namespace tt::tt_metal;

namespace {

uint32_t aligned_page_size(const Tensor& tensor, uint32_t raw_bytes) {
    return tt::align(raw_bytes, tensor.mesh_buffer().alignment());
}

}  // namespace

ttnn::device_operation::ProgramArtifacts MSDAOperation::MSDAProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args, Tensor& output) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName INPUT_TILE{"input_tile"};
    const DFBSpecName SCALAR_TILE{"scalar_tile"};
    const DFBSpecName OUTPUT_TILE{"output_tile"};
    const ScratchpadSpecName VALUE_SCRATCH{"value_scratch"};
    const ScratchpadSpecName GRID_SCRATCH{"grid_scratch"};
    const ScratchpadSpecName ATTN_SCRATCH{"attn_scratch"};
    const ScratchpadSpecName OUTPUT_SCRATCH{"output_scratch"};
    const TensorParamName VALUE{"value"};
    const TensorParamName GRID{"grid"};
    const TensorParamName ATTN{"attn"};
    const TensorParamName OUTPUT{"output"};

    const auto& value = tensor_args.value;
    const auto& grid = tensor_args.grid;
    const auto& attn = tensor_args.attn;

    auto* device = value.device();
    const auto compute_grid = device->compute_with_storage_grid_size();

    // Shape extraction.
    const auto& vs = value.logical_shape();  // (N, h, w, D)
    const auto& as = attn.logical_shape();   // (N, Q, P)

    const uint32_t N = vs[0];
    const uint32_t h_in = vs[1];
    const uint32_t w_in = vs[2];
    const uint32_t D = vs[3];
    const uint32_t Q = as[1];
    const uint32_t P = as[2];
    const uint32_t reduction_size = 4 * P;

    constexpr uint32_t TILE_MAX_ROWS = 32;
    constexpr uint32_t TILE_WIDTH = 32;
    // Number of tiles a D-wide query row spans (trailing tile half-filled
    // when D % 32 == 16). Kernels derive the same value from their D CT arg.
    const uint32_t n_d_tiles = (D + TILE_WIDTH - 1) / TILE_WIDTH;

    // Build the list of output tiles: each tile holds up to 32 contiguous
    // queries from a single batch index n. Q is not required to divide 32 —
    // the trailing tile in each n carries v_rows = Q % 32 if nonzero.
    struct TileAssignment {
        uint32_t n;
        uint32_t q_start;
        uint32_t v_rows;
    };
    std::vector<TileAssignment> tiles;
    tiles.reserve(N * ((Q + TILE_MAX_ROWS - 1) / TILE_MAX_ROWS));
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t q_start = 0; q_start < Q; q_start += TILE_MAX_ROWS) {
            const uint32_t count = std::min(TILE_MAX_ROWS, Q - q_start);
            tiles.push_back({n, q_start, count});
        }
    }
    const uint32_t total_output_tiles = static_cast<uint32_t>(tiles.size());

    // Stick sizes (raw, before alignment).
    const uint32_t value_stick_raw = D * value.element_size();
    const uint32_t grid_stick_raw = 2u * grid.element_size();
    const uint32_t attn_stick_raw = P * attn.element_size();
    const uint32_t output_stick_raw = D * output.element_size();

    const uint32_t value_stick_aligned = aligned_page_size(value, value_stick_raw);
    const uint32_t grid_stick_aligned = aligned_page_size(grid, grid_stick_raw);
    const uint32_t attn_stick_aligned = aligned_page_size(attn, attn_stick_raw);
    const uint32_t output_stick_aligned = aligned_page_size(output, output_stick_raw);

    // Tile size (bf16): 32 * 32 * 2 = 2048 bytes.
    const auto data_format = datatype_to_dataformat_converter(DataType::BFLOAT16);
    const uint32_t tile_nbytes = tt::tile_size(data_format);

    // Work split across cores in tile units.
    auto [num_cores, all_cores, core_group_1, core_group_2, tiles_per_core_group_1, tiles_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(compute_grid, total_output_tiles);
    // Every core's tile list is sized for the larger group; a core reads only its own count.
    const uint32_t max_tiles_per_core = std::max(tiles_per_core_group_1, tiles_per_core_group_2);

    const auto output_fmt = datatype_to_dataformat_converter(output.dtype());

    ProgramSpec spec;
    spec.name = "multi_scale_deformable_attn";

    spec.tensor_parameters.push_back(TensorParameter{.unique_id = VALUE, .spec = value.mesh_tensor().tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = GRID, .spec = grid.mesh_tensor().tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = ATTN, .spec = attn.mesh_tensor().tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.mesh_tensor().tensor_spec()});

    // Reader-only scratches sized to hold one full output tile worth of
    // staging (up to 32 queries per tile); the reader treats each as a
    // linear L1 arena.
    spec.scratchpads.push_back(
        ScratchpadSpec{.unique_id = VALUE_SCRATCH, .size_per_node = TILE_MAX_ROWS * value_stick_aligned});
    spec.scratchpads.push_back(
        ScratchpadSpec{.unique_id = GRID_SCRATCH, .size_per_node = TILE_MAX_ROWS * P * grid_stick_aligned});
    spec.scratchpads.push_back(
        ScratchpadSpec{.unique_id = ATTN_SCRATCH, .size_per_node = TILE_MAX_ROWS * attn_stick_aligned});
    // Writer-only scratch: 1 stick.
    spec.scratchpads.push_back(ScratchpadSpec{.unique_id = OUTPUT_SCRATCH, .size_per_node = output_stick_aligned});

    // Reader -> compute: double-buffered blocks of n_d_tiles tiles.
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INPUT_TILE,
        .entry_size = tile_nbytes,
        .num_entries = 2 * n_d_tiles,
        .data_format_metadata = data_format,
    });
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SCALAR_TILE,
        .entry_size = tile_nbytes,
        .num_entries = 2,
        .data_format_metadata = data_format,
    });
    // Compute -> writer: double-buffered blocks of n_d_tiles tiles.
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUTPUT_TILE,
        .entry_size = tile_nbytes,
        .num_entries = 2 * n_d_tiles,
        .data_format_metadata = output_fmt,
    });

    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/multi_scale_deformable_attn/device/kernels/dataflow/reader_msda.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_TILE,
                    .accessor_name = "input_tile",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = SCALAR_TILE,
                    .accessor_name = "scalar_tile",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .scratchpad_bindings =
            {
                ScratchpadBinding{.scratchpad_spec_name = VALUE_SCRATCH, .accessor_name = "value_scratch"},
                ScratchpadBinding{.scratchpad_spec_name = GRID_SCRATCH, .accessor_name = "grid_scratch"},
                ScratchpadBinding{.scratchpad_spec_name = ATTN_SCRATCH, .accessor_name = "attn_scratch"},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = VALUE, .accessor_name = "value"},
                TensorBinding{.tensor_parameter_name = GRID, .accessor_name = "grid"},
                TensorBinding{.tensor_parameter_name = ATTN, .accessor_name = "attn"},
            },
        .compile_time_args =
            {
                {"D", D},
                {"Q", Q},
                {"P", P},
                {"h_in", h_in},
                {"w_in", w_in},
                {"value_stick_nbytes", value_stick_aligned},
                {"grid_stick_nbytes", grid_stick_aligned},
                {"attn_stick_nbytes", attn_stick_aligned},
                {"align_corners", static_cast<uint32_t>(operation_attributes.align_corners)},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"num_output_tiles"},
                .runtime_array_args = {{.name = "tile_args", .size = 3 * max_tiles_per_core}},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec compute{
        .unique_id = COMPUTE,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/multi_scale_deformable_attn/device/kernels/compute/msda_compute.cpp",
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_TILE,
                    .accessor_name = "input_tile",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = SCALAR_TILE,
                    .accessor_name = "scalar_tile",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_TILE,
                    .accessor_name = "output_tile",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .compile_time_args = {{"reduction_size", reduction_size}, {"n_d_tiles", n_d_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_output_tiles"}},
        .hw_config = ComputeHardwareConfig{},
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/multi_scale_deformable_attn/device/kernels/dataflow/writer_msda.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = OUTPUT_TILE,
                    .accessor_name = "output_tile",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .scratchpad_bindings =
            {
                ScratchpadBinding{.scratchpad_spec_name = OUTPUT_SCRATCH, .accessor_name = "output_scratch"},
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args = {{"output_stick_nbytes", output_stick_aligned}, {"D", D}},
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"num_output_tiles"},
                .runtime_array_args = {{.name = "tile_args", .size = 2 * max_tiles_per_core}},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    // Per-core tile lists: (n, q_start, v_rows) for the reader, (start stick, v_rows) for the writer.
    const auto logical_cores = corerange_to_cores(all_cores, num_cores, /*row_wise=*/true);
    uint32_t tile_cursor = 0;
    for (const auto& core : logical_cores) {
        uint32_t tiles_here = 0;
        if (core_group_1.contains(core)) {
            tiles_here = tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            tiles_here = tiles_per_core_group_2;
        } else {
            continue;
        }

        std::vector<uint32_t> reader_tile_args(3 * max_tiles_per_core, 0);
        std::vector<uint32_t> writer_tile_args(2 * max_tiles_per_core, 0);
        for (uint32_t i = 0; i < tiles_here; ++i) {
            const auto& asn = tiles[tile_cursor + i];
            reader_tile_args[3 * i] = asn.n;
            reader_tile_args[3 * i + 1] = asn.q_start;
            reader_tile_args[3 * i + 2] = asn.v_rows;
            writer_tile_args[2 * i] = asn.n * Q + asn.q_start;
            writer_tile_args[2 * i + 1] = asn.v_rows;
        }

        AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"num_output_tiles", tiles_here}});
        reader_run_args.runtime_array_arg_values["tile_args"][core] = reader_tile_args;
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"num_output_tiles", tiles_here}});
        AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"num_output_tiles", tiles_here}});
        writer_run_args.runtime_array_arg_values["tile_args"][core] = writer_tile_args;

        tile_cursor += tiles_here;
    }

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(compute));
    spec.kernels.push_back(std::move(writer));

    spec.work_units.push_back(WorkUnitSpec{
        .name = "multi_scale_deformable_attn",
        .kernels = {READER, COMPUTE, WRITER},
        .target_nodes = all_cores,
    });

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(reader_run_args),
        std::move(compute_run_args),
        std::move(writer_run_args),
    };
    run_args.tensor_args.emplace(VALUE, value.mesh_tensor());
    run_args.tensor_args.emplace(GRID, grid.mesh_tensor());
    run_args.tensor_args.emplace(ATTN, attn.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::operations::experimental::multi_scale_deformable_attn
