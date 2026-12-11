// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <optional>
#include "tt-metalium/utils/work_split.hpp"
#include "grid_sample_utils.hpp"
#include "ttnn/operations/pool/pool_utils.hpp"

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/operations/experimental/quasar/grid_sample/device/grid_sample_device_operation.hpp"

namespace ttnn::prim::qsr {

using operations::pool::get_aligned_stick_size;

using namespace tt::tt_metal;

ttnn::device_operation::ProgramArtifacts GridSampleNearestProgramFactory::create_program_artifacts(
    const GridSampleParams& operation_attributes, const GridSampleInputs& tensor_args, Tensor& output_tensor) {
    const Tensor& input_tensor = tensor_args.input_tensor;
    const Tensor& grid_tensor = tensor_args.grid;
    const bool use_precomputed_grid = operation_attributes.use_precomputed_grid;
    const bool align_corners = operation_attributes.align_corners;

    const auto& input_mesh_tensor = input_tensor.mesh_tensor();
    const auto& grid_mesh_tensor = grid_tensor.mesh_tensor();
    const auto& output_mesh_tensor = output_tensor.mesh_tensor();
    const bool is_sharded = grid_tensor.is_sharded();

    // Shape and dimensions
    const auto& [input_shape, grid_shape, output_shape] =
        std::tie(input_tensor.padded_shape(), grid_tensor.padded_shape(), output_tensor.padded_shape());
    const uint32_t input_height = input_shape[1], input_width = input_shape[2];
    const uint32_t grid_height = grid_shape[1], grid_width = grid_shape[2];
    const uint32_t grid_hw = grid_height * grid_width;
    const uint32_t grid_batching_factor = get_grid_batching_factor(grid_tensor, use_precomputed_grid, "nearest");
    const bool enable_split_reader =
        should_use_split_reader(input_tensor, grid_tensor, use_precomputed_grid, "nearest");
    tt::tt_metal::CoreRangeSet all_cores;
    uint32_t num_cores, grid_nsticks_per_core, output_nsticks_per_core = 0;
    std::vector<CoreCoord> logical_cores;

    if (is_sharded) {
        const auto grid_shard_spec = grid_tensor.shard_spec().value();
        all_cores = grid_shard_spec.grid;
        num_cores = grid_shard_spec.num_cores();
        grid_nsticks_per_core = grid_shard_spec.shape[0];
        output_nsticks_per_core = output_tensor.shard_spec().value().shape[0];
        logical_cores = corerange_to_cores(
            all_cores, num_cores, grid_shard_spec.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
    } else {
        const auto output_shard_spec = output_tensor.shard_spec().value();
        all_cores = output_shard_spec.grid;
        num_cores = output_shard_spec.num_cores();
        output_nsticks_per_core = output_shard_spec.shape[0];
        const uint32_t output_sticks_per_grid_stick =
            operation_attributes.batch_output_channels ? 1U : grid_batching_factor;
        TT_FATAL(
            output_nsticks_per_core % output_sticks_per_grid_stick == 0,
            "Nearest grid_sample output shard height must be divisible by the number of output rows per grid row ({})",
            output_sticks_per_grid_stick);
        // Each packed grid row expands to K output rows when batching along width.
        grid_nsticks_per_core = output_nsticks_per_core / output_sticks_per_grid_stick;
        logical_cores = corerange_to_cores(
            all_cores, num_cores, output_shard_spec.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
    }

    // ---- Resource names ----
    // No DFBs: the writers are the only kernels, and on Quasar a data-movement kernel cannot bind a DFB as
    // both producer and consumer. Each writer writes its output shard in place (LocalTensorAccessor), reads
    // a sharded grid in place the same way, and keeps its own private scratchpads for the zeroed fill stick
    // and, when the grid is interleaved, the grid stick it is working on.
    const TensorParamName INPUT{"input"};
    const TensorParamName GRID{"grid"};
    const TensorParamName OUTPUT{"output"};
    const ScratchpadSpecName FILL_0{"fill_0"};
    const ScratchpadSpecName FILL_1{"fill_1"};
    const ScratchpadSpecName GRID_STICK_0{"grid_stick_0"};
    const ScratchpadSpecName GRID_STICK_1{"grid_stick_1"};
    const KernelSpecName WRITER_0{"writer_0"};
    const KernelSpecName WRITER_1{"writer_1"};

    // Sharded grid rows are stored at the buffer's aligned page size, so stride by the aligned stick size too.
    const uint32_t grid_stick_size = get_aligned_stick_size(grid_shape, grid_tensor);
    const uint32_t input_stick_size = get_aligned_stick_size(input_shape, input_tensor);

    std::vector<ScratchpadSpec> scratchpads;
    auto writer_scratchpads = [&](const ScratchpadSpecName& fill, const ScratchpadSpecName& grid_stick) {
        scratchpads.push_back(ScratchpadSpec{.unique_id = fill, .size_per_node = input_stick_size});
        Group<KernelSpec::ScratchpadBinding> bindings = {{.scratchpad_spec_name = fill, .accessor_name = "fill"}};
        if (!is_sharded) {
            scratchpads.push_back(ScratchpadSpec{.unique_id = grid_stick, .size_per_node = grid_stick_size});
            bindings.push_back({.scratchpad_spec_name = grid_stick, .accessor_name = "grid_stick"});
        }
        return bindings;
    };

    // Writer for nearest mode with sharded grid - matches sharded reader argument structure
    KernelSpec::CompileTimeArgs writer_compile_time_args = {
        {"input_stick_nbytes", input_stick_size},
        {"grid_stick_nbytes", grid_stick_size},
        {"input_height", input_height},
        {"input_width", input_width},
        {"grid_batching_factor", grid_batching_factor},
        {"grid_dtype", static_cast<uint32_t>(grid_tensor.dtype())},
        {"grid_hw", grid_hw},
        {"use_precomputed_grid", use_precomputed_grid ? 1U : 0U},
        {"align_corners", align_corners ? 1U : 0U},
        {"split_reader", enable_split_reader ? 1U : 0U},  // same as reader
        {"reader_id", 0U},                                // set per writer below
        {"grid_nsticks_per_core", grid_nsticks_per_core},
        {"is_sharded", is_sharded ? 1U : 0U},
        {"batch_size", input_shape[0]},
    };

    // When the grid is interleaved the writers read it page by page through the grid tensor; when it
    // is sharded they read their local shard of it in place.
    KernelSpec::CompilerOptions::Defines writer_defines;
    if (!is_sharded) {
        writer_defines.emplace("GRID_INTERLEAVED", "1");
    }
    const Group<TensorBinding> writer_tensor_bindings = {
        TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
        TensorBinding{.tensor_parameter_name = GRID, .accessor_name = "grid"},
        TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
    };
    const Group<std::string> writer_runtime_arg_names =
        is_sharded ? Group<std::string>{"global_grid_stick_start"} : Group<std::string>{"start_page_id"};

    // With a split reader the two writers alternate grid points on every node.
    std::vector<KernelSpec> kernels;
    kernels.push_back(KernelSpec{
        .unique_id = WRITER_0,
        .source = "ttnn/cpp/ttnn/operations/experimental/quasar/grid_sample/device/kernels/dataflow/"
                  "writer_grid_sample_nearest_sharded.cpp",
        .compiler_options = {.defines = writer_defines},
        .scratchpad_bindings = writer_scratchpads(FILL_0, GRID_STICK_0),
        .tensor_bindings = writer_tensor_bindings,
        .compile_time_args = writer_compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = writer_runtime_arg_names},
        // BRISC on NOC 0 (neither the reader nor the writer default).
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                    },
            },
    });

    if (enable_split_reader) {
        auto writer1_compile_time_args = writer_compile_time_args;
        writer1_compile_time_args["reader_id"] = 1U;
        kernels.push_back(KernelSpec{
            .unique_id = WRITER_1,
            .source = "ttnn/cpp/ttnn/operations/experimental/quasar/grid_sample/device/kernels/dataflow/"
                      "writer_grid_sample_nearest_sharded.cpp",
            .compiler_options = {.defines = writer_defines},
            .scratchpad_bindings = writer_scratchpads(FILL_1, GRID_STICK_1),
            .tensor_bindings = writer_tensor_bindings,
            .compile_time_args = std::move(writer1_compile_time_args),
            .runtime_arg_schema = {.runtime_arg_names = writer_runtime_arg_names},
            // NCRISC on NOC 1 (neither the reader nor the writer default).
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_1,
                            .noc = NOC::RISCV_1_default,
                        },
                },
        });
    }

    // Set runtime arguments
    KernelRunArgs writer0_run_args{.kernel = WRITER_0};
    KernelRunArgs writer1_run_args{.kernel = WRITER_1};
    if (is_sharded) {
        for (uint32_t i = 0; i < num_cores; i++) {
            const CoreCoord& core = logical_cores[i];

            // Runtime arguments for sharded reader
            AddRuntimeArgsForNode(
                writer0_run_args.runtime_arg_values, core, {{"global_grid_stick_start", i * grid_nsticks_per_core}});
            if (enable_split_reader) {
                AddRuntimeArgsForNode(
                    writer1_run_args.runtime_arg_values,
                    core,
                    {{"global_grid_stick_start", i * grid_nsticks_per_core}});
            }
        }
    } else {
        uint32_t grid_processed = 0;

        for (uint32_t i = 0; i < num_cores; i++) {
            const CoreCoord& core = logical_cores[i];
            const uint32_t grid_sticks = grid_nsticks_per_core;

            // Runtime arguments for interleaved reader
            AddRuntimeArgsForNode(writer0_run_args.runtime_arg_values, core, {{"start_page_id", grid_processed}});
            if (enable_split_reader) {
                // For split reader in nearest mode, second writer needs same runtime args
                // The kernel logic handles the split internally via reader_id
                AddRuntimeArgsForNode(writer1_run_args.runtime_arg_values, core, {{"start_page_id", grid_processed}});
            }

            grid_processed += grid_sticks;
        }
    }

    Group<KernelSpecName> wu_kernels = {WRITER_0};
    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(writer0_run_args));
    if (enable_split_reader) {
        wu_kernels.push_back(WRITER_1);
        run_args.kernel_run_args.push_back(std::move(writer1_run_args));
    }
    run_args.tensor_args = {
        {INPUT, input_mesh_tensor},
        {GRID, grid_mesh_tensor},
        {OUTPUT, output_mesh_tensor},
    };

    ProgramSpec spec{
        .name = "grid_sample_nearest",
        .kernels = std::move(kernels),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = GRID, .spec = grid_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_mesh_tensor.tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "grid_sample_nearest",
                    .kernels = std::move(wu_kernels),
                    .target_nodes = all_cores,
                },
            },
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim::qsr
