// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/slice/device/slice_device_operation.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_program_factory_tile.hpp"

#include "ttnn/operations/data_movement/slice/device/slice_metal2_names.hpp"

#include <algorithm>
#include <optional>
#include <span>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/experimental/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

bool SliceTileProgramFactory::batches_tiles(
    const SliceParams& args, const Tensor& input, const uint32_t num_output_tiles) {
    auto* device = input.device();
    if (device->arch() != tt::ARCH::QUASAR) {
        return false;
    }
    // The batch bookkeeping costs a few dozen DM instructions, which a core with fewer tiles does not win back.
    constexpr uint32_t min_tiles_per_core_to_batch = 8;
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores = args.sub_core_grids.has_value() ? args.sub_core_grids->num_cores() : grid.x * grid.y;
    const uint32_t tiles_on_busiest_core =
        tt::tt_metal::experimental::split_work_to_cores_counts(num_cores, num_output_tiles).units_per_leading_core;
    if (tiles_on_busiest_core < min_tiles_per_core_to_batch) {
        return false;
    }
    // L1 is asked last, so that the answer, and with it the program hash, does not change with L1 for a program
    // that keeps the one-tile path anyway. The check is sized for the largest ring, not for this call's.
    return 2 * uint64_t{max_batch_bytes} <= ttnn::operations::core::usable_program_l1_capacity(device);
}

namespace {

// This struct holds the per-core work split and every runtime argument, which
// follow the shapes and slice bounds; everything compile-time follows the rank
// only.
struct SliceTileRunArgs {
    CoreRangeSet all_cores;
    uint32_t max_tiles_per_core;
    ProgramRunArgs run_args;
};

SliceTileRunArgs slice_tile_run_args(const SliceParams& args, const SliceInputs& tensor_args, Tensor& output) {
    using namespace ttnn::prim::slice_metal2;

    const auto& input = tensor_args.input;
    tt::tt_metal::distributed::MeshDevice* device = input.device();

    uint32_t num_unpadded_tiles = output.physical_volume() / TILE_HW;

    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        args.sub_core_grids.has_value()
            ? tt::tt_metal::split_work_to_cores(args.sub_core_grids.value(), num_unpadded_tiles)
            : tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_unpadded_tiles);

    const auto& input_shape = input.padded_shape();
    const auto& output_shape = output.padded_shape();
    std::uint32_t num_dims = static_cast<std::uint32_t>(input_shape.rank());

    // Reader common runtime args: [num_unpadded_per_dim..., num_padded_per_dim...]
    uint32_t num_unpadded_Xt = output_shape[-1] / TILE_WIDTH;
    uint32_t num_total_Xt = input_shape[-1] / TILE_WIDTH;
    uint32_t num_padded_Xt = num_total_Xt - num_unpadded_Xt;
    uint32_t num_unpadded_Yt = output_shape[-2] / TILE_HEIGHT;
    uint32_t num_total_Yt = input_shape[-2] / TILE_HEIGHT;
    uint32_t num_padded_Yt = (num_total_Yt - num_unpadded_Yt) * num_total_Xt;

    std::vector<uint32_t> accumulated_total_per_dim(num_dims);
    accumulated_total_per_dim[0] = num_total_Xt;
    accumulated_total_per_dim[1] = num_total_Yt * num_total_Xt;

    // The source base address is a tensor binding, not an argument, so this vector holds only the
    // per-dim values.
    std::vector<uint32_t> reader_common_dims(num_dims * 2);
    std::span<uint32_t> reader_common_dims_view{reader_common_dims};
    auto num_unpadded_tiles_per_dim = reader_common_dims_view.subspan(0, num_dims);
    auto num_padded_tiles_per_dim = reader_common_dims_view.subspan(num_dims, num_dims);
    num_unpadded_tiles_per_dim[0] = num_unpadded_Xt;
    num_unpadded_tiles_per_dim[1] = num_unpadded_Yt;
    num_padded_tiles_per_dim[0] = num_padded_Xt;
    num_padded_tiles_per_dim[1] = num_padded_Yt;
    for (int32_t i = 2; i < static_cast<int32_t>(num_dims); ++i) {
        uint32_t num_unpadded_dim = output_shape[-(i + 1)];
        uint32_t num_total_dim = input_shape[-(i + 1)];
        uint32_t num_padded_dim = (num_total_dim - num_unpadded_dim) * accumulated_total_per_dim[i - 1];
        num_unpadded_tiles_per_dim[i] = num_unpadded_dim;
        num_padded_tiles_per_dim[i] = num_padded_dim;
        accumulated_total_per_dim[i] = num_total_dim * accumulated_total_per_dim[i - 1];
    }

    uint32_t start_offset = ttnn::operations::data_movement::get_tiled_start_offset(input, args.slice_start);

    // Reader per-core: start_id, num_tiles, and the id_per_dim seed.
    // Writer per-core: num_pages, start_id.
    KernelRunArgs reader_run_args{.kernel = TILE_READER};
    KernelRunArgs writer_run_args{.kernel = TILE_WRITER};
    reader_run_args.advanced_options.common_runtime_varargs = reader_common_dims;

    uint32_t num_tiles_written = 0;
    for (const auto& core : corerange_to_cores(all_cores)) {
        uint32_t num_tiles_per_core;
        if (core_group_1.contains(core)) {
            num_tiles_per_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_per_core = num_tiles_per_core_group_2;
        } else {
            // no-op core
            AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"start_id", 0u}, {"num_tiles", 0u}});
            reader_run_args.advanced_options.runtime_varargs[core] = std::vector<uint32_t>(num_dims, 0u);
            AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"num_pages", 0u}, {"start_id", 0u}});
            continue;
        }

        // Compute per-dim indices for this core's starting position
        std::vector<uint32_t> id_per_dim(num_dims);
        id_per_dim[0] = num_tiles_written % num_unpadded_tiles_per_dim[0];
        uint32_t unpadded_written = num_tiles_written / num_unpadded_tiles_per_dim[0];
        uint32_t start_id = id_per_dim[0] + start_offset;
        for (uint32_t j = 1; j < num_dims; ++j) {
            id_per_dim[j] = unpadded_written % num_unpadded_tiles_per_dim[j];
            unpadded_written = unpadded_written / num_unpadded_tiles_per_dim[j];
            start_id += id_per_dim[j] * accumulated_total_per_dim[j - 1];
        }

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"start_id", start_id}, {"num_tiles", num_tiles_per_core}});
        reader_run_args.advanced_options.runtime_varargs[core] = std::move(id_per_dim);

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_pages", num_tiles_per_core}, {"start_id", num_tiles_written}});

        num_tiles_written += num_tiles_per_core;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {INPUT, input.mesh_tensor()},
        {OUTPUT, output.mesh_tensor()},
    };

    return {
        std::move(all_cores), std::max(num_tiles_per_core_group_1, num_tiles_per_core_group_2), std::move(run_args)};
}

}  // namespace

bool slice_tile_program_is_row_free(const SliceParams& args, const SliceInputs& tensor_args) {
    const auto& input = tensor_args.input;
    const uint32_t rank = input.padded_shape().rank();
    if (input.layout() != Layout::TILE || input.is_sharded() || rank < 2 || args.output_mem_config.is_sharded() ||
        args.sub_core_grids.has_value() || args.use_tensor_args || tensor_args.start_tensor.has_value() ||
        tensor_args.end_tensor.has_value() || tensor_args.preallocated_output.has_value()) {
        return false;
    }
    for (uint32_t i = 0; i < rank; ++i) {
        if (args.step[i] != 1) {
            return false;
        }
    }
    // Every value that follows the input's shape and the row bounds is a
    // runtime argument; only the core set follows the output's tile count (see
    // slice_tile_program_fills_grid).
    return true;
}

bool slice_tile_program_fills_grid(const SliceParams& args, const SliceInputs& tensor_args) {
    uint64_t output_tiles = 1;
    for (uint32_t i = 0; i < args.slice_start.rank(); ++i) {
        output_tiles *= args.slice_end[i] - args.slice_start[i];
    }
    output_tiles /= TILE_HW;
    const CoreCoord grid = tensor_args.input.device()->compute_with_storage_grid_size();
    return output_tiles >= static_cast<uint64_t>(grid.x) * grid.y;
}

ttnn::device_operation::ProgramArtifacts SliceTileProgramFactory::create_program_artifacts(
    const SliceParams& args, const SliceInputs& tensor_args, Tensor& output) {
    using namespace ttnn::prim::slice_metal2;

    const auto& input = tensor_args.input;
    tt::tt_metal::distributed::MeshDevice* device = input.device();

    auto [all_cores, max_tiles_per_core, run_args] = slice_tile_run_args(args, tensor_args, output);
    const bool row_free = slice_tile_program_is_row_free(args, tensor_args);

    TT_ASSERT(output.is_allocated(), "Output buffer should be allocated on device!");

    tt::DataFormat dfb_data_format =
        ttnn::operations::data_movement::get_slice_dfb_data_format(input.dtype(), device->arch());
    uint32_t single_tile_size = tt::tile_size(dfb_data_format);

    std::uint32_t num_dims = static_cast<std::uint32_t>(input.padded_shape().rank());

    // --- Dataflow buffer ---
    // Quasar's single NoC charges the full read latency at every barrier and its DM harts are issue-bound on
    // 2 KB transfers, so there one barrier covers a batch of tiles and the ring holds two batches. The program
    // takes the batched path only when its busiest core holds enough tiles to win back the batch bookkeeping
    // (batches_tiles()); a core below that then runs one short batch. The batch is at most 32 KB of tiles
    // (16 bfloat16 tiles, 8 float32 tiles), so the bytes in flight behind one barrier stay fixed rather than growing
    // with the tensor or the element size: a DRAM tensor is read and written through the same DRAM links, and
    // larger bursts of one kind hold the other back. The batched kernels sync the ring explicitly, which needs
    // implicit sync off. The ring is far larger than the two tiles of the one-tile path, so when tensors leave too
    // little L1 for it the program keeps the one-tile path. WH/BH always keep the one-tile path, which leaves
    // their kernels and build inputs unchanged.
    const uint32_t max_tiles_per_batch = std::max<uint32_t>(max_batch_bytes / single_tile_size, 1);
    // The batch follows the tiles per core, so a row-free program, which serves
    // every row count, keeps the one-tile path.
    const bool batch_tiles =
        !row_free && batches_tiles(args, input, static_cast<uint32_t>(output.physical_volume() / TILE_HW));
    const uint32_t tiles_per_batch = batch_tiles ? std::min(max_tiles_per_core, max_tiles_per_batch) : 1;
    uint32_t num_input_tiles = 2 * tiles_per_batch;

    DataflowBufferSpec dfb_in{
        .unique_id = TILE_IN,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = dfb_data_format,
    };

    // The reader walks a per-dimension tile-index odometer, incrementing it in place as it advances
    // through the source. The host seeds it with this core's starting position (the `id_per_dim`
    // vararg block below); the kernel copies that seed into this scratchpad and mutates it there.
    ScratchpadSpec id_per_dim_scratch{
        .unique_id = TILE_ID_PER_DIM,
        .size_per_node = num_dims * static_cast<uint32_t>(sizeof(uint32_t)),
    };

    KernelSpec reader{
        .unique_id = TILE_READER,
        .source = batch_tiles ? "ttnn/cpp/ttnn/operations/data_movement/slice/device/kernels/dataflow/"
                                "reader_unary_unpad_dims_interleaved_batched.cpp"
                              : "ttnn/cpp/ttnn/operations/data_movement/slice/device/kernels/dataflow/"
                                "reader_unary_unpad_dims_interleaved_start_id.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = TILE_IN,
                    .accessor_name = "in",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .scratchpad_bindings =
            {
                ScratchpadBinding{
                    .scratchpad_spec_name = TILE_ID_PER_DIM,
                    .accessor_name = "id_per_dim",
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = INPUT,
                    .accessor_name = "src",
                },
            },
        .compile_time_args =
            batch_tiles ? KernelSpec::CompileTimeArgs{{"num_dims", num_dims}, {"tiles_per_batch", tiles_per_batch}}
                        : KernelSpec::CompileTimeArgs{{"num_dims", num_dims}},
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"start_id", "num_tiles"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/batch_tiles),
        .advanced_options =
            {
                // Per-core: the id_per_dim seed.
                .num_runtime_varargs = num_dims,
                // Broadcast: num_unpadded_tiles then num_padded_tiles, one entry per dimension each.
                .num_common_runtime_varargs = num_dims * 2,
            },
    };

    KernelSpec writer{
        .unique_id = TILE_WRITER,
        .source = batch_tiles ? "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
                                "writer_unary_interleaved_start_id_batched.cpp"
                              : "ttnn/cpp/ttnn/operations/data_movement/slice/device/kernels/dataflow/"
                                "writer_unary_interleaved_start_id.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = TILE_IN,
                    .accessor_name = "out",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = OUTPUT,
                    .accessor_name = "dst",
                },
            },
        .compile_time_args = batch_tiles ? KernelSpec::CompileTimeArgs{{"pages_per_batch", tiles_per_batch}}
                                         : KernelSpec::CompileTimeArgs{},
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"num_pages", "start_id"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/batch_tiles),
    };

    // A row-free program serves every input row count, and every output row
    // count where slice_tile_program_fills_grid holds, so its tensors may
    // differ from these in shape. Interleaved tiles keep their accessors at any
    // shape.
    TensorSpecRelaxations relaxations;
    relaxations.dynamic_tensor_shape = row_free;

    ProgramSpec spec{
        .name = "slice_tile",
        .kernels = {std::move(reader), std::move(writer)},
        .dataflow_buffers = {std::move(dfb_in)},
        .scratchpads = {std::move(id_per_dim_scratch)},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec(), .relaxations = relaxations},
                TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec(), .relaxations = relaxations},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {TILE_READER, TILE_WRITER},
                    .target_nodes = all_cores,
                },
            },
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

SliceTileProgramFactory::cached_program_t SliceTileProgramFactory::create(
    const SliceParams& args, const SliceInputs& tensor_args, Tensor& output) {
    auto artifacts = create_program_artifacts(args, tensor_args, output);
    tt::tt_metal::Program program(*tensor_args.input.device(), artifacts.spec);
    program.set_program_run_args(artifacts.run_params);
    // Outside the row-free case the cache key includes the full input/output
    // geometry, slice bounds and core grid. Reuse the resulting work
    // assignments, but re-apply them on hits to preserve scalar restoration
    // (#52651); a row-free hit recomputes them instead.
    // Do not retain non-owning references to the miss's tensors after this call.
    artifacts.run_params.tensor_args.clear();
    return {
        std::move(program),
        {.run_args = std::move(artifacts.run_params),
         .all_cores = std::get<CoreRangeSet>(artifacts.spec.work_units.front().target_nodes)}};
}

void SliceTileProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const SliceParams& args, const SliceInputs& tensor_args, Tensor& output) {
    using namespace ttnn::prim::slice_metal2;
    if (slice_tile_program_is_row_free(args, tensor_args)) {
        // The hash leaves the rows out, so the counts, start tiles and dims may
        // differ from the miss's.
        auto [all_cores, max_tiles_per_core, run_args] = slice_tile_run_args(args, tensor_args, output);
        TT_ASSERT(
            all_cores == cached_program.shared_variables.all_cores,
            "slice: a row-free cache hit split the work over other cores than the cached program's");
        cached_program.program.update_program_run_args(
            run_args, ttnn::device_operation::program_args_validation_mode());
        return;
    }
    auto& run_args = cached_program.shared_variables.run_args;
    run_args.tensor_args = {{INPUT, tensor_args.input.mesh_tensor()}, {OUTPUT, output.mesh_tensor()}};
    cached_program.program.update_program_run_args(run_args, ttnn::device_operation::program_args_validation_mode());
    run_args.tensor_args.clear();
}

}  // namespace ttnn::prim
