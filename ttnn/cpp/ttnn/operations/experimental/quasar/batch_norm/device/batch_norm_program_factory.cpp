// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "batch_norm_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::prim::qsr {

using namespace tt::tt_metal;

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};
const TensorParamName MEAN{"mean"};
const TensorParamName VAR{"var"};
const TensorParamName WEIGHT{"weight"};
const TensorParamName BIAS{"bias"};

// Kernel and DFB names of one work unit. The program has up to two (see the work split), each with its own
// thread plan, so each gets its own kernels and rings; `suffix` keeps their names apart.
struct UnitNames {
    explicit UnitNames(const std::string& suffix) :
        reader("reader" + suffix),
        compute("compute" + suffix),
        writer("writer" + suffix),
        in("in" + suffix),
        eps("eps" + suffix),
        params("params" + suffix),
        scale("scale" + suffix),
        shift("shift" + suffix),
        tmp("tmp" + suffix),
        out("out" + suffix) {}

    KernelSpecName reader;
    KernelSpecName compute;
    KernelSpecName writer;
    DFBSpecName in;      // reader -> compute, the unit's tiles
    DFBSpecName eps;     // reader -> compute, one bf16 scalar tile per unit (explicit sync)
    DFBSpecName params;  // reader -> compute, var / weight / mean / bias of a channel at (0, 0) (explicit sync)
    DFBSpecName scale;   // compute self-loop: weight / sqrt(var + eps) at (0, 0)
    DFBSpecName shift;   // compute self-loop: bias - mean * scale, a full tile
    DFBSpecName tmp;     // compute self-loop: scratch of the scale / shift fold
    DFBSpecName out;     // compute -> writer
};

// Tiles [tile_start, tile_start + tiles) of the input for one node.
struct NodeTiles {
    CoreCoord core;
    uint32_t tile_start = 0;
    uint32_t tiles = 0;
};

constexpr const char* KERNEL_DIR = "ttnn/cpp/ttnn/operations/experimental/quasar/batch_norm/device/kernels/";

// Thread plan of a node from the work it gets. DM0 (DFB ISR) and DM1 (remapper) are reserved, leaving six DM
// harts; a kernel runs on 1, 2 or 4 threads. One compute unit per node keeps up with what DRAM delivers to the
// whole grid as long as the time goes into tiles. It does not when the time goes into folding the scale /
// shift of each plane, which costs as much as several tiles: with small planes a node gets more units, up to
// one per whole plane it holds, so that no two units of a node fold the same plane. Every reader hart feeds
// one unit (R == C): a unit then folds only when its own tile enters another plane
// (kernels/batch_norm_common.hpp).
ThreadPlan thread_plan_for(uint32_t tiles_per_node, uint32_t tiles_per_plane) {
    const uint32_t wanted = tiles_per_plane <= 9 ? 4 : (tiles_per_plane <= 16 ? 2 : 1);
    const uint32_t units = std::min(wanted, std::bit_floor(std::max(1u, tiles_per_node / tiles_per_plane)));
    return ThreadPlan{.reader = units, .compute = units, .writer = std::min(units, 2u)};
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::ProgramArtifacts BatchNormProgramFactory::create_program_artifacts(
    const BatchNormParams& operation_attributes, const BatchNormInputs& tensor_args, Tensor& tensor_return_value) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    using namespace tt::constants;

    const Tensor& input = tensor_args.input;
    const Tensor& output = tensor_return_value;
    const Tensor& mean = tensor_args.running_mean;
    const Tensor& var = tensor_args.running_var;
    const auto& weight = tensor_args.weight;
    const auto& bias = tensor_args.bias;
    auto* device = input.device();

    // ---- Geometry ----
    // The unit of work is one tile. Tiles are numbered plane * HtWt + t with plane = n * channels + c, which
    // is the input / output page; the parameter page of a tile is its channel.
    const auto& padded = input.padded_shape();
    const uint32_t N = padded[0];
    const uint32_t channels = padded[1];
    const uint32_t HtWt = (padded[2] / TILE_HEIGHT) * (padded[3] / TILE_WIDTH);
    const uint32_t num_tiles = N * channels * HtWt;
    const float eps = operation_attributes.eps;
    const bool fp32_dest_acc_en = ttnn::get_fp32_dest_acc_en(operation_attributes.compute_kernel_config);
    // Tiles per DST acquire, at most: Quasar's double-buffered DST holds 4 fp32 tiles (8 in 16-bit mode).
    constexpr uint32_t block_size = 4;
    // Entries of dfb::params per fold of a unit: var, mean, and weight / bias when given.
    const uint32_t params_per_fold = 2 + (weight.has_value() ? 1 : 0) + (bias.has_value() ? 1 : 0);

    // ---- Formats ----
    const tt::DataFormat in_df = datatype_to_dataformat_converter(input.dtype());
    const tt::DataFormat out_df = datatype_to_dataformat_converter(output.dtype());
    const tt::DataFormat param_df = datatype_to_dataformat_converter(mean.dtype());
    // Intermediates never use an MX format (the unpacker expands MX to Float16_b): non-fp32 stats are Float16_b.
    // The mean / var / weight / bias parameters stay BFLOAT16 (validated). UNVERIFIED on device.
    const tt::DataFormat stats_df = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const tt::DataFormat eps_df = tt::DataFormat::Float16_b;  // generate_bcast_unary_scalar writes bf16
    const auto& tile = input.tensor_spec().tile();
    auto tile_bytes = [&](tt::DataFormat df) { return tile.get_tile_size(df); };

    // ---- Work split over the compute grid ----
    // Every tile goes to exactly one compute unit of one node. The units of a node work in lock-step: the
    // STRIDED rings hand tiles to (and take them from) the units of a hart's group in a fixed rotation, so
    // all units of a node must have the same number of tiles. Tiles are therefore dealt in groups of C, one
    // tile per unit, and a node of the main work unit gets a whole number of groups (each unit a run of
    // consecutive tiles). The tiles left over (fewer than C) go to one more node with a single unit.
    const auto grid = device->compute_with_storage_grid_size();
    const std::vector<CoreCoord> grid_cores =
        corerange_to_cores(CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})), std::nullopt, true);
    const uint32_t num_nodes = static_cast<uint32_t>(grid_cores.size());
    const ThreadPlan single_unit{.reader = 1, .compute = 1, .writer = 1};
    ThreadPlan main_plan =
        operation_attributes.threads.value_or(thread_plan_for((num_tiles + num_nodes - 1) / num_nodes, HtWt));
    uint32_t num_groups = num_tiles / main_plan.compute;
    uint32_t leftover_tiles = num_tiles % main_plan.compute;
    if (num_groups > 0 && leftover_tiles > 0 && num_nodes < 2) {
        // No node for the leftover work unit: one unit takes every tile instead.
        main_plan = single_unit;
        num_groups = num_tiles;
        leftover_tiles = 0;
    }
    const uint32_t num_main_nodes = std::min(num_groups, num_nodes - (leftover_tiles > 0 ? 1 : 0));
    std::vector<NodeTiles> main_nodes;
    uint32_t next_tile = 0;
    uint32_t next_node = 0;
    for (uint32_t i = 0; i < num_main_nodes; ++i) {
        const uint32_t groups = num_groups / num_main_nodes + (i < num_groups % num_main_nodes ? 1 : 0);
        const uint32_t tiles = groups * main_plan.compute;
        main_nodes.push_back({.core = grid_cores[next_node++], .tile_start = next_tile, .tiles = tiles});
        next_tile += tiles;
    }
    std::vector<NodeTiles> leftover_nodes;
    if (leftover_tiles > 0) {
        leftover_nodes.push_back({.core = grid_cores[next_node++], .tile_start = next_tile, .tiles = leftover_tiles});
        next_tile += leftover_tiles;
    }
    TT_FATAL(next_tile == num_tiles, "batch_norm: work split covers {} of {} tiles", next_tile, num_tiles);

    // ---- ProgramSpec / ProgramRunArgs ----
    ProgramSpec spec;
    spec.name = "quasar_batch_norm";
    ProgramRunArgs run_args;

    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = MEAN, .spec = mean.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = VAR, .spec = var.tensor_spec()});
    if (weight.has_value()) {
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = WEIGHT, .spec = weight->tensor_spec()});
    }
    if (bias.has_value()) {
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = BIAS, .spec = bias->tensor_spec()});
    }

    // One work unit: its kernels, rings and per-node runtime args. `steps_per_unit`: the fewest tiles a unit
    // of these nodes gets.
    auto add_work_unit = [&](const std::string& suffix,
                             const ThreadPlan& plan,
                             uint32_t steps_per_unit,
                             const std::vector<NodeTiles>& nodes) {
        const UnitNames names(suffix);
        const uint32_t R = plan.reader;
        const uint32_t C = plan.compute;
        const uint32_t Wr = plan.writer;

        // ---- Windows ----
        // dfb::in and dfb::out have a window of 2 * batch tiles per unit: one half is the DM0 ISR credit batch
        // in flight, and the ISR hands tiles on a batch at a time. The reader pushes a fold's parameters
        // before the tiles they belong to, so while a batch of dfb::in fills, the parameters of every fold in
        // it wait in dfb::params. The batch is therefore no longer than the steps between two folds of a unit
        // (a plane when a hart feeds one unit; possibly one step when it feeds several, which fold together),
        // which bounds the folds outstanding in a window to three. dfb::params holds four.
        // A unit's stream need not be a whole number of batches: dfb::in is the reader's only implicit-sync
        // ring and dfb::out the compute's, so the end-of-stream top-up in ~DataflowBuffer() has nothing to
        // wait for.
        const uint32_t steps_per_fold = R == C ? HtWt : 1;
        const uint32_t batch = std::bit_floor(std::min({4u, std::max(1u, steps_per_unit), steps_per_fold}));
        const uint32_t window = 2 * batch;
        constexpr uint32_t folds_held = 4;

        // DFBs. num_entries = per-unit capacity x units: STRIDED rings slice into one sub-ring per consumer
        // unit (stride C); compute self-loops are per-unit intra rings.
        auto dfb = [&](const DFBSpecName& name, tt::DataFormat df, uint32_t capacity_per_thread) {
            return DataflowBufferSpec{
                .unique_id = name,
                .entry_size = tile_bytes(df),
                .num_entries = capacity_per_thread * C,
                .data_format_metadata = df,
                .tile_format_metadata = tile,
            };
        };
        spec.dataflow_buffers.push_back(dfb(names.in, in_df, window));
        spec.dataflow_buffers.push_back(dfb(names.eps, eps_df, 1));
        spec.dataflow_buffers.push_back(dfb(names.params, param_df, folds_held * params_per_fold));
        spec.dataflow_buffers.push_back(dfb(names.scale, stats_df, 1));
        spec.dataflow_buffers.push_back(dfb(names.shift, stats_df, 1));
        spec.dataflow_buffers.push_back(dfb(names.tmp, stats_df, 1));
        spec.dataflow_buffers.push_back(dfb(names.out, out_df, window));

        KernelSpec::CompilerOptions::Defines affine_defines;
        if (weight.has_value()) {
            affine_defines.emplace("FUSE_WEIGHT", "1");
        }
        if (bias.has_value()) {
            affine_defines.emplace("FUSE_BIAS", "1");
        }

        // Reader: implicit sync on dfb::in; eps is RISC-filled and the parameters are short reads, both
        // pushed explicitly.
        Group<TensorBinding> reader_tensors{
            TensorBinding{INPUT, "input"}, TensorBinding{MEAN, "mean"}, TensorBinding{VAR, "var"}};
        if (weight.has_value()) {
            reader_tensors.push_back(TensorBinding{WEIGHT, "weight"});
        }
        if (bias.has_value()) {
            reader_tensors.push_back(TensorBinding{BIAS, "bias"});
        }
        auto reader_hw = ttnn::create_reader_datamovement_config();
        reader_hw.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{
            .disable_dfb_implicit_sync_for = Group<DFBSpecName>{names.eps, names.params}};
        KernelSpec reader{
            .unique_id = names.reader,
            .source = std::string(KERNEL_DIR) + "dataflow/reader_batch_norm.cpp",
            .num_threads = R,
            .compiler_options = {.defines = affine_defines},
            .dfb_bindings =
                {ProducerOf(names.in, "in"), ProducerOf(names.eps, "eps"), ProducerOf(names.params, "params")},
            .tensor_bindings = reader_tensors,
            .compile_time_args =
                {{"HtWt", HtWt}, {"channels", channels}, {"compute_threads", C}, {"reader_threads", R}},
            .runtime_arg_schema = {.runtime_arg_names = {"tile_start", "num_tiles", "eps"}},
            .hw_config = reader_hw,
        };

        // Compute: C units.
        auto compute_hw = ttnn::to_compute_hardware_config(operation_attributes.compute_kernel_config);
        if (stats_df == tt::DataFormat::Float32) {
            for (const auto& name : {names.scale, names.shift, names.tmp}) {
                compute_hw.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
            }
        }
        KernelSpec compute{
            .unique_id = names.compute,
            .source = std::string(KERNEL_DIR) + "compute/batch_norm.cpp",
            .num_threads = C,
            .compiler_options = {.defines = affine_defines},
            .dfb_bindings =
                {
                    ConsumerOf(names.in, "in"),
                    ConsumerOf(names.eps, "eps"),
                    ConsumerOf(names.params, "params"),
                    ProducerOf(names.scale, "scale"),
                    ConsumerOf(names.scale, "scale"),
                    ProducerOf(names.shift, "shift"),
                    ConsumerOf(names.shift, "shift"),
                    ProducerOf(names.tmp, "tmp"),
                    ConsumerOf(names.tmp, "tmp"),
                    ProducerOf(names.out, "out"),
                },
            .compile_time_args =
                {{"HtWt", HtWt},
                 {"block_size", block_size},
                 {"window", window},
                 {"compute_threads", C},
                 {"reader_threads", R}},
            .runtime_arg_schema = {.runtime_arg_names = {"tile_start", "num_tiles"}},
            .hw_config = compute_hw,
        };

        // Writer: hart w drains units w, w+Wr, ... in rotation (STRIDED out ring, C producers / Wr consumers).
        KernelSpec writer{
            .unique_id = names.writer,
            .source = std::string(KERNEL_DIR) + "dataflow/writer_batch_norm.cpp",
            .num_threads = Wr,
            .dfb_bindings = {ConsumerOf(names.out, "out")},
            .tensor_bindings = {TensorBinding{OUTPUT, "output"}},
            .compile_time_args = {{"compute_threads", C}},
            .runtime_arg_schema = {.runtime_arg_names = {"tile_start", "num_tiles"}},
            .hw_config = ttnn::create_writer_datamovement_config(),
        };

        std::vector<CoreCoord> cores;
        KernelRunArgs reader_run_args{.kernel = names.reader};
        KernelRunArgs compute_run_args{.kernel = names.compute};
        KernelRunArgs writer_run_args{.kernel = names.writer};
        for (const auto& node : nodes) {
            cores.push_back(node.core);
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                node.core,
                {{"tile_start", node.tile_start}, {"num_tiles", node.tiles}, {"eps", std::bit_cast<uint32_t>(eps)}});
            AddRuntimeArgsForNode(
                compute_run_args.runtime_arg_values,
                node.core,
                {{"tile_start", node.tile_start}, {"num_tiles", node.tiles}});
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                node.core,
                {{"tile_start", node.tile_start}, {"num_tiles", node.tiles}});
        }

        spec.kernels.push_back(std::move(reader));
        spec.kernels.push_back(std::move(compute));
        spec.kernels.push_back(std::move(writer));
        spec.work_units.push_back(WorkUnitSpec{
            .name = "wu" + suffix,
            .kernels = {names.reader, names.compute, names.writer},
            .target_nodes = CoreRangeSet(ttsl::Span<const CoreCoord>(cores)),
        });
        run_args.kernel_run_args.push_back(std::move(reader_run_args));
        run_args.kernel_run_args.push_back(std::move(compute_run_args));
        run_args.kernel_run_args.push_back(std::move(writer_run_args));
    };

    if (!main_nodes.empty()) {
        add_work_unit("", main_plan, num_groups / num_main_nodes, main_nodes);
    }
    if (!leftover_nodes.empty()) {
        add_work_unit("_leftover", single_unit, leftover_tiles, leftover_nodes);
    }

    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());
    run_args.tensor_args.emplace(MEAN, mean.mesh_tensor());
    run_args.tensor_args.emplace(VAR, var.mesh_tensor());
    if (weight.has_value()) {
        run_args.tensor_args.emplace(WEIGHT, weight->mesh_tensor());
    }
    if (bias.has_value()) {
        run_args.tensor_args.emplace(BIAS, bias->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim::qsr
