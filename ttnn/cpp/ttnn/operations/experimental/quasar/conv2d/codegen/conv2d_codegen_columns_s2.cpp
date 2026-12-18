// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Regime COLUMNS at stride 2 of the codegen conv2d: the program of a ColumnsPlan with Plan::columns_strided. The plan
// rule is columns_s2_choice (conv2d_codegen_plan.cpp); the column streams, the store's spec and the columns are the
// ColumnsPlan's own (conv2d_codegen_columns.hpp, conv2d_codegen_stream.hpp); the kernels are
// device/kernels_codegen/conv2d_columns_s2_compute.cpp and conv2d_columns_s2_move.cpp (their layout:
// conv2d_columns_s2.hpp, conv2d_columns_store.hpp) and, for the weights, LANES' reader and sender.
//
// The call: a 1x1 window at stride 2 on a tiled input in L1 whose weights are too many for every core to take them
// all. The output's channel tiles are dealt to the grid's columns, a weight stream each; every core computes a part
// of the output's tile-rows on its column's channel tiles, a pair of them a sweep; every core that holds a shard of
// the input copies its even sticks row-major into its store first (the twin); a core gathers the band of its part
// from the twins and packs into its store (the staging); the core of each shard of the output reads its tile-row
// from the stagings.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_columns.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_lanes.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"

namespace ttnn::prim {

namespace {

namespace cg = ttnn::operations::experimental::quasar::conv2d_codegen;
using cg::i64;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::TensorParamName;

// The kernels' directory, the compute kernel's id and the helpers that write a kernel's arguments, bind its tensors and
// name a launch's tensors: those of both plans at stride 2 (conv2d_codegen_program_factory.hpp).
using conv2d_codegen_kernel_args::bind_named_tensors;
using conv2d_codegen_kernel_args::launch_tensor_args;
using conv2d_codegen_kernel_args::set_named_args;
using conv2d_codegen_kernel_args::u32_arg;
using conv2d_codegen_s2::kS2Compute;
using conv2d_codegen_s2::kS2KernelDir;
// The movers: one kernel on the cores that only compute, and one on the injectors.
constexpr const char* kS2Move = "move";
constexpr const char* kS2InjectorMove = "move_i";

// The cores of a height-sharded tensor in L1 in tile layout, in its shards' order, and its shard's rows.
std::pair<std::vector<CoreCoord>, i64> s2_shards(const Tensor& tensor, const char* what) {
    const auto& memory = tensor.memory_config();
    TT_FATAL(
        memory.buffer_type() == tt::tt_metal::BufferType::L1 &&
            memory.memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED &&
            memory.shard_spec().has_value() && tensor.layout() == tt::tt_metal::Layout::TILE,
        "COLUMNS at stride 2: the {} is height-sharded in L1 in tile layout",
        what);
    const auto& shard = *memory.shard_spec();
    return {
        tt::tt_metal::corerange_to_cores(
            shard.grid, std::nullopt, shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR),
        static_cast<i64>(shard.shape[0])};
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenColumnsS2ProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    const cg::Geometry& geo = plan.geo;
    const i64 C = cg::kCompute;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    TT_FATAL(
        plan.kind == cg::PlanKind::Columns && plan.columns_strided && geo.kh == 1,
        "conv2d codegen: the program of COLUMNS at stride 2 takes a ColumnsPlan with a 1x1 window at stride 2");
    TT_FATAL(plan.columns_chain, "COLUMNS at stride 2: the plan's band comes down a chain");
    TT_FATAL(inputs.bias.has_value() && geo.has_bias, "COLUMNS at stride 2: the call has a bias");
    TT_FATAL(inputs.store.has_value(), "COLUMNS at stride 2: the route allocates the plan's store");
    TT_FATAL(!params.fp32_dest_acc_en, "COLUMNS at stride 2: a 16-bit accumulator");
    TT_FATAL(
        static_cast<i64>(weight.padded_shape()[2]) == geo.k_t() * cg::kTile &&
            static_cast<i64>(weight.padded_shape()[3]) == geo.n_t() * cg::kTile,
        "COLUMNS at stride 2: the prepared weight is {} x {}, the call's window {} x {}",
        weight.padded_shape()[2],
        weight.padded_shape()[3],
        geo.k_t() * cg::kTile,
        geo.n_t() * cg::kTile);
    cg::lanes_check_bank_runs(weight, "weight", geo.tile_bytes);
    cg::lanes_check_bank_runs(*inputs.bias, "bias", geo.tile_bytes);
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    TT_FATAL(
        static_cast<i64>(device->num_dram_channels()) == cg::kLanes,
        "COLUMNS at stride 2: the device has {} DRAM banks, a column's channel tiles are one of each of {}",
        device->num_dram_channels(),
        cg::kLanes);
    const std::vector<cg::Column> columns = cg::columns_of(plan, grid);

    // The shards: the input's, whole tile-rows each, and the output's, a tile-row each, both on the grid's first
    // cores row by row (shard h of either on the core of shard h of the store, which is on every core).
    std::vector<CoreCoord> holders;
    holders.reserve(geo.in_shard_cores.size());
    for (const auto& [x, y] : geo.in_shard_cores) {
        holders.emplace_back(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
    }
    const auto [in_cores, in_rows] = s2_shards(input, "input");
    const auto [out_cores, out_rows] = s2_shards(output, "output");
    TT_FATAL(
        in_rows == geo.in_shard_rows && in_rows % cg::kTile == 0 && in_cores.size() >= holders.size() &&
            std::equal(holders.begin(), holders.end(), in_cores.begin()),
        "COLUMNS at stride 2: an input shard of {} rows on {} cores, the plan's {} rows on its {} first cores",
        in_rows,
        in_cores.size(),
        geo.in_shard_rows,
        holders.size());
    const i64 homes = geo.m_t();  // the output's tile-rows: a shard each
    TT_FATAL(
        out_rows == cg::kTile && homes <= static_cast<i64>(holders.size()) &&
            static_cast<i64>(out_cores.size()) >= homes &&
            std::equal(out_cores.begin(), out_cores.begin() + homes, holders.begin()),
        "COLUMNS at stride 2: an output shard of {} rows on {} cores, the plan's one tile-row on the first {} of the "
        "input's cores",
        out_rows,
        out_cores.size(),
        homes);
    for (std::size_t m = 0; m < holders.size(); ++m) {
        TT_FATAL(
            holders[m] == CoreCoord(m % grid.x, m / grid.x),
            "COLUMNS at stride 2: shard {} on core ({}, {}), the plan's shards go row by row from the grid's first "
            "core",
            m,
            holders[m].x,
            holders[m].y);
    }
    TT_FATAL(
        inputs.store->tensor_spec() == cg::columns_store_spec(plan, grid, input.dtype()),
        "COLUMNS at stride 2: the store is not the plan's");
    const i64 tile_bytes =
        static_cast<i64>(tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input.dtype())));
    TT_FATAL(
        tile_bytes == geo.tile_bytes,
        "COLUMNS at stride 2: a tile of {} B, the plan's {} B",
        tile_bytes,
        geo.tile_bytes);

    tt::tt_metal::Group<tt::tt_metal::TensorParameter> tensor_parameters;
    tensor_parameters.push_back({.unique_id = TensorParamName{"input"}, .spec = input.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"weight"}, .spec = weight.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"bias"}, .spec = inputs.bias->tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"output"}, .spec = output.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"store"}, .spec = inputs.store->tensor_spec()});

    // The columns' streams: the injectors' reader and sender.
    const cg::ColumnStreams streams = cg::columns_streams(plan);
    TT_FATAL(
        streams.store_tiles() == plan.columns_stream_tiles(),
        "COLUMNS at stride 2: the streams take {} tiles of the store, the plan's {}",
        streams.store_tiles(),
        plan.columns_stream_tiles());
    const std::uint32_t nonce = cg::lanes_next_nonce();
    cg::ColumnStreamKernels stream = cg::column_stream_kernels(streams, columns, *device, nonce);

    // What the regime's own kernels know of the call (conv2d_columns_s2.hpp) and of the store's regions behind the
    // stream's (conv2d_columns_store.hpp).
    const std::vector<std::pair<std::string, i64>> columns_ct = {
        {"batch", geo.n},
        {"in_h", geo.h},
        {"in_w", geo.w},
        {"in_shard_sticks", geo.in_shard_rows},
        {"parts", plan.g_m},
        {"in_c_tiles", geo.c_in_t()},
        {"band_tiles", plan.columns_band_tiles()},
        {"stage_tiles", plan.columns_stage_tiles()},
        {"twin_tiles", plan.columns_twin_tiles()},
        {"columns_store_tiles", plan.columns_store_tiles()}};

    // The engines of every core: the pass where it holds a shard of the input, and its part's sweeps.
    KernelSpec compute{
        .unique_id = KernelSpecName{kS2Compute},
        .source = std::string(kS2KernelDir) + "conv2d_columns_s2_compute.cpp",
        .num_threads = u32_arg(C),
    };
    compute.hw_config = tt::tt_metal::ComputeHardwareConfig{
        .fpu_math_fidelity = params.math_fidelity,
        .sfpu_precision_mode =
            params.math_approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = false,
        .double_buffer_dest = true,
    };
    compute.compiler_options.defines = streams.defines();
    bind_named_tensors(compute, {"input", "store"});
    set_named_args(compute.compile_time_args, streams.store_args());
    set_named_args(compute.compile_time_args, columns_ct);
    set_named_args(compute.compile_time_args, {{"activation", static_cast<i64>(params.activation)}});
    compute.runtime_arg_schema.runtime_arg_names = {"in_rows", "part"};
    compute.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // The mover of a core: one hart.
    auto mover = [&](const std::string& id) {
        KernelSpec move{
            .unique_id = KernelSpecName{id},
            .source = std::string(kS2KernelDir) + "conv2d_columns_s2_move.cpp",
            .num_threads = 1,
        };
        move.hw_config = ttnn::create_writer_datamovement_config();
        move.compiler_options.defines = streams.defines();
        bind_named_tensors(move, {"output", "store"});
        set_named_args(move.compile_time_args, streams.store_args());
        set_named_args(move.compile_time_args, columns_ct);
        set_named_args(
            move.compile_time_args,
            {{"band_turns", static_cast<i64>(grid.x)},
             {"grid_columns", static_cast<i64>(grid.x)},
             {"chain_block_sticks", plan.columns_chain_block_sticks()},
             {"out_c_tiles", geo.n_t()}});
        move.runtime_arg_schema.runtime_arg_names = {"part", "band_turn", "band_source", "band_next", "holder"};
        move.runtime_arg_schema.common_runtime_arg_names = {"nonce"};
        return move;
    };
    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    std::vector<KernelSpec> movers = {mover(kS2Move), mover(kS2InjectorMove)};
    std::vector<KernelRunArgs> mover_runs;
    for (const KernelSpec& move : movers) {
        mover_runs.push_back(KernelRunArgs{.kernel = move.unique_id});
        mover_runs.back().common_runtime_arg_values["nonce"] = nonce;
    }

    // Every core's kernels and their arguments.
    KernelRunArgs compute_run{.kernel = KernelSpecName{kS2Compute}};
    compute_run.common_runtime_arg_values["nonce"] = nonce;
    const i64 in_tile_rows = (geo.n * geo.h * geo.w + cg::kTile - 1) / cg::kTile;  // the input's tile-rows
    const i64 shard_tile_rows = geo.in_shard_rows / cg::kTile;
    std::map<CoreCoord, std::vector<std::string>> kernels_at;  // a core's kernels
    for (std::size_t j = 0; j < columns.size(); ++j) {
        const cg::Column& column = columns[j];
        bool injector_computes = false;
        for (i64 y = 0; y < plan.g_m; ++y) {
            const CoreCoord core(column.first.x, column.first.y + static_cast<std::size_t>(y));
            const bool injector = core == column.injector;
            injector_computes = injector_computes || injector;
            // the core's shard of the input and of the output (the first `homes` of the input's cores), or none
            const auto held = std::find(holders.begin(), holders.end(), core);
            const i64 shard = held == holders.end() ? -1 : static_cast<i64>(held - holders.begin());
            const i64 shard_rows =
                shard < 0 ? 0 : std::clamp<i64>(in_tile_rows - shard * shard_tile_rows, 0, shard_tile_rows);
            kernels_at[core] = {kS2Compute};
            compute_run.runtime_arg_values["in_rows"][core] = u32_arg(shard_rows);
            compute_run.runtime_arg_values["part"][core] = u32_arg(y);
            const std::size_t k = injector ? 1 : 0;
            kernels_at[core].push_back(movers[k].unique_id.get());
            mover_runs[k].runtime_arg_values["part"][core] = u32_arg(y);
            mover_runs[k].runtime_arg_values["band_turn"][core] =
                u32_arg(plan.columns_band_turn(static_cast<i64>(j), static_cast<i64>(grid.x)));
            // a chain: the store's shards of the core this one copies its band from (a head has none) and of the
            // core that copies from it (the last of a line has none)
            const i64 source = plan.columns_chain_source(static_cast<i64>(core.x), static_cast<i64>(core.y));
            const i64 next = plan.columns_chain_next(static_cast<i64>(core.x), static_cast<i64>(core.y));
            mover_runs[k].runtime_arg_values["band_source"][core] =
                source < 0 ? std::numeric_limits<std::uint32_t>::max() : u32_arg(source);
            mover_runs[k].runtime_arg_values["band_next"][core] =
                next < 0 ? std::numeric_limits<std::uint32_t>::max() : u32_arg(next);
            mover_runs[k].runtime_arg_values["holder"][core] =
                shard >= 0 && shard < homes ? u32_arg(shard) : std::numeric_limits<std::uint32_t>::max();
        }
        TT_FATAL(
            injector_computes,
            "COLUMNS at stride 2: the injector ({}, {}) is not a core of its column's parts",
            column.injector.x,
            column.injector.y);
        kernels_at[column.injector].push_back(cg::kColumnStreamRead);
        kernels_at[column.injector].push_back(cg::kColumnStreamSend);
    }
    // (a relayed column: the senders of the cores that pass the stream on; a core's one mover leaves them a hart)
    for (const CoreCoord& core : stream.relay_cores) {
        TT_FATAL(
            kernels_at.contains(core),
            "COLUMNS at stride 2: the relay ({}, {}) is no core of the plan",
            core.x,
            core.y);
        kernels_at[core].push_back(cg::kColumnStreamRelay);
    }
    for (const CoreCoord& holder : holders) {
        TT_FATAL(
            kernels_at.contains(holder),
            "COLUMNS at stride 2: the holder ({}, {}) has no engines' kernel for its pass",
            holder.x,
            holder.y);
    }

    // A work unit for each set of kernels: the cores that run exactly that set.
    std::map<std::vector<std::string>, std::vector<CoreCoord>> units;
    for (const auto& [core, ids] : kernels_at) {
        units[ids].push_back(core);
    }
    tt::tt_metal::Group<tt::tt_metal::WorkUnitSpec> work_units;
    for (auto& [ids, cores] : units) {
        std::string name;
        tt::tt_metal::Group<KernelSpecName> names;
        for (const auto& id : ids) {
            name += (name.empty() ? "" : "+") + id;
            names.push_back(KernelSpecName{id});
        }
        // (cores_to_set makes ranges of row runs: the cores in row-major order)
        std::sort(cores.begin(), cores.end(), [](const CoreCoord& a, const CoreCoord& b) {
            return a.y != b.y ? a.y < b.y : a.x < b.x;
        });
        work_units.push_back(tt::tt_metal::WorkUnitSpec{
            .name = name, .kernels = std::move(names), .target_nodes = cg::cores_to_set(cores)});
    }
    tt::tt_metal::Group<KernelSpec> kernels = {stream.read, stream.send};
    if (stream.relay) {
        kernels.push_back(*stream.relay);
    }
    for (KernelSpec& move : movers) {
        kernels.push_back(std::move(move));
    }
    kernels.push_back(compute);
    ProgramSpec spec{
        .name = "conv2d_columns_s2",
        .kernels = std::move(kernels),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(stream.read_run));
    run_args.kernel_run_args.push_back(std::move(stream.send_run));
    if (stream.relay) {
        run_args.kernel_run_args.push_back(std::move(stream.relay_run));
    }
    run_args.kernel_run_args.push_back(std::move(compute_run));
    for (KernelRunArgs& run : mover_runs) {
        run_args.kernel_run_args.push_back(std::move(run));
    }
    launch_tensor_args(run_args, inputs, output);
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs Conv2dCodegenColumnsS2ProgramFactory::override_runtime_arguments(
    const Conv2dCodegenParams& params,
    const Conv2dCodegenInputs& inputs,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // A cache hit: the tensors of this call, and its own nonce for every kernel.
    std::vector<std::string> ids = {cg::kColumnStreamRead, cg::kColumnStreamSend, kS2Compute, kS2Move, kS2InjectorMove};
    if (cg::column_streams_relay(cg::columns_streams(params.plan))) {
        ids.push_back(cg::kColumnStreamRelay);
    }
    return conv2d_codegen_kernel_args::cache_hit_run_args(ids, cg::lanes_next_nonce(), inputs, output);
}

}  // namespace ttnn::prim
