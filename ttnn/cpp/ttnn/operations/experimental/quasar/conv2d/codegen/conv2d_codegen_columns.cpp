// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_columns.hpp"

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
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_lanes.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

tt::tt_metal::MemoryConfig columns_output_memory_config(const Plan& plan) {
    std::vector<CoreCoord> holders;
    holders.reserve(plan.geo.in_shard_cores.size());
    for (const auto& [x, y] : plan.geo.in_shard_cores) {
        holders.emplace_back(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
    }
    const tt::tt_metal::ShardSpec shard(
        cores_to_set(holders),
        {static_cast<std::uint32_t>(plan.out_shard_rows()), static_cast<std::uint32_t>(plan.geo.n_t() * kTile)},
        tt::tt_metal::ShardOrientation::ROW_MAJOR);
    return tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard};
}

tt::tt_metal::TensorSpec columns_store_spec(const Plan& plan, const CoreCoord& grid, tt::tt_metal::DataType dtype) {
    // A shard of one tile's width and the store's tiles' height on every core of the grid.
    const std::uint32_t shard_rows = static_cast<std::uint32_t>(plan.columns_store_tiles() * kTile);
    const std::uint32_t cores = static_cast<std::uint32_t>(grid.x * grid.y);
    const tt::tt_metal::ShardSpec shard(
        tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1))),
        {shard_rows, static_cast<std::uint32_t>(kTile)},
        tt::tt_metal::ShardOrientation::ROW_MAJOR);
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1, 1, shard_rows * cores, static_cast<std::uint32_t>(kTile)}),
        tt::tt_metal::TensorLayout(
            dtype,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            tt::tt_metal::MemoryConfig{
                tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard}));
}

ColumnStreams columns_streams(const Plan& plan) {
    TT_FATAL(plan.kind == PlanKind::Columns, "conv2d codegen: the column streams are a ColumnsPlan's");
    return ColumnStreams{
        .k_tiles = plan.geo.k_t(),
        .bank_row_tiles = plan.geo.n_t() / kLanes,
        .run_tiles = plan.columns_run_tiles(),
        .groups = plan.columns_sweeps(),
        .tile_bytes = plan.geo.tile_bytes,
        .read_window = plan.lanes_read_window,
        .send_window = plan.lanes_send_window,
        .delivery = plan.columns_delivery,
        // (the 3x3 window at stride 2 takes its taps band by band: the stream brings their K tiles in that order)
        .tap_tiles = plan.columns_strided && plan.geo.kh != 1 ? plan.geo.c_in_t() : 0,
    };
}

std::vector<Column> columns_of(const Plan& plan, const CoreCoord& grid) {
    TT_FATAL(
        plan.kind == PlanKind::Columns && static_cast<i64>(grid.x) == plan.g_n &&
            static_cast<i64>(grid.y) == plan.g_m && grid.y >= 2,
        "conv2d codegen: a ColumnsPlan of {} columns of {} parts on a grid of {} x {} cores",
        plan.g_n,
        plan.g_m,
        grid.x,
        grid.y);
    std::vector<Column> columns;
    columns.reserve(grid.x);
    for (std::size_t j = 0; j < grid.x; ++j) {
        columns.push_back(Column{
            .injector = CoreCoord(j, grid.y - 1),
            .first = CoreCoord(j, 0),
            .last = CoreCoord(j, grid.y - 2),
            .bank_tile = static_cast<i64>(j) * plan.columns_sweeps() * plan.columns_run_tiles(),
        });
    }
    return columns;
}

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen

namespace ttnn::prim {

namespace {

namespace cg = ttnn::operations::experimental::quasar::conv2d_codegen;
using cg::i64;
using conv2d_codegen_kernel_args::bind_named_tensors;
using conv2d_codegen_kernel_args::launch_tensor_args;
using conv2d_codegen_kernel_args::set_named_args;
using conv2d_codegen_kernel_args::u32_arg;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::TensorParamName;

constexpr const char* kColumnsKernelDir = "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";
constexpr const char* kColumnsCompute = "compute";
constexpr const char* kColumnsMove = "move";
// An injector's mover of thread `thread`: a kernel of its own.
std::string columns_injector_mover(i64 thread) { return std::string(kColumnsMove) + "_i" + std::to_string(thread); }

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenColumnsProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    const cg::Geometry& geo = plan.geo;
    const i64 C = cg::kCompute;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    TT_FATAL(plan.kind == cg::PlanKind::Columns, "conv2d codegen: the COLUMNS program takes a ColumnsPlan");
    TT_FATAL(inputs.bias.has_value() && geo.has_bias, "COLUMNS: the call has a bias");
    TT_FATAL(inputs.store.has_value(), "COLUMNS: the route allocates the plan's store");
    TT_FATAL(!params.fp32_dest_acc_en, "COLUMNS: a 16-bit accumulator");
    TT_FATAL(
        static_cast<i64>(weight.padded_shape()[2]) == geo.k_t() * cg::kTile &&
            static_cast<i64>(weight.padded_shape()[3]) == geo.n_t() * cg::kTile,
        "COLUMNS: the prepared weight is {} x {}, the call's window {} x {}",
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
        "COLUMNS: the device has {} DRAM banks, a column's channel tiles are one of each of {}",
        device->num_dram_channels(),
        cg::kLanes);
    const std::vector<cg::Column> columns = cg::columns_of(plan, grid);

    // The shards: the input's (a tile-row each at stride 1, whole tile-rows at stride 2) and the output's, a
    // tile-row each, on the grid's first cores row by row; the store on every core.
    std::vector<CoreCoord> holders;
    holders.reserve(geo.in_shard_cores.size());
    for (const auto& [x, y] : geo.in_shard_cores) {
        holders.emplace_back(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
    }
    TT_FATAL(
        plan.columns_strided ? geo.kh != 1 && geo.sh == 2 && plan.columns_chain
                             : geo.in_shard_rows == cg::kTile && !plan.columns_chain,
        "conv2d codegen: the COLUMNS program takes the plan's 3x3 window: at stride 1 every core gathers its band, at "
        "stride 2 the bands come down a chain");
    for (const Tensor* tensor : {&input, static_cast<const Tensor*>(&output)}) {
        const auto& memory = tensor->memory_config();
        TT_FATAL(
            memory.buffer_type() == tt::tt_metal::BufferType::L1 &&
                memory.memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED &&
                memory.shard_spec().has_value() && tensor->layout() == tt::tt_metal::Layout::TILE,
            "COLUMNS: the input and the output are height-sharded in L1 in tile layout");
        const auto& shard = *memory.shard_spec();
        const auto cores = tt::tt_metal::corerange_to_cores(
            shard.grid, std::nullopt, shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
        const i64 rows = tensor == &input ? geo.in_shard_rows : cg::kTile;
        TT_FATAL(
            static_cast<i64>(shard.shape[0]) == rows && rows % cg::kTile == 0 && cores.size() >= holders.size() &&
                std::equal(holders.begin(), holders.end(), cores.begin()),
            "COLUMNS: a shard of {} rows on {} cores, the plan's {} rows on its {} first cores",
            shard.shape[0],
            cores.size(),
            rows,
            holders.size());
    }
    TT_FATAL(
        geo.m_t() <= static_cast<i64>(holders.size()),
        "COLUMNS: {} tile-rows of the output, a shard each on the first of the input's {} cores",
        geo.m_t(),
        holders.size());
    for (std::size_t m = 0; m < holders.size(); ++m) {
        TT_FATAL(
            holders[m] == CoreCoord(m % grid.x, m / grid.x),
            "COLUMNS: shard {} on core ({}, {}), the plan's shards go row by row from the grid's first core",
            m,
            holders[m].x,
            holders[m].y);
    }
    TT_FATAL(
        inputs.store->tensor_spec() == cg::columns_store_spec(plan, grid, input.dtype()),
        "COLUMNS: the store is not the plan's");
    const i64 tile_bytes =
        static_cast<i64>(tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input.dtype())));
    TT_FATAL(tile_bytes == geo.tile_bytes, "COLUMNS: a tile of {} B, the plan's {} B", tile_bytes, geo.tile_bytes);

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
        "COLUMNS: the streams take {} tiles of the store, the plan's {}",
        streams.store_tiles(),
        plan.columns_stream_tiles());
    const std::uint32_t nonce = cg::lanes_next_nonce();
    cg::ColumnStreamKernels stream = cg::column_stream_kernels(streams, columns, *device, nonce);

    // What the regime's own kernels know of the call (conv2d_columns.hpp) and of the store's regions behind the
    // stream's (conv2d_columns_store.hpp).
    const std::vector<std::pair<std::string, i64>> columns_ct = {
        {"batch", geo.n},
        {"in_h", geo.h},
        {"in_w", geo.w},
        {"stride", geo.sh},
        {"in_shard_sticks", geo.in_shard_rows},
        {"chain_block_sticks", plan.columns_chain_block_sticks()},
        {"parts", plan.g_m},
        {"in_c_tiles", geo.c_in_t()},
        {"band_tiles", plan.columns_band_tiles()},
        {"stage_tiles", plan.columns_stage_tiles()},
        {"twin_tiles", plan.columns_twin_tiles()},
        {"columns_store_tiles", plan.columns_store_tiles()}};

    // The engines of every core: its part's sweep, and the twin pass where it holds a shard of the input.
    KernelSpec compute{
        .unique_id = KernelSpecName{kColumnsCompute},
        .source = std::string(kColumnsKernelDir) + "conv2d_columns_compute.cpp",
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
    compute.runtime_arg_schema.runtime_arg_names = {"twin_rows", "part"};
    compute.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // The movers. Of a core that only computes: one kernel on every data-movement hart. Of an injector: a kernel of
    // one thread for each hart that its reader and sender leave.
    // (home_first, home_count: the output's shards on the kernel's cores, which are the input's shards' cores)
    const i64 upper_holders =
        std::min<i64>(static_cast<i64>(holders.size()), static_cast<i64>(grid.x) * (plan.g_m - 1));
    auto mover = [&](const std::string& id, i64 kernel_threads, i64 threads, i64 first_thread, bool injectors) {
        KernelSpec move{
            .unique_id = KernelSpecName{id},
            .source = std::string(kColumnsKernelDir) + "conv2d_columns_move.cpp",
            .num_threads = u32_arg(kernel_threads),
        };
        move.hw_config = ttnn::create_writer_datamovement_config();
        move.compiler_options.defines = streams.defines();
        bind_named_tensors(move, {"output", "store"});
        // The stream's harts on the kernel's cores, whose transaction ids the way home's (home_trids) keep clear of:
        // an injector's reader and sender (2), or the sender of a core that passes the stream on (1).
        const i64 stream_harts = injectors ? 2 : static_cast<i64>(cg::column_streams_relay(streams));
        set_named_args(move.compile_time_args, streams.store_args());
        set_named_args(move.compile_time_args, columns_ct);
        set_named_args(
            move.compile_time_args,
            {{"move_threads", threads},
             {"move_thread", first_thread},
             {"home_trids", injectors ? cg::kColumnsInjectorHomeTrids : cg::kColumnsHomeTrids},
             {"stream_harts", stream_harts},
             {"band_turns", static_cast<i64>(grid.x)},
             {"grid_columns", static_cast<i64>(grid.x)},
             {"home_first", injectors ? upper_holders : 0},
             {"home_count", injectors ? static_cast<i64>(holders.size()) - upper_holders : upper_holders},
             {"out_c_tiles", geo.n_t()}});
        move.runtime_arg_schema.runtime_arg_names = {"part", "band_turn", "band_source", "band_next", "holder"};
        move.runtime_arg_schema.common_runtime_arg_names = {"nonce"};
        return move;
    };
    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    // (a relayed column: a core that passes the stream on does so with a hart of its own, which its movers leave)
    const i64 move_threads = cg::kColumnsMoveThreads - (cg::column_streams_relay(streams) ? 1 : 0);
    std::vector<KernelSpec> movers = {mover(kColumnsMove, move_threads, move_threads, 0, false)};
    for (i64 t = 0; t < cg::kColumnsInjectorMoveThreads; ++t) {
        movers.push_back(mover(columns_injector_mover(t), 1, cg::kColumnsInjectorMoveThreads, t, true));
    }
    std::vector<KernelRunArgs> mover_runs;
    for (const KernelSpec& move : movers) {
        mover_runs.push_back(KernelRunArgs{.kernel = move.unique_id});
        mover_runs.back().common_runtime_arg_values["nonce"] = nonce;
    }

    // Every core's kernels and their arguments.
    KernelRunArgs compute_run{.kernel = KernelSpecName{kColumnsCompute}};
    compute_run.common_runtime_arg_values["nonce"] = nonce;
    // (a core's tile-rows of the input: those of its shard that the input has)
    const i64 in_tile_rows = (geo.n * geo.h * geo.w + cg::kTile - 1) / cg::kTile;
    const i64 shard_tile_rows = geo.in_shard_rows / cg::kTile;
    auto held_rows = [&](const CoreCoord& core) {
        const auto held = std::find(holders.begin(), holders.end(), core);
        return held == holders.end()
                   ? i64{0}
                   : std::clamp<i64>(
                         in_tile_rows - static_cast<i64>(held - holders.begin()) * shard_tile_rows, 0, shard_tile_rows);
    };
    std::map<CoreCoord, std::vector<std::string>> kernels_at;  // a core's kernels
    for (std::size_t j = 0; j < columns.size(); ++j) {
        const cg::Column& column = columns[j];
        bool injector_computes = false;
        for (i64 y = 0; y < plan.g_m; ++y) {
            const CoreCoord core(column.first.x, column.first.y + static_cast<std::size_t>(y));
            const bool injector = core == column.injector;
            injector_computes = injector_computes || injector;
            kernels_at[core] = {kColumnsCompute};
            compute_run.runtime_arg_values["twin_rows"][core] = u32_arg(held_rows(core));
            compute_run.runtime_arg_values["part"][core] = u32_arg(y);
            // the core's movers: the one kernel, or an injector's
            for (std::size_t k = injector ? 1 : 0; k < (injector ? movers.size() : 1); ++k) {
                kernels_at[core].push_back(movers[k].unique_id.get());
                mover_runs[k].runtime_arg_values["part"][core] = u32_arg(y);
                mover_runs[k].runtime_arg_values["band_turn"][core] =
                    u32_arg(plan.columns_band_turn(static_cast<i64>(j), static_cast<i64>(grid.x)));
                // a chain: the store's shards of the core this one copies its band from (a head has none) and of
                // the core that copies from it (the last of a line has none)
                const i64 source = plan.columns_chain_source(static_cast<i64>(core.x), static_cast<i64>(core.y));
                const i64 next = plan.columns_chain_next(static_cast<i64>(core.x), static_cast<i64>(core.y));
                mover_runs[k].runtime_arg_values["band_source"][core] =
                    source < 0 ? std::numeric_limits<std::uint32_t>::max() : u32_arg(source);
                mover_runs[k].runtime_arg_values["band_next"][core] =
                    next < 0 ? std::numeric_limits<std::uint32_t>::max() : u32_arg(next);
                // the core's shard of the output (the first of the input's shards' cores hold the output's), or
                // none
                const auto held = std::find(holders.begin(), holders.end(), core);
                const i64 shard = static_cast<i64>(held - holders.begin());
                const bool holds = held != holders.end() && shard < geo.m_t();
                // (a mover's kernel sizes its table of pieces for the shards on its own cores: home_first and
                // home_count above)
                TT_FATAL(
                    !holds || (injector ? shard >= upper_holders : shard < upper_holders),
                    "COLUMNS: shard {} of the output is on core ({}, {}), {} injector: its movers' kernel is built for "
                    "the shards {} {}",
                    shard,
                    core.x,
                    core.y,
                    injector ? "an" : "no",
                    injector ? "from" : "below",
                    upper_holders);
                mover_runs[k].runtime_arg_values["holder"][core] =
                    holds ? u32_arg(shard) : std::numeric_limits<std::uint32_t>::max();
            }
        }
        TT_FATAL(
            injector_computes,
            "COLUMNS: the injector ({}, {}) is not a core of its column's parts",
            column.injector.x,
            column.injector.y);
        kernels_at[column.injector].push_back(cg::kColumnStreamRead);
        kernels_at[column.injector].push_back(cg::kColumnStreamSend);
    }
    // (a relayed column: the senders of the cores that pass the stream on)
    for (const CoreCoord& core : stream.relay_cores) {
        TT_FATAL(kernels_at.contains(core), "COLUMNS: the relay ({}, {}) is no core of the plan", core.x, core.y);
        kernels_at[core].push_back(cg::kColumnStreamRelay);
    }
    for (const CoreCoord& holder : holders) {
        TT_FATAL(
            kernels_at.contains(holder),
            "COLUMNS: the holder ({}, {}) has no engines' kernel for its twin",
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
        .name = "conv2d_columns",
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

ProgramRunArgs Conv2dCodegenColumnsProgramFactory::override_runtime_arguments(
    const Conv2dCodegenParams& params,
    const Conv2dCodegenInputs& inputs,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // A cache hit: the tensors of this call, and its own nonce for every kernel.
    std::vector<std::string> ids = {cg::kColumnStreamRead, cg::kColumnStreamSend, kColumnsCompute, kColumnsMove};
    if (cg::column_streams_relay(cg::columns_streams(params.plan))) {
        ids.push_back(cg::kColumnStreamRelay);
    }
    for (i64 t = 0; t < cg::kColumnsInjectorMoveThreads; ++t) {
        ids.push_back(columns_injector_mover(t));
    }
    return conv2d_codegen_kernel_args::cache_hit_run_args(ids, cg::lanes_next_nonce(), inputs, output);
}

}  // namespace ttnn::prim
