// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The program of a LanesPlan at stride 2 on the cores of the output's shards: a 1x1 window at stride 2 on a tiled input
// in L1.
//
// The input's shards and the output's are on other cores and of other heights, and the window reads one stick in
// four. So the call runs in three steps, all in one program without a dataflow buffer:
//   1. the NEOs of every core that holds input (a source) copy the even sticks, the ones the window reads, into the
//      export of the core's store (kernels' conv2d_lanes_s2.hpp has the export, the band and the store);
//   2. one hart of every core that holds tile-rows of the output (a holder) gathers the sticks its positions read
//      from the sources' exports into its own band;
//   3. the holders' NEOs run the LanesPlan's passes on the band, the weights reaching them as the LanesPlan's streams
//      (one stream, or two lanes from one sender: conv2d_codegen_lanes.hpp), and pack into the output's shards, which
//      are the native op's.

#include <algorithm>
#include <array>
#include <cstdint>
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
#include "ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes_s2_gather_args.hpp"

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
// The other kernels' ids. The lanes' own are the LanesPlan's.
constexpr const char* kS2Read = "read";
constexpr const char* kS2Send = "send";
constexpr const char* kS2Forward = "forward";
constexpr const char* kS2Gather = "gather";
constexpr i64 kS2ChannelStep = 2;
constexpr i64 kS2FirstSendTrid = 2;
// The sources a holder's positions lie in, at most (the gather's arguments name that many:
// conv2d_lanes_s2_gather_args.hpp), the units (a row group's tile-rows) whose reads a gather hart keeps in flight,
// and the bytes of one of its reads at most.
constexpr i64 kS2MostSources = lanes_s2_gather::kMostSources;
constexpr i64 kS2GatherWindow = 2;
constexpr i64 kS2GatherReadBytes = 8192;

// The kernels of a plan's program, by id (the order of ProgramRunArgs::kernel_run_args).
std::vector<std::string> s2_kernel_ids(const cg::Plan& plan) {
    std::vector<std::string> ids = {kS2Read, kS2Compute, kS2Gather, kS2Send};
    if (plan.lanes_mode == cg::LanesMode::OneSender) {
        ids.push_back(kS2Forward);
    }
    return ids;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenLanesS2ProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    const cg::Geometry& geo = plan.geo;
    const i64 C = cg::kCompute;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    TT_FATAL(
        plan.kind == cg::PlanKind::Lanes && plan.lanes_strided,
        "conv2d codegen: the program of LANES at stride 2 takes a LanesPlan at stride 2");
    TT_FATAL(
        plan.lanes_mode == cg::LanesMode::OneStream || plan.lanes_mode == cg::LanesMode::OneSender,
        "LANES at stride 2: one stream, or two lanes from one sender");
    TT_FATAL(geo.taps() == 1, "LANES at stride 2: a 1x1 window");
    TT_FATAL(inputs.bias.has_value() && geo.has_bias, "LANES at stride 2: the call has a bias");
    TT_FATAL(inputs.store.has_value(), "LANES at stride 2: the route allocates the plan's store");
    TT_FATAL(!params.fp32_dest_acc_en, "LANES at stride 2: a 16-bit accumulator");
    TT_FATAL(
        static_cast<i64>(weight.padded_shape()[2]) == geo.k_t() * cg::kTile &&
            static_cast<i64>(weight.padded_shape()[3]) == geo.n_t() * cg::kTile,
        "LANES at stride 2: the prepared weight is {} x {}, the call's window {} x {}",
        weight.padded_shape()[2],
        weight.padded_shape()[3],
        geo.k_t() * cg::kTile,
        geo.n_t() * cg::kTile);
    cg::lanes_check_bank_runs(weight, "weight", geo.tile_bytes);
    cg::lanes_check_bank_runs(*inputs.bias, "bias", geo.tile_bytes);
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    TT_FATAL(
        static_cast<i64>(grid.x) == cg::kLanesGridX && static_cast<i64>(grid.y) == cg::kLanesGridY,
        "LANES at stride 2: a grid of {} x {} cores, the plan is made for {} x {}",
        grid.x,
        grid.y,
        cg::kLanesGridX,
        cg::kLanesGridY);
    const cg::LanesMap map = cg::lanes_map(plan, *device);
    const std::vector<CoreCoord>& holders = map.holders;  // the cores that hold tile-rows of the output

    // The shards: the input's as the plan read them, the output's the plan's (the native op's), the store's.
    TT_FATAL(
        input.layout() == tt::tt_metal::Layout::TILE && output.layout() == tt::tt_metal::Layout::TILE &&
            input.memory_config().shard_spec().has_value() &&
            static_cast<i64>(input.memory_config().shard_spec()->shape[0]) == geo.in_shard_rows,
        "LANES at stride 2: the input is in tile layout in shards of {} rows",
        geo.in_shard_rows);
    // (the same shards on the same cores in the same order: a core set may be written as other ranges)
    const auto shard_cores_of = [](const tt::tt_metal::ShardSpec& shard) {
        return tt::tt_metal::corerange_to_cores(
            shard.grid, std::nullopt, shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
    };
    const tt::tt_metal::MemoryConfig plan_memory = cg::lanes_output_memory_config(plan);
    TT_FATAL(
        output.memory_config().shard_spec().has_value() &&
            output.memory_config().shard_spec()->shape == plan_memory.shard_spec()->shape &&
            shard_cores_of(*output.memory_config().shard_spec()) == shard_cores_of(*plan_memory.shard_spec()),
        "LANES at stride 2: the output is not in the plan's shards");
    TT_FATAL(
        inputs.store->tensor_spec() == cg::lanes_store_spec(plan, grid, input.dtype()),
        "LANES at stride 2: the store is not the plan's");
    const i64 tile_bytes =
        static_cast<i64>(tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input.dtype())));
    TT_FATAL(
        tile_bytes == geo.tile_bytes, "LANES at stride 2: a tile of {} B, the plan's {} B", tile_bytes, geo.tile_bytes);

    tt::tt_metal::Group<tt::tt_metal::TensorParameter> tensor_parameters;
    tensor_parameters.push_back({.unique_id = TensorParamName{"input"}, .spec = input.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"weight"}, .spec = weight.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"bias"}, .spec = inputs.bias->tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"output"}, .spec = output.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"store"}, .spec = inputs.store->tensor_spec()});

    // What the lanes' kernels know of the store (conv2d_lanes.hpp: its first tiles, the streams' part: no tile-row is
    // spread to another core here), and what the kernels at stride 2 know beside (conv2d_lanes_s2.hpp).
    TT_FATAL(
        !plan.lanes_spread && plan.lanes_foreign_rows() == 0,
        "LANES at stride 2: the lanes' spread is not for this plan");
    const std::vector<std::pair<std::string, i64>> store_ct = {
        {"k_tiles", geo.k_t()},
        {"groups", plan.lanes_groups()},
        {"streams", plan.lanes_streams()},
        {"part_tiles", plan.lanes_part_tiles()},
        {"part_banks", plan.lanes_part_banks()},
        {"tile_bytes", tile_bytes},
        {"store_tiles", plan.lanes_stream_store_tiles()},
        {"foreign_rows", 0},
        {"spread_groups", 0},
        {"in_row_tiles", geo.c_in_t()},
        {"out_row_tiles", geo.n_t()},
        {"turn_tiles", cg::kLanesTurnTiles},
        {"neos", C}};
    const std::vector<std::pair<std::string, i64>> s2_ct = {
        {"in_w", geo.w},
        {"in_h", geo.h},
        {"in_shard_sticks", geo.in_shard_rows},
        {"out_rows", plan.lanes_out_rows},
        {"export_rows", plan.lanes_export_rows()},
        {"band_rows", plan.lanes_band_rows()},
        {"s2_store_tiles", plan.lanes_store_tiles()}};
    // The engines of a source and of a holder.
    KernelSpec compute{
        .unique_id = KernelSpecName{kS2Compute},
        .source = std::string(kS2KernelDir) + "conv2d_lanes_s2_compute.cpp",
        .num_threads = u32_arg(C),
    };
    compute.hw_config = tt::tt_metal::ComputeHardwareConfig{
        .fpu_math_fidelity = params.math_fidelity,
        .sfpu_precision_mode =
            params.math_approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = false,
        .double_buffer_dest = true,
    };
    bind_named_tensors(compute, {"input", "output", "store"});
    set_named_args(compute.compile_time_args, store_ct);
    set_named_args(compute.compile_time_args, s2_ct);
    set_named_args(compute.compile_time_args, {{"activation", static_cast<i64>(params.activation)}});
    compute.runtime_arg_schema.runtime_arg_names = {"rows", "own_lane", "in_rows"};
    compute.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // A holder's gather hart.
    KernelSpec gather{
        .unique_id = KernelSpecName{kS2Gather},
        .source = std::string(kS2KernelDir) + "conv2d_lanes_s2_gather.cpp",
        .num_threads = 1,
    };
    gather.hw_config = ttnn::create_reader_datamovement_config();
    bind_named_tensors(gather, {"store"});
    set_named_args(gather.compile_time_args, store_ct);
    set_named_args(gather.compile_time_args, s2_ct);
    set_named_args(
        gather.compile_time_args, {{"gather_window", kS2GatherWindow}, {"gather_read_bytes", kS2GatherReadBytes}});
    // (the words of conv2d_lanes_s2_gather_args.hpp)
    gather.runtime_arg_schema.runtime_arg_names = {"shape", "place", "sources01", "sources23"};
    gather.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // The injector's reader and its sender (the LanesPlan's kernels as they are).
    KernelSpec read{
        .unique_id = KernelSpecName{kS2Read},
        .source = std::string(kS2KernelDir) + "conv2d_lanes_read.cpp",
        .num_threads = 1,
    };
    read.hw_config = ttnn::create_reader_datamovement_config();
    bind_named_tensors(read, {"weight", "bias", "store"});
    set_named_args(read.compile_time_args, store_ct);
    set_named_args(read.compile_time_args, {{"read_window", plan.lanes_read_window}});
    read.runtime_arg_schema.runtime_arg_names = {"stream"};
    read.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    KernelSpec send{
        .unique_id = KernelSpecName{kS2Send},
        .source = std::string(kS2KernelDir) + "conv2d_lanes_send.cpp",
        .num_threads = 1,
    };
    send.hw_config = ttnn::create_writer_datamovement_config();
    bind_named_tensors(send, {"store"});
    set_named_args(send.compile_time_args, store_ct);
    set_named_args(
        send.compile_time_args,
        {{"send_window", plan.lanes_send_window}, {"send_trid", kS2FirstSendTrid}, {"proof_lag", 0}});
    send.runtime_arg_schema.runtime_arg_names = {"stream", "rect"};
    send.runtime_arg_schema.common_runtime_arg_names = {"nonce"};
    // The one sender's forwarder of the feeder's lane (conv2d_codegen_lanes.cpp).
    KernelSpec forward = send;
    forward.unique_id = KernelSpecName{kS2Forward};
    set_named_args(forward.compile_time_args, {{"send_trid", kS2FirstSendTrid + 1}, {"proof_lag", 1}});

    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    const bool one_sender = plan.lanes_mode == cg::LanesMode::OneSender;
    const std::uint32_t nonce = cg::lanes_next_nonce();
    const std::vector<std::string> ids = s2_kernel_ids(plan);
    std::map<std::string, KernelRunArgs> runs;
    for (const auto& id : ids) {
        runs[id] = KernelRunArgs{.kernel = KernelSpecName{id}};
        runs[id].common_runtime_arg_values["nonce"] = nonce;
    }
    std::map<CoreCoord, std::vector<std::string>> kernels_at;  // a core's kernels

    // The injectors (conv2d_codegen_lanes.cpp: one stream from one core to the whole grid; or the one sender, which
    // reads one bank and sends both lanes, and its feeder, which reads the other and sends it to the one sender).
    const CoreCoord whole_first(0, 0), whole_last(grid.x - 1, grid.y - 1);
    for (i64 stream = 0; stream < plan.lanes_streams(); ++stream) {
        const CoreCoord& core = map.injector[stream];
        kernels_at[core].push_back(kS2Read);
        runs[kS2Read].runtime_arg_values["stream"][core] = u32_arg(stream);
        kernels_at[core].push_back(kS2Send);
        runs[kS2Send].runtime_arg_values["stream"][core] = u32_arg(stream);
        if (one_sender && core != *map.sender) {
            runs[kS2Send].runtime_arg_values["rect"][core] = cg::lanes_rect(*device, *map.sender, *map.sender, core, 0);
        } else {
            runs[kS2Send].runtime_arg_values["rect"][core] = cg::lanes_rect(*device, whole_first, whole_last, core, 0);
        }
        if (one_sender && core == *map.sender) {
            kernels_at[core].push_back(kS2Forward);
            runs[kS2Forward].runtime_arg_values["stream"][core] = u32_arg(1 - stream);
            runs[kS2Forward].runtime_arg_values["rect"][core] =
                cg::lanes_rect(*device, whole_first, whole_last, core, kS2ChannelStep);
        }
    }

    // The sources: the cores of the input's shards that hold sticks the window reads (the kept ones), each with the
    // tile-rows of its shard that hold sticks.
    const i64 sticks = geo.n * geo.h * geo.w;
    const i64 in_shards = (sticks + geo.in_shard_rows - 1) / geo.in_shard_rows;
    TT_FATAL(
        in_shards <= static_cast<i64>(geo.in_shard_cores.size()),
        "LANES at stride 2: {} sticks in shards of {} on {} cores",
        sticks,
        geo.in_shard_rows,
        geo.in_shard_cores.size());
    const auto shard_core = [&](i64 shard) {
        const auto& [x, y] = geo.in_shard_cores[static_cast<std::size_t>(shard)];
        return CoreCoord(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
    };
    std::map<CoreCoord, i64> in_rows_at;
    for (i64 j = 0; j < in_shards; ++j) {
        const auto [first, end] = plan.lanes_kept(j);
        if (end != first) {
            const i64 held = std::min(geo.in_shard_rows, sticks - j * geo.in_shard_rows);
            in_rows_at[shard_core(j)] = (held + cg::kTile - 1) / cg::kTile;
        }
    }

    // A holder's tile-rows, its positions, and the shards its positions' sticks lie in.
    struct Holder {
        i64 rows = 0, first = 0, end = 0, first_shard = 0, last_shard = 0;
    };
    const i64 image_positions = geo.h_out * geo.w_out;
    std::map<CoreCoord, Holder> holder_at;
    for (i64 m = 0; m < static_cast<i64>(holders.size()); ++m) {
        Holder h;
        h.rows = std::min(plan.lanes_out_rows, geo.m_t() - m * plan.lanes_out_rows);
        h.first = m * plan.lanes_out_rows * cg::kTile;
        h.end = std::min(h.first + h.rows * cg::kTile, geo.m());
        // The sticks the core's band holds: those its positions read.
        i64 low = sticks, high = -1;
        for (i64 p = h.first; p < h.end; ++p) {
            const i64 image = p / image_positions, oh = p % image_positions / geo.w_out, ow = p % geo.w_out;
            const i64 stick = image * geo.h * geo.w + 2 * oh * geo.w + 2 * ow;
            low = std::min(low, stick);
            high = std::max(high, stick);
        }
        h.first_shard = low / geo.in_shard_rows;
        h.last_shard = high / geo.in_shard_rows;
        TT_FATAL(
            high >= low && h.last_shard - h.first_shard < kS2MostSources && h.last_shard < in_shards,
            "LANES at stride 2: the sticks of a core lie in the shards {} to {}",
            h.first_shard,
            h.last_shard);
        holder_at[holders[m]] = std::move(h);
    }

    // The compute kernel: on every source and every holder.
    for (std::size_t y = 0; y < grid.y; ++y) {
        for (std::size_t x = 0; x < grid.x; ++x) {
            const CoreCoord core(x, y);
            if (!holder_at.count(core) && !in_rows_at.count(core)) {
                continue;
            }
            kernels_at[core].push_back(kS2Compute);
            runs[kS2Compute].runtime_arg_values["rows"][core] =
                u32_arg(holder_at.count(core) ? holder_at.at(core).rows : 0);
            runs[kS2Compute].runtime_arg_values["own_lane"][core] =
                u32_arg(map.single ? 0 : map.own_lane(static_cast<i64>(core.y)));
            runs[kS2Compute].runtime_arg_values["in_rows"][core] =
                u32_arg(in_rows_at.count(core) ? in_rows_at.at(core) : 0);
        }
    }

    // The gather kernel: on every holder, with its positions and the sources its sticks lie in, in the order of
    // their shards.
    for (i64 m = 0; m < static_cast<i64>(holders.size()); ++m) {
        const CoreCoord& core = holders[m];
        const Holder& h = holder_at.at(core);
        kernels_at[core].push_back(kS2Gather);
        const i64 n_sources = h.last_shard - h.first_shard + 1;
        // Where the first position's stick lies (its column, and the stick counted from its source's shard's first),
        // and up to four sources: a few arguments to a word, as the kernel takes them apart
        // (conv2d_lanes_s2_gather_args.hpp).
        namespace words = lanes_s2_gather;
        const i64 in_image = h.first % image_positions;
        const i64 stick = (h.first / image_positions) * geo.h * geo.w + 2 * (in_image / geo.w_out) * geo.w +
                          2 * (in_image % geo.w_out);
        const words::Shape shape{u32_arg(h.rows), u32_arg(n_sources), u32_arg(in_image % geo.w_out)};
        const words::Place place{u32_arg(h.end - h.first), u32_arg(stick - h.first_shard * geo.in_shard_rows)};
        TT_FATAL(
            words::fits(shape) && words::fits(place),
            "LANES at stride 2: a holder of {} tile-rows and {} positions in {} shards, its first at column {} and "
            "stick {} of its shard, does not fit the gather's arguments",
            shape.rows,
            place.positions,
            shape.sources,
            shape.ow,
            place.stick);
        runs[kS2Gather].runtime_arg_values["shape"][core] = words::pack(shape);
        runs[kS2Gather].runtime_arg_values["place"][core] = words::pack(place);
        std::array<words::Source, words::kMostSources> at{};
        for (i64 t = 0; t < n_sources; ++t) {
            const i64 shard = h.first_shard + t;
            TT_FATAL(
                in_rows_at.count(shard_core(shard)),
                "LANES at stride 2: shard {} of the input holds positions of a core and is not a source",
                shard);
            const CoreCoord w = device->worker_core_from_logical_core(shard_core(shard));
            at[static_cast<std::size_t>(t)] = words::Source{u32_arg(w.x), u32_arg(w.y)};
            TT_FATAL(
                words::fits(at[static_cast<std::size_t>(t)]),
                "LANES at stride 2: a source at NoC ({}, {}) does not fit the gather's arguments",
                w.x,
                w.y);
        }
        runs[kS2Gather].runtime_arg_values["sources01"][core] = words::pack(at[0], at[1]);
        runs[kS2Gather].runtime_arg_values["sources23"][core] = words::pack(at[2], at[3]);
    }

    // A work unit for each set of kernels: the cores that run exactly that set.
    std::map<std::vector<std::string>, std::vector<CoreCoord>> units;
    for (auto& [core, core_ids] : kernels_at) {
        std::sort(core_ids.begin(), core_ids.end());
        units[core_ids].push_back(core);
    }
    tt::tt_metal::Group<tt::tt_metal::WorkUnitSpec> work_units;
    for (auto& [unit_ids, cores] : units) {
        std::string name;
        tt::tt_metal::Group<KernelSpecName> names;
        for (const auto& id : unit_ids) {
            name += (name.empty() ? "" : "+") + id;
            names.push_back(KernelSpecName{id});
        }
        std::sort(cores.begin(), cores.end(), [](const CoreCoord& a, const CoreCoord& b) {
            return a.y != b.y ? a.y < b.y : a.x < b.x;
        });
        work_units.push_back(tt::tt_metal::WorkUnitSpec{
            .name = name, .kernels = std::move(names), .target_nodes = cg::cores_to_set(cores)});
    }
    tt::tt_metal::Group<KernelSpec> kernels = {read, send};
    if (one_sender) {
        kernels.push_back(forward);
    }
    kernels.push_back(gather);
    kernels.push_back(compute);
    ProgramSpec spec{
        .name = "conv2d_lanes_s2",
        .kernels = std::move(kernels),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    ProgramRunArgs run_args;
    for (const auto& id : ids) {
        run_args.kernel_run_args.push_back(std::move(runs[id]));
    }
    launch_tensor_args(run_args, inputs, output);
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs Conv2dCodegenLanesS2ProgramFactory::override_runtime_arguments(
    const Conv2dCodegenParams& params,
    const Conv2dCodegenInputs& inputs,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // A cache hit: the tensors of this call, and its own nonce for every kernel.
    return conv2d_codegen_kernel_args::cache_hit_run_args(
        s2_kernel_ids(params.plan), cg::lanes_next_nonce(), inputs, output);
}

}  // namespace ttnn::prim
