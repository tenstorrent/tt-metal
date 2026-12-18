// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_lanes.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

namespace {

// The cores of the input's shards with data, in shard order: the plan's first g_m (a shard past them is empty). At
// stride 2 the cores that compute: the output's shards' cores that hold tile-rows.
std::vector<CoreCoord> lanes_holders(const Plan& plan) {
    std::vector<CoreCoord> cores;
    if (plan.lanes_strided) {
        TT_FATAL(
            plan.g_m >= 1 && plan.g_m <= static_cast<i64>(plan.lanes_out_cores.size()),
            "LANES: {} holders of {} cores of the output's shards",
            plan.g_m,
            plan.lanes_out_cores.size());
        for (i64 m = 0; m < plan.g_m; ++m) {
            const auto& [x, y] = plan.lanes_out_cores[static_cast<std::size_t>(m)];
            cores.emplace_back(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
        }
        return cores;
    }
    TT_FATAL(
        plan.g_m >= 1 && plan.g_m <= static_cast<i64>(plan.geo.in_shard_cores.size()),
        "LANES: {} holders of {} shard cores",
        plan.g_m,
        plan.geo.in_shard_cores.size());
    cores.reserve(static_cast<std::size_t>(plan.g_m));
    for (i64 m = 0; m < plan.g_m; ++m) {
        const auto& [x, y] = plan.geo.in_shard_cores[static_cast<std::size_t>(m)];
        cores.emplace_back(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
    }
    return cores;
}

// The cores of the output's shards, in shard order: the holders, and at stride 2 every core of the native op's grid
// (its last shards may hold no tile-row).
std::vector<CoreCoord> lanes_output_cores(const Plan& plan) {
    if (!plan.lanes_strided) {
        return lanes_holders(plan);
    }
    std::vector<CoreCoord> cores;
    cores.reserve(plan.lanes_out_cores.size());
    for (const auto& [x, y] : plan.lanes_out_cores) {
        cores.emplace_back(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
    }
    return cores;
}

}  // namespace

tt::tt_metal::MemoryConfig lanes_output_memory_config(const Plan& plan) {
    const tt::tt_metal::ShardSpec shard(
        cores_to_set(lanes_output_cores(plan)),
        {static_cast<std::uint32_t>(plan.out_shard_rows()), static_cast<std::uint32_t>(plan.geo.n_t() * kTile)},
        tt::tt_metal::ShardOrientation::ROW_MAJOR);
    return tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard};
}

tt::tt_metal::TensorSpec lanes_store_spec(const Plan& plan, const CoreCoord& grid, tt::tt_metal::DataType dtype) {
    // A shard of one tile's width and the store's tiles' height on every core of the grid.
    const std::uint32_t shard_rows = static_cast<std::uint32_t>(plan.lanes_store_tiles() * kTile);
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

LanesMap lanes_map(const Plan& plan, tt::tt_metal::distributed::MeshDevice& device) {
    TT_FATAL(plan.kind == PlanKind::Lanes, "conv2d codegen: the lanes' map is a LanesPlan's");
    TT_FATAL(
        static_cast<i64>(device.num_dram_channels()) == kLanes,
        "LANES: the device has {} DRAM banks, the lanes are {}",
        device.num_dram_channels(),
        kLanes);
    const auto grid = device.compute_with_storage_grid_size();
    LanesMap map;
    map.holders = lanes_holders(plan);
    map.single = plan.lanes_mode == LanesMode::OneStream;
    auto holds = [&](const CoreCoord& core) {
        return std::find(map.holders.begin(), map.holders.end(), core) != map.holders.end();
    };
    if (map.single) {
        // The injector's packets go to the whole grid, a packet after the other the sooner the nearer the farthest
        // corner: the core without a shard that has it nearest, else the last holder.
        TT_FATAL(!map.holders.empty(), "LANES: no core holds a shard");
        CoreCoord seat = map.holders.back();
        std::size_t reach = grid.x + grid.y;
        for (std::size_t y = 0; y < grid.y; ++y) {
            for (std::size_t x = 0; x < grid.x; ++x) {
                const std::size_t far = std::max(x, grid.x - 1 - x) + std::max(y, grid.y - 1 - y);
                if (!holds(CoreCoord(x, y)) && far < reach) {
                    seat = CoreCoord(x, y);
                    reach = far;
                }
            }
        }
        map.injector = {seat, seat};
        return map;
    }
    // The bank that answers above the grid: the one whose NoC row is the smaller.
    std::array<CoreCoord, 2> bank{};
    for (std::uint32_t b = 0; b < kLanes; ++b) {
        bank[b] = device.virtual_core_from_logical_core(device.logical_core_from_dram_channel(b), tt::CoreType::DRAM);
    }
    TT_FATAL(bank[0].y != bank[1].y, "LANES: both DRAM banks answer in NoC row {}", bank[0].y);
    map.upper_lane = bank[0].y < bank[1].y ? 0 : 1;
    // One sender: it and its feeder.
    const auto seats = lanes_one_sender_seats(static_cast<i64>(grid.x), static_cast<i64>(grid.y));
    const CoreCoord sender(static_cast<std::size_t>(seats[0].first), static_cast<std::size_t>(seats[0].second));
    const CoreCoord feeder(static_cast<std::size_t>(seats[1].first), static_cast<std::size_t>(seats[1].second));
    for (const auto& core : {sender, feeder}) {
        TT_FATAL(
            !holds(core),
            "LANES: core ({}, {}) holds a shard; the one sender and its feeder hold none",
            core.x,
            core.y);
    }
    map.injector[1 - map.upper_lane] = sender;
    map.injector[map.upper_lane] = feeder;
    map.sender = sender;
    return map;
}

std::uint32_t lanes_next_nonce() {
    static std::atomic<std::uint32_t> calls{0};
    return ++calls;
}

std::uint32_t lanes_rect(
    tt::tt_metal::distributed::MeshDevice& device,
    const CoreCoord& first,
    const CoreCoord& last,
    const CoreCoord& sender,
    i64 channel) {
    const CoreCoord a = device.worker_core_from_logical_core(first);
    const CoreCoord b = device.worker_core_from_logical_core(last);
    const bool inside = sender.x >= first.x && sender.x <= last.x && sender.y >= first.y && sender.y <= last.y;
    const i64 dests =
        static_cast<i64>((last.x - first.x + 1) * (last.y - first.y + 1)) - static_cast<i64>(inside ? 1 : 0);
    const i64 sx = std::min(a.x, b.x), sy = std::min(a.y, b.y), ex = std::max(a.x, b.x), ey = std::max(a.y, b.y);
    TT_FATAL(
        ex < 64 && ey < 64 && dests > 0 && dests < 64 && channel >= 0 && channel < 4,
        "LANES: a rectangle to NoC ({}, {}) of {} destinations on channel {} does not fit its argument",
        ex,
        ey,
        dests,
        channel);
    return static_cast<std::uint32_t>(sx | (sy << 6) | (ex << 12) | (ey << 18) | (dests << 24) | (channel << 30));
}

void lanes_check_bank_runs(const ttnn::Tensor& tensor, const char* what, i64 tile_bytes) {
    const auto& memory = tensor.memory_config();
    TT_FATAL(
        tensor.layout() == tt::tt_metal::Layout::TILE && memory.buffer_type() == tt::tt_metal::BufferType::DRAM &&
            memory.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
        "conv2d codegen: the {} is not a tensor of tiles interleaved in DRAM, whose banks its reader reads in runs",
        what);
    TT_FATAL(
        static_cast<i64>(tensor.mesh_buffer().aligned_page_size()) == tile_bytes,
        "conv2d codegen: a page of the {} is {} B in DRAM, the plan's tile {} B: a bank's tiles of it are not that far "
        "apart",
        what,
        tensor.mesh_buffer().aligned_page_size(),
        tile_bytes);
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

constexpr const char* kLanesKernelDir = "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";
// The kernels' ids.
constexpr const char* kLanesRead = "read";
constexpr const char* kLanesSend = "send";
constexpr const char* kLanesForward = "forward";
constexpr const char* kLanesMove = "move";
constexpr const char* kLanesCompute = "compute";
// The multicast channels of the two lanes that one core sends: channel 0 and channel kLanesChannelStep, so that the
// two route alike; and the senders' transaction ids (the reader's is 1).
constexpr i64 kLanesChannelStep = 2;
constexpr i64 kLanesFirstSendTrid = 2;
// Every kernel of an injector is one-threaded and runs on the injectors alone. The spread's mover runs on cores
// with no other data-movement kernel: no injector has foreign tile-rows.

using cg::lanes_next_nonce;
using cg::lanes_rect;

// The kernels of a LanesPlan's program, by id: the reader, the engines, the sender, the one sender's forwarder, and
// with the spread the mover.
std::vector<std::string> lanes_kernel_ids(const cg::Plan& plan) {
    std::vector<std::string> ids = {kLanesRead, kLanesCompute, kLanesSend};
    if (plan.lanes_mode == cg::LanesMode::OneSender) {
        ids.push_back(kLanesForward);
    }
    if (plan.lanes_spread) {
        ids.push_back(kLanesMove);
    }
    return ids;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenLanesProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    const cg::Geometry& geo = plan.geo;
    const i64 C = cg::kCompute;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    TT_FATAL(plan.kind == cg::PlanKind::Lanes, "conv2d codegen: the LANES program takes a LanesPlan");
    TT_FATAL(inputs.bias.has_value() && geo.has_bias, "LANES: the call has a bias");
    TT_FATAL(inputs.store.has_value(), "LANES: the route allocates the plan's store");
    TT_FATAL(!params.fp32_dest_acc_en, "LANES: a 16-bit accumulator");
    TT_FATAL(
        static_cast<i64>(weight.padded_shape()[2]) == geo.k_t() * cg::kTile &&
            static_cast<i64>(weight.padded_shape()[3]) == geo.n_t() * cg::kTile,
        "LANES: the prepared weight is {} x {}, the call's window {} x {}",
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
        "LANES: a grid of {} x {} cores, the plan is made for {} x {}",
        grid.x,
        grid.y,
        cg::kLanesGridX,
        cg::kLanesGridY);
    const cg::LanesMap map = cg::lanes_map(plan, *device);
    const std::vector<CoreCoord>& holders = map.holders;

    // The shards: the output's on the holders, in their order; the input's on them too, and on cores past them only
    // where those shards are empty; the store on every core.
    const i64 rows = plan.lanes_rows();
    for (const Tensor* tensor : {&input, static_cast<const Tensor*>(&output)}) {
        const auto& memory = tensor->memory_config();
        // The output is in tile layout; the input in the layout the plan was made for (a row-major one is tilized
        // by the engines as they unpack it).
        const bool tiled = tensor == &input ? plan.geo.tiled : true;
        TT_FATAL(
            memory.buffer_type() == tt::tt_metal::BufferType::L1 &&
                memory.memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED &&
                memory.shard_spec().has_value() && (tensor->layout() == tt::tt_metal::Layout::TILE) == tiled,
            "LANES: the input and the output are height-sharded in L1, the output in tile layout and the input in "
            "the plan's");
        const auto& shard = *memory.shard_spec();
        const auto cores = tt::tt_metal::corerange_to_cores(
            shard.grid, std::nullopt, shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
        // A grid may go on past the holders: such a shard holds no row of the call (an input that the tensor before
        // it left on more cores; an output in the native op's grid of an input padded past its rows), and no cluster
        // packs into it or reads it.
        const bool on_holders =
            cores.size() >= holders.size() && std::equal(holders.begin(), holders.end(), cores.begin());
        TT_FATAL(
            static_cast<i64>(shard.shape[0]) == rows * cg::kTile && on_holders,
            "LANES: a shard of {} rows on {} cores, the plan's {} rows on {} cores",
            shard.shape[0],
            cores.size(),
            rows * cg::kTile,
            holders.size());
    }
    TT_FATAL(
        inputs.store->tensor_spec() == cg::lanes_store_spec(plan, grid, input.dtype()),
        "LANES: the store is not the plan's");
    const i64 tile_bytes =
        static_cast<i64>(tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input.dtype())));
    TT_FATAL(tile_bytes == geo.tile_bytes, "LANES: a tile of {} B, the plan's {} B", tile_bytes, geo.tile_bytes);

    tt::tt_metal::Group<tt::tt_metal::TensorParameter> tensor_parameters;
    tensor_parameters.push_back({.unique_id = TensorParamName{"input"}, .spec = input.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"weight"}, .spec = weight.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"bias"}, .spec = inputs.bias->tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"output"}, .spec = output.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"store"}, .spec = inputs.store->tensor_spec()});

    // What every kernel knows of the store (conv2d_lanes.hpp): its streams, the foreign tile-rows it has room for and
    // the groups of a lane for which they are computed.
    TT_FATAL(
        plan.lanes_spread_groups == (plan.lanes_spread ? plan.lanes_stream_groups() : 0) &&
            plan.lanes_spread_groups * plan.lanes_foreign_rows() <= cg::kLanesMostPackedRows,
        "LANES: {} of a lane's {} groups are spread (spread: {}); a NEO counts {} packed rows at most",
        plan.lanes_spread_groups,
        plan.lanes_stream_groups(),
        plan.lanes_spread,
        cg::kLanesMostPackedRows);
    const std::vector<std::pair<std::string, i64>> store_ct = {
        {"k_tiles", geo.k_t()},
        {"groups", plan.lanes_groups()},
        {"streams", plan.lanes_streams()},
        {"part_tiles", plan.lanes_part_tiles()},
        {"part_banks", plan.lanes_part_banks()},
        {"tile_bytes", tile_bytes},
        {"store_tiles", plan.lanes_store_tiles()},
        {"foreign_rows", plan.lanes_foreign_rows()},
        {"spread_groups", plan.lanes_spread_groups},
        {"in_row_tiles", geo.c_in_t()},
        {"out_row_tiles", geo.n_t()},
        {"turn_tiles", cg::kLanesTurnTiles},
        {"neos", C}};
    KernelSpec::CompilerOptions::Defines defines;
    if (plan.lanes_bias_rows) {
        defines["LANES_BIAS_ROWS"] = "1";
    }

    // The engines of a core that computes.
    KernelSpec compute{
        .unique_id = KernelSpecName{kLanesCompute},
        .source = std::string(kLanesKernelDir) + "conv2d_lanes_compute.cpp",
        .num_threads = u32_arg(C),
    };
    compute.hw_config = tt::tt_metal::ComputeHardwareConfig{
        .fpu_math_fidelity = params.math_fidelity,
        .sfpu_precision_mode =
            params.math_approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = false,
        .double_buffer_dest = true,
    };
    compute.compiler_options.defines = defines;
    bind_named_tensors(compute, {"input", "output", "store"});
    set_named_args(compute.compile_time_args, store_ct);
    set_named_args(
        compute.compile_time_args,
        {{"activation", static_cast<i64>(params.activation)}, {"in_row_major", plan.geo.tiled ? 0 : 1}});
    compute.runtime_arg_schema.runtime_arg_names = {"rows", "own_lane", "own_rows", "half"};
    compute.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // An injector's reader and its senders.
    KernelSpec read{
        .unique_id = KernelSpecName{kLanesRead},
        .source = std::string(kLanesKernelDir) + "conv2d_lanes_read.cpp",
        .num_threads = 1,
    };
    read.hw_config = ttnn::create_reader_datamovement_config();
    read.compiler_options.defines = defines;
    bind_named_tensors(read, {"weight", "bias", "store"});
    set_named_args(read.compile_time_args, store_ct);
    set_named_args(read.compile_time_args, {{"read_window", plan.lanes_read_window}});
    read.runtime_arg_schema.runtime_arg_names = {"stream"};
    read.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // An injector's sender: its stream goes to one rectangle of cores.
    const bool one_sender = plan.lanes_mode == cg::LanesMode::OneSender;
    KernelSpec send{
        .unique_id = KernelSpecName{kLanesSend},
        .source = std::string(kLanesKernelDir) + "conv2d_lanes_send.cpp",
        .num_threads = 1,
    };
    send.hw_config = ttnn::create_writer_datamovement_config();
    send.compiler_options.defines = defines;
    bind_named_tensors(send, {"store"});
    set_named_args(send.compile_time_args, store_ct);
    set_named_args(
        send.compile_time_args,
        {{"send_window", plan.lanes_send_window}, {"send_trid", kLanesFirstSendTrid}, {"proof_lag", 0}});
    send.runtime_arg_schema.runtime_arg_names = {"stream", "rect"};
    send.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // The one sender's forwarder of the feeder's lane: a sender hart for which the next slot's mark, which the
    // feeder's next packet brings, proves a slot whole in its core's store.
    KernelSpec forward = send;
    forward.unique_id = KernelSpecName{kLanesForward};
    set_named_args(forward.compile_time_args, {{"send_trid", kLanesFirstSendTrid + 1}, {"proof_lag", 1}});

    // The spread: the mover of a core with foreign tile-rows. A foreign row is named by its first page (tile) of the
    // input and of the output: both tensors are tiled.
    KernelSpec move{
        .unique_id = KernelSpecName{kLanesMove},
        .source = std::string(kLanesKernelDir) + "conv2d_lanes_move.cpp",
        .num_threads = 1,
    };
    move.hw_config = ttnn::create_reader_datamovement_config();
    move.compiler_options.defines = defines;
    bind_named_tensors(move, {"input", "output", "store"});
    set_named_args(move.compile_time_args, store_ct);
    set_named_args(
        move.compile_time_args,
        {{"move_window", cg::kLanesMoveWindow}, {"move_stream_window", cg::kLanesMoveStreamWindow}});
    move.runtime_arg_schema.runtime_arg_names = {"rows", "half"};
    for (i64 j = 0; j < cg::kLanesForeignRows; ++j) {
        move.runtime_arg_schema.runtime_arg_names.push_back("in_page" + std::to_string(j));
        move.runtime_arg_schema.runtime_arg_names.push_back("out_page" + std::to_string(j));
    }
    move.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // Every core's kernels and their arguments.
    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    const std::uint32_t nonce = lanes_next_nonce();
    std::map<std::string, KernelRunArgs> runs;
    const std::vector<std::string> ids = lanes_kernel_ids(plan);
    const std::vector<cg::LanesWork> work = plan.lanes_work();
    for (const auto& id : ids) {
        runs[id] = KernelRunArgs{.kernel = KernelSpecName{id}};
        runs[id].common_runtime_arg_values["nonce"] = nonce;
    }
    std::map<CoreCoord, std::vector<std::string>> kernels_at;  // a core's kernels
    for (i64 stream = 0; stream < plan.lanes_streams(); ++stream) {
        const CoreCoord& core = map.injector[stream];
        TT_FATAL(
            map.single || std::find(holders.begin(), holders.end(), core) == holders.end(),
            "LANES: the injector ({}, {}) of a lane holds a shard",
            core.x,
            core.y);
        kernels_at[core] = {kLanesRead, kLanesSend};
        runs[kLanesRead].runtime_arg_values["stream"][core] = u32_arg(stream);
        runs[kLanesSend].runtime_arg_values["stream"][core] = u32_arg(stream);
        if (one_sender && core != *map.sender) {
            // The feeder's tree is the one link to the sender beside it.
            runs[kLanesSend].runtime_arg_values["rect"][core] = lanes_rect(*device, *map.sender, *map.sender, core, 0);
        } else {
            // The one sender's own lane, or the one stream, goes to every core on the first channel.
            runs[kLanesSend].runtime_arg_values["rect"][core] =
                lanes_rect(*device, CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1), core, 0);
        }
        if (one_sender && core == *map.sender) {
            // The feeder's lane goes on from the one sender to every core: on a channel of its own, two trees over
            // the same cores.
            kernels_at[core].push_back(kLanesForward);
            runs[kLanesForward].runtime_arg_values["stream"][core] = u32_arg(1 - stream);
            runs[kLanesForward].runtime_arg_values["rect"][core] =
                lanes_rect(*device, CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1), core, kLanesChannelStep);
        }
    }
    // The cores that compute: the holders, and with the spread the cores without a shard that take tile-rows.
    bool moves = false;
    for (const cg::LanesWork& w : work) {
        const CoreCoord core(static_cast<std::size_t>(w.core.first), static_cast<std::size_t>(w.core.second));
        const i64 own = map.single ? 0 : map.own_lane(static_cast<i64>(core.y));
        const i64 foreign = static_cast<i64>(w.foreign.size());
        // What the engines and the mover take for granted of a core's work: its foreign tile-rows are whole ones
        // after its own, or the one half row, so it packs `foreign` rows of a group, the store's foreign rows at
        // most; with the spread a NEO's accumulators are one pass a group, and a half row's accumulator is the one
        // beside those of a full holder's kept rows.
        TT_FATAL(
            foreign <= plan.lanes_foreign_rows() && w.rows - w.own_rows == (w.half == 2 ? 0 : foreign) &&
                (w.half != 2 || foreign == 1) && (!plan.lanes_spread || w.rows <= cg::kLanesMostRows) &&
                (w.half == 0 || (plan.lanes_spread && w.rows == cg::kLanesMostRows - 1)),
            "LANES: the core ({}, {}) has {} tile-rows, {} of them its own, half {} and {} foreign ones",
            core.x,
            core.y,
            w.rows,
            w.own_rows,
            w.half,
            foreign);
        if (foreign != 0) {
            TT_FATAL(
                !kernels_at.contains(core),
                "LANES: the core ({}, {}) has foreign tile-rows and another data-movement kernel",
                core.x,
                core.y);
            kernels_at[core].push_back(kLanesMove);
            runs[kLanesMove].runtime_arg_values["rows"][core] = u32_arg(foreign);
            runs[kLanesMove].runtime_arg_values["half"][core] = u32_arg(w.half == 2 ? 1 : 0);
            for (i64 j = 0; j < cg::kLanesForeignRows; ++j) {
                const i64 row = j < foreign ? w.foreign[static_cast<std::size_t>(j)] : 0;
                runs[kLanesMove].runtime_arg_values["in_page" + std::to_string(j)][core] = u32_arg(row * geo.c_in_t());
                runs[kLanesMove].runtime_arg_values["out_page" + std::to_string(j)][core] = u32_arg(row * geo.n_t());
            }
            moves = true;
        }
        kernels_at[core].push_back(kLanesCompute);
        runs[kLanesCompute].runtime_arg_values["rows"][core] = u32_arg(w.rows);
        runs[kLanesCompute].runtime_arg_values["own_lane"][core] = u32_arg(own);
        runs[kLanesCompute].runtime_arg_values["own_rows"][core] = u32_arg(w.own_rows);
        runs[kLanesCompute].runtime_arg_values["half"][core] = u32_arg(w.half);
    }
    TT_FATAL(moves == plan.lanes_spread, "LANES: a plan that spreads its tile-rows, and no other, has movers");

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
    tt::tt_metal::Group<KernelSpec> kernels = {read, send};
    if (one_sender) {
        kernels.push_back(forward);
    }
    if (plan.lanes_spread) {
        kernels.push_back(move);
    }
    kernels.push_back(compute);
    ProgramSpec spec{
        .name = "conv2d_lanes",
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

ProgramRunArgs Conv2dCodegenLanesProgramFactory::override_runtime_arguments(
    const Conv2dCodegenParams& params,
    const Conv2dCodegenInputs& inputs,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // A cache hit: the tensors of this call, and its own nonce for every kernel.
    return conv2d_codegen_kernel_args::cache_hit_run_args(
        lanes_kernel_ids(params.plan), lanes_next_nonce(), inputs, output);
}

}  // namespace ttnn::prim
