// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The program of a LanesPlan at stride 2 that is computed where the input lies (Plan::lanes_local): a
// 3x3 window with a padding of 1 at stride 2 on a tiled input in L1.
//
// A core's output is a quarter of the input it reads, so the cores of the input's shards compute and the output
// travels (the kernels' conv2d_lanes_s2p.hpp has the padded grid, the bands and the store). One program without a
// dataflow buffer:
//   1. the NEOs of every core that holds input copy its sticks into two exports of the core's store, and those of a
//      core that computes then lay the bands of its own rows out from them;
//   2. one hart of a core that computes reads the band tiles whose rows lie in a neighbour's shard;
//   3. the NEOs run the LanesPlan's sweeps on the bands, the weights reaching them as the LanesPlan's streams (one
//      stream, or two lanes from one sender: conv2d_codegen_lanes.hpp), and pack into the core's staging;
//   4. the hart of a core that holds a shard of the output, which are the native op's, reads its rows from the
//      stagings of the cores that computed them, and its NEOs tilize them into the shard.

#include <algorithm>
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

constexpr const char* kLocalKernelDir = "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";
// The kernels' ids. The lanes' own are the LanesPlan's.
constexpr const char* kLocalRead = "read";
constexpr const char* kLocalSend = "send";
constexpr const char* kLocalForward = "forward";
constexpr const char* kLocalMove = "move";
constexpr const char* kLocalCompute = "compute";
constexpr i64 kLocalChannelStep = 2;
constexpr i64 kLocalFirstSendTrid = 2;
// The kernels' arguments: a row argument that names no row (lanes_s2p::kNoRow), the bits of a band's mask of engine
// tiles (kMaskBits), and the most cores a shard of the output takes its rows from (the mover's kMostSources).
constexpr i64 kLocalNoRow = 0xFF;
constexpr i64 kLocalMaskBits = 16;
constexpr i64 kLocalMostSources = 3;
constexpr i64 kLocalBands = 4;

// The kernels of a plan's program, by id (the order of ProgramRunArgs::kernel_run_args).
std::vector<std::string> local_kernel_ids(const cg::Plan& plan) {
    std::vector<std::string> ids = {kLocalRead, kLocalCompute, kLocalMove, kLocalSend};
    if (plan.lanes_mode == cg::LanesMode::OneSender) {
        ids.push_back(kLocalForward);
    }
    return ids;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenLanesLocalProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    const cg::Geometry& geo = plan.geo;
    const i64 C = cg::kCompute;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    TT_FATAL(
        plan.kind == cg::PlanKind::Lanes && plan.lanes_strided && plan.lanes_local,
        "conv2d codegen: this program takes a LanesPlan at stride 2 computed where its input lies");
    TT_FATAL(
        plan.lanes_mode == cg::LanesMode::OneStream || plan.lanes_mode == cg::LanesMode::OneSender,
        "LANES: one stream, or two lanes from one sender");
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
    const std::vector<CoreCoord>& homes = map.holders;  // the cores of the output's shards with tile-rows

    // The shards: the input's as the plan read them, the output's the plan's (the native op's), the store's.
    TT_FATAL(
        input.layout() == tt::tt_metal::Layout::TILE && output.layout() == tt::tt_metal::Layout::TILE &&
            input.memory_config().shard_spec().has_value() &&
            static_cast<i64>(input.memory_config().shard_spec()->shape[0]) == geo.in_shard_rows,
        "LANES: the input is in tile layout in shards of {} rows",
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
        "LANES: the output is not in the plan's shards");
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

    // What the lanes' kernels know of the store (conv2d_lanes.hpp: its first tiles, the streams' part: no tile-row is
    // the lanes' spread's here), and what this plan's know beside (conv2d_lanes_s2p.hpp).
    TT_FATAL(!plan.lanes_spread && plan.lanes_foreign_rows() == 0, "LANES: the lanes' spread is not for this plan");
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
    const std::vector<std::pair<std::string, i64>> local_ct = {
        {"in_w", geo.w},
        {"in_h", geo.h},
        {"in_shard_sticks", geo.in_shard_rows},
        {"export_rows", plan.lanes_export_rows()},
        {"cap_rows", plan.lanes_local_cap},
        {"out_rows", plan.lanes_out_rows},
        {"s2p_store_tiles", plan.lanes_store_tiles()}};

    // The engines of a core of the program.
    KernelSpec compute{
        .unique_id = KernelSpecName{kLocalCompute},
        .source = std::string(kLocalKernelDir) + "conv2d_lanes_s2p_compute.cpp",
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
    set_named_args(compute.compile_time_args, local_ct);
    set_named_args(compute.compile_time_args, {{"activation", static_cast<i64>(params.activation)}});
    compute.runtime_arg_schema.runtime_arg_names = {
        "rows", "in_rows", "home_rows", "own_lane", "zero_row", "stick0", "halo", "eng_oo_oe", "eng_eo_ee"};
    compute.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // The hart of a core that computes or holds a shard of the output.
    KernelSpec move{
        .unique_id = KernelSpecName{kLocalMove},
        .source = std::string(kLocalKernelDir) + "conv2d_lanes_s2p_move.cpp",
        .num_threads = 1,
    };
    move.hw_config = ttnn::create_reader_datamovement_config();
    bind_named_tensors(move, {"store"});
    set_named_args(move.compile_time_args, store_ct);
    set_named_args(move.compile_time_args, local_ct);
    move.runtime_arg_schema.runtime_arg_names = {
        "shape",
        "stick0",
        "eng_oo_oe",
        "eng_eo_ee",
        "cores",
        "after",
        "home",
        "home_row",
        "sources01",
        "sources2",
        "source_rows0",
        "source_rows1",
        "source_rows2"};
    move.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // The injector's reader and its sender (the LanesPlan's kernels as they are).
    KernelSpec read{
        .unique_id = KernelSpecName{kLocalRead},
        .source = std::string(kLocalKernelDir) + "conv2d_lanes_read.cpp",
        .num_threads = 1,
    };
    read.hw_config = ttnn::create_reader_datamovement_config();
    bind_named_tensors(read, {"weight", "bias", "store"});
    set_named_args(read.compile_time_args, store_ct);
    set_named_args(read.compile_time_args, {{"read_window", plan.lanes_read_window}});
    read.runtime_arg_schema.runtime_arg_names = {"stream"};
    read.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    KernelSpec send{
        .unique_id = KernelSpecName{kLocalSend},
        .source = std::string(kLocalKernelDir) + "conv2d_lanes_send.cpp",
        .num_threads = 1,
    };
    send.hw_config = ttnn::create_writer_datamovement_config();
    bind_named_tensors(send, {"store"});
    set_named_args(send.compile_time_args, store_ct);
    set_named_args(
        send.compile_time_args,
        {{"send_window", plan.lanes_send_window}, {"send_trid", kLocalFirstSendTrid}, {"proof_lag", 0}});
    send.runtime_arg_schema.runtime_arg_names = {"stream", "rect"};
    send.runtime_arg_schema.common_runtime_arg_names = {"nonce"};
    // The one sender's forwarder of the feeder's lane (conv2d_codegen_lanes.cpp).
    KernelSpec forward = send;
    forward.unique_id = KernelSpecName{kLocalForward};
    set_named_args(forward.compile_time_args, {{"send_trid", kLocalFirstSendTrid + 1}, {"proof_lag", 1}});

    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    const bool one_sender = plan.lanes_mode == cg::LanesMode::OneSender;
    const std::uint32_t nonce = cg::lanes_next_nonce();
    const std::vector<std::string> ids = local_kernel_ids(plan);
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
        kernels_at[core].push_back(kLocalRead);
        runs[kLocalRead].runtime_arg_values["stream"][core] = u32_arg(stream);
        kernels_at[core].push_back(kLocalSend);
        runs[kLocalSend].runtime_arg_values["stream"][core] = u32_arg(stream);
        if (one_sender && core != *map.sender) {
            runs[kLocalSend].runtime_arg_values["rect"][core] =
                cg::lanes_rect(*device, *map.sender, *map.sender, core, 0);
        } else {
            runs[kLocalSend].runtime_arg_values["rect"][core] =
                cg::lanes_rect(*device, whole_first, whole_last, core, 0);
        }
        if (one_sender && core == *map.sender) {
            kernels_at[core].push_back(kLocalForward);
            runs[kLocalForward].runtime_arg_values["stream"][core] = u32_arg(1 - stream);
            runs[kLocalForward].runtime_arg_values["rect"][core] =
                cg::lanes_rect(*device, whole_first, whole_last, core, kLocalChannelStep);
        }
    }

    // The deal: the rows each core of the input's shards computes.
    const i64 sticks = geo.n * geo.h * geo.w;
    const i64 shards = (sticks + geo.in_shard_rows - 1) / geo.in_shard_rows;
    TT_FATAL(
        shards <= static_cast<i64>(geo.in_shard_cores.size()),
        "LANES: {} sticks in shards of {} on {} cores",
        sticks,
        geo.in_shard_rows,
        geo.in_shard_cores.size());
    const auto deal = plan.lanes_local_deal();
    TT_FATAL(deal.has_value() && static_cast<i64>(deal->size()) == shards, "LANES: the plan's rows have no deal");
    const auto shard_core = [&](i64 shard) {
        const auto& [x, y] = geo.in_shard_cores[static_cast<std::size_t>(shard)];
        return CoreCoord(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
    };
    const auto noc_byte_pair = [&](const CoreCoord& core) {
        const CoreCoord w = device->worker_core_from_logical_core(core);
        TT_FATAL(w.x < 0x100 && w.y < 0x100, "LANES: a core at NoC ({}, {})", w.x, w.y);
        return static_cast<i64>(w.x | (w.y << 8));
    };
    const i64 rpt = plan.lanes_local_rows_per_tile();

    // A core of the program: its shard of the input, its rows, its shard of the output.
    struct Core {
        i64 shard = -1;           // its shard of the input (-1: none)
        i64 in_rows = 0;          // the shard's tile-rows with sticks
        cg::LanesLocalRows rows;  // the rows it computes
        i64 home = -1;            // its shard of the output (-1: none, or none with rows)
    };
    std::map<CoreCoord, Core> cores;
    for (i64 c = 0; c < shards; ++c) {
        Core& core = cores[shard_core(c)];
        core.shard = c;
        core.in_rows = (std::min(geo.in_shard_rows, sticks - c * geo.in_shard_rows) + cg::kTile - 1) / cg::kTile;
        core.rows = (*deal)[static_cast<std::size_t>(c)];
    }
    for (i64 m = 0; m < static_cast<i64>(homes.size()); ++m) {
        cores[homes[static_cast<std::size_t>(m)]].home = m;
    }
    // The cores that compute, in the order of their rows: where each one's rows start.
    std::vector<std::pair<i64, CoreCoord>> computing;  // (first output row, core)
    for (i64 c = 0; c < shards; ++c) {
        if ((*deal)[static_cast<std::size_t>(c)].rows != 0) {
            computing.emplace_back((*deal)[static_cast<std::size_t>(c)].row0, shard_core(c));
        }
    }

    for (const auto& [at, core] : cores) {
        const cg::LanesLocalRows& rows = core.rows;
        const i64 tile_rows = (rows.rows + rpt - 1) / rpt;
        TT_FATAL(
            rows.rows <= 0xFE && tile_rows <= plan.lanes_local_cap && tile_rows <= kLocalMaskBits,
            "LANES: a core of {} rows, {} tile-rows",
            rows.rows,
            tile_rows);
        // The engine tiles of each band: those whose rows lie whole in the core's own shard. And where the rows of
        // the hart's tiles lie: in the core's own shard, in the shard before, in the shard after.
        i64 engine[kLocalBands] = {};
        bool read_own = false, read_before = false, read_after = false;
        const i64 stick0 = rows.rows == 0 ? 0 : 2 * geo.w * rows.row0 - core.shard * geo.in_shard_rows;
        const bool halo = rows.rows != 0 && rows.row0 % geo.h_out != 0;
        for (i64 band = 0; rows.rows != 0 && band < kLocalBands; ++band) {
            const i64 row_parity = band < 2 ? 1 : 0;  // the bands OO, OE, EO, EE
            for (i64 tile = 0; tile <= tile_rows; ++tile) {
                if (plan.lanes_local_engine_tile(core.shard, rows, tile, row_parity)) {
                    engine[band] |= i64{1} << (tile - 1);
                    continue;
                }
                for (i64 i = 0; i < rpt; ++i) {
                    const auto stick = plan.lanes_local_row_stick(core.shard, rows, (tile - 1) * rpt + i, row_parity);
                    if (!stick) {
                        continue;
                    }
                    // (the row's first and last stick, of either column parity, from the shard's first)
                    const i64 first = *stick, last = *stick + geo.w - 1;
                    TT_FATAL(
                        first >= -geo.in_shard_rows && last < 2 * geo.in_shard_rows &&
                            (first >= 0 || core.shard >= 1) && (last < geo.in_shard_rows || core.shard + 1 < shards),
                        "LANES: a row of core ({}, {}) lies in sticks {} to {} of its shard",
                        at.x,
                        at.y,
                        first,
                        last);
                    read_before = read_before || first < 0;
                    read_after = read_after || last >= geo.in_shard_rows;
                    read_own = read_own || (last >= 0 && first < geo.in_shard_rows);
                }
            }
        }
        const i64 eng_oo_oe = engine[0] | (engine[1] << kLocalMaskBits);
        const i64 eng_eo_ee = engine[2] | (engine[3] << kLocalMaskBits);
        // The core's shard of the output: its positions, where the first lies, and the cores that computed its rows.
        i64 home_positions = 0, home_row = 0, home_column = 0;
        std::vector<std::pair<i64, CoreCoord>> sources;
        if (core.home >= 0) {
            const i64 first = core.home * plan.lanes_out_rows * cg::kTile;
            home_positions = std::min(plan.lanes_out_rows * cg::kTile, geo.m() - first);
            TT_FATAL(home_positions > 0 && home_positions <= 0xFFFF, "LANES: a shard of {} positions", home_positions);
            home_row = first / geo.w_out;
            home_column = first % geo.w_out;
            const i64 last_row = (first + home_positions - 1) / geo.w_out;
            for (std::size_t k = 0; k < computing.size(); ++k) {
                const i64 end = k + 1 < computing.size() ? computing[k + 1].first : geo.n * geo.h_out;
                if (computing[k].first <= last_row && end > home_row) {
                    sources.push_back(computing[k]);
                }
            }
            TT_FATAL(
                !sources.empty() && static_cast<i64>(sources.size()) <= kLocalMostSources,
                "LANES: a shard of the output takes its rows from {} cores",
                sources.size());
        }

        // The compute kernel: on every core that holds input, computes, or holds rows of the output.
        if (core.in_rows == 0 && rows.rows == 0 && core.home < 0) {
            continue;
        }
        kernels_at[at].push_back(kLocalCompute);
        auto& compute_args = runs[kLocalCompute].runtime_arg_values;
        compute_args["rows"][at] = u32_arg(rows.rows);
        compute_args["in_rows"][at] = u32_arg(core.in_rows);
        compute_args["home_rows"][at] = u32_arg((home_positions + cg::kTile - 1) / cg::kTile);
        compute_args["own_lane"][at] = u32_arg(map.single ? 0 : map.own_lane(static_cast<i64>(at.y)));
        compute_args["zero_row"][at] = u32_arg(rows.zero_row < 0 ? kLocalNoRow : rows.zero_row);
        compute_args["stick0"][at] = static_cast<std::uint32_t>(static_cast<std::int32_t>(stick0));
        compute_args["halo"][at] = halo ? 1 : 0;
        compute_args["eng_oo_oe"][at] = u32_arg(eng_oo_oe);
        compute_args["eng_eo_ee"][at] = u32_arg(eng_eo_ee);

        // The mover: on every core that computes or holds rows of the output.
        if (rows.rows == 0 && core.home < 0) {
            continue;
        }
        kernels_at[at].push_back(kLocalMove);
        auto& move_args = runs[kLocalMove].runtime_arg_values;
        move_args["shape"][at] = u32_arg(
            rows.rows | ((rows.zero_row < 0 ? kLocalNoRow : rows.zero_row) << 8) | (i64{halo} << 16) |
            (i64{read_before} << 17) | (i64{read_after} << 18) | (i64{read_own} << 19));
        move_args["stick0"][at] = static_cast<std::uint32_t>(static_cast<std::int32_t>(stick0));
        move_args["eng_oo_oe"][at] = u32_arg(eng_oo_oe);
        move_args["eng_eo_ee"][at] = u32_arg(eng_eo_ee);
        move_args["cores"][at] =
            u32_arg(noc_byte_pair(at) | (read_before ? noc_byte_pair(shard_core(core.shard - 1)) << 16 : 0));
        move_args["after"][at] = u32_arg(read_after ? noc_byte_pair(shard_core(core.shard + 1)) : 0);
        move_args["home"][at] = u32_arg(home_positions | (home_column << 16));
        move_args["home_row"][at] = u32_arg(home_row);
        i64 source_xy[kLocalMostSources] = {}, source_rows[kLocalMostSources] = {};
        for (std::size_t k = 0; k < sources.size(); ++k) {
            const cg::LanesLocalRows& theirs = cores.at(sources[k].second).rows;
            TT_FATAL(theirs.row0 <= 0xFFFF, "LANES: {} rows of the output", theirs.row0);
            source_xy[k] = noc_byte_pair(sources[k].second);
            source_rows[k] =
                theirs.row0 | (theirs.rows << 16) | ((theirs.zero_row < 0 ? kLocalNoRow : theirs.zero_row) << 24);
        }
        move_args["sources01"][at] = u32_arg(source_xy[0] | (source_xy[1] << 16));
        move_args["sources2"][at] = u32_arg(source_xy[2] | (static_cast<i64>(sources.size()) << 16));
        move_args["source_rows0"][at] = u32_arg(source_rows[0]);
        move_args["source_rows1"][at] = u32_arg(source_rows[1]);
        move_args["source_rows2"][at] = u32_arg(source_rows[2]);
    }

    // A work unit for each set of kernels: the cores that run exactly that set.
    std::map<std::vector<std::string>, std::vector<CoreCoord>> units;
    for (auto& [core, core_ids] : kernels_at) {
        std::sort(core_ids.begin(), core_ids.end());
        units[core_ids].push_back(core);
    }
    tt::tt_metal::Group<tt::tt_metal::WorkUnitSpec> work_units;
    for (auto& [unit_ids, unit_cores] : units) {
        std::string name;
        tt::tt_metal::Group<KernelSpecName> names;
        for (const auto& id : unit_ids) {
            name += (name.empty() ? "" : "+") + id;
            names.push_back(KernelSpecName{id});
        }
        std::sort(unit_cores.begin(), unit_cores.end(), [](const CoreCoord& a, const CoreCoord& b) {
            return a.y != b.y ? a.y < b.y : a.x < b.x;
        });
        work_units.push_back(tt::tt_metal::WorkUnitSpec{
            .name = name, .kernels = std::move(names), .target_nodes = cg::cores_to_set(unit_cores)});
    }
    tt::tt_metal::Group<KernelSpec> kernels = {read, send};
    if (one_sender) {
        kernels.push_back(forward);
    }
    kernels.push_back(move);
    kernels.push_back(compute);
    ProgramSpec spec{
        .name = "conv2d_lanes_local",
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

ProgramRunArgs Conv2dCodegenLanesLocalProgramFactory::override_runtime_arguments(
    const Conv2dCodegenParams& params,
    const Conv2dCodegenInputs& inputs,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // A cache hit: the tensors of this call, and its own nonce for every kernel.
    return conv2d_codegen_kernel_args::cache_hit_run_args(
        local_kernel_ids(params.plan), cg::lanes_next_nonce(), inputs, output);
}

}  // namespace ttnn::prim
