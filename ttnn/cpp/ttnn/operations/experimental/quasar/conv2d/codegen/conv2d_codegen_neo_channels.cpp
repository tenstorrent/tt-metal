// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_neo_channels.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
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
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_padgrid.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

namespace {

// The most wave rectangles any member of the plan's group sees, its clusters at `cores` with their pads.
i64 neo_channels_wave_rects(
    const Plan& plan,
    tt::tt_metal::distributed::MeshDevice& device,
    const std::vector<CoreCoord>& cores,
    const std::map<i64, std::vector<CoreCoord>>& pads) {
    const auto grid = device.compute_with_storage_grid_size();
    const CoreValues values = wmc_runtime_args(plan, device, cores, static_cast<i64>(grid.x), pads);
    i64 most = 0;
    for (const auto& [core, rects] : values.at("wmc_num_rects")) {
        most = std::max<i64>(most, rects);
    }
    return most;
}

}  // namespace

bool neo_channels_head_wave(const Plan& plan, tt::tt_metal::distributed::MeshDevice& device) {
    const auto cores = cluster_cores(plan, device.compute_with_storage_grid_size()).cores;
    return plan.head_wave(neo_channels_wave_rects(plan, device, cores, wmc_pad_groups(plan, cores)));
}

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen

namespace ttnn::prim {

namespace {

namespace cg = ttnn::operations::experimental::quasar::conv2d_codegen;
using cg::i64;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::DataflowBufferSpec;
using tt::tt_metal::DataMovementHardwareConfig;
using tt::tt_metal::DFBSpecName;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::SemaphoreSpec;
using tt::tt_metal::SemaphoreSpecName;
using tt::tt_metal::TensorParamName;

constexpr const char* kNeoChannelsKernelDir =
    "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";
// Harts: one band reader, the op's one weight reader, and the writers that return the credits of the borrowed output.
// A writer hart returns one block's credit at a time and a NEO pushes a block a tile-row. One hart keeps up with NEOs
// whose block is kNeoChannelsWriterBlockProducts products or more. Where a block is fewer, a single hart would still
// be returning credits after the cluster's last product, and the cluster has a hart for every two NEOs. So has a
// cluster that runs its tile-rows as one pass (Plan::dest_whole), whose blocks are all pushed at the pass's end. Every
// further hart starts the cluster's kernels later, so a plan has no more of them than it needs.
constexpr i64 kNeoChannelsBandReaders = 1;
constexpr i64 kNeoChannelsWriters = 1;
constexpr i64 kNeoChannelsShortBlockWriters = 2;
constexpr i64 kNeoChannelsWriterBlockProducts = 8;
constexpr i64 kNeoChannelsOnePassWriters = 2;
// With several N groups the regime's own writer takes every block of the ring in order: one hart.
constexpr i64 kNeoChannelsGroupWriters = 1;
static_assert(
    cg::kCompute % kNeoChannelsWriters == 0 && cg::kCompute % kNeoChannelsShortBlockWriters == 0 &&
        cg::kCompute % kNeoChannelsOnePassWriters == 0,
    "a writer hart returns the credits of whole NEOs");

// The plan's writer harts: the factory's count for the kernel spec and the kernel's `writer_threads`.
i64 neo_channels_writers(const cg::Plan& plan) {
    // (the regime's own writer: several N groups, or the output sent to the native op's shards)
    if (plan.g_n > 1 || plan.out_through_writer()) {
        return kNeoChannelsGroupWriters;
    }
    // A cluster that runs its tile-rows as one pass (Plan::dest_whole) pushes every block at the pass's end, one
    // after another: two harts return those credits side by side.
    if (plan.dest_whole()) {
        return kNeoChannelsOnePassWriters;
    }
    const i64 block_products = plan.geo.k_t() * plan.n_neo();
    return block_products < kNeoChannelsWriterBlockProducts ? kNeoChannelsShortBlockWriters : kNeoChannelsWriters;
}
// The weight reader's id sorts before "band_reader": the runtime deals it the first data-movement hart, whose kernel
// starts first, so the wave starts with the weight reader.
constexpr const char* kNeoChannelsWeightReader = "a_weight_reader";
// The row-pairs of a band whose reads are in flight at once (each on a NoC transaction id of its own: at most 7).
// One, where the weight slice is the larger of a cluster's two deliveries: the NEOs' first passes follow the wave, and
// more band reads in flight would hold the wave's packets back at the cluster's interface. Where the band is the
// larger one, the NEOs take a row-pair in less time than one read's round trip, so the reader keeps a second in flight.
constexpr i64 kNeoChannelsBandAhead = 1;
constexpr i64 kNeoChannelsLongBandAhead = 2;
constexpr i64 kNeoChannelsBandAheadMost = 7;
static_assert(
    kNeoChannelsBandAhead <= kNeoChannelsBandAheadMost && kNeoChannelsLongBandAhead <= kNeoChannelsBandAheadMost,
    "a row-pair in flight has a NoC transaction id of its own");

// The op's wave semaphores and arguments (as kWmc* in conv2d_codegen_program_factory.cpp).
const std::vector<std::string> kNeoChannelsWmcSemaphores = {
    "wmc_ready", "wmc_landed", "wmc_tok0", "wmc_tok1", "wmc_tok2", "wmc_val"};
const std::vector<std::string> kNeoChannelsWmcDchainSemaphores = {"wmc_dgo"};
const std::vector<std::string> kNeoChannelsWmcDchainArgs = {"wmc_dram_readers", "wmc_dnext"};
const std::vector<std::string> kNeoChannelsWmcPullArgs = {"wmc_src", "wmc_nself", "wmc_self0", "wmc_self1"};
const std::vector<std::string> kNeoChannelsWmcBiasSemaphores = {"wmc_bias"};
const std::vector<std::string> kNeoChannelsWmcBiasArgs = {"wmc_bias_inj"};

std::vector<std::string> neo_channels_wmc_runtime_arg_names() {
    std::vector<std::string> names = {
        "wmc_share_begin",
        "wmc_share_end",
        "wmc_others",
        "wmc_rank",
        "wmc_num_inj",
        "wmc_next",
        "wmc_first",
        "wmc_num_rects"};
    for (i64 r = 0; r < cg::kWmcMaxRects; ++r) {
        for (const char* f : {"sx", "sy", "ex", "ey", "dests"}) {
            names.push_back("wmc_r" + std::to_string(r) + "_" + f);
        }
    }
    return names;
}

std::uint32_t neo_channels_u32(i64 value) {
    TT_FATAL(
        value >= 0 && value <= static_cast<i64>(std::numeric_limits<std::uint32_t>::max()),
        "conv2d codegen: {} does not fit a 32-bit argument",
        value);
    return static_cast<std::uint32_t>(value);
}

DataflowBufferSpec neo_channels_ring(
    const std::string& name,
    i64 entries,
    tt::tt_metal::DataType dtype,
    std::optional<TensorParamName> borrowed_from = std::nullopt) {
    const tt::DataFormat format = tt::tt_metal::datatype_to_dataformat_converter(dtype);
    return DataflowBufferSpec{
        .unique_id = DFBSpecName{name},
        .entry_size = neo_channels_u32(static_cast<i64>(tt::tile_size(format))),
        .num_entries = neo_channels_u32(entries),
        .data_format_metadata = format,
        .borrowed_from = std::move(borrowed_from),
    };
}

DataMovementHardwareConfig neo_channels_explicit_sync(
    DataMovementHardwareConfig hw, const std::vector<std::string>& dfbs) {
    tt::tt_metal::Group<DFBSpecName> names;
    for (const auto& name : dfbs) {
        names.push_back(DFBSpecName{name});
    }
    hw.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = names};
    return hw;
}

void neo_channels_set_args(KernelSpec::CompileTimeArgs& args, const std::vector<std::pair<std::string, i64>>& values) {
    for (const auto& [name, value] : values) {
        args[name] = neo_channels_u32(value);
    }
}

void neo_channels_bind_semaphores(KernelSpec& kernel, const std::vector<std::string>& names) {
    for (const auto& name : names) {
        kernel.semaphore_bindings.push_back({.semaphore_spec_name = SemaphoreSpecName{name}, .accessor_name = name});
    }
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenNeoChannelsProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    const cg::Geometry& geo = plan.geo;
    const i64 C = cg::kCompute;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    const bool has_bias = inputs.bias.has_value();
    TT_FATAL(
        plan.kind == cg::PlanKind::NeoChannels, "conv2d codegen: the NEO_CHANNELS program takes a NeoChannelsPlan");
    TT_FATAL(has_bias == geo.has_bias, "conv2d codegen: the plan was sized for another bias setting");
    TT_FATAL(
        static_cast<i64>(weight.padded_shape()[2]) == geo.k_t() * cg::kTile,
        "conv2d: the prepared weight has {} rows, the plan's window {}",
        weight.padded_shape()[2],
        geo.k_t() * cg::kTile);
    TT_FATAL(plan.wmc(), "conv2d: a NEO_CHANNELS plan multicasts its weight slice (WMC)");
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const auto clusters = cg::cluster_cores(plan, grid);
    tt::tt_metal::CoreRangeSet core_set = clusters.core_set;
    const std::vector<CoreCoord>& cores = clusters.cores;
    // The idle cores that close the group into one rectangle join the program: no tile-rows, the same rings,
    // receivers of the wave.
    const std::map<i64, std::vector<CoreCoord>> pads = cg::wmc_pad_groups(plan, cores);
    std::vector<CoreCoord> pad_cores;
    for (const auto& [n, group_pads] : pads) {
        pad_cores.insert(pad_cores.end(), group_pads.begin(), group_pads.end());
    }
    if (!pads.empty()) {
        std::vector<CoreRange> ranges;
        ranges.reserve(cores.size() + pad_cores.size());
        for (const auto& c : cores) {
            ranges.emplace_back(c, c);
        }
        for (const auto& c : pad_cores) {
            ranges.emplace_back(c, c);
        }
        core_set = tt::tt_metal::CoreRangeSet(ranges);
    }

    tt::tt_metal::Group<DataflowBufferSpec> dfbs;
    // The band: staged into a ring by the band reader, or in place (Plan::band_in_place): cb_band is then the
    // cluster's own shard of the input, which the band reader's hart pushes whole and reads nothing.
    const bool band_in_place = plan.band_in_place();
    if (band_in_place) {
        const auto& memory = input.memory_config();
        TT_FATAL(
            memory.buffer_type() == tt::tt_metal::BufferType::L1 &&
                memory.memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED &&
                memory.shard_spec().has_value(),
            "NEO_CHANNELS: a band in place needs the input height-sharded in L1");
        const auto& shard = *memory.shard_spec();
        TT_FATAL(
            static_cast<i64>(shard.shape[0]) == plan.rounds_per_group * plan.m_b * cg::kTile &&
                static_cast<i64>(input.mesh_buffer().aligned_page_size()) == geo.stick_bytes(),
            "NEO_CHANNELS: the input's shards hold {} sticks {} B apart, a band in place {} sticks of {} B",
            shard.shape[0],
            input.mesh_buffer().aligned_page_size(),
            plan.rounds_per_group * plan.m_b * cg::kTile,
            geo.stick_bytes());
        const auto shard_cores = tt::tt_metal::corerange_to_cores(
            shard.grid, std::nullopt, shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
        TT_FATAL(
            static_cast<i64>(shard_cores.size()) >= plan.g_m,
            "NEO_CHANNELS: the input has {} shards, the plan's band in place {} clusters",
            shard_cores.size(),
            plan.g_m);
        for (i64 m = 0; m < plan.g_m; ++m) {
            TT_FATAL(
                shard_cores[m] == cores[m],
                "NEO_CHANNELS: the input's shard {} is not on the cluster that unpacks it in place",
                m);
        }
    }
    dfbs.push_back(neo_channels_ring(
        "cb_band",
        plan.band_entries(),
        input.dtype(),
        band_in_place ? std::optional<TensorParamName>(TensorParamName{"input"}) : std::nullopt));
    dfbs.push_back(neo_channels_ring("cb_weight", plan.weight_entries(), weight.dtype()));
    // The output's ring: the output's own shard, borrowed; or, through the writer (Plan::out_through_writer: the
    // output lies in the native op's shards, which the plan's clusters do not pack), a ring of the program of the same
    // size on every cluster, from which the writer sends every block to the output's pages.
    const bool out_native = plan.out_through_writer();
    dfbs.push_back(neo_channels_ring(
        "cb_out_tiles",
        plan.out_entries(),
        output.dtype(),
        out_native ? std::nullopt : std::optional<TensorParamName>(TensorParamName{"output"})));
    if (has_bias) {
        dfbs.push_back(neo_channels_ring("cb_bias", plan.bias_entries(), inputs.bias->dtype()));
    }

    // The head-first wave: its shares, its readers and a bias injector for the group.
    const bool head = cg::neo_channels_head_wave(plan, *device);
    cg::Plan wave_plan = plan;
    wave_plan.head_first = head;
    const bool wmc_bias = wave_plan.wmc_bias_inject();
    std::vector<std::string> wave_semaphores;
    if (head) {
        for (i64 j = 0; j < cg::kHeadMaxShares; ++j) {
            wave_semaphores.push_back("wmc_w" + std::to_string(j));
        }
    } else {
        wave_semaphores = kNeoChannelsWmcSemaphores;
    }
    std::vector<std::string> semaphores = wave_semaphores;
    if (wmc_bias) {
        semaphores.insert(semaphores.end(), kNeoChannelsWmcBiasSemaphores.begin(), kNeoChannelsWmcBiasSemaphores.end());
    }

    tt::tt_metal::Group<tt::tt_metal::TensorParameter> tensor_parameters;
    tensor_parameters.push_back({.unique_id = TensorParamName{"input"}, .spec = input.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"weight"}, .spec = weight.tensor_spec()});
    if (has_bias) {
        tensor_parameters.push_back({.unique_id = TensorParamName{"bias"}, .spec = inputs.bias->tensor_spec()});
    }
    tensor_parameters.push_back({.unique_id = TensorParamName{"output"}, .spec = output.tensor_spec()});
    KernelSpec::CompilerOptions::Defines bias_defines;
    if (has_bias) {
        bias_defines["CONV2D_HAS_BIAS"] = "1";
    }
    const std::vector<std::pair<std::string, i64>> channel_ct = {
        {"n_tiles", geo.n_t()}, {"n_block_tiles", plan.n_b()}, {"n_subblock_tiles", plan.n_sub()}};

    // The band reader: the cluster's input sticks into cb_band, row-pair by row-pair (a last tile-row alone where the
    // cluster has an odd count).
    TT_FATAL(
        plan.band_entries() == plan.rounds_per_group * plan.m_b * geo.c_in_t(),
        "NEO_CHANNELS: a band of {} entries is not a cluster's {} tile-rows of {} entries",
        plan.band_entries(),
        plan.rounds_per_group * plan.m_b,
        geo.c_in_t());
    KernelSpec band_reader{
        .unique_id = KernelSpecName{"band_reader"},
        .source = std::string(kNeoChannelsKernelDir) + "conv2d_neo_channels_band_reader.cpp",
        .num_threads = neo_channels_u32(kNeoChannelsBandReaders),
    };
    band_reader.hw_config = neo_channels_explicit_sync(ttnn::create_reader_datamovement_config(), {"cb_band"});
    if (band_in_place) {
        band_reader.compiler_options.defines = {{"CONV2D_NEO_CHANNELS_BAND_IN_PLACE", "1"}};
    }
    band_reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_band"}, "cb_band"));
    band_reader.tensor_bindings.push_back(
        {.tensor_parameter_name = TensorParamName{"input"}, .accessor_name = "input"});
    neo_channels_set_args(
        band_reader.compile_time_args,
        {{"in_sticks", geo.source_sticks()},
         {"stick_bytes", geo.stick_bytes()},
         {"page_pitch", static_cast<i64>(input.mesh_buffer().aligned_page_size())},
         {"in_shard_rows", geo.in_shard_rows},
         {"read_bytes", cg::kBandReadBytes},
         {"band_entries", plan.band_entries()},
         {"unit_sticks", plan.band_unit_sticks()},
         {"unit_entries", plan.band_unit_entries()},
         {"units_ahead",
          plan.band_entries() > plan.weight_entries() ? kNeoChannelsLongBandAhead : kNeoChannelsBandAhead}});
    band_reader.runtime_arg_schema.runtime_arg_names = {"band_lo", "band_count"};

    // The weight reader: the op's kernel and its arguments, with the slice's slots pass-major (CONV2D_WSLOT) where a
    // NEO's channel tiles take several passes.
    cg::CoreValues wmc_values = cg::wmc_runtime_args(wave_plan, *device, cores, static_cast<i64>(grid.x), pads);
    auto any_set = [&](const std::string& name) {
        const auto it = wmc_values.find(name);
        if (it == wmc_values.end()) {
            return false;
        }
        return std::any_of(it->second.begin(), it->second.end(), [](const auto& kv) { return kv.second != 0; });
    };
    auto drop = [&](const std::vector<std::string>& names) {
        for (const auto& name : names) {
            wmc_values.erase(name);
        }
    };
    TT_FATAL(!any_set("wmc_self"), "NEO_CHANNELS: no member pulls its slice (the slice in one ring)");
    const std::map<CoreCoord, std::uint32_t> shares = wmc_values.at("wmc_num_inj");
    // the head-first wave's shares are whole rows of the slot order (one K tile of a pass group)
    const cg::CoreValues head_values = head ? cg::head_wave_args(wave_plan, wmc_values, has_bias) : cg::CoreValues{};
    drop({"wmc_self"});
    drop(kNeoChannelsWmcPullArgs);
    const bool wmc_dchain = any_set("wmc_dnext");
    if (wmc_dchain) {
        semaphores.insert(
            semaphores.end(), kNeoChannelsWmcDchainSemaphores.begin(), kNeoChannelsWmcDchainSemaphores.end());
    } else {
        drop(kNeoChannelsWmcDchainArgs);
    }
    if (!wmc_bias) {
        drop(kNeoChannelsWmcBiasArgs);
    }
    if (head) {  // the wave's arguments are its packed words (and the turn on DRAM, where the reads are chained)
        cg::CoreValues packed = head_values;
        if (wmc_dchain) {
            packed["wmc_dnext"] = wmc_values.at("wmc_dnext");
        }
        wmc_values = std::move(packed);
    }

    KernelSpec weight_reader{
        .unique_id = KernelSpecName{kNeoChannelsWeightReader},
        .source = std::string(kNeoChannelsKernelDir) + "conv2d_weight_reader.cpp",
        .num_threads = neo_channels_u32(cg::kWeightReaders),
    };
    {
        std::vector<std::string> explicit_dfbs = {"cb_weight"};
        if (has_bias) {
            explicit_dfbs.push_back("cb_bias");
        }
        weight_reader.hw_config = neo_channels_explicit_sync(ttnn::create_reader_datamovement_config(), explicit_dfbs);
    }
    {
        auto defines = bias_defines;
        defines["CONV2D_WMC"] = "1";
        if (wmc_dchain) {
            defines["CONV2D_WMC_DCHAIN"] = "1";
        }
        if (wmc_bias) {
            defines["CONV2D_WMC_BIAS"] = "1";
        }
        // the bias injector reads the bias's rows alone where the bias would hold share 0 back
        if (head && has_bias && cg::head_bias_rows(plan)) {
            defines["CONV2D_WMC_BIAS_ROWS"] = "1";
        }
        if (head) {
            defines["CONV2D_WMC_HEAD"] = "1";
            defines["CONV2D_WMC_HEAD_MAX_SHARES"] = std::to_string(cg::kHeadMaxShares);
        } else if (plan.wmc_pipe()) {
            defines["CONV2D_WMC_PIPE"] = "1";
        }
        if (plan.wslot()) {
            defines["CONV2D_WSLOT"] = "1";
        }
        weight_reader.compiler_options.defines = defines;
    }
    weight_reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_weight"}, "cb_weight"));
    weight_reader.tensor_bindings.push_back(
        {.tensor_parameter_name = TensorParamName{"weight"}, .accessor_name = "weight"});
    if (has_bias) {
        weight_reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_bias"}, "cb_bias"));
        weight_reader.tensor_bindings.push_back(
            {.tensor_parameter_name = TensorParamName{"bias"}, .accessor_name = "bias"});
    }
    neo_channels_set_args(weight_reader.compile_time_args, channel_ct);
    neo_channels_set_args(
        weight_reader.compile_time_args,
        {{"k_lo_tiles", geo.k_t()}, {"kw_lo_tiles", geo.k_t()}, {"k_tiles", geo.k_t()}});
    if (plan.wslot()) {
        neo_channels_set_args(
            weight_reader.compile_time_args,
            {{"wslot_group_tiles", plan.wslot_group_tiles()},
             {"wslot_run_tiles", plan.n_sub()},
             {"wslot_run_pitch", plan.n_neo()}});
    }
    neo_channels_bind_semaphores(weight_reader, wave_semaphores);
    if (wmc_dchain) {
        neo_channels_bind_semaphores(weight_reader, kNeoChannelsWmcDchainSemaphores);
    }
    if (wmc_bias) {
        neo_channels_bind_semaphores(weight_reader, kNeoChannelsWmcBiasSemaphores);
    }
    std::vector<std::string> weight_args = {"col_start"};
    if (head) {
        weight_args.insert(weight_args.end(), cg::kHeadWaveArgs.begin(), cg::kHeadWaveArgs.end());
        if (wmc_dchain) {
            weight_args.push_back("wmc_dnext");
        }
    } else {
        const auto names = neo_channels_wmc_runtime_arg_names();
        weight_args.insert(weight_args.end(), names.begin(), names.end());
        if (wmc_dchain) {
            weight_args.insert(weight_args.end(), kNeoChannelsWmcDchainArgs.begin(), kNeoChannelsWmcDchainArgs.end());
        }
        if (wmc_bias) {
            weight_args.insert(weight_args.end(), kNeoChannelsWmcBiasArgs.begin(), kNeoChannelsWmcBiasArgs.end());
        }
    }
    for (const auto& name : weight_args) {
        weight_reader.runtime_arg_schema.runtime_arg_names.push_back(name);
    }

    // The NEOs: every one on the cluster's tile-rows, NEO t on its own N_neo channel tiles, the window unpacked in
    // place from cb_band, the output packed in place into the cluster's shard (with several N groups: into N group 0's
    // clusters' shards; the other clusters pack into the same place of their own L1 and their writer sends it on). A
    // pass's snake alternates along a side of two: the pass is one row-pair, or more tile-rows of two channel tiles,
    // which is what single tile-rows are dealt to.
    TT_FATAL(
        plan.pass_rows() == 2 || (plan.pass_rows() > 2 && plan.n_sub() == 2),
        "NEO_CHANNELS: a pass of {} tile-rows x {} channel tiles has no side of two",
        plan.pass_rows(),
        plan.n_sub());
    TT_FATAL(
        plan.m_b == 2 || plan.pass_rows() > 2,
        "NEO_CHANNELS: units of {} tile-rows cannot go to passes of {} tile-rows",
        plan.m_b,
        plan.pass_rows());
    // The output ring's block. One N group: a NEO's channel tiles of a tile-row, pushed when the tile-row's last pass
    // is packed. Several N groups: the N_sub channel tiles a pass packs of a tile-row, which a cluster that does not
    // hold the output's shard hands to its writer pass by pass (conv2d_neo_channels_writer.cpp).
    // Through the writer every cluster packs block by block for its writer, as the clusters of a second N group do,
    // whatever the count of N groups: the kernels are built as for several N groups.
    const bool groups = plan.g_n > 1 || out_native;
    const i64 out_block = groups ? plan.n_sub() : plan.n_neo();
    TT_FATAL(
        static_cast<i64>(cores.size()) == plan.clusters() && geo.n_t() == plan.g_n * C * plan.n_neo(),
        "NEO_CHANNELS: {} clusters placed for {} x {} groups, {} channel tiles for {} N groups of {} a NEO",
        cores.size(),
        plan.g_m,
        plan.g_n,
        geo.n_t(),
        plan.g_n,
        plan.n_neo());
    KernelSpec compute{
        .unique_id = KernelSpecName{"compute"},
        .source = std::string(kNeoChannelsKernelDir) + "conv2d_neo_channels_compute.cpp",
        .num_threads = neo_channels_u32(C),
    };
    compute.hw_config = tt::tt_metal::ComputeHardwareConfig{
        .fpu_math_fidelity = params.math_fidelity,
        .sfpu_precision_mode =
            params.math_approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = params.fp32_dest_acc_en,
        // a cluster's tile-rows as one pass (Plan::dest_whole) take the whole register
        .double_buffer_dest = !plan.dest_whole(),
    };
    {
        // the head-first wave's plans wait for the slice K tile by K tile
        auto defines = bias_defines;
        if (head) {
            defines["CONV2D_NEO_CHANNELS_ROWWAIT"] = "1";
        }
        if (groups) {
            defines["CONV2D_NEO_CHANNELS_GROUPS"] = "1";
        }
        if (out_native) {
            defines["CONV2D_NEO_CHANNELS_OUT_NATIVE"] = "1";
        }
        compute.compiler_options.defines = defines;
    }
    compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_band"}, "cb_band"));
    compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_weight"}, "cb_weight"));
    compute.dfb_bindings.push_back(
        tt::tt_metal::BlockedProducerOf(DFBSpecName{"cb_out_tiles"}, "cb_out_tiles", neo_channels_u32(out_block)));
    if (has_bias) {
        compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_bias"}, "cb_bias"));
    }
    neo_channels_set_args(compute.compile_time_args, channel_ct);
    neo_channels_set_args(
        compute.compile_time_args,
        {{"compute_threads", C},
         {"unit_tile_rows", plan.m_b},
         {"pass_tile_rows", plan.pass_rows()},
         {"k_tiles", geo.k_t()},
         {"in_c_tiles", geo.c_in_t()},
         {"n_neo_tiles", plan.n_neo()},
         {"band_entries", plan.band_entries()},
         {"out_block_tiles", out_block},
         {"activation", static_cast<i64>(params.activation)},
         {"tag_threads", 0}});
    compute.runtime_arg_schema.runtime_arg_names = {"num_units", "wmc_shares"};
    if (groups) {
        compute.runtime_arg_schema.runtime_arg_names.push_back("col_start");
    }

    // The writers: the op's kernel on its borrowed-shard path (CONV2D_OUT_DIRECT): each hart waits for and pops the
    // blocks of its NEOs in order, one a NEO and tile-row, and moves no byte.
    // With several N groups the regime's own writer (conv2d_neo_channels_writer.cpp), one hart: on a cluster of N
    // group 0, which holds the shard, it returns the credits likewise; on any other it sends every block to the shard
    // of its tile-rows. Through the writer (out_native) that kernel on every cluster, whatever the count of N groups:
    // it sends every block to the output's pages, in the native op's shards (CONV2D_NEO_CHANNELS_OUT_NATIVE).
    const i64 writers = neo_channels_writers(plan);
    KernelSpec writer{
        .unique_id = KernelSpecName{"writer"},
        .source =
            std::string(kNeoChannelsKernelDir) + (groups ? "conv2d_neo_channels_writer.cpp" : "conv2d_writer.cpp"),
        .num_threads = neo_channels_u32(writers),
    };
    writer.hw_config = neo_channels_explicit_sync(ttnn::create_writer_datamovement_config(), {"cb_out_tiles"});
    if (!groups) {
        KernelSpec::CompilerOptions::Defines defines;
        defines["CONV2D_OUT_BLOCKED"] = "1";
        defines["CONV2D_OUT_DIRECT"] = "1";
        writer.compiler_options.defines = defines;
    } else if (out_native) {
        writer.compiler_options.defines = {{"CONV2D_NEO_CHANNELS_OUT_NATIVE", "1"}};
    }
    writer.dfb_bindings.push_back(
        tt::tt_metal::BlockedConsumerOf(DFBSpecName{"cb_out_tiles"}, "cb_out_tiles", neo_channels_u32(out_block)));
    writer.tensor_bindings.push_back({.tensor_parameter_name = TensorParamName{"output"}, .accessor_name = "output"});
    if (groups) {
        neo_channels_set_args(
            writer.compile_time_args,
            {{"compute_threads", C},
             {"m_tiles", geo.m_t()},
             {"n_tiles", geo.n_t()},
             {"n_neo_tiles", plan.n_neo()},
             {"n_subblock_tiles", plan.n_sub()},
             {"out_block_tiles", out_block}});
        if (out_native) {
            // The most tiles of one write to the output's shards.
            neo_channels_set_args(writer.compile_time_args, {{"out_write_tiles", cg::kOutWriteMostTiles}});
        }
    } else {
        neo_channels_set_args(
            writer.compile_time_args,
            {{"reader_threads", kNeoChannelsBandReaders},
             {"compute_threads", C},
             {"writer_threads", writers},
             {"unit_tile_rows", 1},
             {"m_tiles", geo.m_t()},
             {"n_tiles", geo.n_t()},
             {"n_block_tiles", plan.n_neo()},
             {"n_subblock_tiles", plan.n_sub()}});
    }
    writer.runtime_arg_schema.runtime_arg_names = {"num_rounds", "round_start", "col_start"};

    tt::tt_metal::Group<SemaphoreSpec> semaphore_specs;
    for (const auto& name : semaphores) {
        semaphore_specs.push_back(SemaphoreSpec{.unique_id = SemaphoreSpecName{name}, .target_nodes = core_set});
    }
    const KernelSpecName weight_reader_name{kNeoChannelsWeightReader};
    ProgramSpec spec{
        .name = "conv2d_neo_channels",
        .kernels = {band_reader, weight_reader, compute, writer},
        .dataflow_buffers = std::move(dfbs),
        .semaphores = std::move(semaphore_specs),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {tt::tt_metal::WorkUnitSpec{
            .name = "main",
            .kernels =
                {KernelSpecName{"band_reader"},
                 weight_reader_name,
                 KernelSpecName{"compute"},
                 KernelSpecName{"writer"}},
            .target_nodes = core_set}},
    };

    // Cluster (m, n): its M group's units (row-pairs, or single tile-rows), tile-rows, first tile-row and band, and its
    // N group's first channel tile; a pad has no tile-rows.
    std::map<CoreCoord, std::uint32_t> num_units, tile_rows, row_start, col_start, band_lo, band_count;
    for (i64 n = 0; n < plan.g_n; ++n) {
        for (i64 m = 0; m < plan.g_m; ++m) {
            const CoreCoord& core = cores[n * plan.g_m + m];
            const auto [first, units] = plan.group_rounds(m);
            num_units[core] = neo_channels_u32(units);
            tile_rows[core] = neo_channels_u32(units * plan.m_b);
            row_start[core] = neo_channels_u32(first * plan.m_b);
            col_start[core] = neo_channels_u32(n * plan.n_b());
            const auto [lo, count] = plan.band_of(m);
            band_lo[core] = neo_channels_u32(lo);
            band_count[core] = neo_channels_u32(count);
        }
    }
    for (const auto& [n, group_pads] : pads) {
        for (const auto& core : group_pads) {
            num_units[core] = tile_rows[core] = row_start[core] = 0;
            col_start[core] = neo_channels_u32(n * plan.n_b());
            band_lo[core] = band_count[core] = 0;
        }
    }

    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    auto put = [](KernelRunArgs& run, const std::string& name, const std::map<CoreCoord, std::uint32_t>& values) {
        for (const auto& [core, value] : values) {
            run.runtime_arg_values[name][core] = value;
        }
    };
    KernelRunArgs band_run{.kernel = KernelSpecName{"band_reader"}};
    put(band_run, "band_lo", band_lo);
    put(band_run, "band_count", band_count);
    KernelRunArgs weight_run{.kernel = weight_reader_name};
    put(weight_run, "col_start", col_start);
    for (const auto& name : weight_args) {
        if (name != "col_start") {
            put(weight_run, name, wmc_values.at(name));
        }
    }
    KernelRunArgs compute_run{.kernel = KernelSpecName{"compute"}};
    put(compute_run, "num_units", num_units);
    put(compute_run, "wmc_shares", shares);
    if (groups) {
        put(compute_run, "col_start", col_start);
    }
    KernelRunArgs writer_run{.kernel = KernelSpecName{"writer"}};
    put(writer_run, "num_rounds", tile_rows);
    put(writer_run, "round_start", row_start);
    put(writer_run, "col_start", col_start);

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(band_run));
    run_args.kernel_run_args.push_back(std::move(weight_run));
    run_args.kernel_run_args.push_back(std::move(compute_run));
    run_args.kernel_run_args.push_back(std::move(writer_run));
    run_args.tensor_args.insert({TensorParamName{"input"}, input.mesh_tensor()});
    run_args.tensor_args.insert({TensorParamName{"weight"}, weight.mesh_tensor()});
    if (has_bias) {
        run_args.tensor_args.insert({TensorParamName{"bias"}, inputs.bias->mesh_tensor()});
    }
    run_args.tensor_args.insert({TensorParamName{"output"}, output.mesh_tensor()});
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
