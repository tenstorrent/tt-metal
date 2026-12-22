// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_cell_runs.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_taps_spans.hpp"

namespace ttnn::prim {

namespace {

namespace cg = ttnn::operations::experimental::quasar::conv2d_codegen;
using cg::i64;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::DataflowBufferSpec;
using tt::tt_metal::DataMovementHardwareConfig;
using tt::tt_metal::DFBAccessPattern;
using tt::tt_metal::DFBBinding;
using tt::tt_metal::DFBEndpointType;
using tt::tt_metal::DFBSpecName;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::ScratchpadSpec;
using tt::tt_metal::SemaphoreSpec;
using tt::tt_metal::TensorParamName;

constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";

// The wave's semaphores and runtime arguments, its read chain's, its pull's and its bias injector's.
const std::vector<std::string> kWmcSemaphores = {
    "wmc_ready", "wmc_landed", "wmc_tok0", "wmc_tok1", "wmc_tok2", "wmc_val"};
const std::vector<std::string> kWmcDchainSemaphores = {"wmc_dgo"};
const std::vector<std::string> kWmcDchainArgs = {"wmc_dram_readers", "wmc_dnext"};
const std::vector<std::string> kWmcPullArgs = {"wmc_src", "wmc_nself", "wmc_self0", "wmc_self1"};
const std::vector<std::string> kWmcBiasSemaphores = {"wmc_bias"};
const std::vector<std::string> kWmcBiasArgs = {"wmc_bias_inj"};

std::vector<std::string> wmc_runtime_arg_names() {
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

constexpr const char* kBand = "band";
constexpr const char* kBandReady = "band_ready";
// TAPS with spans: the word in which the writer hart hands the gather reader the L1 address of the band's ring.
constexpr const char* kBandBase = "band_base";

std::uint32_t u32(i64 value) {
    TT_FATAL(
        value >= 0 && value <= static_cast<i64>(std::numeric_limits<std::uint32_t>::max()),
        "conv2d codegen: {} does not fit a 32-bit argument",
        value);
    return static_cast<std::uint32_t>(value);
}

void append(std::vector<std::string>& to, const std::vector<std::string>& from) {
    to.insert(to.end(), from.begin(), from.end());
}

DataflowBufferSpec ring(
    const std::string& name,
    i64 entries,
    tt::tt_metal::DataType dtype,
    i64 entry_tiles = 1,
    std::optional<TensorParamName> borrowed_from = std::nullopt) {
    const tt::DataFormat format = tt::tt_metal::datatype_to_dataformat_converter(dtype);
    return DataflowBufferSpec{
        .unique_id = DFBSpecName{name},
        .entry_size = u32(entry_tiles * static_cast<i64>(tt::tile_size(format))),
        .num_entries = u32(entries),
        .data_format_metadata = format,
        .borrowed_from = std::move(borrowed_from),
    };
}

DataMovementHardwareConfig with_explicit_sync(DataMovementHardwareConfig hw, const std::vector<std::string>& dfbs) {
    tt::tt_metal::Group<DFBSpecName> names;
    for (const auto& name : dfbs) {
        names.push_back(DFBSpecName{name});
    }
    hw.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = names};
    return hw;
}

KernelSpec::CompilerOptions::Defines defines_of(const std::vector<std::pair<std::string, bool>>& flags) {
    KernelSpec::CompilerOptions::Defines defines;
    for (const auto& [name, on] : flags) {
        if (on) {
            defines[name] = "1";
        }
    }
    return defines;
}

void set_args(KernelSpec::CompileTimeArgs& args, const std::vector<std::pair<std::string, i64>>& values) {
    for (const auto& [name, value] : values) {
        args[name] = u32(value);
    }
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    const cg::Geometry& geo = plan.geo;
    const i64 C = cg::kCompute;
    const i64 W = cg::kWriters;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    const bool has_bias = inputs.bias.has_value();
    TT_FATAL(has_bias == geo.has_bias, "conv2d codegen: the plan was sized for another bias setting");
    TT_FATAL(!geo.taps_regime || plan.mb2(), "conv2d codegen: a TAPS plan's unit is the fused two-tile-row unit");
    TT_FATAL(
        static_cast<i64>(weight.padded_shape()[2]) == geo.k_t() * cg::kTile,
        "conv2d codegen: the prepared weight has {} rows, the plan's window {}",
        weight.padded_shape()[2],
        geo.k_t() * cg::kTile);

    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    auto clusters = cg::cluster_cores(plan, grid);
    CoreRangeSet core_set = clusters.core_set;
    const std::vector<CoreCoord>& cores = clusters.cores;
    // The idle cores that close an N group into one rectangle join the program: no rounds, the same rings, receivers
    // of the wave. Not those of a fused two-tile-row plan with its groups on rows of their own.
    std::map<i64, std::vector<CoreCoord>> pads;
    if (!(cg::compact_placement(plan, grid) && plan.mb2())) {
        pads = cg::wmc_pad_groups(plan, cores);
    }
    if (!pads.empty()) {
        std::vector<CoreRange> ranges;
        ranges.reserve(cores.size());
        for (const auto& c : cores) {
            ranges.emplace_back(c, c);
        }
        for (const auto& [n, group_pads] : pads) {
            for (const auto& c : group_pads) {
                ranges.emplace_back(c, c);
            }
        }
        core_set = CoreRangeSet(ranges);
    }

    // The output's way out of the NEOs: packed in place into the output's shard (out_direct, out_shadow), a blocked
    // ring of the writer's own, or one write a tile (an output in DRAM).
    const bool one_writer = W == 1;
    const bool out_direct = plan.out_in_place();
    const bool out_shadow = plan.out_shadow();
    // Through the writer (Plan::out_through_writer): the output lies in the native op's shards, which the plan's
    // clusters do not pack. They pack as below all the same; the ring that is the output's shard below is then a ring
    // of the program of that layout, and the writer sends each block it takes to the output's pages.
    const bool out_native = plan.out_through_writer();
    const i64 neo_blocks = plan.rounds_per_group * plan.m_b * (plan.n_b() / plan.n_sub());
    const bool out_blocked = !plan.out_dram && one_writer &&
                             (out_direct || out_shadow || neo_blocks <= plan.out_entries() / (plan.n_sub() * plan.C()));
    // The window's way into the NEOs: gathered entry by entry into cb_window_rows by the gather reader, or in place
    // (Plan::window_in_place): cb_window_rows is then the cluster's own shard of the input, an entry a tile-row, which
    // the writer hart pushes whole and every NEO sees whole; the program has no gather reader. Such a plan deals the
    // cluster's tile-rows to its NEOs in runs, or its cells (Plan::cells_dealt), so a block of the borrowed output is
    // a NEO's run.
    // A plan that deals cells of a gathered window (Plan::window_gathered) has the same block, filled by the gather
    // reader: an entry a tile-row of the group, each reader thread's slots holding a group of them
    // (conv2d_cells::group_rows), which the NEOs take in turn.
    const bool window_in_place = plan.window_in_place();
    const bool window_block = plan.window_block();
    const bool window_gathered = window_block && !window_in_place;
    const bool cells_dealt = plan.cells_dealt();
    // (With a gathered block the NEOs take their cells by channel tiles: a block is a NEO's channel tiles of one
    // tile-row.)
    // (TAPS with spans deals a cluster's tile-rows to its NEOs in runs, conv2d_spans::Run: a block is a NEO's run.)
    const bool out_run = geo.spans_regime && out_direct;
    const i64 run_rows = plan.rounds_per_group * plan.m_b;
    const i64 out_block = window_gathered              ? plan.n_b() / C
                          : out_run                    ? run_rows * geo.n_t()
                          : window_block               ? plan.neo_cells()
                          : (out_direct || out_shadow) ? plan.m_b * geo.n_t()
                                                       : plan.n_sub();
    const bool sub_blocked = out_blocked && !out_shadow;
    const TensorParamName kInput{"input"};
    if (window_block) {
        TT_FATAL(
            out_direct && plan.mb2() && geo.row_entries() == 1 && !geo.taps_regime,
            "conv2d codegen: a window in one block needs the output packed in place ({}), the fused unit ({}) of one "
            "entry a tile-row ({}) and no taps regime ({})",
            out_direct,
            plan.mb2(),
            geo.row_entries(),
            geo.taps_regime);
        TT_FATAL(
            window_gathered || plan.group_rows_dealt * plan.n_b() == C * out_block,
            "conv2d codegen: a group of {} tile-rows x {} channel tiles is not {} runs of {} tiles",
            plan.group_rows_dealt,
            plan.n_b(),
            C,
            out_block);
        if (cells_dealt) {
            TT_FATAL(
                plan.cell_passes() >= 1 && plan.cell_passes() <= static_cast<i64>(conv2d_cells::kMaxRunPasses) &&
                    plan.pass_cells() <= static_cast<i64>(conv2d_cells::kMaxPassCells),
                "conv2d codegen: a NEO's run of {} tiles over {} channel tiles has no cut into passes (found: {} "
                "passes of up to {} tiles; the kernel holds {} passes of up to {})",
                out_block,
                plan.n_b(),
                plan.cell_passes(),
                plan.pass_cells(),
                conv2d_cells::kMaxRunPasses,
                conv2d_cells::kMaxPassCells);
        }
        TT_FATAL(
            out_block <= cg::kRingBlockTiles,
            "conv2d codegen: a NEO's run of the output is {} tiles, a block of its ring at most {}",
            out_block,
            cg::kRingBlockTiles);
    }
    if (window_gathered) {
        TT_FATAL(
            cells_dealt && !geo.banded() && plan.window_rows_entries() >= plan.group_rows_dealt,
            "conv2d codegen: a gathered block holds the cells ({}) of a group's {} tile-rows in {} entries, read "
            "straight from the input's shards ({})",
            cells_dealt,
            plan.group_rows_dealt,
            plan.window_rows_entries(),
            !geo.banded());
    }
    if (window_in_place) {
        TT_FATAL(
            geo.m() % cg::kTile == 0 && geo.in_shard_rows == std::min(plan.out_shard_rows(), geo.m()),
            "conv2d codegen: a window in place needs the input's shards ({} sticks) to be the output's ({} of {} "
            "positions)",
            geo.in_shard_rows,
            plan.out_shard_rows(),
            geo.m());
        const auto& memory = input.memory_config();
        TT_FATAL(
            memory.buffer_type() == tt::tt_metal::BufferType::L1 &&
                memory.memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED &&
                memory.shard_spec().has_value(),
            "conv2d codegen: a window in place needs the input height-sharded in L1");
        const auto& shard = *memory.shard_spec();
        TT_FATAL(
            static_cast<i64>(shard.shape[0]) == geo.in_shard_rows,
            "conv2d codegen: the input's shards hold {} sticks, the plan's window in place {}",
            shard.shape[0],
            geo.in_shard_rows);
        TT_FATAL(
            static_cast<i64>(input.mesh_buffer().aligned_page_size()) == geo.stick_bytes(),
            "conv2d codegen: the input's sticks are {} B apart in a shard, a window in place needs them back to back "
            "({} B)",
            input.mesh_buffer().aligned_page_size(),
            geo.stick_bytes());
        const auto shard_cores = tt::tt_metal::corerange_to_cores(
            shard.grid, std::nullopt, shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
        TT_FATAL(
            static_cast<i64>(shard_cores.size()) >= plan.g_m,
            "conv2d codegen: the input has {} shards, the plan's window in place {} clusters",
            shard_cores.size(),
            plan.g_m);
        for (i64 m = 0; m < plan.g_m; ++m) {
            TT_FATAL(
                shard_cores[m] == cores[m],
                "conv2d codegen: the input's shard {} is not on the cluster that reads its window in place",
                m);
        }
    }

    const TensorParamName kOutput{"output"};
    tt::tt_metal::Group<DataflowBufferSpec> dfbs;
    dfbs.push_back(ring(
        "cb_window_rows",
        plan.window_rows_entries(),
        input.dtype(),
        geo.entry_tiles(),
        window_in_place ? std::optional<TensorParamName>(kInput) : std::nullopt));
    if (!plan.mb2()) {
        dfbs.push_back(ring("cb_window_tiles", plan.window_tiles_entries(), input.dtype()));
    }
    dfbs.push_back(ring("cb_weight", plan.weight_entries(), weight.dtype()));
    if (out_direct || out_shadow) {
        dfbs.push_back(ring(
            "cb_out_tiles",
            plan.out_shard_rows() / cg::kTile * geo.n_t(),
            output.dtype(),
            1,
            out_native ? std::nullopt : std::optional<TensorParamName>(kOutput)));
    } else {
        dfbs.push_back(ring("cb_out_tiles", plan.out_entries(), output.dtype()));
    }
    const bool split_k = plan.k_hi() > 0;
    const bool split_w = plan.kw_hi() > 0;
    if (split_k) {
        dfbs.push_back(ring("cb_window_tiles_hi", plan.window_tiles_hi_entries(), input.dtype()));
    }
    if (split_w) {
        dfbs.push_back(ring("cb_weight_hi", plan.weight_hi_entries(), weight.dtype()));
    }
    if (has_bias) {
        dfbs.push_back(ring("cb_bias", plan.bias_entries(), inputs.bias->dtype()));
    }
    const bool unband = geo.unband();
    if (unband) {
        dfbs.push_back(ring("cb_band_tiles", plan.band_tiles_entries(), input.dtype()));
        dfbs.push_back(ring("cb_band_rows", plan.band_rows_entries(), input.dtype()));
    }
    auto band_rows_binding = [&](DFBEndpointType endpoint) {
        return DFBBinding{
            .dfb_spec_name = DFBSpecName{"cb_band_rows"},
            .accessor_name = "cb_band_rows",
            .endpoint_type = endpoint,
            .access_pattern = DFBAccessPattern::BLOCKED,
            .block_size = u32(geo.c_in_t()),
        };
    };

    const bool banded = geo.banded();
    // TAPS with spans: the band is a ring of the compute side (cb_band), which the writer hart reserves and pushes (one
    // producer: every NEO sees the ring whole) and the NEOs unpack their units as spans from; the gather reader's
    // threads stage it and read the other units' sticks from it, at the address the writer leaves in a word that the
    // two kernels share, and tell the writer through the semaphore band_ready what of it has landed.
    const bool spans = geo.spans_regime;
    tt::tt_metal::Group<ScratchpadSpec> scratchpads;
    if (spans) {
        dfbs.push_back(ring("cb_band", plan.band_entries(), input.dtype()));
        ScratchpadSpec band_base{
            .unique_id = tt::tt_metal::ScratchpadSpecName{kBandBase}, .size_per_node = u32(cg::kBandBaseBytes)};
        band_base.advanced_options.allow_instance_multi_binding = true;
        scratchpads.push_back(std::move(band_base));
    } else if (banded && !unband) {
        scratchpads.push_back(ScratchpadSpec{
            .unique_id = tt::tt_metal::ScratchpadSpecName{kBand}, .size_per_node = u32(plan.band_bytes())});
    }
    tt::tt_metal::Group<SemaphoreSpec> semaphores;
    auto add_semaphores = [&](const std::vector<std::string>& names) {
        for (const auto& name : names) {
            semaphores.push_back(
                SemaphoreSpec{.unique_id = tt::tt_metal::SemaphoreSpecName{name}, .target_nodes = core_set});
        }
    };
    if (banded) {
        add_semaphores({kBandReady});
    }
    const bool wmc_bias = plan.wmc_bias_inject();
    if (plan.wmc()) {
        add_semaphores(kWmcSemaphores);
        if (wmc_bias) {
            add_semaphores(kWmcBiasSemaphores);
        }
    }

    tt::tt_metal::Group<tt::tt_metal::TensorParameter> tensor_parameters;
    tensor_parameters.push_back({.unique_id = kInput, .spec = input.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"weight"}, .spec = weight.tensor_spec()});
    if (has_bias) {
        tensor_parameters.push_back({.unique_id = TensorParamName{"bias"}, .spec = inputs.bias->tensor_spec()});
    }
    tensor_parameters.push_back({.unique_id = kOutput, .spec = output.tensor_spec()});
    const std::vector<std::pair<std::string, bool>> common_defines = {
        {"CONV2D_HAS_BIAS", has_bias}, {"CONV2D_SPLIT_K", split_k}, {"CONV2D_SPLIT_W", split_w}};

    const std::vector<std::pair<std::string, i64>> threads_ct = {
        {"reader_threads", plan.reader_threads()}, {"compute_threads", C}, {"writer_threads", W}};
    const std::vector<std::pair<std::string, i64>> unit_ct = {{"unit_tile_rows", plan.m_b}, {"m_tiles", geo.m_t()}};
    const std::vector<std::pair<std::string, i64>> channel_ct = {
        {"n_tiles", geo.n_t()}, {"n_block_tiles", plan.n_b()}, {"n_subblock_tiles", plan.n_sub()}};
    const std::vector<std::pair<std::string, i64>> window_ct = {
        {"taps", geo.taps()},
        {"entry_tiles", geo.entry_tiles()},
        {"row_entries", geo.row_entries()},
        {"k_tiles", geo.k_t()}};
    const std::vector<std::pair<std::string, i64>> split_ct = {
        {"k_lo_tiles", plan.k_lo()}, {"kw_lo_tiles", plan.kw_lo()}};

    // Gather reader (not part of the program with the window in place): explicit sync on cb_window_rows (an entry is
    // assembled from several transfers).
    std::vector<std::string> reader_explicit = {"cb_window_rows"};
    if (unband) {
        append(reader_explicit, {"cb_band_tiles", "cb_band_rows"});
    }
    // The pitch of consecutive sticks in a shard or the band: a run is one NoC read where it equals the stick.
    const i64 page_pitch = unband ? geo.in_pitch : static_cast<i64>(input.mesh_buffer().aligned_page_size());
    const bool lean = cg::lean_gather(geo, page_pitch, unband || banded);
    const bool band_chunk = plan.band_chunked() && page_pitch == geo.stick_bytes();
    const bool rotated = plan.rounds_rotated();
    const bool pad_skip = rotated && (plan.out_shadow() || plan.out_in_place());
    // TAPS with spans: the reader and the NEOs tell by one rule (conv2d_taps_spans.hpp) which of a cluster's units are
    // read as spans in the band, and take the others, which the reader gathers, in the same order.
    if (spans) {
        TT_FATAL(
            geo.taps_regime && plan.mb2() && !rotated && !unband && page_pitch == geo.stick_bytes(),
            "conv2d codegen: spans need the TAPS unit ({}, {}), rounds in order ({}) and sticks back to back ({} B "
            "apart, {} B each)",
            geo.taps_regime,
            plan.mb2(),
            !rotated,
            page_pitch,
            geo.stick_bytes());
        // The band: input rows of a height-sharded input at a pitch of whole L1 rows of 32 values, laid out in rounds
        // (a row of each thread) of whole tiles, from an image without padding above it.
        TT_FATAL(
            geo.source == cg::Source::Shard && geo.band_row_sticks() >= geo.w &&
                geo.band_row_sticks() * geo.c_in % cg::kTile == 0 &&
                conv2d_spans::band_rounds_are_tiles(u32(plan.C()), u32(geo.band_row_sticks()), u32(geo.c_in)) &&
                geo.pt == 0,
            "conv2d codegen: spans need a height-sharded input ({}), a band row of whole L1 rows and a round of {} of "
            "them of whole tiles ({} sticks of {} channels for {} input sticks) and no padding above the image ({})",
            geo.source == cg::Source::Shard,
            plan.C(),
            geo.band_row_sticks(),
            geo.c_in,
            geo.w,
            geo.pt);
        TT_FATAL(
            plan.band_rounds() >= 1,
            "conv2d codegen: spans need a band of at least one round ({})",
            plan.band_rounds());
        // The cluster's tile-rows are dealt to its NEOs in runs, each NEO's run one block of the output's shard.
        TT_FATAL(
            plan.out_in_place() && geo.n_t() == plan.n_b() &&
                plan.out_shard_rows() == plan.rounds_per_group * plan.C() * plan.m_b * cg::kTile,
            "conv2d codegen: spans need the output packed in place ({}), whole tile-rows a NEO ({} of {} channel "
            "tiles) and a shard of the group's rounds ({} rows, {} rounds)",
            plan.out_in_place(),
            plan.n_b(),
            geo.n_t(),
            plan.out_shard_rows(),
            plan.rounds_per_group);
        // A NEO pops a unit's entries in one pop: its slots of the window ring are whole units.
        TT_FATAL(
            plan.window_depth_blocks() % plan.m_b == 0,
            "conv2d codegen: spans need a window ring of whole units a NEO ({} entries, {} a unit)",
            plan.window_depth_blocks(),
            plan.m_b);
    }

    KernelSpec reader{
        .unique_id = tt::tt_metal::KernelSpecName{"reader"},
        .source = std::string(kKernelDir) + "conv2d_reader.cpp",
        .num_threads = u32(plan.reader_threads()),
    };
    reader.hw_config = with_explicit_sync(ttnn::create_reader_datamovement_config(), reader_explicit);
    reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_window_rows"}, "cb_window_rows"));
    if (unband) {
        reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_band_tiles"}, "cb_band_tiles"));
        reader.dfb_bindings.push_back(band_rows_binding(DFBEndpointType::CONSUMER));
    }
    reader.compiler_options.defines = defines_of({
        {"CONV2D_MB2", plan.mb2() && geo.row_entries() > 1},
        {"CONV2D_WINDOW_BLOCK", window_gathered},
        {"CONV2D_TAPS", geo.taps_regime},
        {"CONV2D_SPANS", spans},
        {"CONV2D_ROT", rotated},
        {"CONV2D_PAD_SKIP", pad_skip},
        {"CONV2D_LEAN", lean},
        {"CONV2D_BAND_CHUNK", band_chunk},
        {"CONV2D_UNBAND", unband},
        {"CONV2D_BAND", !unband && banded},
        {"CONV2D_BAND_SHARD", !unband && banded && !spans && geo.source == cg::Source::Shard},
    });
    if (banded) {
        reader.semaphore_bindings.push_back(
            {.semaphore_spec_name = tt::tt_metal::SemaphoreSpecName{kBandReady}, .accessor_name = kBandReady});
    }
    if (spans) {
        reader.scratchpad_bindings.push_back(
            {.scratchpad_spec_name = tt::tt_metal::ScratchpadSpecName{kBandBase}, .accessor_name = kBandBase});
    } else if (banded && !unband) {
        reader.scratchpad_bindings.push_back(
            {.scratchpad_spec_name = tt::tt_metal::ScratchpadSpecName{kBand}, .accessor_name = kBand});
    }
    reader.tensor_bindings.push_back({.tensor_parameter_name = kInput, .accessor_name = "input"});
    set_args(reader.compile_time_args, threads_ct);
    set_args(reader.compile_time_args, unit_ct);
    set_args(reader.compile_time_args, window_ct);
    set_args(
        reader.compile_time_args,
        {{"batch", geo.n},
         {"in_h", geo.h},
         {"in_w", geo.w},
         {"in_c", geo.c_in},
         {"elem_bytes", geo.elem_bytes},
         {"out_h", geo.h_out},
         {"out_w", geo.w_out},
         {"kernel_w", geo.kw},
         {"stride_h", geo.sh},
         {"stride_w", geo.sw},
         {"pad_top", geo.pt},
         {"pad_left", geo.pl},
         {"dil_h", geo.dh},
         {"dil_w", geo.dw},
         {"in_shard_rows", geo.in_shard_rows},
         {"in_w_stride", geo.in_w_stride},
         {"in_c_tiles", geo.c_in_t()},
         {"page_pitch", page_pitch},
         {"band_stage_batch", plan.band_stage_batch()}});
    if (band_chunk || spans) {
        set_args(reader.compile_time_args, {{"band_read_bytes", cg::kBandReadBytes}});
    }
    set_args(reader.compile_time_args, {{"window_depth_blocks", plan.window_depth_blocks()}});
    if (spans) {
        set_args(
            reader.compile_time_args,
            {{"neo_tile_rows", run_rows},
             {"band_row_sticks", geo.band_row_sticks()},
             {"band_push_rounds", cg::kBandPushRounds}});
    }
    if (window_gathered) {
        set_args(reader.compile_time_args, {{"window_block_rows", plan.group_rows_dealt}});
    }
    if (lean) {
        set_args(reader.compile_time_args, {{"gather_inflight", plan.gather_inflight()}});
    }
    reader.runtime_arg_schema.runtime_arg_names = {
        "num_rounds", "round_start", "band_first", "band_sticks", "band_rows"};
    if (window_gathered) {
        append(reader.runtime_arg_schema.runtime_arg_names, {"window_first", "window_rows"});
    }
    if (rotated) {
        reader.runtime_arg_schema.runtime_arg_names.push_back("round_rot");
    }

    // The weight reader: the wave fills its rings with explicit sync (a multicast lands without the handler's credit).
    cg::CoreValues wmc_values;
    if (plan.wmc()) {
        wmc_values = cg::wmc_runtime_args(plan, *device, cores, static_cast<i64>(grid.x), pads);
    }
    auto any_set = [&](const std::string& name) {
        auto it = wmc_values.find(name);
        if (it == wmc_values.end()) {
            return false;
        }
        for (const auto& [core, value] : it->second) {
            if (value != 0) {
                return true;
            }
        }
        return false;
    };
    auto drop = [&](const std::vector<std::string>& names) {
        for (const auto& name : names) {
            wmc_values.erase(name);
        }
    };
    const bool wmc_self = any_set("wmc_self");
    if (!wmc_self) {
        drop({"wmc_self"});
        drop(kWmcPullArgs);
    }
    const bool wmc_dchain = any_set("wmc_dnext");
    if (wmc_dchain) {
        add_semaphores(kWmcDchainSemaphores);
    } else {
        drop(kWmcDchainArgs);
    }
    if (!wmc_bias) {
        drop(kWmcBiasArgs);
    }
    KernelSpec weight_reader{
        .unique_id = tt::tt_metal::KernelSpecName{"weight_reader"},
        .source = std::string(kKernelDir) + "conv2d_weight_reader.cpp",
        .num_threads = u32(cg::kWeightReaders),
    };
    if (plan.wmc()) {
        std::vector<std::string> weight_explicit = {"cb_weight"};
        if (split_w) {
            weight_explicit.push_back("cb_weight_hi");
        }
        if (has_bias) {
            weight_explicit.push_back("cb_bias");
        }
        weight_reader.hw_config = with_explicit_sync(ttnn::create_reader_datamovement_config(), weight_explicit);
    } else {
        weight_reader.hw_config = ttnn::create_reader_datamovement_config();
    }
    {
        auto flags = common_defines;
        flags.insert(
            flags.end(),
            {{"CONV2D_WMC", plan.wmc()},
             {"CONV2D_WMC_SUB", cg::wmc_sub_major(plan)},
             {"CONV2D_WMC_SELF", wmc_self},
             {"CONV2D_WMC_DCHAIN", wmc_dchain},
             {"CONV2D_WMC_BIAS", wmc_bias},
             {"CONV2D_WMC_PIPE", plan.wmc_pipe()},
             {"CONV2D_WMC_BANK_READS", plan.wmc_bank_reads()}});
        weight_reader.compiler_options.defines = defines_of(flags);
    }
    weight_reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_weight"}, "cb_weight"));
    if (split_w) {
        weight_reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_weight_hi"}, "cb_weight_hi"));
    }
    weight_reader.tensor_bindings.push_back(
        {.tensor_parameter_name = TensorParamName{"weight"}, .accessor_name = "weight"});
    if (has_bias) {
        weight_reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_bias"}, "cb_bias"));
        weight_reader.tensor_bindings.push_back(
            {.tensor_parameter_name = TensorParamName{"bias"}, .accessor_name = "bias"});
    }
    set_args(weight_reader.compile_time_args, channel_ct);
    set_args(weight_reader.compile_time_args, split_ct);
    set_args(weight_reader.compile_time_args, {{"k_tiles", geo.k_t()}});
    std::vector<std::string> weight_semaphores;
    std::vector<std::string> weight_args = {"col_start"};
    if (plan.wmc()) {
        append(weight_semaphores, kWmcSemaphores);
        if (wmc_dchain) {
            append(weight_semaphores, kWmcDchainSemaphores);
        }
        if (wmc_bias) {
            append(weight_semaphores, kWmcBiasSemaphores);
        }
        append(weight_args, wmc_runtime_arg_names());
    }
    if (wmc_self) {
        weight_args.push_back("wmc_self");
        append(weight_args, kWmcPullArgs);
    }
    if (wmc_dchain) {
        append(weight_args, kWmcDchainArgs);
    }
    if (wmc_bias) {
        append(weight_args, kWmcBiasArgs);
    }
    for (const auto& name : weight_semaphores) {
        weight_reader.semaphore_bindings.push_back(
            {.semaphore_spec_name = tt::tt_metal::SemaphoreSpecName{name}, .accessor_name = name});
    }
    for (const auto& name : weight_args) {
        weight_reader.runtime_arg_schema.runtime_arg_names.push_back(name);
    }

    // The NEOs.
    const bool progressive = cg::wmc_progressive(plan);
    const bool sub_major = cg::wmc_sub_major(plan);
    const bool shares_arg = progressive || sub_major || plan.mb2();
    KernelSpec compute{
        .unique_id = tt::tt_metal::KernelSpecName{"compute"},
        .source = std::string(kKernelDir) + "conv2d_compute.cpp",
        .num_threads = u32(C),
    };
    compute.hw_config = tt::tt_metal::ComputeHardwareConfig{
        .fpu_math_fidelity = params.math_fidelity,
        .sfpu_precision_mode =
            params.math_approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = params.fp32_dest_acc_en,
        .double_buffer_dest = true,
    };
    {
        auto flags = common_defines;
        flags.insert(
            flags.end(),
            {{"CONV2D_UNBAND", unband},
             {"CONV2D_WMC_PROGRESSIVE", progressive},
             {"CONV2D_WMC_SUB", sub_major},
             {"CONV2D_FUSED_TILIZE", cg::fused_tilize(plan)},
             {"CONV2D_OUT_BLOCKED", sub_blocked},
             {"CONV2D_OUT_UNIT", sub_blocked && !window_block && !out_run && out_block != plan.n_sub()},
             {"CONV2D_OUT_RUN", out_run},
             {"CONV2D_OUT_SHADOW", out_shadow},
             {"CONV2D_MB2", plan.mb2()},
             {"CONV2D_MB2_ONE", plan.mb2() && geo.row_entries() == 1},
             {"CONV2D_TAPS", geo.taps_regime},
             {"CONV2D_SPANS", spans},
             {"CONV2D_WINDOW_IN_PLACE", window_block},
             {"CONV2D_CELL_RUNS", cells_dealt},
             {"CONV2D_CELL_COLUMNS", window_gathered},
             {"CONV2D_WMC_PADS", !pads.empty()}});
        compute.compiler_options.defines = defines_of(flags);
    }
    compute.dfb_bindings.push_back(
        window_block ? tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_window_rows"}, "cb_window_rows")
                     : tt::tt_metal::ConsumerOf(DFBSpecName{"cb_window_rows"}, "cb_window_rows"));
    if (!plan.mb2()) {
        compute.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_window_tiles"}, "cb_window_tiles"));
        compute.dfb_bindings.push_back(tt::tt_metal::ConsumerOf(DFBSpecName{"cb_window_tiles"}, "cb_window_tiles"));
    }
    compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_weight"}, "cb_weight"));
    compute.dfb_bindings.push_back(
        out_blocked ? tt::tt_metal::BlockedProducerOf(DFBSpecName{"cb_out_tiles"}, "cb_out_tiles", u32(out_block))
                    : tt::tt_metal::ProducerOf(DFBSpecName{"cb_out_tiles"}, "cb_out_tiles"));
    if (split_k) {
        compute.dfb_bindings.push_back(
            tt::tt_metal::ProducerOf(DFBSpecName{"cb_window_tiles_hi"}, "cb_window_tiles_hi"));
        compute.dfb_bindings.push_back(
            tt::tt_metal::ConsumerOf(DFBSpecName{"cb_window_tiles_hi"}, "cb_window_tiles_hi"));
    }
    if (split_w) {
        compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_weight_hi"}, "cb_weight_hi"));
    }
    if (has_bias) {
        compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_bias"}, "cb_bias"));
    }
    if (unband) {
        compute.dfb_bindings.push_back(tt::tt_metal::ConsumerOf(DFBSpecName{"cb_band_tiles"}, "cb_band_tiles"));
        compute.dfb_bindings.push_back(band_rows_binding(DFBEndpointType::PRODUCER));
    }
    if (spans) {
        compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_band"}, "cb_band"));
    }
    set_args(compute.compile_time_args, threads_ct);
    set_args(compute.compile_time_args, unit_ct);
    set_args(compute.compile_time_args, channel_ct);
    set_args(compute.compile_time_args, window_ct);
    set_args(compute.compile_time_args, split_ct);
    set_args(
        compute.compile_time_args,
        {{"activation", static_cast<i64>(params.activation)}, {"tag_threads", 0}, {"in_c_tiles", geo.c_in_t()}});
    if (geo.taps_regime) {
        set_args(compute.compile_time_args, {{"window_row_faces", geo.stick_faces()}});
    }
    if (spans) {
        set_args(
            compute.compile_time_args,
            {{"kernel_w", geo.kw},
             {"in_c", geo.c_in},
             {"out_w", geo.w_out},
             {"out_h", geo.h_out},
             {"in_h", geo.h},
             {"in_w", geo.w},
             {"stride_h", geo.sh},
             {"dil_h", geo.dh},
             {"out_positions", geo.m()},
             {"window_depth_blocks", plan.window_depth_blocks()},
             {"neo_tile_rows", run_rows},
             {"neo_run_tiles", out_block},
             {"band_row_sticks", geo.band_row_sticks()},
             {"band_entries", plan.band_entries()},
             {"band_push_rounds", cg::kBandPushRounds}});
    }
    // A NEO's run of the cluster's output tiles, by tile-rows or by cells: its block of the borrowed output.
    const std::vector<std::pair<std::string, i64>> window_ring_ct = {
        {"window_ring_rows", plan.window_rows_entries()}, {"neo_run_tiles", plan.neo_cells()}};
    if (window_block) {
        set_args(compute.compile_time_args, window_ring_ct);
        if (cells_dealt) {
            // The kernel cuts a run into passes itself (conv2d_cell_runs.hpp), and checks that it finds the plan's.
            set_args(compute.compile_time_args, {{"cell_passes", plan.cell_passes()}});
        } else {
            set_args(
                compute.compile_time_args,
                {{"neo_tile_rows", plan.neo_tile_rows()}, {"pass_tile_rows", plan.pass_rows()}});
        }
        compute.runtime_arg_schema.runtime_arg_names = {"window_rows"};
    } else {
        compute.runtime_arg_schema.runtime_arg_names = {"num_rounds", "band_rows"};
    }
    if (spans) {
        compute.runtime_arg_schema.runtime_arg_names.push_back("round_start");
    }
    if (shares_arg) {
        compute.runtime_arg_schema.runtime_arg_names.push_back("wmc_shares");
    }
    if (out_shadow) {
        compute.runtime_arg_schema.runtime_arg_names.push_back("col_start");
    }

    // The writer: explicit sync where it waits for, stores or not, and pops whole blocks.
    KernelSpec writer{
        .unique_id = tt::tt_metal::KernelSpecName{"writer"},
        .source = std::string(kKernelDir) + "conv2d_writer.cpp",
        .num_threads = u32(W),
    };
    std::vector<std::string> writer_explicit;
    if (out_blocked) {
        writer_explicit.push_back("cb_out_tiles");
    }
    if (window_in_place) {
        writer_explicit.push_back("cb_window_rows");
    }
    if (spans) {
        writer_explicit.push_back("cb_band");
    }
    writer.hw_config = writer_explicit.empty()
                           ? ttnn::create_writer_datamovement_config()
                           : with_explicit_sync(ttnn::create_writer_datamovement_config(), writer_explicit);
    writer.compiler_options.defines = defines_of({
        {"CONV2D_WINDOW_IN_PLACE", window_block},
        {"CONV2D_WINDOW_GATHERED", window_gathered},
        {"CONV2D_CELL_COLUMNS", window_gathered},
        {"CONV2D_ROT", rotated},
        {"CONV2D_OUT_BLOCKED", sub_blocked},
        {"CONV2D_OUT_DIRECT", out_direct},
        {"CONV2D_OUT_RUN", out_run},
        {"CONV2D_OUT_SHADOW", out_shadow},
        {"CONV2D_OUT_NATIVE", out_native},
        {"CONV2D_SUB_MAJOR", plan.mb2() && plan.n_sub() != plan.n_b()},
        {"CONV2D_SPANS", spans},
    });
    writer.dfb_bindings.push_back(
        out_blocked ? tt::tt_metal::BlockedConsumerOf(DFBSpecName{"cb_out_tiles"}, "cb_out_tiles", u32(out_block))
                    : tt::tt_metal::ConsumerOf(DFBSpecName{"cb_out_tiles"}, "cb_out_tiles"));
    if (window_in_place) {
        writer.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_window_rows"}, "cb_window_rows"));
    }
    if (window_block) {
        set_args(writer.compile_time_args, window_ring_ct);
    }
    if (out_run) {
        set_args(writer.compile_time_args, {{"neo_run_tiles", out_block}});
    }
    if (spans) {
        TT_FATAL(W == 1, "conv2d codegen: spans need one writer hart, which pushes the band ({} harts)", W);
        writer.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_band"}, "cb_band"));
        writer.semaphore_bindings.push_back(
            {.semaphore_spec_name = tt::tt_metal::SemaphoreSpecName{kBandReady}, .accessor_name = kBandReady});
        writer.scratchpad_bindings.push_back(
            {.scratchpad_spec_name = tt::tt_metal::ScratchpadSpecName{kBandBase}, .accessor_name = kBandBase});
        set_args(
            writer.compile_time_args,
            {{"in_h", geo.h},
             {"in_c", geo.c_in},
             {"out_h", geo.h_out},
             {"out_w", geo.w_out},
             {"out_positions", geo.m()},
             {"stride_h", geo.sh},
             {"window_reach_rows", geo.dh * (geo.kh - 1)},
             {"neo_tile_rows", run_rows},
             {"band_row_sticks", geo.band_row_sticks()},
             {"band_entries", plan.band_entries()},
             {"band_push_rounds", cg::kBandPushRounds}});
    }
    writer.tensor_bindings.push_back({.tensor_parameter_name = kOutput, .accessor_name = "output"});
    set_args(writer.compile_time_args, threads_ct);
    set_args(writer.compile_time_args, unit_ct);
    set_args(writer.compile_time_args, channel_ct);
    if (window_block) {
        writer.runtime_arg_schema.runtime_arg_names = {"window_rows"};
    } else {
        writer.runtime_arg_schema.runtime_arg_names = {"num_rounds", "round_start", "col_start"};
    }
    if (out_native) {
        TT_FATAL(
            W == 1 && geo.native_out_rows >= 1,
            "conv2d codegen: the writer sends the output to the native op's shards with one hart ({}), shards of {} "
            "tile-rows",
            W,
            geo.native_out_rows);
        // The output's shards, in tile-rows; the most tiles of one write; and of a plan that deals tile-rows, the first
        // one of the cluster's.
        set_args(
            writer.compile_time_args,
            {{"out_shard_tile_rows", geo.native_out_rows}, {"out_write_tiles", cg::kOutWriteMostTiles}});
        if (window_block) {
            writer.runtime_arg_schema.runtime_arg_names.push_back("window_first");
        }
    }
    if (rotated) {
        writer.runtime_arg_schema.runtime_arg_names.push_back("round_rot");
    }

    tt::tt_metal::Group<KernelSpec> kernels;
    if (!window_in_place) {
        kernels.push_back(reader);
    }
    kernels.insert(kernels.end(), {weight_reader, compute, writer});
    tt::tt_metal::Group<tt::tt_metal::KernelSpecName> kernel_names;
    kernel_names.reserve(kernels.size());
    for (const auto& kernel : kernels) {
        kernel_names.push_back(kernel.unique_id);
    }
    ProgramSpec spec{
        .name = "conv2d",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dfbs),
        .semaphores = std::move(semaphores),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {tt::tt_metal::WorkUnitSpec{
            .name = "main", .kernels = std::move(kernel_names), .target_nodes = core_set}},
    };

    // Cluster (m, n) = cores[n * g_m + m]: the rounds of M group m, the channel tiles of N group n. A pad has no
    // rounds, no band and no tile-row of the output; its bias is its group's.
    struct CoreArgs {
        i64 num_rounds = 0, round_start = 0, col_start = 0, band_first = 0, band_sticks = 0, band_rows = 0;
        i64 round_rot = 0;
        // A plan that deals tile-rows (its window in place): the tile-rows of M group m, from the first of its shard.
        i64 window_rows = 0, window_first = 0;
    };
    std::vector<std::pair<CoreCoord, CoreArgs>> per_core;
    for (i64 n = 0; n < plan.g_n; ++n) {
        for (i64 m = 0; m < plan.g_m; ++m) {
            CoreArgs a;
            std::tie(a.round_start, a.num_rounds) = plan.group_rounds(m);
            a.col_start = n * plan.n_b();
            std::tie(a.band_first, a.band_sticks) = plan.band_of(m);
            a.band_rows = plan.band_rows_of(m);
            a.round_rot = plan.round_rot(n, a.num_rounds);
            if (window_block) {
                a.window_rows = std::min(plan.group_rows_dealt, geo.m_t() - m * plan.group_rows_dealt);
                a.window_first = m * plan.group_rows_dealt;
                TT_FATAL(a.window_rows >= 1, "conv2d codegen: M group {} of {} has no tile-row", m, plan.g_m);
            }
            per_core.emplace_back(cores[n * plan.g_m + m], a);
        }
    }
    for (const auto& [n, group_pads] : pads) {
        for (const auto& core : group_pads) {
            CoreArgs a;
            a.col_start = n * plan.n_b();
            per_core.emplace_back(core, a);
        }
    }

    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    KernelRunArgs reader_args{.kernel = reader.unique_id};
    KernelRunArgs weight_args_values{.kernel = weight_reader.unique_id};
    KernelRunArgs compute_args{.kernel = compute.unique_id};
    KernelRunArgs writer_args{.kernel = writer.unique_id};
    for (const auto& [core, a] : per_core) {
        if (!window_in_place) {
            auto& r = reader_args.runtime_arg_values;
            r["num_rounds"][core] = u32(a.num_rounds);
            r["round_start"][core] = u32(a.round_start);
            r["band_first"][core] = u32(a.band_first);
            r["band_sticks"][core] = u32(a.band_sticks);
            r["band_rows"][core] = u32(a.band_rows);
            if (rotated) {
                r["round_rot"][core] = u32(a.round_rot);
            }
            if (window_gathered) {
                r["window_first"][core] = u32(a.window_first);
                r["window_rows"][core] = u32(a.window_rows);
            }
        }
        weight_args_values.runtime_arg_values["col_start"][core] = u32(a.col_start);
        auto& c = compute_args.runtime_arg_values;
        if (window_block) {
            c["window_rows"][core] = u32(a.window_rows);
        } else {
            c["num_rounds"][core] = u32(a.num_rounds);
            c["band_rows"][core] = u32(a.band_rows);
        }
        if (spans) {
            c["round_start"][core] = u32(a.round_start);
        }
        if (out_shadow) {
            c["col_start"][core] = u32(a.col_start);
        }
        if (shares_arg) {
            c["wmc_shares"][core] = plan.wmc() ? wmc_values.at("wmc_num_inj").at(core) : 1u;
        }
        auto& w = writer_args.runtime_arg_values;
        if (window_block) {
            w["window_rows"][core] = u32(a.window_rows);
            if (out_native) {
                w["window_first"][core] = u32(a.window_first);
            }
        } else {
            w["num_rounds"][core] = u32(a.num_rounds);
            w["round_start"][core] = u32(a.round_start);
            w["col_start"][core] = u32(a.col_start);
        }
        if (rotated) {
            w["round_rot"][core] = u32(a.round_rot);
        }
    }
    for (const auto& name : weight_args) {
        if (name == "col_start") {
            continue;
        }
        for (const auto& [core, value] : wmc_values.at(name)) {
            weight_args_values.runtime_arg_values[name][core] = value;
        }
    }

    ProgramRunArgs run_args;
    if (!window_in_place) {
        run_args.kernel_run_args.push_back(std::move(reader_args));
    }
    run_args.kernel_run_args.push_back(std::move(weight_args_values));
    run_args.kernel_run_args.push_back(std::move(compute_args));
    run_args.kernel_run_args.push_back(std::move(writer_args));
    run_args.tensor_args.insert({kInput, input.mesh_tensor()});
    run_args.tensor_args.insert({TensorParamName{"weight"}, weight.mesh_tensor()});
    if (has_bias) {
        run_args.tensor_args.insert({TensorParamName{"bias"}, inputs.bias->mesh_tensor()});
    }
    run_args.tensor_args.insert({kOutput, output.mesh_tensor()});
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
