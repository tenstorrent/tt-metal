// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_planes.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_padgrid.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_planes_rows.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

namespace {

// The planes' row classes, [(r, Q_r)] in the shard's order: r = a mod s_h over the window's rows a, Q_r the plane rows
// a tap of class r reaches past an output row. kW planes a class.
std::vector<std::pair<i64, i64>> plane_classes(const Geometry& geo) {
    std::vector<std::pair<i64, i64>> classes;
    classes.reserve(static_cast<std::size_t>(std::min(geo.kh, geo.sh)));
    for (i64 r = 0; r < std::min(geo.kh, geo.sh); ++r) {
        classes.emplace_back(r, (geo.kh - 1 - r) / geo.sh);
    }
    return classes;
}

// The host input `x` ([N, H, W, C_in]) as the plan's plane shards, [clusters * shard_sticks, C_in] (planes_upload).
std::vector<bfloat16> plane_shards(const std::vector<bfloat16>& x, const Plan& plan) {
    const Geometry& g = plan.geo;
    const i64 G = plan.group_sticks();
    const i64 S = plan.shard_sticks();
    const i64 c = g.c_in;
    std::vector<bfloat16> shards(static_cast<std::size_t>(plan.g_m * S * c), bfloat16(0.0f));
    i64 at = 0;
    for (const auto& [r, q_r] : plane_classes(g)) {
        const i64 rows = g.h_out + q_r;
        const i64 plane_sticks = g.n * rows * g.w_out;
        const i64 length = G + q_r * g.w_out;
        for (i64 b = 0; b < g.kw; ++b) {
            for (i64 m = 0; m < plan.g_m; ++m) {
                const i64 first = plan.group_rounds(m).first * kTile;  // M group m's first output position
                for (i64 t = 0; t < length; ++t) {
                    const i64 p = first + t;  // the plane's stick
                    if (p >= plane_sticks) {
                        break;
                    }
                    const i64 img = p / (rows * g.w_out);
                    const i64 i = p / g.w_out % rows;
                    const i64 j = p % g.w_out;
                    const i64 y = i * g.sh - g.pt + r;
                    const i64 xx = j * g.sw - g.pl + b;
                    if (y < 0 || y >= g.h || xx < 0 || xx >= g.w) {
                        continue;
                    }
                    const auto src = x.begin() + ((img * g.h + y) * g.w + xx) * c;
                    std::copy(src, src + c, shards.begin() + (m * S + at + t) * c);
                }
            }
            at += length;
        }
    }
    TT_FATAL(at == S, "conv2d codegen: the planes fill {} of a shard's {} sticks", at, S);
    // The g_n clusters of an M group hold the same sticks: shard n * g_m + m is M group m's.
    std::vector<bfloat16> out;
    out.reserve(static_cast<std::size_t>(plan.g_n) * shards.size());
    for (i64 n = 0; n < plan.g_n; ++n) {
        out.insert(out.end(), shards.begin(), shards.end());
    }
    return out;
}

}  // namespace

std::vector<CoreCoord> planes_cores(const Plan& plan, const CoreCoord& grid) { return plan_cores(plan, grid); }

tt::tt_metal::MemoryConfig planes_input_memory_config(const Plan& plan, const CoreCoord& grid) {
    const tt::tt_metal::ShardSpec shard(
        cores_to_set(planes_cores(plan, grid)),
        {static_cast<std::uint32_t>(plan.shard_sticks()), static_cast<std::uint32_t>(plan.geo.c_in)},
        tt::tt_metal::ShardOrientation::ROW_MAJOR);
    return tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard};
}

Tensor planes_upload(const Tensor& input, const Plan& plan, tt::tt_metal::distributed::MeshDevice* device) {
    const Geometry& g = plan.geo;
    TT_FATAL(
        input.storage_type() == ttnn::StorageType::HOST && input.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
            input.dtype() == tt::tt_metal::DataType::BFLOAT16,
        "PLANES: a row-major bfloat16 input from the host");
    const std::vector<bfloat16> x = input.to_vector<bfloat16>();
    TT_FATAL(
        static_cast<i64>(x.size()) == g.n * g.h * g.w * g.c_in,
        "conv2d codegen: the input has {} values, the call {}",
        x.size(),
        g.n * g.h * g.w * g.c_in);
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape(
            {1,
             1,
             static_cast<std::uint32_t>(plan.clusters() * plan.shard_sticks()),
             static_cast<std::uint32_t>(g.c_in)}),
        tt::tt_metal::TensorLayout(
            input.dtype(),
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
            planes_input_memory_config(plan, device->compute_with_storage_grid_size())));
    return Tensor::from_vector(plane_shards(x, plan), spec, device);
}

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen

namespace ttnn::prim {

namespace {

namespace cg = ttnn::operations::experimental::quasar::conv2d_codegen;
using cg::i64;
using tt::tt_metal::CoreCoord;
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

constexpr const char* kPlanesKernelDir = "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";
// One hart hands the plane shard to the NEOs and stores the output.
constexpr i64 kPlanesWriters = 1;

// The op's wave semaphores and arguments (as kWmc* in conv2d_codegen_program_factory.cpp).
const std::vector<std::string> kPlanesWmcSemaphores = {
    "wmc_ready", "wmc_landed", "wmc_tok0", "wmc_tok1", "wmc_tok2", "wmc_val"};
const std::vector<std::string> kPlanesWmcDchainSemaphores = {"wmc_dgo"};
const std::vector<std::string> kPlanesWmcDchainArgs = {"wmc_dram_readers", "wmc_dnext"};
const std::vector<std::string> kPlanesWmcPullArgs = {"wmc_src", "wmc_nself", "wmc_self0", "wmc_self1"};
const std::vector<std::string> kPlanesWmcBiasSemaphores = {"wmc_bias"};
const std::vector<std::string> kPlanesWmcBiasArgs = {"wmc_bias_inj"};

std::vector<std::string> planes_wmc_runtime_arg_names() {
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

std::uint32_t planes_u32(i64 value) {
    TT_FATAL(
        value >= 0 && value <= static_cast<i64>(std::numeric_limits<std::uint32_t>::max()),
        "conv2d codegen: {} does not fit a 32-bit argument",
        value);
    return static_cast<std::uint32_t>(value);
}

DataflowBufferSpec planes_ring(
    const std::string& name,
    i64 entries,
    tt::tt_metal::DataType dtype,
    std::optional<TensorParamName> borrowed_from = std::nullopt) {
    const tt::DataFormat format = tt::tt_metal::datatype_to_dataformat_converter(dtype);
    return DataflowBufferSpec{
        .unique_id = DFBSpecName{name},
        .entry_size = planes_u32(static_cast<i64>(tt::tile_size(format))),
        .num_entries = planes_u32(entries),
        .data_format_metadata = format,
        .borrowed_from = std::move(borrowed_from),
    };
}

DataMovementHardwareConfig planes_explicit_sync(DataMovementHardwareConfig hw, const std::vector<std::string>& dfbs) {
    tt::tt_metal::Group<DFBSpecName> names;
    for (const auto& name : dfbs) {
        names.push_back(DFBSpecName{name});
    }
    hw.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = names};
    return hw;
}

void planes_set_args(KernelSpec::CompileTimeArgs& args, const std::vector<std::pair<std::string, i64>>& values) {
    for (const auto& [name, value] : values) {
        args[name] = planes_u32(value);
    }
}

void planes_bind_semaphores(KernelSpec& kernel, const std::vector<std::string>& names) {
    for (const auto& name : names) {
        kernel.semaphore_bindings.push_back({.semaphore_spec_name = SemaphoreSpecName{name}, .accessor_name = name});
    }
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenPlanesProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    const cg::Geometry& geo = plan.geo;
    const i64 C = cg::kCompute;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    const bool has_bias = inputs.bias.has_value();
    TT_FATAL(plan.kind == cg::PlanKind::Planes, "conv2d codegen: the PLANES program takes a PlanesPlan");
    TT_FATAL(has_bias == geo.has_bias, "conv2d codegen: the plan was sized for another bias setting");
    TT_FATAL(
        static_cast<i64>(weight.padded_shape()[2]) == geo.k_t() * cg::kTile,
        "conv2d: the prepared weight has {} rows, the call's window {}",
        weight.padded_shape()[2],
        geo.k_t() * cg::kTile);
    TT_FATAL(
        plan.wmc() && plan.kw_hi() == 0, "conv2d: a PLANES plan multicasts its weight slices (WMC), each in one ring");
    TT_FATAL(
        plan.group_sticks() == plan.rounds_per_group * cg::kTile,
        "conv2d: a PLANES plan counts a cluster's tile-rows, {} of them are not its {} output positions",
        plan.rounds_per_group,
        plan.group_sticks());
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const std::vector<CoreCoord> cores = cg::planes_cores(plan, grid);
    const tt::tt_metal::CoreRangeSet core_set = cg::cores_to_set(cores);
    TT_FATAL(cg::wmc_pad_groups(plan, cores).empty(), "conv2d: a PLANES plan's N groups are one rectangle each");

    tt::tt_metal::Group<DataflowBufferSpec> dfbs;
    dfbs.push_back(planes_ring("cb_band", plan.band_entries(), input.dtype(), TensorParamName{"input"}));
    dfbs.push_back(planes_ring("cb_weight", plan.weight_entries(), weight.dtype()));
    dfbs.push_back(planes_ring("cb_out_tiles", plan.out_entries(), output.dtype()));
    if (has_bias) {
        dfbs.push_back(planes_ring("cb_bias", plan.bias_entries(), inputs.bias->dtype()));
    }
    const bool head = plan.planes_head();
    const bool rowwait = head;  // the NEOs follow the wave K tile-row by K tile-row
    const bool wmc_bias = plan.wmc_bias_inject();
    std::vector<std::string> wave_semaphores;
    if (head) {
        for (i64 j = 0; j < cg::kHeadMaxShares; ++j) {
            wave_semaphores.push_back("wmc_w" + std::to_string(j));
        }
    } else {
        wave_semaphores = kPlanesWmcSemaphores;
    }
    if (wmc_bias) {
        wave_semaphores.insert(wave_semaphores.end(), kPlanesWmcBiasSemaphores.begin(), kPlanesWmcBiasSemaphores.end());
    }
    std::vector<std::string> semaphores = wave_semaphores;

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

    // N group n's first channel tile, by cluster.
    std::map<CoreCoord, std::uint32_t> col_start;
    for (i64 n = 0; n < plan.g_n; ++n) {
        for (i64 m = 0; m < plan.g_m; ++m) {
            col_start[cores[n * plan.g_m + m]] = planes_u32(n * plan.n_b());
        }
    }

    // The op's weight reader (the streamed head-first wave, or the PIPE one), the slice K-major.
    cg::CoreValues wmc_values = cg::wmc_runtime_args(plan, *device, cores, static_cast<i64>(grid.x), {});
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
    TT_FATAL(!any_set("wmc_self"), "PLANES: no member pulls its slice");
    const std::map<CoreCoord, std::uint32_t> shares = wmc_values.at("wmc_num_inj");
    const cg::CoreValues head_values = head ? cg::head_wave_args(plan, wmc_values, has_bias) : cg::CoreValues{};
    drop({"wmc_self"});
    drop(kPlanesWmcPullArgs);
    const bool wmc_dchain = any_set("wmc_dnext");
    if (wmc_dchain) {
        semaphores.insert(semaphores.end(), kPlanesWmcDchainSemaphores.begin(), kPlanesWmcDchainSemaphores.end());
    } else {
        drop(kPlanesWmcDchainArgs);
    }
    if (!wmc_bias) {
        drop(kPlanesWmcBiasArgs);
    }
    if (head) {  // the wave's arguments are its packed words (and the turn on DRAM, where the reads are chained)
        cg::CoreValues packed = head_values;
        if (wmc_dchain) {
            packed["wmc_dnext"] = wmc_values.at("wmc_dnext");
        }
        wmc_values = std::move(packed);
    }

    KernelSpec weight_reader{
        .unique_id = KernelSpecName{"weight_reader"},
        .source = std::string(kPlanesKernelDir) + "conv2d_weight_reader.cpp",
        .num_threads = planes_u32(cg::kWeightReaders),
    };
    {
        std::vector<std::string> explicit_dfbs = {"cb_weight"};
        if (has_bias) {
            explicit_dfbs.push_back("cb_bias");
        }
        weight_reader.hw_config = planes_explicit_sync(ttnn::create_reader_datamovement_config(), explicit_dfbs);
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
        defines[head ? "CONV2D_WMC_HEAD" : "CONV2D_WMC_PIPE"] = "1";
        if (head) {
            defines["CONV2D_WMC_HEAD_MAX_SHARES"] = std::to_string(cg::kHeadMaxShares);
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
    planes_set_args(
        weight_reader.compile_time_args,
        {{"n_tiles", geo.n_t()},
         {"n_block_tiles", plan.n_b()},
         {"n_subblock_tiles", plan.n_sub()},
         {"k_lo_tiles", plan.k_lo()},
         {"kw_lo_tiles", plan.kw_lo()},
         {"k_tiles", geo.k_t()}});
    planes_bind_semaphores(weight_reader, wave_semaphores);
    if (wmc_dchain) {
        planes_bind_semaphores(weight_reader, kPlanesWmcDchainSemaphores);
    }
    std::vector<std::string> weight_args = {"col_start"};
    if (head) {
        weight_args.insert(weight_args.end(), cg::kHeadWaveArgs.begin(), cg::kHeadWaveArgs.end());
        if (wmc_dchain) {
            weight_args.push_back("wmc_dnext");
        }
    } else {
        const auto names = planes_wmc_runtime_arg_names();
        weight_args.insert(weight_args.end(), names.begin(), names.end());
        if (wmc_dchain) {
            weight_args.insert(weight_args.end(), kPlanesWmcDchainArgs.begin(), kPlanesWmcDchainArgs.end());
        }
        if (wmc_bias) {
            weight_args.insert(weight_args.end(), kPlanesWmcBiasArgs.begin(), kPlanesWmcBiasArgs.end());
        }
    }
    for (const auto& name : weight_args) {
        weight_reader.runtime_arg_schema.runtime_arg_names.push_back(name);
    }

    // The dealing of a cluster's tile-rows to its NEOs and passes (conv2d_planes_rows.hpp), as the compute kernel and
    // the writer both take it.
    const std::vector<std::pair<std::string, i64>> deal_ct = {
        {"compute_threads", C},
        {"n_block_tiles", plan.n_b()},
        {"n_subblock_tiles", plan.n_sub()},
        {"pass_tile_rows", plan.planes_pass_rows()},
        {"block_tile_rows", plan.planes_block_rows()},
        {"neo_passes", plan.planes_neo_passes()},
        {"band_entries", plan.band_entries()}};

    KernelSpec compute{
        .unique_id = KernelSpecName{"compute"},
        .source = std::string(kPlanesKernelDir) + "conv2d_planes_compute.cpp",
        .num_threads = planes_u32(C),
    };
    compute.hw_config = tt::tt_metal::ComputeHardwareConfig{
        .fpu_math_fidelity = params.math_fidelity,
        .sfpu_precision_mode =
            params.math_approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = params.fp32_dest_acc_en,
        .double_buffer_dest = true,
    };
    {
        auto defines = bias_defines;
        if (rowwait) {
            defines["CONV2D_PLANES_ROWWAIT"] = "1";
        }
        compute.compiler_options.defines = defines;
    }
    compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_band"}, "cb_band"));
    compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_weight"}, "cb_weight"));
    compute.dfb_bindings.push_back(
        tt::tt_metal::BlockedProducerOf(DFBSpecName{"cb_out_tiles"}, "cb_out_tiles", planes_u32(plan.blk())));
    if (has_bias) {
        compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_bias"}, "cb_bias"));
    }
    planes_set_args(compute.compile_time_args, deal_ct);
    planes_set_args(
        compute.compile_time_args,
        {{"cluster_tile_rows", plan.rounds_per_group},
         {"k_tiles", geo.k_t()},
         {"in_c_tiles", geo.c_in_t()},
         {"kernel_w", geo.kw},
         {"taps", geo.taps()},
         {"stride_h", geo.sh},
         {"out_w", geo.w_out},
         {"activation", static_cast<i64>(params.activation)}});
    compute.runtime_arg_schema.runtime_arg_names = {"pl_rows"};
    if (!rowwait) {
        compute.runtime_arg_schema.runtime_arg_names.push_back("wmc_shares");
    }

    // The writer hart: the plane shard handed to the NEOs, the output's blocks stored to DRAM.
    KernelSpec writer{
        .unique_id = KernelSpecName{"writer"},
        .source = std::string(kPlanesKernelDir) + "conv2d_planes_writer.cpp",
        .num_threads = planes_u32(kPlanesWriters),
    };
    writer.hw_config = planes_explicit_sync(ttnn::create_writer_datamovement_config(), {"cb_band", "cb_out_tiles"});
    writer.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_band"}, "cb_band"));
    writer.dfb_bindings.push_back(
        tt::tt_metal::BlockedConsumerOf(DFBSpecName{"cb_out_tiles"}, "cb_out_tiles", planes_u32(plan.blk())));
    writer.tensor_bindings.push_back({.tensor_parameter_name = TensorParamName{"output"}, .accessor_name = "output"});
    planes_set_args(writer.compile_time_args, deal_ct);
    planes_set_args(writer.compile_time_args, {{"n_tiles", geo.n_t()}});
    writer.runtime_arg_schema.runtime_arg_names = {"pl_rows", "pl_row0", "col_start"};

    tt::tt_metal::Group<SemaphoreSpec> semaphore_specs;
    for (const auto& name : semaphores) {
        semaphore_specs.push_back(SemaphoreSpec{.unique_id = SemaphoreSpecName{name}, .target_nodes = core_set});
    }
    ProgramSpec spec{
        .name = "conv2d_planes",
        .kernels = {weight_reader, compute, writer},
        .dataflow_buffers = std::move(dfbs),
        .semaphores = std::move(semaphore_specs),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {tt::tt_metal::WorkUnitSpec{
            .name = "main",
            .kernels = {KernelSpecName{"weight_reader"}, KernelSpecName{"compute"}, KernelSpecName{"writer"}},
            .target_nodes = core_set}},
    };

    // Cluster (m, n): its M group's output tile-rows and the first of them.
    std::map<CoreCoord, std::uint32_t> pl_rows, pl_row0;
    i64 dealt = 0;
    for (i64 m = 0; m < plan.g_m; ++m) {
        const auto [first, rows] = plan.group_rounds(m);
        TT_FATAL(
            first == dealt && rows <= plan.rounds_per_group,
            "conv2d: M group {} of a PLANES plan takes {} tile-rows from {}, after {} dealt and with {} a cluster at "
            "most",
            m,
            rows,
            first,
            dealt,
            plan.rounds_per_group);
        dealt += rows;
        // The output ring holds neo_passes blocks a NEO for each run of channel tiles: every cluster's passes.
        const i64 passes = conv2d_planes::cluster_passes(
            planes_u32(rows), planes_u32(C), planes_u32(plan.planes_pass_rows()), planes_u32(plan.planes_block_rows()));
        TT_FATAL(
            passes <= plan.planes_neo_passes(),
            "conv2d: M group {} of a PLANES plan takes {} passes a NEO, the output ring holds {}",
            m,
            passes,
            plan.planes_neo_passes());
        for (i64 n = 0; n < plan.g_n; ++n) {
            const CoreCoord& core = cores[n * plan.g_m + m];
            pl_rows[core] = planes_u32(rows);
            pl_row0[core] = planes_u32(first);
        }
    }
    TT_FATAL(dealt == geo.m_t(), "conv2d: a PLANES plan deals {} of the output's {} tile-rows", dealt, geo.m_t());

    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    auto put = [](KernelRunArgs& run, const std::string& name, const std::map<CoreCoord, std::uint32_t>& values) {
        for (const auto& [core, value] : values) {
            run.runtime_arg_values[name][core] = value;
        }
    };
    KernelRunArgs weight_run{.kernel = KernelSpecName{"weight_reader"}};
    put(weight_run, "col_start", col_start);
    for (const auto& name : weight_args) {
        if (name != "col_start") {
            put(weight_run, name, wmc_values.at(name));
        }
    }
    KernelRunArgs compute_run{.kernel = KernelSpecName{"compute"}};
    put(compute_run, "pl_rows", pl_rows);
    if (!rowwait) {
        put(compute_run, "wmc_shares", shares);
    }
    KernelRunArgs writer_run{.kernel = KernelSpecName{"writer"}};
    put(writer_run, "pl_rows", pl_rows);
    put(writer_run, "pl_row0", pl_row0);
    put(writer_run, "col_start", col_start);

    ProgramRunArgs run_args;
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
