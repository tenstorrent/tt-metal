// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_ksplit.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

namespace {

tt::tt_metal::CoreRangeSet ksplit_grid_set(const Plan& plan) {
    return tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange(
        CoreCoord(0, 0), CoreCoord(static_cast<std::size_t>(plan.g_m - 1), static_cast<std::size_t>(plan.g_k - 1))));
}

tt::tt_metal::MemoryConfig ksplit_block_shards(const Plan& plan, i64 width) {
    const tt::tt_metal::ShardSpec shard(
        ksplit_grid_set(plan),
        {static_cast<std::uint32_t>(plan.out_shard_rows()), static_cast<std::uint32_t>(width)},
        tt::tt_metal::ShardOrientation::COL_MAJOR);
    return tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::BLOCK_SHARDED, tt::tt_metal::BufferType::L1, shard};
}

}  // namespace

std::vector<CoreCoord> ksplit_cores(const Plan& plan) {
    std::vector<CoreCoord> cores;
    for (i64 k = 0; k < plan.g_k; ++k) {
        for (i64 m = 0; m < plan.g_m; ++m) {
            cores.emplace_back(static_cast<std::size_t>(m), static_cast<std::size_t>(k));
        }
    }
    return cores;
}

tt::tt_metal::MemoryConfig ksplit_input_memory_config(const Plan& plan) {
    return ksplit_block_shards(plan, plan.geo.c_in);
}

tt::tt_metal::MemoryConfig ksplit_output_memory_config(const Plan& plan) {
    return ksplit_block_shards(plan, plan.n_blk() * kTile);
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

constexpr const char* kKsplitKernelDir = "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";
// One hart sends the partials, receives them, and hands the band and the identity to the NEOs; one writer returns
// the borrowed output's credits.
constexpr i64 kKsplitXferThreads = 1;
constexpr i64 kKsplitWriters = 1;
// Semaphores ks_p0.. and owner arguments ks_own0..: at most this many K groups.
constexpr i64 kKsplitMaxGroups = 4;

// The op's wave semaphores and arguments (as kWmc* in conv2d_codegen_program_factory.cpp).
const std::vector<std::string> kKsplitWmcSemaphores = {
    "wmc_ready", "wmc_landed", "wmc_tok0", "wmc_tok1", "wmc_tok2", "wmc_val"};
const std::vector<std::string> kKsplitWmcDchainSemaphores = {"wmc_dgo"};
const std::vector<std::string> kKsplitWmcDchainArgs = {"wmc_dram_readers", "wmc_dnext"};
const std::vector<std::string> kKsplitWmcPullArgs = {"wmc_src", "wmc_nself", "wmc_self0", "wmc_self1"};
const std::vector<std::string> kKsplitWmcBiasSemaphores = {"wmc_bias"};
const std::vector<std::string> kKsplitWmcBiasArgs = {"wmc_bias_inj"};

std::vector<std::string> ksplit_semaphore_names() {
    std::vector<std::string> names;
    names.reserve(static_cast<std::size_t>(kKsplitMaxGroups - 1));
    for (i64 s = 0; s < kKsplitMaxGroups - 1; ++s) {
        names.push_back("ks_p" + std::to_string(s));
    }
    return names;
}

std::vector<std::string> ksplit_owner_arg_names() {
    std::vector<std::string> names;
    names.reserve(static_cast<std::size_t>(kKsplitMaxGroups));
    for (i64 b = 0; b < kKsplitMaxGroups; ++b) {
        names.push_back("ks_own" + std::to_string(b));
    }
    return names;
}

std::vector<std::string> ksplit_wmc_runtime_arg_names() {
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

std::uint32_t ksplit_u32(i64 value) {
    TT_FATAL(
        value >= 0 && value <= static_cast<i64>(std::numeric_limits<std::uint32_t>::max()),
        "conv2d codegen: {} does not fit a 32-bit argument",
        value);
    return static_cast<std::uint32_t>(value);
}

std::uint32_t ksplit_noc_xy(tt::tt_metal::distributed::MeshDevice& device, const CoreCoord& core) {
    const CoreCoord w = device.worker_core_from_logical_core(core);
    return static_cast<std::uint32_t>((w.x << 16) | w.y);
}

DataflowBufferSpec ksplit_ring(
    const std::string& name,
    i64 entries,
    tt::tt_metal::DataType dtype,
    std::optional<TensorParamName> borrowed_from = std::nullopt) {
    const tt::DataFormat format = tt::tt_metal::datatype_to_dataformat_converter(dtype);
    return DataflowBufferSpec{
        .unique_id = DFBSpecName{name},
        .entry_size = ksplit_u32(static_cast<i64>(tt::tile_size(format))),
        .num_entries = ksplit_u32(entries),
        .data_format_metadata = format,
        .borrowed_from = std::move(borrowed_from),
    };
}

DataMovementHardwareConfig ksplit_explicit_sync(DataMovementHardwareConfig hw, const std::vector<std::string>& dfbs) {
    tt::tt_metal::Group<DFBSpecName> names;
    for (const auto& name : dfbs) {
        names.push_back(DFBSpecName{name});
    }
    hw.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = names};
    return hw;
}

void ksplit_set_args(KernelSpec::CompileTimeArgs& args, const std::vector<std::pair<std::string, i64>>& values) {
    for (const auto& [name, value] : values) {
        args[name] = ksplit_u32(value);
    }
}

void ksplit_bind_semaphores(KernelSpec& kernel, const std::vector<std::string>& names) {
    for (const auto& name : names) {
        kernel.semaphore_bindings.push_back({.semaphore_spec_name = SemaphoreSpecName{name}, .accessor_name = name});
    }
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenKsplitProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    TT_FATAL(plan.kind == cg::PlanKind::Ksplit, "conv2d codegen: the KSPLIT program takes a KsplitPlan");
    TT_FATAL(plan.full.has_value(), "conv2d codegen: a KsplitPlan carries the call's geometry");
    const cg::Geometry& geo = plan.geo;
    const cg::Geometry& full = *plan.full;
    const i64 C = cg::kCompute;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    const bool has_bias = inputs.bias.has_value();
    TT_FATAL(has_bias == full.has_bias, "conv2d: the plan was sized for another bias setting");
    TT_FATAL(
        static_cast<i64>(weight.padded_shape()[2]) == full.k_t() * cg::kTile,
        "conv2d: the prepared weight has {} rows, the call's window {}",
        weight.padded_shape()[2],
        full.k_t() * cg::kTile);
    TT_FATAL(plan.wmc(), "conv2d: a KSPLIT plan multicasts its weight slices (WMC)");
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const std::vector<CoreCoord> cores = cg::ksplit_cores(plan);
    const tt::tt_metal::CoreRangeSet core_set(tt::tt_metal::CoreRange(
        CoreCoord(0, 0), CoreCoord(static_cast<std::size_t>(plan.g_m - 1), static_cast<std::size_t>(plan.g_k - 1))));

    // The partials: a 16-bit DEST's values, exactly.
    const tt::tt_metal::DataType part_dtype = tt::tt_metal::DataType::BFLOAT16;
    tt::tt_metal::Group<DataflowBufferSpec> dfbs;
    dfbs.push_back(ksplit_ring("cb_band", plan.band_entries(), input.dtype(), TensorParamName{"input"}));
    dfbs.push_back(ksplit_ring("cb_weight", plan.weight_entries(), weight.dtype()));
    dfbs.push_back(ksplit_ring("cb_send", plan.send_entries(), part_dtype));
    dfbs.push_back(ksplit_ring("cb_recv", plan.send_entries(), part_dtype));
    dfbs.push_back(ksplit_ring("cb_ident", 1, input.dtype()));
    dfbs.push_back(ksplit_ring("cb_out_tiles", plan.out_entries(), output.dtype(), TensorParamName{"output"}));
    if (has_bias) {
        dfbs.push_back(ksplit_ring("cb_bias", plan.bias_entries(), inputs.bias->dtype()));
    }
    const bool wmc_bias = plan.wmc_bias_inject();
    // All of the partials' semaphores: the xfer kernel names each (an unused one stays 0).
    const std::vector<std::string> ks_sems = ksplit_semaphore_names();
    std::vector<std::string> semaphores = kKsplitWmcSemaphores;
    if (wmc_bias) {
        semaphores.insert(semaphores.end(), kKsplitWmcBiasSemaphores.begin(), kKsplitWmcBiasSemaphores.end());
    }
    semaphores.insert(semaphores.end(), ks_sems.begin(), ks_sems.end());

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

    // The xfer hart: the band and the identity handed to the NEOs, the partials out and in.
    const std::vector<std::string> owner_args = ksplit_owner_arg_names();
    KernelSpec xfer{
        .unique_id = KernelSpecName{"xfer"},
        .source = std::string(kKsplitKernelDir) + "conv2d_ksplit_xfer.cpp",
        .num_threads = ksplit_u32(kKsplitXferThreads),
    };
    xfer.hw_config =
        ksplit_explicit_sync(ttnn::create_reader_datamovement_config(), {"cb_band", "cb_ident", "cb_send", "cb_recv"});
    xfer.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_band"}, "cb_band"));
    xfer.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_ident"}, "cb_ident"));
    xfer.dfb_bindings.push_back(
        tt::tt_metal::BlockedConsumerOf(DFBSpecName{"cb_send"}, "cb_send", ksplit_u32(plan.blk())));
    xfer.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_recv"}, "cb_recv"));
    ksplit_set_args(
        xfer.compile_time_args,
        {{"compute_threads", C},
         {"k_groups", plan.g_k},
         {"units_per_neo", plan.units_per_neo()},
         {"n_block_tiles", plan.n_blk()},
         {"band_entries", plan.band_entries()}});
    ksplit_bind_semaphores(xfer, ks_sems);
    xfer.runtime_arg_schema.runtime_arg_names = {"ks_k", "ks_rows"};
    for (const auto& name : owner_args) {
        xfer.runtime_arg_schema.runtime_arg_names.push_back(name);
    }

    // The weight reader: the op's kernel (the wave), the slots block-major in pass order (CONV2D_WSLOT +
    // CONV2D_KSPLIT: K group k's rows from k K_s, its blocks from k + 1 on).
    TT_FATAL(cg::wmc_pad_groups(plan, cores).empty(), "KSPLIT: a K group is one grid row, its own rectangle");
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
    TT_FATAL(!any_set("wmc_self"), "KSPLIT: no member pulls its slice");
    drop({"wmc_self"});
    drop(kKsplitWmcPullArgs);
    const bool wmc_dchain = any_set("wmc_dnext");
    if (wmc_dchain) {
        semaphores.insert(semaphores.end(), kKsplitWmcDchainSemaphores.begin(), kKsplitWmcDchainSemaphores.end());
    } else {
        drop(kKsplitWmcDchainArgs);
    }
    if (!wmc_bias) {
        drop(kKsplitWmcBiasArgs);
    }

    KernelSpec weight_reader{
        .unique_id = KernelSpecName{"weight_reader"},
        .source = std::string(kKsplitKernelDir) + "conv2d_weight_reader.cpp",
        .num_threads = ksplit_u32(cg::kWeightReaders),
    };
    {
        std::vector<std::string> explicit_dfbs = {"cb_weight"};
        if (has_bias) {
            explicit_dfbs.push_back("cb_bias");
        }
        weight_reader.hw_config = ksplit_explicit_sync(ttnn::create_reader_datamovement_config(), explicit_dfbs);
    }
    {
        auto defines = bias_defines;
        defines["CONV2D_WMC"] = "1";
        defines["CONV2D_WSLOT"] = "1";
        defines["CONV2D_KSPLIT"] = "1";
        if (wmc_dchain) {
            defines["CONV2D_WMC_DCHAIN"] = "1";
        }
        if (wmc_bias) {
            defines["CONV2D_WMC_BIAS"] = "1";
        }
        if (plan.wmc_pipe()) {
            defines["CONV2D_WMC_PIPE"] = "1";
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
    ksplit_set_args(
        weight_reader.compile_time_args,
        {{"n_tiles", geo.n_t()},
         {"n_block_tiles", plan.n_b()},
         {"n_subblock_tiles", plan.n_sub()},
         {"k_lo_tiles", geo.k_t()},
         {"kw_lo_tiles", geo.k_t()},
         {"k_tiles", geo.k_t()},
         {"wslot_group_tiles", plan.n_blk()},
         {"wslot_run_tiles", plan.n_blk()},
         {"wslot_run_pitch", plan.n_blk()},
         {"ks_groups", plan.g_k}});
    ksplit_bind_semaphores(weight_reader, kKsplitWmcSemaphores);
    if (wmc_dchain) {
        ksplit_bind_semaphores(weight_reader, kKsplitWmcDchainSemaphores);
    }
    if (wmc_bias) {
        ksplit_bind_semaphores(weight_reader, kKsplitWmcBiasSemaphores);
    }
    std::vector<std::string> weight_args = {"col_start", "ks_k0", "ks_rot"};
    {
        const auto names = ksplit_wmc_runtime_arg_names();
        weight_args.insert(weight_args.end(), names.begin(), names.end());
        if (wmc_dchain) {
            weight_args.insert(weight_args.end(), kKsplitWmcDchainArgs.begin(), kKsplitWmcDchainArgs.end());
        }
        if (wmc_bias) {
            weight_args.insert(weight_args.end(), kKsplitWmcBiasArgs.begin(), kKsplitWmcBiasArgs.end());
        }
    }
    for (const auto& name : weight_args) {
        weight_reader.runtime_arg_schema.runtime_arg_names.push_back(name);
    }

    // The NEOs: g_k passes over the output's N blocks a row-pair, the window unpacked in place from cb_band, the
    // partials into cb_send, the owner's adds from cb_recv, the output packed in place into the owner's shard.
    KernelSpec compute{
        .unique_id = KernelSpecName{"compute"},
        .source = std::string(kKsplitKernelDir) + "conv2d_ksplit_compute.cpp",
        .num_threads = ksplit_u32(C),
    };
    compute.hw_config = tt::tt_metal::ComputeHardwareConfig{
        .fpu_math_fidelity = params.math_fidelity,
        .sfpu_precision_mode =
            params.math_approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = params.fp32_dest_acc_en,
        .double_buffer_dest = true,
    };
    compute.compiler_options.defines = bias_defines;
    compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_band"}, "cb_band"));
    compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_weight"}, "cb_weight"));
    compute.dfb_bindings.push_back(
        tt::tt_metal::BlockedProducerOf(DFBSpecName{"cb_send"}, "cb_send", ksplit_u32(plan.blk())));
    compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_recv"}, "cb_recv"));
    compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_ident"}, "cb_ident"));
    compute.dfb_bindings.push_back(
        tt::tt_metal::BlockedProducerOf(DFBSpecName{"cb_out_tiles"}, "cb_out_tiles", ksplit_u32(plan.blk())));
    if (has_bias) {
        compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_bias"}, "cb_bias"));
    }
    ksplit_set_args(
        compute.compile_time_args,
        {{"compute_threads", C},
         {"unit_tile_rows", plan.m_b},
         {"k_tiles", geo.k_t()},
         {"n_tiles", geo.n_t()},
         {"n_block_tiles", plan.n_blk()},
         {"k_groups", plan.g_k},
         {"units_per_neo", plan.units_per_neo()},
         {"band_entries", plan.band_entries()},
         {"activation", static_cast<i64>(params.activation)}});
    compute.runtime_arg_schema.runtime_arg_names = {"ks_k", "wmc_shares"};

    // The writer: the op's kernel on its borrowed-shard path (CONV2D_OUT_DIRECT): one block (a row-pair's 2 x N_blk
    // tiles) a NEO and unit, popped in order; it moves no byte.
    KernelSpec writer{
        .unique_id = KernelSpecName{"writer"},
        .source = std::string(kKsplitKernelDir) + "conv2d_writer.cpp",
        .num_threads = ksplit_u32(kKsplitWriters),
    };
    writer.hw_config = ksplit_explicit_sync(ttnn::create_writer_datamovement_config(), {"cb_out_tiles"});
    {
        KernelSpec::CompilerOptions::Defines defines;
        defines["CONV2D_OUT_BLOCKED"] = "1";
        defines["CONV2D_OUT_DIRECT"] = "1";
        writer.compiler_options.defines = defines;
    }
    writer.dfb_bindings.push_back(
        tt::tt_metal::BlockedConsumerOf(DFBSpecName{"cb_out_tiles"}, "cb_out_tiles", ksplit_u32(plan.blk())));
    writer.tensor_bindings.push_back({.tensor_parameter_name = TensorParamName{"output"}, .accessor_name = "output"});
    ksplit_set_args(
        writer.compile_time_args,
        {{"reader_threads", kKsplitXferThreads},
         {"compute_threads", C},
         {"writer_threads", kKsplitWriters},
         {"unit_tile_rows", plan.m_b},
         {"m_tiles", geo.m_t()},
         {"n_tiles", geo.n_t()},
         {"n_block_tiles", plan.n_blk()},
         {"n_subblock_tiles", plan.n_sub()}});
    writer.runtime_arg_schema.runtime_arg_names = {"num_rounds", "round_start", "col_start"};

    tt::tt_metal::Group<SemaphoreSpec> semaphore_specs;
    for (const auto& name : semaphores) {
        semaphore_specs.push_back(SemaphoreSpec{.unique_id = SemaphoreSpecName{name}, .target_nodes = core_set});
    }
    ProgramSpec spec{
        .name = "conv2d_ksplit",
        .kernels = {xfer, weight_reader, compute, writer},
        .dataflow_buffers = std::move(dfbs),
        .semaphores = std::move(semaphore_specs),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {tt::tt_metal::WorkUnitSpec{
            .name = "main",
            .kernels =
                {KernelSpecName{"xfer"},
                 KernelSpecName{"weight_reader"},
                 KernelSpecName{"compute"},
                 KernelSpecName{"writer"}},
            .target_nodes = core_set}},
    };

    // Cluster (m, k): its K group, its real row-pairs, its rows of the weight and its first block, and the owners of
    // N block b of its M group.
    std::map<CoreCoord, std::uint32_t> ks_k, ks_rows, col_start, k0, rot, rounds, rstart;
    std::map<std::string, std::map<CoreCoord, std::uint32_t>> owners;
    for (i64 k = 0; k < plan.g_k; ++k) {
        for (i64 m = 0; m < plan.g_m; ++m) {
            const CoreCoord& core = cores[k * plan.g_m + m];
            const auto [first, real] = plan.group_rounds(m);
            ks_k[core] = ksplit_u32(k);
            ks_rows[core] = ksplit_u32(real);
            col_start[core] = 0;
            k0[core] = ksplit_u32(k * geo.k_t());
            rot[core] = ksplit_u32((k + 1) % plan.g_k);
            rounds[core] = ksplit_u32(plan.units_per_neo());
            rstart[core] = 0;
            for (i64 b = 0; b < kKsplitMaxGroups; ++b) {
                owners[owner_args[b]][core] =
                    b < plan.g_k
                        ? ksplit_noc_xy(*device, CoreCoord(static_cast<std::size_t>(m), static_cast<std::size_t>(b)))
                        : 0;
            }
        }
    }
    const std::map<CoreCoord, std::uint32_t> shares = wmc_values.at("wmc_num_inj");

    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    auto put = [](KernelRunArgs& run, const std::string& name, const std::map<CoreCoord, std::uint32_t>& values) {
        for (const auto& [core, value] : values) {
            run.runtime_arg_values[name][core] = value;
        }
    };
    KernelRunArgs xfer_run{.kernel = KernelSpecName{"xfer"}};
    put(xfer_run, "ks_k", ks_k);
    put(xfer_run, "ks_rows", ks_rows);
    for (const auto& name : owner_args) {
        put(xfer_run, name, owners.at(name));
    }
    KernelRunArgs weight_run{.kernel = KernelSpecName{"weight_reader"}};
    put(weight_run, "col_start", col_start);
    put(weight_run, "ks_k0", k0);
    put(weight_run, "ks_rot", rot);
    for (const auto& name : weight_args) {
        if (name != "col_start" && name != "ks_k0" && name != "ks_rot") {
            put(weight_run, name, wmc_values.at(name));
        }
    }
    KernelRunArgs compute_run{.kernel = KernelSpecName{"compute"}};
    put(compute_run, "ks_k", ks_k);
    put(compute_run, "wmc_shares", shares);
    KernelRunArgs writer_run{.kernel = KernelSpecName{"writer"}};
    put(writer_run, "num_rounds", rounds);
    put(writer_run, "round_start", rstart);
    put(writer_run, "col_start", col_start);

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(xfer_run));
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
