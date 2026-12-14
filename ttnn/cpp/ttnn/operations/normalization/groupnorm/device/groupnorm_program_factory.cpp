// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_program_factory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "kernels/groupnorm_args.hpp"
#include "ttnn/core.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::normalization::group_norm {

using namespace tt::tt_metal;
namespace args = ::groupnorm_kernel_args;

namespace {

constexpr const char* kFactoryKernelDir = "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/";

std::filesystem::path factory_kernel_path(const char* name) { return std::filesystem::path(kFactoryKernelDir) / name; }

CoreRangeSet merged(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const auto& c : cores) {
        ranges.emplace_back(c, c);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

std::string upper(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

// Kernel names. The cache hit names kernels again (compute's eps_bits; interleaved: every kernel's addresses), so these
// must match what the miss created.
std::string reader_name(uint32_t sw) { return sw != 0 ? "reader_swapped" : "reader"; }
std::string writer_name(uint32_t role, uint32_t sw) {
    return std::string(role == 0 ? "writer_root" : "writer_member") + (sw != 0 ? "_swapped" : "");
}
std::string compute_name(uint32_t role) { return role == 0 ? "compute_root" : "compute_member"; }

// Every work unit is cpi cores with its root in slot 0, so member cores (and the compute_member kernel) exist exactly
// when cpi > 1. The cache hit reads this off the memoized plan instead of rebuilding the work list.
bool has_member_cores(const planner::Plan& plan) { return plan.cpi > 1; }

// The NoC pairing of a core's reader / writer: interleaved members in odd columns swap NoCs.
uint32_t noc_swap(bool sharded, bool is_root, const CoreCoord& core) {
    return (!sharded && !is_root && core.x % 2 == 1) ? 1 : 0;
}

// An interleaved plan's cores and roles, as distribute_work lays them out (core c at (c % grid_x, c / grid_x), a root
// every cpi cores while U < P, else every core a root), without the per-core work. The cache hit names each kernel's
// cores with it; the miss checks it against the work list.
struct NodeRole {
    CoreCoord core;
    bool is_root;
};
std::vector<NodeRole> interleaved_node_roles(const planner::Plan& plan) {
    const uint32_t n = plan.U < plan.P ? plan.U * plan.cpi : plan.P;
    std::vector<NodeRole> roles;
    roles.reserve(n);
    for (uint32_t c = 0; c < n; ++c) {
        roles.push_back(NodeRole{
            .core = CoreCoord(c % plan.grid_x, c / plan.grid_x), .is_root = plan.U >= plan.P || c % plan.cpi == 0});
    }
    return roles;
}

// Per-node tensor addresses of an interleaved plan (the cache hit sets them again every call). A tensor binding's
// address would be a common runtime arg, which dispatch writes once per core rectangle of each kernel group, behind
// a NoC write barrier each; an interleaved plan's swapped columns make tens of rectangles.
struct TensorAddrs {
    uint32_t in, out, gamma, beta, mean, rstd;
};
TensorAddrs tensor_addrs(const GroupNormInputs& t, const Tensor& output) {
    return TensorAddrs{
        .in = static_cast<uint32_t>(t.input.buffer()->address()),
        .out = static_cast<uint32_t>(output.buffer()->address()),
        .gamma = t.gamma.has_value() ? static_cast<uint32_t>(t.gamma->buffer()->address()) : 0u,
        .beta = t.beta.has_value() ? static_cast<uint32_t>(t.beta->buffer()->address()) : 0u,
        .mean = t.mean.has_value() ? static_cast<uint32_t>(t.mean->buffer()->address()) : 0u,
        .rstd = t.rstd.has_value() ? static_cast<uint32_t>(t.rstd->buffer()->address()) : 0u};
}

// An interleaved plan's cache-hit run args with every value 0: each kernel's per-node address args and compute's
// eps_bits. Memoized by core layout and the stats export (the root writers' mean / rstd addresses): a hit copies it
// and writes the values in place, because building the entries by name costs tens of us per call on a 96-core plan.
ProgramRunArgs hit_run_args(const planner::Plan& plan) {
    using Key = std::array<uint32_t, 5>;
    static std::mutex mutex;
    static std::map<Key, ProgramRunArgs> memo;
    const Key key{plan.grid_x, plan.U, plan.P, plan.cpi, plan.stats ? 1u : 0u};
    const std::lock_guard lock(mutex);
    if (auto it = memo.find(key); it != memo.end()) {
        return it->second;
    }
    std::map<std::string, KernelRunArgs> runs;
    auto run_of = [&runs](const std::string& name) -> KernelRunArgs& {
        auto [it, inserted] = runs.try_emplace(name);
        if (inserted) {
            it->second.kernel = KernelSpecName(name);
        }
        return it->second;
    };
    for (const NodeRole& node : interleaved_node_roles(plan)) {
        const uint32_t sw = noc_swap(false, node.is_root, node.core);
        const uint32_t role = node.is_root ? 0 : 1;
        AddRuntimeArgsForNode(
            run_of(reader_name(sw)).runtime_arg_values,
            node.core,
            {{"in_addr", 0u}, {"out_addr", 0u}, {"gamma_addr", 0u}, {"beta_addr", 0u}});
        AddRuntimeArgsForNode(run_of(writer_name(role, sw)).runtime_arg_values, node.core, {{"out_addr", 0u}});
        if (plan.stats && node.is_root) {
            AddRuntimeArgsForNode(
                run_of(writer_name(role, sw)).runtime_arg_values, node.core, {{"mean_addr", 0u}, {"rstd_addr", 0u}});
        }
        AddRuntimeArgsForNode(run_of(compute_name(role)).runtime_arg_values, node.core, {{"eps_bits", 0u}});
    }
    ProgramRunArgs args;
    args.kernel_run_args.reserve(runs.size());
    for (auto& [name, run] : runs) {
        args.kernel_run_args.push_back(std::move(run));
    }
    // Plans of one process repeat a handful of layouts; the bound only stops a shape sweep from growing it.
    if (memo.size() >= 64) {
        memo.clear();
    }
    return memo.emplace(key, std::move(args)).first->second;
}

// Every tensor of the call, by parameter name. An in-place call names the one tensor as both input and output.
void add_tensor_args(ProgramRunArgs& run_args, const GroupNormInputs& t, const Tensor& output) {
    run_args.tensor_args.emplace(TensorParamName("input"), t.input.mesh_tensor());
    run_args.tensor_args.emplace(TensorParamName("output"), output.mesh_tensor());
    if (t.gamma.has_value()) {
        run_args.tensor_args.emplace(TensorParamName("gamma"), t.gamma->mesh_tensor());
    }
    if (t.beta.has_value()) {
        run_args.tensor_args.emplace(TensorParamName("beta"), t.beta->mesh_tensor());
    }
}

}  // namespace

uint64_t l1_budget_before_output(const Tensor& input, const std::optional<Tensor>& output) {
    // The budget is measured before the output exists. The entry runs before the prim allocates one, so only
    // a caller's output_tensor exists yet: when it is an L1 buffer that is not the input, it is left out of the
    // lowest-live-buffer scan.
    const Buffer* exclude = nullptr;
    if (output.has_value() && output->buffer() != input.buffer() && output->buffer()->buffer_type() == BufferType::L1) {
        exclude = output->buffer();
    }
    return planner::l1_cb_budget(input.device(), exclude);
}

planner::PlanInputs plan_inputs(const GroupNormParams& attrs, const GroupNormInputs& t) {
    const Tensor& input = t.input;
    const auto& shape = input.logical_shape();
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    planner::PlanInputs in{
        .N = static_cast<uint32_t>(shape[0]),
        .HW = static_cast<uint32_t>(shape[2]),
        .C = static_cast<uint32_t>(shape[3]),
        .G = attrs.num_groups,
        .is_rm = input.layout() == Layout::ROW_MAJOR,
        .has_gamma = t.gamma.has_value() || t.beta.has_value(),
        .has_beta = t.beta.has_value(),
        .gamma_one = !t.gamma.has_value() && t.beta.has_value(),
        .in_place = attrs.in_place,
        .out_l1 = attrs.out_l1,
        .fmt = planner::formats_of(input, t.gamma, t.beta),
        .grid_x = static_cast<uint32_t>(grid.x),
        .grid_y = static_cast<uint32_t>(grid.y),
        .l1_budget = attrs.l1_budget,
        .l1_num_banks = attrs.out_l1 ? static_cast<uint32_t>(device->allocator()->get_num_banks(BufferType::L1)) : 0u,
        .l1_alignment = attrs.out_l1 ? device->allocator()->get_alignment(BufferType::L1) : 0u,
        .stats = t.mean.has_value() || t.rstd.has_value(),
    };
    const auto& mc = input.memory_config();
    if (input.is_sharded() && mc.shard_spec().has_value()) {
        const auto& spec = *mc.shard_spec();
        const CoreRange bbox = spec.grid.bounding_box();
        in.sharded = true;
        in.height_sharded = mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
        in.col_major = spec.orientation == ShardOrientation::COL_MAJOR;
        in.shard_in_l1 = mc.buffer_type() == BufferType::L1;
        in.shard_h = spec.shape[0];
        in.shard_w = spec.shape[1];
        in.shard_x0 = static_cast<uint32_t>(bbox.start_coord.x);
        in.shard_y0 = static_cast<uint32_t>(bbox.start_coord.y);
        in.shard_bw = static_cast<uint32_t>(bbox.end_coord.x - bbox.start_coord.x + 1);
        in.shard_bh = static_cast<uint32_t>(bbox.end_coord.y - bbox.start_coord.y + 1);
        in.shard_num_cores = static_cast<uint32_t>(spec.grid.num_cores());
    }
    return in;
}

ttnn::device_operation::ProgramArtifacts GroupNormProgramFactory::create_program_artifacts(
    const GroupNormParams& attrs, const GroupNormInputs& t, Tensor& output) {
    const Tensor& input = t.input;
    auto* device = input.device();
    const planner::PlanInputs inputs = plan_inputs(attrs, t);
    const planner::Plan plan = planner::solve_plan(inputs);
    // A program is being compiled for this budget: a later trace capture may reuse it (planner::stable_budget).
    planner::record_budget(
        inputs, device->id(), plan, ttnn::core::current_mesh_command_queue(*device).trace_id().has_value());
    const std::vector<planner::CoreWork> work = planner::distribute_work(plan, inputs);
    const auto& fmt = plan.fmt;
    TT_FATAL(output.dtype() == input.dtype(), "group_norm: output dtype must be the input dtype");
    TT_FATAL(!plan.in_place || output.buffer() == input.buffer(), "group_norm: in place writes the input");
    TT_FATAL(
        !plan.map_aliased || (plan.sharded && plan.has_gamma && plan.NSEG == 1),
        "group_norm: the group map is aliased onto the gamma map only on a sharded core with one image segment");

    const uint32_t W = plan.W, T = plan.T, R = plan.R, h = plan.h;
    const bool is_rm = plan.is_rm, sharded = plan.sharded;
    const uint32_t hg = plan.has_gamma ? 1 : 0, hb = plan.has_beta ? 1 : 0;
    const tt::DataFormat in_df = datatype_to_dataformat_converter(fmt.in_dtype);
    const tt::DataFormat bf16_df = datatype_to_dataformat_converter(DataType::BFLOAT16);
    const tt::DataFormat f32_df = datatype_to_dataformat_converter(DataType::FLOAT32);
    const tt::DataFormat u32_df = datatype_to_dataformat_converter(DataType::UINT32);
    const uint32_t in_tile = fmt.in_tile;
    const CoreRangeSet cores = planner::used_cores(plan, inputs, work.size());
    const uint32_t map_period = plan.map_period;
    const uint32_t NU = plan.NU, NSEG = plan.NSEG;
    using planner::BF16_TILE_BYTES;
    using planner::F32_TILE_BYTES;

    ProgramSpec spec{.name = "group_norm"};
    ProgramRunArgs run_args;
    const TensorParamName INPUT("input");
    const TensorParamName OUTPUT("output");

    // ---------------- Dataflow buffers ----------------
    std::map<std::string, tt::DataFormat> dfb_format;
    auto add_dfb = [&](const std::string& name,
                       uint32_t total_size,
                       uint32_t page_size,
                       tt::DataFormat data_format,
                       std::optional<TensorParamName> borrowed_from = std::nullopt) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = DFBSpecName(name),
            .entry_size = page_size,
            .num_entries = total_size / page_size,
            .data_format_metadata = data_format,
            .borrowed_from = std::move(borrowed_from),
        });
        dfb_format.emplace(name, data_format);
    };
    // Buffers that share one allocation are declared as alias groups.
    auto alias_group = [&](const std::vector<std::string>& members) {
        for (auto& dfb : spec.dataflow_buffers) {
            if (std::find(members.begin(), members.end(), dfb.unique_id.get()) == members.end()) {
                continue;
            }
            for (const auto& other : members) {
                if (other != dfb.unique_id.get()) {
                    dfb.advanced_options.alias_with.push_back(DFBSpecName(other));
                }
            }
        }
    };
    // A shard-backed buffer's bytes: tile-sized entries spanning the shard's whole tiles.
    auto shard_total = [&](const Tensor& tensor) {
        const auto& shard = *tensor.memory_config().shard_spec();
        const uint32_t shard_bytes = shard.shape[0] * shard.shape[1] * plan.fmt.in_elem;
        return (shard_bytes / in_tile) * in_tile;
    };

    if (is_rm) {
        if (sharded) {
            add_dfb("input_rm", shard_total(input), in_tile, in_df, INPUT);
            add_dfb("output_rm", shard_total(output), in_tile, in_df, OUTPUT);
        } else {
            add_dfb("input_rm", planner::D_RM * T * in_tile, in_tile, in_df);
        }
    }
    // The input ring: one allocation, two FIFO views (alias group A). Float32 adds compute's UnpackToDest view of the
    // same bytes (f32_view_at reads it at the walked view's read pointer, so it must share the ring's base, size and
    // page).
    std::vector<std::string> ring_group = {"input_tiles", "input_keep"};
    if (plan.sfpu_shift) {
        ring_group.emplace_back("input_f32");
    }
    if (sharded && !is_rm) {
        const uint32_t ring_total = shard_total(input);
        for (const auto& name : ring_group) {
            add_dfb(name, ring_total, in_tile, in_df, INPUT);
        }
        add_dfb("output_tiles", shard_total(output), in_tile, in_df, OUTPUT);
    } else {
        const uint32_t ring_pages = plan.ring_pages != 0 ? plan.ring_pages : planner::input_ring_pages(plan);
        for (const auto& name : ring_group) {
            add_dfb(name, ring_pages * in_tile, in_tile, in_df);
        }
        if (!sharded) {
            const uint32_t chunk_bytes = T * in_tile;
            const uint32_t seq_bytes = planner::OUT_SEQ_PAGES * planner::OUT_SEQ_PAGE_BYTES;
            add_dfb("output_tiles", plan.out_writer_chunks * chunk_bytes, in_tile, in_df);
            add_dfb("output_b", planner::OUT_READER_CHUNKS * chunk_bytes, in_tile, in_df);
            add_dfb("out_seq_a", seq_bytes, planner::OUT_SEQ_PAGE_BYTES, u32_df);
            add_dfb("out_seq_b", seq_bytes, planner::OUT_SEQ_PAGE_BYTES, u32_df);
        }
    }
    alias_group(ring_group);
    add_dfb("sum_acc", W * F32_TILE_BYTES, F32_TILE_BYTES, f32_df);
    add_dfb("chan_scale", W * F32_TILE_BYTES, F32_TILE_BYTES, f32_df);
    alias_group({"sum_acc", "chan_scale"});
    add_dfb("sumsq_acc", W * F32_TILE_BYTES, F32_TILE_BYTES, f32_df);
    add_dfb("chan_work", W * F32_TILE_BYTES, F32_TILE_BYTES, f32_df);
    alias_group({"sumsq_acc", "chan_work"});
    if (!plan.map_aliased) {
        add_dfb("group_map", W * BF16_TILE_BYTES, BF16_TILE_BYTES, bf16_df);
    }
    // SFPU shift: the pilot rows hold a Float32 k (compute copies them to DEST; planner::pilot_tile_bytes).
    const uint32_t pilot_tile = planner::pilot_tile_bytes(plan.sfpu_shift);
    add_dfb("pilot_rows", W * pilot_tile, pilot_tile, plan.sfpu_shift ? f32_df : bf16_df);
    add_dfb("neg_one", BF16_TILE_BYTES, BF16_TILE_BYTES, bf16_df);
    add_dfb("group_shift", F32_TILE_BYTES, F32_TILE_BYTES, f32_df);
    if (hg != 0) {
        const uint32_t gamma_rows_total = (hg + hb) * W * fmt.amap_tile;
        add_dfb("gamma_rows", gamma_rows_total, fmt.amap_tile, datatype_to_dataformat_converter(fmt.amap_dtype));
        if (plan.map_aliased) {
            // The group map over the first W bf16 tiles (amap_tile >= BF16_TILE_BYTES, so they fit). The kernels
            // hand the bytes over (GN_MAP_ALIASED): the reader builds the gamma / beta maps after compute pops the map.
            add_dfb("group_map", gamma_rows_total, BF16_TILE_BYTES, bf16_df);
            alias_group({"gamma_rows", "group_map"});
        }
    }
    add_dfb("local_partials", 2 * NSEG * F32_TILE_BYTES, F32_TILE_BYTES, f32_df);
    add_dfb("gathered_partials", 2 * R * NU * F32_TILE_BYTES, F32_TILE_BYTES, f32_df);
    add_dfb("stats_out", 2 * NU * F32_TILE_BYTES, F32_TILE_BYTES, f32_df);
    add_dfb("group_stats", (2 * NU + 1) * F32_TILE_BYTES, F32_TILE_BYTES, f32_df);
    if (plan.stats) {
        // [mean, rstd] per image in the stats dtype, the input's (planner Footprint::stats_tile).
        add_dfb("stats_export", 2 * NU * in_tile, in_tile, in_df);
    }
    const uint32_t stage = planner::staging_bytes(plan);
    add_dfb("affine_staging", stage, stage, bf16_df);
    const bool has_stage = plan.stage_pages > 0;
    if (has_stage) {
        add_dfb("rm_stage_in", plan.stage_pages * in_tile, in_tile, in_df);
        add_dfb("rm_stage_out", plan.stage_pages * in_tile, in_tile, in_df);
        alias_group({"rm_stage_in", "rm_stage_out"});
    }

    if (plan.out_l1) {
        // Now that the L1 output exists, hold the static buffers to the real lowest live L1 buffer. An alias group
        // is one allocation, and a shard-backed buffer is the tensor's own.
        const uint64_t live_budget = planner::l1_cb_budget(device, nullptr);
        uint64_t static_bytes = 0;
        std::set<std::string> counted;
        for (const auto& dfb : spec.dataflow_buffers) {
            if (dfb.borrowed_from.has_value() || counted.contains(dfb.unique_id.get())) {
                continue;
            }
            counted.insert(dfb.unique_id.get());
            for (const auto& other : dfb.advanced_options.alias_with) {
                counted.insert(other.get());
            }
            static_bytes += static_cast<uint64_t>(dfb.entry_size) * dfb.num_entries;
        }
        if (static_bytes > live_budget) {
            throw PlanNotImplemented(fmt::format(
                "group_norm: the static CBs ({} B) exceed the L1 left below the L1 interleaved output "
                "({} B)",
                static_bytes,
                live_budget));
        }
    }

    // ---------------- Tensor parameters ----------------
    // Sharded plans bind the tensors; interleaved plans take addresses as per-node runtime args (TensorAddrs).
    if (sharded) {
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});
        if (t.gamma.has_value()) {
            spec.tensor_parameters.push_back(
                TensorParameter{.unique_id = TensorParamName("gamma"), .spec = t.gamma->tensor_spec()});
        }
        if (t.beta.has_value()) {
            spec.tensor_parameters.push_back(
                TensorParameter{.unique_id = TensorParamName("beta"), .spec = t.beta->tensor_spec()});
        }
        add_tensor_args(run_args, t, output);
    }
    const TensorAddrs addrs = tensor_addrs(t, output);
    auto accessor_varargs = [](std::initializer_list<const Buffer*> buffers) {
        std::vector<uint32_t> words;
        for (const Buffer* b : buffers) {
            const auto cta = TensorAccessorArgs(b).get_compile_time_args();
            words.insert(words.end(), cta.begin(), cta.end());
        }
        return words;
    };
    TT_FATAL(
        plan.stats == (t.mean.has_value() || t.rstd.has_value()),
        "group_norm: the plan's stats export must match the mean / rstd tensors");
    TT_FATAL(!plan.stats || (!sharded && NU == 1), "group_norm: mean / rstd are exported by interleaved plans only");
    const Buffer* gamma_buffer = t.gamma.has_value() ? t.gamma->buffer() : nullptr;
    const Buffer* beta_buffer = t.beta.has_value() ? t.beta->buffer() : nullptr;

    // ---------------- Kernel arguments ----------------
    const auto in_page_bytes = static_cast<uint32_t>(input.buffer()->page_size());
    const auto out_page_bytes = static_cast<uint32_t>(output.buffer()->page_size());
    const std::optional<Tensor>& aff_ref = t.gamma.has_value() ? t.gamma : t.beta;
    const uint32_t aff_page_bytes = aff_ref.has_value() ? static_cast<uint32_t>(aff_ref->buffer()->page_size()) : 0u;
    const uint32_t vc_last = plan.vc_last != 0 ? plan.vc_last : map_period;

    KernelSpec::CompileTimeArgs reader_ct = {
        {"w", W},
        {"chunk_ht", h},
        {"is_rm", is_rm ? 1u : 0u},
        {"has_gamma", plan.gamma_one ? args::GAMMA_ONES : hg},
        {"has_beta", hb},
        {"r", R},
        {"cg", plan.Cg},
        {"wt_total", plan.Wt},
        {"ht", plan.Ht},
        {"gx", plan.gx},
        {"in_page_bytes", in_page_bytes},
        {"map_period", map_period},
        {"sharded", sharded ? 1u : 0u},
        {"has_stage", has_stage ? 1u : 0u},
        {"ops_path", plan.ops_path ? 1u : 0u},
        {"in_tile_bytes", in_tile},
        {"aff_elem", fmt.aff_elem},
        {"aff_tile", fmt.aff_tile ? 1u : 0u},
        {"aff_page_bytes", aff_page_bytes},
        {"hw", plan.HW},
        {"vc_last", vc_last},
        {"in_bfp8", fmt.in_bfp8 ? 1u : 0u},
        {"aff_bfp8", fmt.aff_bfp8 ? 1u : 0u},
        {"sfpu_shift", plan.sfpu_shift ? 1u : 0u},
        {"out_page_bytes", out_page_bytes},
    };
    auto compute_ct = [&](bool is_root) {
        return KernelSpec::CompileTimeArgs{
            {"w", W},
            {"chunk_ht", h},
            {"is_rm", is_rm ? 1u : 0u},
            {"has_gamma", hg},
            {"has_beta", hb},
            {"r", R},
            {"sharded", sharded ? 1u : 0u},
            {"is_root", is_root ? 1u : 0u},
            {"nu", NU},
            {"map_period", map_period},
            {"col_mask", plan.col_mask ? 1u : 0u},
            {"has_stage", has_stage ? 1u : 0u},
            {"ops_path", plan.ops_path ? 1u : 0u},
            {"gx", plan.gx},
            {"vc_last", vc_last},
            {"gather_rows", plan.gather_rows},
            {"exact_moments", plan.exact_moments ? 1u : 0u},
            {"sfpu_shift", plan.sfpu_shift ? 1u : 0u},
            {"gathered_rows", plan.gather_rows * plan.cpi},
        };
    };
    auto writer_ct = [&](bool is_root) {
        return KernelSpec::CompileTimeArgs{
            {"w", W},
            {"chunk_ht", h},
            {"r", R},
            {"wt_total", plan.Wt},
            {"ht", plan.Ht},
            {"gx", plan.gx},
            {"out_page_bytes", out_page_bytes},
            {"is_root", is_root ? 1u : 0u},
            {"is_rm", is_rm ? 1u : 0u},
            {"sharded", sharded ? 1u : 0u},
            {"nu", NU},
            {"has_stage", has_stage ? 1u : 0u},
            {"ops_path", plan.ops_path ? 1u : 0u},
            {"map_period", map_period},
            {"vc_last", vc_last},
            {"gather_rows_per_core", plan.gather_rows},
        };
    };
    // The root writer's mean / rstd export (GN_STATS_OUT): the elements are in the stats dtype, the input's.
    auto add_stats_ct = [&](KernelSpec::CompileTimeArgs& ct) {
        ct["stats_g"] = plan.G;
        ct["stats_g_core"] = plan.G_core;
        ct["stats_page_bytes"] = in_tile;
        ct["stats_elem"] = in_tile / tt::constants::TILE_HW;
    };

    // Compute in double, round to fp32 where the value is packed.
    const uint32_t inv_n_bits =
        std::bit_cast<uint32_t>(static_cast<float>(1.0 / (static_cast<double>(plan.HW) * plan.Cg)));
    const uint32_t eps_bits = std::bit_cast<uint32_t>(static_cast<float>(attrs.eps));

    // The staged-row tails below take their length from the work list's entry type.
    static_assert(std::tuple_size_v<decltype(planner::CoreWork::staged)::value_type> == args::STAGED_ROW_WORDS);

    // Kernel groups: readers by NoC pairing (sw), writers / compute by (role, sw) / role.
    std::array<std::vector<const planner::CoreWork*>, 2> reader_work;
    std::array<std::array<std::vector<const planner::CoreWork*>, 2>, 2> writer_work;  // [root ? 0 : 1][sw]
    std::array<std::vector<const planner::CoreWork*>, 2> compute_work;                // [root ? 0 : 1]
    for (const auto& wk : work) {
        const uint32_t sw = noc_swap(sharded, wk.is_root, wk.core);
        const uint32_t role = wk.is_root ? 0 : 1;
        reader_work[sw].push_back(&wk);
        writer_work[role][sw].push_back(&wk);
        compute_work[role].push_back(&wk);
    }
    TT_FATAL(
        compute_work[1].empty() != has_member_cores(plan),
        "group_norm: member cores must exist exactly when cpi > 1 (cpi {})",
        plan.cpi);
    if (!sharded) {
        const std::vector<NodeRole> roles = interleaved_node_roles(plan);
        TT_FATAL(
            std::equal(
                roles.begin(),
                roles.end(),
                work.begin(),
                work.end(),
                [](const NodeRole& r, const planner::CoreWork& wk) {
                    return r.core == wk.core && r.is_root == wk.is_root;
                }),
            "group_norm: the cache hit's core roles must match the work list");
    }
    // A runtime array holds as many words as the kernel's longest per-core list (at least one); shorter lists pad with
    // 0.
    auto longest = [](const std::vector<const planner::CoreWork*>& ws, auto&& words) {
        size_t n = 1;
        for (const auto* wk : ws) {
            n = std::max<size_t>(n, words(*wk));
        }
        return static_cast<uint32_t>(n);
    };
    auto pilot_words = [](const planner::CoreWork& wk) { return args::PILOT_CORE_WORDS * wk.pilot_cores.size(); };
    auto staged_words = [](const planner::CoreWork& wk) { return args::STAGED_ROW_WORDS * wk.staged.size(); };
    auto ops_words = [](const planner::CoreWork& wk) { return wk.ops.size(); };

    // Binds a dataflow buffer to a kernel; the define names it to the kernel's header (args header: GN_DFB_*).
    auto bind = [](KernelSpec& kernel, const char* dfb, DFBEndpointType endpoint_type) {
        kernel.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = DFBSpecName(dfb), .accessor_name = dfb, .endpoint_type = endpoint_type});
        kernel.compiler_options.defines.emplace("GN_DFB_" + upper(dfb), "1");
    };
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;
    auto self_loop = [&](KernelSpec& kernel, const char* dfb) {
        bind(kernel, dfb, PRODUCER);
        bind(kernel, dfb, CONSUMER);
    };
    auto bind_tensor = [](KernelSpec& kernel, const char* parameter, const char* accessor) {
        kernel.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = TensorParamName(parameter), .accessor_name = accessor});
    };

    std::vector<KernelSpec> reader_kernels;
    std::vector<KernelSpec> writer_kernels;
    std::vector<KernelSpec> compute_kernels;
    std::vector<KernelRunArgs> reader_run;
    std::vector<KernelRunArgs> writer_run;
    std::vector<KernelRunArgs> compute_run;

    for (uint32_t sw = 0; sw < 2; ++sw) {
        if (reader_work[sw].empty()) {
            continue;
        }
        KernelSpec::CompilerOptions::Defines defines;
        // Defines, not compile-time args (as GN_PAD_HR): plans without the alias keep their kernel binaries.
        if (plan.map_aliased) {
            defines["GN_MAP_ALIASED"] = "1";
        }
        const uint32_t pilot_size = longest(reader_work[sw], pilot_words);
        const uint32_t staged_size = longest(reader_work[sw], staged_words);
        KernelSpec k{
            .unique_id = KernelSpecName(reader_name(sw)),
            .source = factory_kernel_path("groupnorm_reader.cpp"),
            .compiler_options = {.defines = std::move(defines)},
            .compile_time_args = reader_ct,
            .runtime_arg_schema =
                {
                    .runtime_arg_names =
                        {"unit_start",
                         "num_blocks",
                         "row_start",
                         "rows_core",
                         "resident_chunks",
                         "is_root",
                         "xs",
                         "vc",
                         "l0",
                         "off0",
                         "g_unit",
                         "rm_credit_pages",
                         "n_cols",
                         "n_staged"},
                    .runtime_array_args =
                        {{.name = "pilot_cores", .size = pilot_size}, {.name = "staged_rows", .size = staged_size}},
                },
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_1, .noc = sw != 0 ? NOC::NOC_1 : NOC::NOC_0}},
        };
        if (is_rm) {
            bind(k, "input_rm", PRODUCER);
        } else {
            bind(k, "input_tiles", PRODUCER);
            bind(k, "input_keep", PRODUCER);
        }
        bind(k, "group_map", PRODUCER);
        if (hg != 0) {
            bind(k, "gamma_rows", PRODUCER);
        }
        self_loop(k, "affine_staging");
        bind(k, "pilot_rows", PRODUCER);
        bind(k, "group_shift", PRODUCER);
        if (has_stage) {
            bind(k, "rm_stage_in", PRODUCER);
        }
        if (!sharded) {
            bind(k, "output_b", CONSUMER);
            bind(k, "out_seq_b", CONSUMER);
        }
        if (sharded) {
            bind_tensor(k, "input", "in");
            if (t.gamma.has_value()) {
                bind_tensor(k, "gamma", "gamma");
            }
            if (t.beta.has_value()) {
                bind_tensor(k, "beta", "beta");
            }
            bind_tensor(k, "output", "out");
        } else {
            k.compiler_options.defines.emplace("GN_ADDR_RTA", "1");
            for (const char* name : {"in_addr", "out_addr", "gamma_addr", "beta_addr"}) {
                k.runtime_arg_schema.runtime_arg_names.push_back(name);
            }
            k.advanced_options.compile_time_varargs =
                accessor_varargs({input.buffer(), output.buffer(), gamma_buffer, beta_buffer});
        }

        KernelRunArgs run{.kernel = k.unique_id};
        for (const auto* wk : reader_work[sw]) {
            const uint32_t K_core = std::min(plan.K_alloc, tt::div_up(wk->rows_core, h));
            AddRuntimeArgsForNode(
                run.runtime_arg_values,
                wk->core,
                {
                    {"unit_start", wk->unit_start},
                    {"num_blocks", wk->num_blocks},
                    {"row_start", wk->row_start},
                    {"rows_core", wk->rows_core},
                    {"resident_chunks", K_core},
                    {"is_root", wk->is_root ? 1u : 0u},
                    {"xs", wk->xs},
                    {"vc", wk->vc},
                    {"l0", wk->l0},
                    {"off0", wk->off0},
                    {"g_unit", wk->g_unit},
                    {"rm_credit_pages", wk->rm_credit_pages},
                    {"n_cols", static_cast<uint32_t>(wk->pilot_cores.size())},
                    {"n_staged", static_cast<uint32_t>(wk->staged.size())},
                });
            if (!sharded) {
                AddRuntimeArgsForNode(
                    run.runtime_arg_values,
                    wk->core,
                    {{"in_addr", addrs.in},
                     {"out_addr", addrs.out},
                     {"gamma_addr", addrs.gamma},
                     {"beta_addr", addrs.beta}});
            }
            // The unit's core columns: the band-first core of each (pilot sources), virtual (x, y) pairs.
            std::vector<uint32_t> pilot(pilot_size, 0u);
            for (size_t i = 0; i < wk->pilot_cores.size(); ++i) {
                const CoreCoord v = device->worker_core_from_logical_core(wk->pilot_cores[i]);
                pilot[args::PILOT_CORE_WORDS * i] = static_cast<uint32_t>(v.x);
                pilot[args::PILOT_CORE_WORDS * i + 1] = static_cast<uint32_t>(v.y);
            }
            std::vector<uint32_t> staged(staged_size, 0u);
            for (size_t i = 0; i < wk->staged.size(); ++i) {
                for (size_t j = 0; j < args::STAGED_ROW_WORDS; ++j) {
                    staged[args::STAGED_ROW_WORDS * i + j] = wk->staged[i][j];
                }
            }
            run.runtime_array_arg_values["pilot_cores"][wk->core] = pilot;
            run.runtime_array_arg_values["staged_rows"][wk->core] = staged;
        }
        reader_kernels.push_back(std::move(k));
        reader_run.push_back(std::move(run));
    }

    for (uint32_t role = 0; role < 2; ++role) {
        for (uint32_t sw = 0; sw < 2; ++sw) {
            if (writer_work[role][sw].empty()) {
                continue;
            }
            const uint32_t staged_size = longest(writer_work[role][sw], staged_words);
            const bool stats_export = plan.stats && role == 0;
            KernelSpec::CompileTimeArgs ct = writer_ct(role == 0);
            if (stats_export) {
                add_stats_ct(ct);
            }
            KernelSpec k{
                .unique_id = KernelSpecName(writer_name(role, sw)),
                .source = factory_kernel_path("groupnorm_writer.cpp"),
                .compile_time_args = std::move(ct),
                .runtime_arg_schema =
                    {
                        .runtime_arg_names =
                            {"unit_start",
                             "num_blocks",
                             "row_start",
                             "rows_core",
                             "resident_chunks",
                             "slot",
                             "root_x",
                             "root_y",
                             "cpi",
                             "n_img",
                             "n_seg",
                             "seg_img0",
                             "rm_credit_pages",
                             "n_staged"},
                        .runtime_array_args = {{.name = "staged_rows", .size = staged_size}},
                    },
                .hw_config =
                    DataMovementHardwareConfig{
                        .config_1xx =
                            DataMovementHardwareConfig::DataMovement1XXConfig{
                                .processor = DataMovementProcessor::RISCV_0, .noc = sw != 0 ? NOC::NOC_0 : NOC::NOC_1}},
            };
            if (sharded && is_rm) {
                bind(k, "output_rm", CONSUMER);
            } else {
                bind(k, "output_tiles", CONSUMER);
            }
            bind(k, "local_partials", CONSUMER);
            bind(k, "gathered_partials", PRODUCER);
            bind(k, "stats_out", CONSUMER);
            bind(k, "group_stats", PRODUCER);
            if (has_stage) {
                bind(k, "rm_stage_out", CONSUMER);
            }
            if (!sharded) {
                bind(k, "out_seq_a", CONSUMER);
            }
            if (sharded) {
                bind_tensor(k, "output", "out");
            } else {
                k.compiler_options.defines.emplace("GN_ADDR_RTA", "1");
                k.runtime_arg_schema.runtime_arg_names.push_back("out_addr");
                k.advanced_options.compile_time_varargs = accessor_varargs({output.buffer()});
            }
            if (stats_export) {
                // mean's then rstd's accessor layout follow the output's in the varargs, for those requested.
                bind(k, "stats_export", CONSUMER);
                k.compiler_options.defines.emplace("GN_STATS_OUT", "1");
                k.runtime_arg_schema.runtime_arg_names.push_back("mean_addr");
                k.runtime_arg_schema.runtime_arg_names.push_back("rstd_addr");
                auto& varargs = k.advanced_options.compile_time_varargs;
                for (const auto* stat : {&t.mean, &t.rstd}) {
                    if (stat->has_value()) {
                        const auto words = accessor_varargs({(*stat)->buffer()});
                        varargs.insert(varargs.end(), words.begin(), words.end());
                    }
                }
                if (t.mean.has_value()) {
                    k.compiler_options.defines.emplace("GN_STATS_MEAN", "1");
                }
                if (t.rstd.has_value()) {
                    k.compiler_options.defines.emplace("GN_STATS_RSTD", "1");
                }
            }
            k.semaphore_bindings.push_back(
                SemaphoreBinding{.semaphore_spec_name = SemaphoreSpecName("gather"), .accessor_name = "gather"});

            KernelRunArgs run{.kernel = k.unique_id};
            for (const auto* wk : writer_work[role][sw]) {
                const uint32_t K_core = std::min(plan.K_alloc, tt::div_up(wk->rows_core, h));
                const CoreCoord root_virt = device->worker_core_from_logical_core(wk->root);
                AddRuntimeArgsForNode(
                    run.runtime_arg_values,
                    wk->core,
                    {
                        {"unit_start", wk->unit_start},
                        {"num_blocks", wk->num_blocks},
                        {"row_start", wk->row_start},
                        {"rows_core", wk->rows_core},
                        {"resident_chunks", K_core},
                        {"slot", wk->slot},
                        {"root_x", static_cast<uint32_t>(root_virt.x)},
                        {"root_y", static_cast<uint32_t>(root_virt.y)},
                        {"cpi", plan.cpi},
                        {"n_img", wk->n_img},
                        {"n_seg", wk->n_seg},
                        {"seg_img0", wk->seg_img0},
                        {"rm_credit_pages", wk->rm_credit_pages},
                        {"n_staged", static_cast<uint32_t>(wk->staged.size())},
                    });
                if (!sharded) {
                    AddRuntimeArgsForNode(run.runtime_arg_values, wk->core, {{"out_addr", addrs.out}});
                }
                if (stats_export) {
                    AddRuntimeArgsForNode(
                        run.runtime_arg_values, wk->core, {{"mean_addr", addrs.mean}, {"rstd_addr", addrs.rstd}});
                }
                std::vector<uint32_t> staged(staged_size, 0u);
                for (size_t i = 0; i < wk->staged.size(); ++i) {
                    for (size_t j = 0; j < args::STAGED_ROW_WORDS; ++j) {
                        staged[args::STAGED_ROW_WORDS * i + j] = wk->staged[i][j];
                    }
                }
                run.runtime_array_arg_values["staged_rows"][wk->core] = staged;
            }
            writer_kernels.push_back(std::move(k));
            writer_run.push_back(std::move(run));
        }
    }

    // Compute in HiFi3, fp32 DEST, precise SFPU: the unpack modes below are per consumed buffer, Float32 ones stated.
    ComputeHardwareConfig compute_hw{
        .fpu_math_fidelity = MathFidelity::HiFi3,
        .sfpu_precision_mode = Precision::Precise,
        .enable_32_bit_dest = true,
        .double_buffer_dest = true,
        .config_1xx = ComputeHardwareConfig::Compute1XXConfig{},
    };
    for (uint32_t role = 0; role < 2; ++role) {
        if (compute_work[role].empty()) {
            continue;
        }
        KernelSpec::CompilerOptions::Defines defines;
        // A define, not a compile-time arg: tile-aligned shapes keep their compile args and defines, so their compute
        // binaries are unchanged.
        if (plan.pad_hr != 0) {
            defines["GN_PAD_HR"] = std::to_string(plan.pad_hr);
        }
        if (plan.map_aliased) {
            defines["GN_MAP_ALIASED"] = "1";
        }
        // Only the root finalizes; without mean / rstd the compute binaries stay as they are.
        if (plan.stats && role == 0) {
            defines["GN_STATS_OUT"] = "1";
        }
        const uint32_t ops_size = longest(compute_work[role], ops_words);
        KernelSpec k{
            .unique_id = KernelSpecName(compute_name(role)),
            .source = factory_kernel_path("groupnorm_compute.cpp"),
            .compiler_options = {.defines = std::move(defines), .opt_level = KernelBuildOptLevel::O3},
            .compile_time_args = compute_ct(role == 0),
            .runtime_arg_schema =
                {
                    .runtime_arg_names =
                        {"num_blocks",
                         "rows_core",
                         "resident_chunks",
                         "inv_n_bits",
                         "n_img",
                         "seg_img0",
                         "w_valid",
                         "vc",
                         "unit_start",
                         "n_ops"},
                    .runtime_array_args = {{.name = "ops", .size = ops_size}},
                },
            .hw_config = compute_hw,
        };
        if (is_rm) {
            bind(k, "input_rm", CONSUMER);
            // RM tilizes into the input ring itself.
            self_loop(k, "input_tiles");
            self_loop(k, "input_keep");
        } else {
            bind(k, "input_tiles", CONSUMER);
            bind(k, "input_keep", CONSUMER);
        }
        if (plan.sfpu_shift) {
            self_loop(k, "input_f32");
        }
        if (sharded && is_rm) {
            bind(k, "output_rm", PRODUCER);
        } else {
            bind(k, "output_tiles", PRODUCER);
        }
        self_loop(k, "neg_one");
        self_loop(k, "sum_acc");
        self_loop(k, "sumsq_acc");
        self_loop(k, "chan_scale");
        self_loop(k, "chan_work");
        bind(k, "group_map", CONSUMER);
        if (hg != 0) {
            bind(k, "gamma_rows", CONSUMER);
        }
        bind(k, "local_partials", PRODUCER);
        bind(k, "gathered_partials", CONSUMER);
        bind(k, "stats_out", PRODUCER);
        bind(k, "group_stats", CONSUMER);
        if (plan.stats && role == 0) {
            bind(k, "stats_export", PRODUCER);
        }
        bind(k, "pilot_rows", CONSUMER);
        bind(k, "group_shift", CONSUMER);
        if (has_stage) {
            bind(k, "rm_stage_in", CONSUMER);
            bind(k, "rm_stage_out", PRODUCER);
        }
        if (!sharded) {
            bind(k, "output_b", PRODUCER);
            bind(k, "out_seq_a", PRODUCER);
            bind(k, "out_seq_b", PRODUCER);
        }

        // eps is left out of the program key: a hit rewrites it. Per node where the addresses are (interleaved), for
        // the same reason as TensorAddrs.
        if (sharded) {
            k.runtime_arg_schema.common_runtime_arg_names.push_back("eps_bits");
        } else {
            k.runtime_arg_schema.runtime_arg_names.push_back("eps_bits");
        }

        auto& hw = std::get<ComputeHardwareConfig>(k.hw_config);
        // UnpackToDest: the statistic sums always; with the SFPU shift the Float32 input's DEST view, the pilot rows,
        // the group shift and (RM) the tilize source, which goes through srcA as tf32 otherwise. Sharded staged rows
        // tilize from rm_stage_in; its alias rm_stage_out is only packed to.
        hw.unpack_modes[DFBSpecName("sum_acc")] = UnpackMode::UnpackToDest;
        hw.unpack_modes[DFBSpecName("sumsq_acc")] = UnpackMode::UnpackToDest;
        if (plan.sfpu_shift) {
            hw.unpack_modes[DFBSpecName("input_f32")] = UnpackMode::UnpackToDest;
            hw.unpack_modes[DFBSpecName("pilot_rows")] = UnpackMode::UnpackToDest;
            hw.unpack_modes[DFBSpecName("group_shift")] = UnpackMode::UnpackToDest;
            if (is_rm) {
                hw.unpack_modes[DFBSpecName("input_rm")] = UnpackMode::UnpackToDest;
                if (has_stage) {
                    hw.unpack_modes[DFBSpecName("rm_stage_in")] = UnpackMode::UnpackToDest;
                }
            }
        }
        // Every other consumed Float32 buffer unpacks to srcA / srcB, which Metal 2.0 wants stated under fp32 DEST.
        for (const auto& binding : k.dfb_bindings) {
            if (binding.endpoint_type == CONSUMER &&
                dfb_format.at(binding.dfb_spec_name.get()) == tt::DataFormat::Float32 &&
                !hw.unpack_modes.contains(binding.dfb_spec_name)) {
                hw.unpack_modes[binding.dfb_spec_name] = UnpackMode::UnpackToSrc;
            }
        }

        KernelRunArgs run{.kernel = k.unique_id};
        if (sharded) {
            run.common_runtime_arg_values["eps_bits"] = eps_bits;
        }
        for (const auto* wk : compute_work[role]) {
            const uint32_t K_core = std::min(plan.K_alloc, tt::div_up(wk->rows_core, h));
            AddRuntimeArgsForNode(
                run.runtime_arg_values,
                wk->core,
                {
                    {"num_blocks", wk->num_blocks},
                    {"rows_core", wk->rows_core},
                    {"resident_chunks", K_core},
                    {"inv_n_bits", inv_n_bits},
                    {"n_img", wk->n_img},
                    {"seg_img0", wk->seg_img0},
                    {"w_valid", wk->w_valid},
                    {"vc", wk->vc},
                    {"unit_start", wk->unit_start},
                    {"n_ops", static_cast<uint32_t>(wk->ops.size())},
                });
            if (!sharded) {
                AddRuntimeArgsForNode(run.runtime_arg_values, wk->core, {{"eps_bits", eps_bits}});
            }
            std::vector<uint32_t> ops(ops_size, 0u);
            std::copy(wk->ops.begin(), wk->ops.end(), ops.begin());
            run.runtime_array_arg_values["ops"][wk->core] = ops;
        }
        compute_kernels.push_back(std::move(k));
        compute_run.push_back(std::move(run));
    }

    // ---------------- Assemble ----------------
    // The gather semaphore: every writer signals its unit root's.
    spec.semaphores.push_back(SemaphoreSpec{.unique_id = SemaphoreSpecName("gather"), .target_nodes = cores});

    // One work unit per distinct kernel triple (reader, writer, compute).
    std::map<std::pair<uint32_t, uint32_t>, std::vector<CoreCoord>> unit_cores;  // (role, sw) -> cores
    for (const auto& wk : work) {
        const uint32_t sw = noc_swap(sharded, wk.is_root, wk.core);
        unit_cores[{wk.is_root ? 0u : 1u, sw}].push_back(wk.core);
    }
    for (const auto& [key, unit] : unit_cores) {
        const auto [role, sw] = key;
        spec.work_units.push_back(WorkUnitSpec{
            .name = compute_name(role) + (sw != 0 ? "_swapped" : ""),
            .kernels =
                {KernelSpecName(reader_name(sw)),
                 KernelSpecName(writer_name(role, sw)),
                 KernelSpecName(compute_name(role))},
            .target_nodes = merged(unit),
        });
    }

    std::vector<KernelSpecName> writer_names;
    for (auto& k : reader_kernels) {
        spec.kernels.push_back(std::move(k));
    }
    for (auto& k : writer_kernels) {
        writer_names.push_back(k.unique_id);
        spec.kernels.push_back(std::move(k));
    }
    for (auto& k : compute_kernels) {
        spec.kernels.push_back(std::move(k));
    }
    for (auto* group : {&reader_run, &writer_run, &compute_run}) {
        for (auto& run : *group) {
            run_args.kernel_run_args.push_back(std::move(run));
        }
    }

    // Stats multicast: groups of cpi consecutive cores, sender = slot 0 (the unit root).
    const ttnn::kernel_lib::host::Mcast mcast(
        *device,
        ttnn::kernel_lib::host::McastConfig{.noc = NOC::NOC_1, .handshake = true},
        cores,
        plan.cpi,
        ttnn::kernel_lib::host::McastFixedSenderConfig{.sender_index = 0},
        sharded && !plan.mcast_row_major ? ttnn::kernel_lib::host::McastCoreOrder::ColumnMajor
                                         : ttnn::kernel_lib::host::McastCoreOrder::RowMajor);
    mcast.attach(spec, run_args, "mcast", writer_names);

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs GroupNormProgramFactory::override_runtime_arguments(
    const GroupNormParams& attrs,
    const GroupNormInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins every argument but the tensors and compute's eps_bits (eps is left out of the key). The key solved
    // this call's plan a moment ago, so this lookup hits the front of the plan memo. The work list, a per-core walk,
    // is not rebuilt here.
    ProgramRunArgs run_args;
    const planner::Plan& plan = planner::solve_plan(plan_inputs(attrs, t));
    const bool has_member = has_member_cores(plan);
    const uint32_t eps_bits = std::bit_cast<uint32_t>(static_cast<float>(attrs.eps));
    if (plan.sharded) {
        add_tensor_args(run_args, t, output);
        for (uint32_t role = 0; role < (has_member ? 2u : 1u); ++role) {
            KernelRunArgs compute{.kernel = KernelSpecName(compute_name(role))};
            compute.common_runtime_arg_values["eps_bits"] = eps_bits;
            run_args.kernel_run_args.push_back(std::move(compute));
        }
        return run_args;
    }

    const TensorAddrs addrs = tensor_addrs(t, output);
    run_args = hit_run_args(plan);
    for (auto& run : run_args.kernel_run_args) {
        for (auto& [name, per_node] : run.runtime_arg_values) {
            const uint32_t value = name == "in_addr"      ? addrs.in
                                   : name == "out_addr"   ? addrs.out
                                   : name == "gamma_addr" ? addrs.gamma
                                   : name == "beta_addr"  ? addrs.beta
                                   : name == "mean_addr"  ? addrs.mean
                                   : name == "rstd_addr"  ? addrs.rstd
                                                          : eps_bits;
            for (auto& [node, v] : per_node) {
                v = value;
            }
        }
    }
    return run_args;
}

}  // namespace ttnn::operations::normalization::group_norm
