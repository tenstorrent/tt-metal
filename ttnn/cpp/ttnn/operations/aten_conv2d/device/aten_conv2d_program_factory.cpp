// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_conv2d_program_factory.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include "aten_conv2d_planner.hpp"
#include "kernels/aten_conv2d_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_conv2d {

using namespace tt::tt_metal;
namespace args = ::aten_conv2d_args;
namespace mc = ttnn::kernel_lib::host;

namespace {

constexpr const char* kConvKernelDir = "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/";

std::string conv_kernel_path(const char* name) { return std::string(kConvKernelDir) + name; }

// Length of ComputeConfigDescriptor::unpack_to_dest_mode the generic op passed (one entry per CB index, the host's
// NUM_CIRCULAR_BUFFERS).
constexpr uint32_t kUnpackModeEntries = 64;
// The weight-multicast knob values the Python planner always selected.
constexpr uint32_t kWeightPrefetch = 0;
constexpr uint32_t kSfpuMaxQ = 4;
// Bank-run read piece (BANK_RUN_PIECE_BYTES), bytes.
constexpr uint32_t kBankRunPieceBytes = 8 * 1024;
// Token CBs: 16-byte pages.
constexpr uint32_t kTokenPageBytes = 16;
constexpr uint32_t kWlTokenPages = 32;
constexpr uint32_t kWindowStagePages = 2;
constexpr uint32_t kSplitTokenPages = 32;
// The phase-ring constants of the generic op (conv2d_nhwc_program_descriptor NCHW_*).
constexpr uint32_t kNchwInPages = 32;
constexpr uint32_t kNchwRingTiles = 32;
constexpr uint32_t kNchwRmPages = 32;
constexpr uint32_t kNchwGTiles = 8;
constexpr uint32_t kNchwOutGroup = 32;
// The share of the worker L1 the CB set may use (L1_BUDGET_FRACTION).
constexpr double kL1BudgetFraction = 0.85;

uint32_t l1_budget_bytes() {
    return static_cast<uint32_t>(static_cast<double>(hal::get_max_worker_l1_unreserved_size()) * kL1BudgetFraction);
}

detail::ConvPlanInputs factory_plan_inputs(const AtenConv2dParams& attrs, const AtenConv2dInputs& t) {
    const auto& shape = t.x.logical_shape();
    auto* device = t.x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const CoreCoord dram = device->dram_grid_size();
    detail::ConvPlanInputs in;
    in.nhwc_shape = {shape[0], shape[2], shape[3], shape[1]};
    in.out_channels = attrs.out_channels;
    in.kernel_size = attrs.kernel_size;
    in.stride = attrs.stride;
    in.padding = attrs.padding;
    in.dilation = attrs.dilation;
    in.groups = attrs.groups;
    in.dtype = t.x.dtype();
    in.has_bias = t.bias.has_value();
    in.math_fidelity = attrs.math_fidelity;
    in.fp32_sfpu = attrs.fp32_sfpu;
    in.win_fallback = attrs.win_fallback;
    in.grid_x = static_cast<uint32_t>(grid.x);
    in.grid_y = static_cast<uint32_t>(grid.y);
    in.num_dram_banks = static_cast<uint32_t>(dram.x * dram.y);
    in.l1_budget = l1_budget_bytes();
    in.gather_align = hal::get_l1_alignment();
    return in;
}

DataType conv_cb_dtype(uint32_t cb_id, const detail::ConvPlan& plan, DataType dtype) {
    switch (cb_id) {
        case args::cb::IM2COL_TILES: return plan.a_bf8 ? DataType::BFLOAT8_B : dtype;
        case args::cb::MATMUL_PARTIALS:
        case args::cb::PHASE_TOK_C:
        case args::cb::PHASE_TOK_W:
        case args::cb::PHASE_GO: return DataType::FLOAT32;
        case args::cb::WL_TOKEN:
        case args::cb::WINDOW_STAGE:
        case args::cb::SPLIT_TOKEN: return DataType::BFLOAT16;
        default: return dtype;
    }
}

uint32_t alias_off_of(const detail::ConvPlan& plan, uint32_t cb_id) {
    switch (cb_id) {
        case args::cb::PHASE_IN: return plan.alias_off_in;
        case args::cb::PHASE_OUT: return plan.alias_off_out;
        case args::cb::PHASE_RM: return plan.alias_off_rm;
        case args::cb::PHASE_G: return plan.alias_off_g;
        default: return args::ALIAS_NONE;
    }
}

CBDescriptor token_cb(uint32_t cb_id, uint32_t pages, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = pages * kTokenPageBytes,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_id),
            .data_format = cb_dataformat_for(DataType::BFLOAT16),
            .page_size = kTokenPageBytes,
        }},
    };
}

uint32_t take_semaphore_id(const ProgramDescriptor& desc, const CoreRangeSet& cores) {
    uint32_t id = 0;
    for (const CoreCoord& core : corerange_to_cores(cores, std::nullopt, true)) {
        const auto free_id = desc.find_available_semaphore_id(core, tt::CoreType::WORKER);
        TT_FATAL(free_id.has_value(), "aten_conv2d: no free semaphore id on core {}", core);
        id = std::max(id, *free_id);
    }
    return id;
}

void push_semaphore(ProgramDescriptor& desc, uint32_t id, const CoreRangeSet& cores) {
    desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_type = tt::CoreType::WORKER, .core_ranges = cores});
}

// A slot-indexed list (filled by name) as the descriptor's runtime-arg list, Buffer* entries kept as bindings.
KernelDescriptor::RTArgList as_rt_arg_list(const std::vector<std::variant<uint32_t, Buffer*>>& slots) {
    KernelDescriptor::RTArgList list;
    list.reserve(slots.size());
    for (const auto& slot : slots) {
        std::visit([&list](auto value) { list.push_back(value); }, slot);
    }
    return list;
}

// Writes `value` into `slot` only when it differs (a hit that repeats the last one writes nothing).
void write_if_changed(RuntimeArgsData& data, uint32_t slot, uint32_t value) {
    if (data[slot] != value) {
        data[slot] = value;
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// The conv program
// ---------------------------------------------------------------------------------------------------

ProgramDescriptor AtenConv2dProgramFactory::create_descriptor(
    const AtenConv2dParams& attrs, const AtenConv2dInputs& t, Tensor& output) {
    TT_FATAL(
        args::cb::COUNT - 1 < hal::get_num_dataflow_buffers(),
        "aten_conv2d: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        args::cb::COUNT - 1,
        hal::get_num_dataflow_buffers());
    const detail::ConvPlan& plan = detail::solve_conv_plan(factory_plan_inputs(attrs, t));
    const detail::ConvGeometry& g = plan.g;
    auto* device = t.x.device();
    const DataType dtype = t.x.dtype();
    const bool has_bias = t.bias.has_value();
    const CoreRangeSet& all_cores = plan.all_cores;
    TT_FATAL(!plan.assignment.empty(), "aten_conv2d: the plan assigns no core");
    TT_FATAL(
        plan.cb_layout.size() == args::cb::COUNT, "aten_conv2d: the CB layout is out of sync with the args header");

    const uint32_t t_act = tile_size(dtype);
    const uint32_t t_w = tile_size(t.weight.dtype());
    const uint32_t t_out = tile_size(output.dtype());
    const uint32_t in_tile_bytes = t_act;

    // ---- circular buffers (sorted by id, the aliased phase CBs as extra indices of the weight CB) ----
    ProgramDescriptor desc;
    for (uint32_t id = 0; id < args::cb::COUNT; ++id) {
        if (id == args::cb::WL_TOKEN || id == args::cb::WINDOW_STAGE || id == args::cb::SPLIT_TOKEN) {
            continue;  // token CBs, added by their flags below
        }
        const detail::CbSize& size = plan.cb_layout[id];
        if (size.num_pages == 0) {
            continue;
        }
        CBDescriptor cb{
            .total_size = size.page_bytes * size.num_pages,
            .core_ranges = all_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(id),
                .data_format = cb_dataformat_for(conv_cb_dtype(id, plan, dtype)),
                .page_size = size.page_bytes,
            }},
        };
        if (id == args::cb::WEIGHT_TILES) {
            for (const uint32_t aliased :
                 {args::cb::PHASE_IN, args::cb::PHASE_OUT, args::cb::PHASE_RM, args::cb::PHASE_G}) {
                if (alias_off_of(plan, aliased) == args::ALIAS_NONE) {
                    continue;
                }
                cb.format_descriptors.push_back(CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(aliased),
                    .data_format = cb_dataformat_for(conv_cb_dtype(aliased, plan, dtype)),
                    .page_size = plan.cb_layout[aliased].page_bytes,
                });
            }
        }
        desc.cbs.push_back(std::move(cb));
    }
    if (plan.weight_wl) {
        desc.cbs.push_back(token_cb(args::cb::WL_TOKEN, kWlTokenPages, all_cores));
    }
    if (plan.uiw_progressive) {
        desc.cbs.push_back(token_cb(args::cb::WINDOW_STAGE, kWindowStagePages, all_cores));
    }
    if (plan.fill_split) {
        desc.cbs.push_back(token_cb(args::cb::SPLIT_TOKEN, kSplitTokenPages, all_cores));
    }

    // ---- semaphores: the grid barrier first, the weight multicast's after it, then the rest ----
    const uint32_t nchw_sem = take_semaphore_id(desc, all_cores);
    push_semaphore(desc, nchw_sem, all_cores);

    // ---- named compile-time args (one list, shared by the three kernels) ----
    const uint32_t num_k_blocks = plan.num_k_blocks;
    const uint32_t lead_max = g.lead.empty() ? 0u : *std::max_element(g.lead.begin(), g.lead.end());
    const bool out_tiled = true;
    KernelDescriptor::NamedCompileTimeArgs named = {
        {"weight_wl", plan.weight_wl ? 1u : 0u},
        {"cb_wl_token", args::cb::WL_TOKEN},
        {"cb_window_cache", args::cb::WINDOW_CACHE},
        {"cb_fill_constants", args::cb::FILL_CONSTANTS},
        {"cb_im2col_rows", args::cb::IM2COL_ROWS},
        {"cb_im2col_tiles", args::cb::IM2COL_TILES},
        {"cb_weight_tiles", args::cb::WEIGHT_TILES},
        {"cb_matmul_partials", args::cb::MATMUL_PARTIALS},
        {"cb_output_rows", args::cb::OUTPUT_ROWS},
        {"cb_window_staging", args::cb::WINDOW_STAGING},
        {"cb_input_shard", args::cb::INPUT_SHARD},
        {"is_sharded", 0u},
        {"shard_px", 1u},
        {"shard_ch", 1u},
        {"num_slices", 1u},
        {"in_page_bytes", plan.in_page_bytes},
        {"window_staging_px", plan.staging_px},
        {"window_staging_depth", 2u},
        {"num_dram_banks", factory_plan_inputs(attrs, t).num_dram_banks},
        {"im2col_rows_depth", 2u},
        {"is_window", plan.regime == detail::Regime::WINDOW ? 1u : 0u},
        {"tile_direct", plan.regime == detail::Regime::TILES ? 1u : 0u},
        {"img_n", g.N},
        {"img_h", g.H},
        {"img_w", g.W},
        {"out_h", g.H_out},
        {"out_w", g.W_out},
        {"k_h", g.kH},
        {"k_w", g.kW},
        {"s_h", g.s_h},
        {"s_w", g.s_w},
        {"pad_t", g.pt},
        {"pad_l", g.pl},
        {"d_h", g.d_h},
        {"d_w", g.d_w},
        {"win_d_h", plan.win_d_h},
        {"chunk_major", plan.win_chunk != 0 ? 1u : 0u},
        {"win_slot", plan.win_slot},
        {"c_in", g.C_in},
        {"c_out", g.C_out},
        {"band_cin", g.band_cin},
        {"band_cout", g.band_cout},
        {"e_act", g.e_act},
        {"e_out", 0u},
        {"gather_align", g.gather_align},
        {"tap_stride", g.tap_stride},
        {"tap_tiles", g.tap_tiles},
        {"num_taps", g.num_taps},
        {"block_h_out", plan.block_h_out},
        {"block_w_out", plan.block_w_out},
        {"block_m_tiles", plan.block_m_tiles},
        {"block_n_tiles", plan.block_n_tiles},
        {"block_k_tiles", plan.block_k_tiles},
        {"k_block_taps", plan.k_block_taps},
        {"k_block_chunk_tiles", plan.k_block_chunk_tiles},
        {"num_h_blks", plan.num_h_blks},
        {"num_w_blks", plan.num_w_blks},
        {"num_bands", g.num_bands},
        {"num_n_blocks", plan.num_n_blocks},
        {"unit_stride", plan.unit_stride},
        {"num_tap_groups", plan.num_tap_groups},
        {"chunks_per_tap", plan.chunks_per_tap},
        {"num_k_blocks", num_k_blocks},
        {"has_bias", has_bias ? 1u : 0u},
        {"cache_rows", plan.cache_rows},
        {"cache_cols", plan.cache_cols},
        {"k_band_tiles", g.K_band_tiles},
        {"n_band_tiles", g.N_band_tiles},
        {"act_tile_bytes", t_act},
        {"w_tile_bytes", t_w},
        {"weight_mcast", plan.weight_mcast ? 1u : 0u},
        {"mcast_units", plan.mcast_units},
        {"weight_depth", plan.weight_depth},
        {"weight_prefetch", kWeightPrefetch},
        {"weight_mcast_stagger", plan.weight_mcast_stagger},
        {"out_tile_bytes", t_out},
        {"packer_l1_acc", plan.sfpu ? 0u : 1u},
        {"out_subblock_h", plan.out_subblock_h},
        {"out_subblock_w", plan.out_subblock_w},
        {"cb_input_tiles", args::cb::INPUT_TILES},
        {"cb_input_rows", args::cb::INPUT_ROWS},
        {"in_tiled", 1u},
        {"in_wt", tt::div_up(g.W, tt::constants::TILE_WIDTH)},
        {"in_ct", tt::div_up(g.C_in, tt::constants::TILE_WIDTH)},
        {"in_ct_block", plan.in_ct_block},
        {"fill_batch", plan.fill_batch},
        {"fill_split", plan.fill_split ? 1u : 0u},
        {"cb_split_token", args::cb::SPLIT_TOKEN},
        {"fill_share", plan.fill_share ? 1u : 0u},
        {"share_n", plan.fill_share ? plan.num_n_blocks : 0u},
        {"share_ready_sem", 0u},  // set below, once the id is taken
        {"share_data_sem", 0u},
        {"share_rt_base", static_cast<uint32_t>(args::writer_rt::COUNT)},
        {"fill_tiles_ring", plan.fill_tiles_ring},
        {"fill_rows_ring", plan.fill_rows_ring},
        {"in_tile_bytes", in_tile_bytes},
        {"out_tiled", out_tiled ? 1u : 0u},
        {"row_pitch", plan.row_pitch},
        {"out_wt", tt::div_up(g.W_out, tt::constants::TILE_WIDTH)},
        {"out_ct", tt::div_up(g.C_out, tt::constants::TILE_WIDTH)},
        {"fuse_relu", 0u},
        {"pad_mode", 0u},
        {"bank_run", 0u},
        {"bank_run_coalesced", 0u},
        {"weight_resident", plan.weight_resident ? 1u : 0u},
        {"weight_bcast", plan.weight_bcast ? 1u : 0u},
        {"bank_run_piece", std::max(1u, kBankRunPieceBytes / plan.in_page_bytes)},
        {"out_write_batch", 1u},
        {"tilize_from_window", plan.tfw ? 1u : 0u},
        {"fill_before_weight", (plan.tfw && plan.weight_depth == 1) ? 1u : 0u},
        {"tfw_window_depth", plan.tfw_window_depth},
        {"untilize_into_window", plan.uiw ? 1u : 0u},
        {"uiw_progressive", plan.uiw_progressive ? 1u : 0u},
        {"cb_window_stage", args::cb::WINDOW_STAGE},
        {"win_pitch", plan.win_pitch},
        {"win_origin", plan.win_origin},
        {"rowstream", plan.rowstream ? 1u : 0u},
        {"rs_a_pages", plan.rowstream ? plan.rs_a_pages : 1u},
        {"zero_im2col_ring",
         (plan.regime == detail::Regime::DIRECT || g.W_out % tt::constants::TILE_WIDTH != 0) ? 1u : 0u},
        {"nchw", 1u},
        {"cb_phase_scratch", args::cb::PHASE_SCRATCH},
        {"cb_phase_in", args::cb::PHASE_IN},
        {"cb_phase_out", args::cb::PHASE_OUT},
        {"cb_phase_rm", args::cb::PHASE_RM},
        {"cb_phase_g", args::cb::PHASE_G},
        {"cb_phase_tok_c", args::cb::PHASE_TOK_C},
        {"cb_phase_tok_w", args::cb::PHASE_TOK_W},
        {"phase_alias", plan.phase_alias ? 1u : 0u},
        {"cb_phase_go", args::cb::PHASE_GO},
        {"alias_off_in", plan.alias_off_in},
        {"alias_off_out", plan.alias_off_out},
        {"alias_off_rm", plan.alias_off_rm},
        {"alias_off_g", plan.alias_off_g},
        {"nchw_rm_pages", kNchwRmPages},
        {"nchw_take_a_sem", 0u},  // set below
        {"nchw_take_c_sem", 0u},
        {"nchw_in_ring", kNchwInPages},
        {"nchw_out_ring", kNchwRingTiles},
        {"nchw_out_group", kNchwOutGroup},
        {"nchw_g_tiles", kNchwGTiles},
        {"nchw_k_in", plan.nchw_k_in},
        {"nchw_k_out", plan.nchw_k_out},
        {"nchw_scratch_bytes", 0u},
        {"nchw_sem", nchw_sem},
        {"in_ht", tt::div_up(g.H, tt::constants::TILE_HEIGHT)},
        {"out_ht", tt::div_up(g.H_out, tt::constants::TILE_HEIGHT)},
        {"bias_tiles", tt::div_up(g.C_out, tt::constants::TILE_WIDTH)},
        {"fp32_sfpu", plan.sfpu ? 1u : 0u},
        {"sfpu_tap_used", lead_max + g.band_cin},
        {"sfpu_max_q", kSfpuMaxQ},
    };

    // ---- kernels ----
    Buffer* xs = t.input_scratch.buffer();
    Buffer* weight = t.weight.buffer();
    Buffer* bias = has_bias ? t.bias->buffer() : nullptr;
    Buffer* ys = t.output_scratch.buffer();
    Buffer* x = t.x.buffer();
    Buffer* out = output.buffer();

    const CoreCoord master = device->worker_core_from_logical_core(plan.assignment.front().core);
    const auto core_count = static_cast<uint32_t>(plan.assignment.size());
    std::vector<std::variant<uint32_t, Buffer*>> rw_common(args::common_arg::COUNT, 0u);
    rw_common[args::common_arg::ADDR_IN] = xs;
    rw_common[args::common_arg::ADDR_WEIGHT] = weight;
    rw_common[args::common_arg::ADDR_BIAS] = bias;
    rw_common[args::common_arg::ADDR_OUT] = ys;
    rw_common[args::common_arg::ADDR_NCHW_X] = x;
    rw_common[args::common_arg::ADDR_NCHW_OUT] = out;
    rw_common[args::common_arg::CORE_COUNT] = core_count;
    rw_common[args::common_arg::MASTER_X] = static_cast<uint32_t>(master.x);
    rw_common[args::common_arg::MASTER_Y] = static_cast<uint32_t>(master.y);

    KernelDescriptor reader;
    reader.kernel_source = conv_kernel_path("conv2d_nhwc_reader.cpp");
    reader.core_ranges = all_cores;
    TensorAccessorArgs(xs).append_to(reader.compile_time_args);
    TensorAccessorArgs(weight).append_to(reader.compile_time_args);
    TensorAccessorArgs(bias).append_to(reader.compile_time_args);
    TensorAccessorArgs(x).append_to(reader.compile_time_args);
    TensorAccessorArgs(ys).append_to(reader.compile_time_args);
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = conv_kernel_path("conv2d_nhwc_writer.cpp");
    writer.core_ranges = all_cores;
    TensorAccessorArgs(ys).append_to(writer.compile_time_args);
    TensorAccessorArgs(xs).append_to(writer.compile_time_args);
    TensorAccessorArgs(weight).append_to(writer.compile_time_args);
    TensorAccessorArgs(out).append_to(writer.compile_time_args);
    writer.config = WriterConfigDescriptor{};

    KernelDescriptor compute;
    compute.kernel_source = conv_kernel_path("conv2d_nhwc_compute.cpp");
    compute.core_ranges = all_cores;
    std::vector<uint32_t> compute_common(args::compute_common::COUNT);
    compute_common[args::compute_common::CORE_COUNT] = core_count;
    compute.common_runtime_args = compute_common;
    ComputeConfigDescriptor cfg{
        .math_fidelity = attrs.math_fidelity,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = plan.sfpu,
        .math_approx_mode = false,
    };
    cfg.unpack_to_dest_mode.assign(kUnpackModeEntries, UnpackToDestMode::Default);
    cfg.unpack_to_dest_mode[args::cb::MATMUL_PARTIALS] = UnpackToDestMode::UnpackToDestFp32;
    if (plan.sfpu) {
        for (const uint32_t id :
             {args::cb::WEIGHT_TILES,
              args::cb::INPUT_TILES,
              args::cb::PHASE_IN,
              args::cb::PHASE_RM,
              args::cb::PHASE_G}) {
            cfg.unpack_to_dest_mode[id] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    compute.config = cfg;

    // Per-core args (only what differs by core), in the Python's assignment order.
    const CoreCoord wl_core = corerange_to_cores(all_cores, std::nullopt, true).front();
    for (uint32_t core_idx = 0; core_idx < core_count; ++core_idx) {
        const detail::CoreAssignment& a = plan.assignment[core_idx];
        std::vector<uint32_t> r(args::reader_rt::COUNT);
        r[args::reader_rt::FIRST_UNIT] = a.first_unit;
        r[args::reader_rt::NUM_UNITS] = a.num_units;
        r[args::reader_rt::OWN_SHARD_ROW] = args::NO_SHARD;
        r[args::reader_rt::OWN_SLICE] = args::NO_SHARD;
        r[args::reader_rt::CORE_INDEX] = core_idx;
        reader.runtime_args.emplace_back(a.core, KernelDescriptor::CoreRuntimeArgs(r.begin(), r.end()));

        std::vector<uint32_t> w(args::writer_rt::COUNT);
        w[args::writer_rt::FIRST_UNIT] = a.first_unit;
        w[args::writer_rt::NUM_UNITS] = a.num_units;
        w[args::writer_rt::OWN_SHARD_ROW] = args::NO_SHARD;
        w[args::writer_rt::OWN_SLICE] = args::NO_SHARD;
        w[args::writer_rt::WL_INJECTOR] = (plan.weight_wl && a.core == wl_core) ? 1u : 0u;
        w[args::writer_rt::CORE_INDEX] = core_idx;
        if (plan.fill_share) {
            TT_FATAL(plan.group_rows > 0, "aten_conv2d: a shared fill without n-groups");
            const auto band = static_cast<uint32_t>(a.core.y) / plan.group_rows;
            TT_FATAL(a.first_unit % plan.num_n_blocks == band, "a core's first unit names its band's n-block");
            w.push_back(band);
            for (uint32_t b = 0; b < plan.num_n_blocks; ++b) {
                const CoreCoord v = device->worker_core_from_logical_core(
                    CoreCoord(a.core.x, (b * plan.group_rows) + (static_cast<uint32_t>(a.core.y) % plan.group_rows)));
                w.push_back(static_cast<uint32_t>(v.x));
                w.push_back(static_cast<uint32_t>(v.y));
            }
        }
        writer.runtime_args.emplace_back(a.core, KernelDescriptor::CoreRuntimeArgs(w.begin(), w.end()));

        std::vector<uint32_t> c(args::compute_rt::COUNT);
        c[args::compute_rt::NUM_UNITS] = a.num_units;
        c[args::compute_rt::FIRST_UNIT] = a.first_unit;
        c[args::compute_rt::CORE_INDEX] = core_idx;
        compute.runtime_args.emplace_back(a.core, KernelDescriptor::CoreRuntimeArgs(c.begin(), c.end()));
    }
    reader.emplace_common_runtime_args(as_rt_arg_list(rw_common));
    writer.emplace_common_runtime_args(as_rt_arg_list(rw_common));
    TT_FATAL(
        reader.common_runtime_args.size() == args::common_arg::COUNT &&
            writer.common_runtime_args.size() == args::common_arg::COUNT,
        "aten_conv2d: common runtime argument layout is out of sync with aten_conv2d_args.hpp");

    // ---- weight multicast (attached before the kernels are pushed) ----
    auto set_named = [&](const char* name, uint32_t value) {
        for (auto& [key, val] : named) {
            if (key == name) {
                val = value;
                return;
            }
        }
        TT_THROW("aten_conv2d: named compile-time arg {} missing", name);
    };
    const uint32_t first_mcast_sem = take_semaphore_id(desc, all_cores);
    reader.named_compile_time_args = named;  // attach appends its offsets after the kernel's own names
    if (plan.mcast_mode == detail::WeightMcastMode::ABSENT) {
        mc::attach_absent_mcast(reader, "weight_mcast");
    } else {
        const auto cores = corerange_to_cores(all_cores, std::nullopt, true);
        const uint32_t groups = plan.mcast_groups;
        TT_FATAL(groups >= 1 && cores.size() % groups == 0, "aten_conv2d: uneven weight-multicast groups");
        const auto group_size = static_cast<uint32_t>(cores.size() / groups);
        mc::McastSenderConfig sender;
        if (plan.mcast_rotating) {
            sender = mc::McastRotatingSenderConfig{};
        } else {
            std::vector<CoreCoord> senders;
            senders.reserve(groups);
            for (uint32_t k = 0; k < groups; ++k) {
                senders.push_back(cores[k * group_size]);
            }
            sender = mc::McastExplicitFixedSenderConfig{.senders_per_group = std::move(senders)};
        }
        const mc::Mcast mcast(*device, mc::McastConfig{.handshake = true}, all_cores, group_size, sender);
        const std::array kernels{std::ref(reader)};
        mcast.attach(desc, "weight_mcast", kernels, first_mcast_sem);
    }

    // ---- the remaining semaphores, each the lowest id free on every core ----
    const uint32_t take_a_sem = take_semaphore_id(desc, all_cores);
    push_semaphore(desc, take_a_sem, all_cores);
    const uint32_t take_c_sem = take_semaphore_id(desc, all_cores);
    push_semaphore(desc, take_c_sem, all_cores);
    uint32_t share_ready_sem = 0;
    uint32_t share_data_sem = 0;
    if (plan.fill_share) {
        share_ready_sem = take_semaphore_id(desc, all_cores);
        push_semaphore(desc, share_ready_sem, all_cores);
        share_data_sem = take_semaphore_id(desc, all_cores);
        push_semaphore(desc, share_data_sem, all_cores);
    }
    set_named("nchw_take_a_sem", take_a_sem);
    set_named("nchw_take_c_sem", take_c_sem);
    set_named("share_ready_sem", share_ready_sem);
    set_named("share_data_sem", share_data_sem);
    for (auto& [key, val] : reader.named_compile_time_args) {
        for (const auto& [nkey, nval] : named) {
            if (key == nkey) {
                val = nval;
                break;
            }
        }
    }
    writer.named_compile_time_args = named;
    compute.named_compile_time_args = named;

    desc.kernels.resize(args::kernel_index::COUNT);
    desc.kernels[args::kernel_index::READER] = std::move(reader);
    desc.kernels[args::kernel_index::WRITER] = std::move(writer);
    desc.kernels[args::kernel_index::COMPUTE] = std::move(compute);
    return desc;
}

void AtenConv2dProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenConv2dParams& /*attrs*/,
    const AtenConv2dInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key (attributes + tensor specs) pins every per-core arg, CORE_COUNT and the barrier core; only the six buffer
    // addresses of the reader's and the writer's common args can change. A repeat of the last hit writes nothing.
    const std::array<std::pair<uint32_t, uint32_t>, 6> addresses{{
        {args::common_arg::ADDR_IN, t.input_scratch.buffer()->address()},
        {args::common_arg::ADDR_WEIGHT, t.weight.buffer()->address()},
        {args::common_arg::ADDR_BIAS, t.bias.has_value() ? t.bias->buffer()->address() : 0u},
        {args::common_arg::ADDR_OUT, t.output_scratch.buffer()->address()},
        {args::common_arg::ADDR_NCHW_X, t.x.buffer()->address()},
        {args::common_arg::ADDR_NCHW_OUT, output.buffer()->address()},
    }};
    for (const uint32_t kernel : {args::kernel_index::READER, args::kernel_index::WRITER}) {
        auto& common = GetCommonRuntimeArgs(program, kernel);
        for (const auto& [slot, value] : addresses) {
            write_if_changed(common, slot, value);
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// The weight preparation program
// ---------------------------------------------------------------------------------------------------

ProgramDescriptor AtenConv2dPrepareWeightProgramFactory::create_descriptor(
    const AtenConv2dPrepareWeightParams& attrs, const AtenConv2dPrepareWeightInputs& t, Tensor& output) {
    TT_FATAL(
        args::prep_cb::OUT < hal::get_num_dataflow_buffers(),
        "aten_conv2d_prepare_weight: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        args::prep_cb::OUT,
        hal::get_num_dataflow_buffers());
    const DataType dtype = t.weight.dtype();
    const detail::ConvGeometry g = detail::weight_geometry(
        attrs.out_channels, attrs.in_channels_per_group, attrs.kernel_size, attrs.groups, dtype);
    const uint32_t tile_bytes = tile_size(dtype);
    const uint32_t elem_bytes = dtype == DataType::FLOAT32 ? 4u : 2u;
    const bool src_2d = t.weight.logical_shape().rank() == 2;
    const detail::PrepareWeightPlan p =
        detail::solve_prepare_weight_plan(g, src_2d, tile_bytes, elem_bytes, hal::get_max_worker_l1_unreserved_size());

    const uint32_t num_units = g.num_bands * g.N_band_tiles * g.tap_tiles;
    const CoreCoord grid = t.weight.device()->compute_with_storage_grid_size();
    const auto [num_cores, all_cores, group_1, group_2, per_1, per_2] =
        split_work_to_cores(grid, num_units, /*row_wise=*/true);

    KernelDescriptor kernel;
    kernel.kernel_source = conv_kernel_path("aten_conv2d_prepare_weight.cpp");
    kernel.core_ranges = all_cores;
    TensorAccessorArgs(t.weight.buffer()).append_to(kernel.compile_time_args);
    TensorAccessorArgs(output.buffer()).append_to(kernel.compile_time_args);
    kernel.named_compile_time_args = {
        {"src_2d", src_2d ? 1u : 0u},
        {"elem_bytes", elem_bytes},
        {"tile_bytes", tile_bytes},
        {"c_in", g.C_in},
        {"c_out", g.C_out},
        {"cin_g", g.Cin_g},
        {"cout_g", g.Cout_g},
        {"k_w", g.kW},
        {"num_taps", g.num_taps},
        {"band_cin", g.band_cin},
        {"band_cout", g.band_cout},
        {"tap_tiles", g.tap_tiles},
        {"k_band_tiles", g.K_band_tiles},
        {"n_band_tiles", g.N_band_tiles},
        {"gather_align", g.gather_align},
        {"cb_stage", args::prep_cb::STAGE},
        {"cb_out", args::prep_cb::OUT},
        {"tap_batch", p.tap_batch},
        {"src_kt", p.src_kt},
        {"rect_tiles", p.rect_tiles},
        {"src_kht", p.src_kht},
        {"src_kwt", p.src_kwt},
        {"compact_plane", p.compact_plane},
        {"corner_bytes", p.corner_bytes},
        {"plane_bytes", p.plane_bytes},
        {"q_batch", p.q_batch},
    };
    std::vector<std::variant<uint32_t, Buffer*>> common(args::prep_common::COUNT, 0u);
    common[args::prep_common::SRC_ADDR] = t.weight.buffer();
    common[args::prep_common::DST_ADDR] = output.buffer();
    kernel.emplace_common_runtime_args(as_rt_arg_list(common));
    kernel.config = ReaderConfigDescriptor{};

    uint32_t start = 0;
    for (const auto& [group, per_core] : {std::pair{group_1, per_1}, std::pair{group_2, per_2}}) {
        if (per_core == 0) {
            continue;
        }
        for (const CoreCoord& core : corerange_to_cores(group, std::nullopt, true)) {
            std::vector<uint32_t> rt(args::prep_rt::COUNT);
            rt[args::prep_rt::FIRST_UNIT] = start;
            rt[args::prep_rt::NUM_UNITS] = per_core;
            kernel.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs(rt.begin(), rt.end()));
            start += per_core;
        }
    }
    TT_FATAL(start == num_units, "aten_conv2d_prepare_weight: the work split covers {} of {} units", start, num_units);

    auto cb = [&](uint32_t index, uint32_t total) {
        return CBDescriptor{
            .total_size = total,
            .core_ranges = all_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(index),
                .data_format = cb_dataformat_for(dtype),
                .page_size = total,
            }},
        };
    };
    ProgramDescriptor desc;
    desc.cbs.push_back(cb(args::prep_cb::STAGE, p.stage_bytes));
    desc.cbs.push_back(cb(args::prep_cb::OUT, p.tap_batch * tile_bytes));
    desc.kernels.push_back(std::move(kernel));
    return desc;
}

void AtenConv2dPrepareWeightProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenConv2dPrepareWeightParams& /*attrs*/,
    const AtenConv2dPrepareWeightInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins the work split; only the source and destination addresses change.
    auto& common = GetCommonRuntimeArgs(program, args::prep_kernel_index::MAIN);
    write_if_changed(common, args::prep_common::SRC_ADDR, t.weight.buffer()->address());
    write_if_changed(common, args::prep_common::DST_ADDR, output.buffer()->address());
}

}  // namespace ttnn::operations::aten_conv2d
