// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include <string>
#include "aten_conv2d_program_factory.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include "aten_conv2d_device_operation.hpp"
#include "aten_conv2d_planner.hpp"
#include "kernels/aten_conv2d_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_conv2d {

using namespace tt::tt_metal;
namespace args = ::aten_conv2d;
namespace mc = ttnn::kernel_lib::host;

namespace {

constexpr const char* kConvKernelDir = "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/";

std::string conv_kernel_path(const char* name) { return std::string(kConvKernelDir) + name; }

// Fixed knobs of the generic op's descriptor builder (conv2d_nhwc_program_descriptor.py), the values it always used.
constexpr uint32_t kIm2colRowsDepth = 2;             // IM2COL_ROWS_DEPTH
constexpr uint32_t kWindowStagingDepth = 2;          // WINDOW_STAGING_DEPTH
constexpr uint32_t kStagingTargetBytes = 16 * 1024;  // WINDOW_STAGING_TARGET_BYTES, per staging half
constexpr uint32_t kStagingMaxRun = 8;               // WINDOW_STAGING_MAX_RUN, pages per bank run
constexpr uint32_t kBankRunPieceBytes = 8 * 1024;    // BANK_RUN_PIECE_BYTES
constexpr uint32_t kNchwOutGroup = 32;               // NCHW_OUT_GROUP
constexpr uint32_t kSplitTokenPages = 32;            // SPLIT_TOKEN_PAGES
// The ring and token sizes the solve also reads (NCHW_*, *_TOKEN_*, SFPU_MAX_Q) are planner:: constants.

// The data format of each convolution CB (cb_dtype of the Python builder; both entries run one dtype for the input,
// the weight and the output).
tt::DataFormat conv_cb_format(uint32_t id, DataType dtype) {
    switch (id) {
        case args::cb::MATMUL_PARTIALS:  // fp32 DEST: float32 partials
        case args::cb::PHASE_TOK_C:
        case args::cb::PHASE_TOK_W:
        case args::cb::PHASE_GO: return tt::DataFormat::Float32;
        case args::cb::WL_TOKEN:
        case args::cb::WINDOW_STAGE:
        case args::cb::SPLIT_TOKEN: return tt::DataFormat::Float16_b;
        default: return datatype_to_dataformat_converter(dtype);
    }
}

// A semaphore id free on every core of `cores`.
uint32_t free_semaphore_id(const ProgramDescriptor& desc, const CoreRangeSet& cores) {
    uint32_t id = 0;
    for (const CoreCoord& core : corerange_to_cores(cores, std::nullopt, true)) {
        const auto free_id = desc.find_available_semaphore_id(core, tt::CoreType::WORKER);
        TT_FATAL(free_id.has_value(), "aten_conv2d: no free semaphore id on core {}", core);
        id = std::max(id, *free_id);
    }
    return id;
}

uint32_t push_semaphore(ProgramDescriptor& desc, const CoreRangeSet& cores) {
    const uint32_t id = free_semaphore_id(desc, cores);
    desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_type = tt::CoreType::WORKER, .core_ranges = cores});
    return id;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// The convolution
// ---------------------------------------------------------------------------------------------------

namespace {

// The buffers of one convolution program, in the order of the reader's and the writer's common args (the addresses
// the cache hits rewrite).
struct ConvBuffers {
    Buffer* in;        // the core's activation: the NHWC input (NHWC entry) / the scratch tensor, xs at its base (NCHW)
    Buffer* weight;    // the prepared weight
    Buffer* bias;      // the prepared bias (NHWC) / torch's [O] bias (NCHW); nullptr: none
    Buffer* out;       // the core's output: the NHWC output (NHWC) / the scratch tensor, ys at ys_offset (NCHW)
    Buffer* nchw_x;    // NCHW entry: torch's x; nullptr on the NHWC entry
    Buffer* nchw_out;  // NCHW entry: torch's output; nullptr on the NHWC entry
};

// create_program_descriptor of conv2d_nhwc_program_descriptor.py for a solved plan, either entry (plan.g.nchw).
ProgramDescriptor conv_descriptor(
    const planner::ConvPlanInputs& in,
    const planner::ConvPlan& plan,
    distributed::MeshDevice* device,
    DataType dtype,
    const ConvBuffers& io,
    bool fuse_relu) {
    TT_FATAL(
        args::cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "aten_conv2d: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        args::cb::MAX_ID,
        hal::get_num_dataflow_buffers());
    const planner::ConvGeometry& g = plan.g;
    const uint32_t tile_w = tt::constants::TILE_WIDTH;
    const CoreRangeSet& all_cores = plan.all_cores;
    const auto num_cores = static_cast<uint32_t>(plan.assignment.size());
    TT_FATAL(num_cores > 0, "aten_conv2d: the plan assigns no core");

    // ---- circular buffers (sizes from the plan's layout; aliased phase CBs ride on the weight CB) ----
    ProgramDescriptor desc;
    for (uint32_t id = 0; id < plan.cbs.size(); ++id) {
        const planner::CbSize& cb = plan.cbs[id];
        if (cb.num_pages == 0) {
            continue;
        }
        CBDescriptor d{
            .total_size = cb.page_size * cb.num_pages,
            .core_ranges = all_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(id),
                .data_format = conv_cb_format(id, dtype),
                .page_size = cb.page_size}},
        };
        if (id == args::cb::WEIGHT_TILES) {
            const std::array<uint32_t, 4> phase_cbs{
                args::cb::PHASE_IN, args::cb::PHASE_OUT, args::cb::PHASE_RM, args::cb::PHASE_G};
            for (size_t i = 0; i < phase_cbs.size(); ++i) {
                if (plan.alias_off[i] != args::ALIAS_NONE) {
                    d.format_descriptors.push_back(CBFormatDescriptor{
                        .buffer_index = static_cast<uint8_t>(phase_cbs[i]),
                        .data_format = conv_cb_format(phase_cbs[i], dtype),
                        .page_size = plan.cbs[phase_cbs[i]].page_size});
                }
            }
        }
        desc.cbs.push_back(std::move(d));
    }
    auto token_cb = [&](bool wanted, uint32_t id, uint32_t pages) {
        if (wanted && plan.cbs[id].num_pages == 0) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = pages * planner::TOKEN_PAGE_BYTES,
                .core_ranges = all_cores,
                .format_descriptors = {CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(id),
                    .data_format = conv_cb_format(id, dtype),
                    .page_size = planner::TOKEN_PAGE_BYTES}},
            });
        }
    };
    token_cb(plan.weight_wl, args::cb::WL_TOKEN, planner::WL_TOKEN_PAGES);
    token_cb(plan.uiw_progressive, args::cb::WINDOW_STAGE, planner::WINDOW_STAGE_PAGES);
    token_cb(plan.fill_split, args::cb::SPLIT_TOKEN, kSplitTokenPages);

    // ---- named compile-time args (the Python's `common` dict, same names and values) ----
    const uint32_t gather_page = tt::div_up(g.C_in * g.e_act, g.gather_align) * g.gather_align;
    const uint32_t staging_run =
        std::max(1u, std::min(kStagingMaxRun, kStagingTargetBytes / (gather_page * in.num_banks)));
    const uint32_t max_lead = g.lead.empty() ? 0 : *std::max_element(g.lead.begin(), g.lead.end());

    // Semaphores: the grid barrier first (NCHW entry), then the weight multicast's, then the conversion takes (NCHW
    // entry) and the shared fill.
    const uint32_t nchw_sem = g.nchw ? push_semaphore(desc, all_cores) : 0;
    const uint32_t mcast_first_sem = free_semaphore_id(desc, all_cores);

    KernelDescriptor::NamedCompileTimeArgs named;
    auto add = [&](const char* name, uint32_t value) { named.emplace_back(name, value); };
    add("weight_wl", plan.weight_wl ? 1 : 0);
    add("cb_wl_token", args::cb::WL_TOKEN);
    add("cb_window_cache", args::cb::WINDOW_CACHE);
    add("cb_fill_constants", args::cb::FILL_CONSTANTS);
    add("cb_im2col_rows", args::cb::IM2COL_ROWS);
    add("cb_im2col_tiles", args::cb::IM2COL_TILES);
    add("cb_weight_tiles", args::cb::WEIGHT_TILES);
    add("cb_matmul_partials", args::cb::MATMUL_PARTIALS);
    add("cb_output_rows", args::cb::OUTPUT_ROWS);
    add("cb_window_staging", args::cb::WINDOW_STAGING);
    add("cb_input_shard", args::cb::INPUT_SHARD);
    add("is_sharded", 0);
    add("shard_px", 1);
    add("shard_ch", 1);
    add("num_slices", 1);
    add("in_page_bytes", in.t_in);
    add("window_staging_px", in.num_banks * staging_run);
    add("window_staging_depth", kWindowStagingDepth);
    add("num_dram_banks", in.num_banks);
    add("im2col_rows_depth", kIm2colRowsDepth);
    add("is_window", plan.tile_direct ? 0 : 1);
    add("tile_direct", plan.tile_direct ? 1 : 0);
    add("img_n", g.N);
    add("img_h", g.H);
    add("img_w", g.W);
    add("out_h", g.H_out);
    add("out_w", g.W_out);
    add("k_h", g.kH);
    add("k_w", g.kW);
    add("s_h", g.s_h);
    add("s_w", g.s_w);
    add("pad_t", g.pt);
    add("pad_l", g.pl);
    add("d_h", g.d_h);
    add("d_w", g.d_w);
    add("win_d_h", plan.win_d_h);
    add("chunk_major", plan.win_chunk != 0 ? 1 : 0);
    add("win_slot", plan.win_slot);
    add("c_in", g.C_in);
    add("c_out", g.C_out);
    add("band_cin", g.band_cin);
    add("band_cout", g.band_cout);
    add("e_act", g.e_act);
    add("e_out", 0);  // TILE output
    add("gather_align", g.gather_align);
    add("tap_stride", g.tap_stride);
    add("tap_tiles", g.tap_tiles);
    add("num_taps", g.num_taps);
    add("block_h_out", plan.block_h_out);
    add("block_w_out", plan.block_w_out);
    add("block_m_tiles", plan.block_m_tiles);
    add("block_n_tiles", plan.block_n_tiles);
    add("block_k_tiles", plan.block_k_tiles);
    add("k_block_taps", plan.k_block_taps);
    add("k_block_chunk_tiles", plan.k_block_chunk_tiles);
    add("num_h_blks", plan.num_h_blks);
    add("num_w_blks", plan.num_w_blks);
    add("num_bands", g.num_bands);
    add("num_n_blocks", plan.num_n_blocks);
    add("unit_stride", plan.unit_stride);
    add("num_tap_groups", plan.num_tap_groups);
    add("chunks_per_tap", plan.chunks_per_tap);
    add("num_k_blocks", plan.num_k_blocks);
    add("has_bias", io.bias != nullptr ? 1 : 0);
    add("cache_rows", plan.cache_rows);
    add("cache_cols", plan.cache_cols);
    add("k_band_tiles", g.K_band_tiles);
    add("n_band_tiles", g.N_band_tiles);
    add("act_tile_bytes", in.t_act);
    add("w_tile_bytes", in.t_w);
    add("weight_mcast", plan.weight_mcast ? 1 : 0);
    add("mcast_units", plan.mcast_units);
    add("weight_depth", plan.weight_depth);
    add("weight_prefetch", 0);  // WEIGHT_MCAST_PREFETCH
    add("weight_mcast_stagger", plan.weight_mcast_stagger);
    add("out_tile_bytes", in.t_out);
    add("packer_l1_acc", plan.sfpu ? 0 : 1);  // PACKER_L1_ACC; the SFPU path spills its partials itself
    add("out_subblock_h", plan.out_subblock_h);
    add("out_subblock_w", plan.out_subblock_w);
    add("cb_input_tiles", args::cb::INPUT_TILES);
    add("cb_input_rows", args::cb::INPUT_ROWS);
    add("in_tiled", 1);
    add("in_wt", tt::div_up(g.W, tile_w));
    add("in_ct", tt::div_up(g.C_in, tile_w));
    add("in_ct_block", plan.in_ct_block);
    add("fill_batch", plan.fill_batch);
    add("fill_split", plan.fill_split ? 1 : 0);
    add("cb_split_token", args::cb::SPLIT_TOKEN);
    add("fill_share", plan.fill_share ? 1 : 0);
    add("share_n", plan.fill_share ? plan.num_n_blocks : 0);
    add("share_rt_base", args::writer_rt::COUNT);
    add("fill_tiles_ring", plan.fill_tiles_ring);
    add("fill_rows_ring", plan.fill_rows_ring);
    add("in_tile_bytes", in.t_in);
    add("out_tiled", 1);
    add("row_pitch", plan.row_pitch);
    add("out_wt", tt::div_up(g.W_out, tile_w));
    add("out_ct", tt::div_up(g.C_out, tile_w));
    add("fuse_relu", fuse_relu ? 1 : 0);
    add("pad_mode", 0);  // zeros
    add("bank_run", 0);
    add("bank_run_coalesced", 0);
    add("weight_resident", plan.weight_resident ? 1 : 0);
    add("weight_bcast", plan.weight_bcast ? 1 : 0);
    add("bank_run_piece", std::max(1u, kBankRunPieceBytes / in.t_in));
    add("out_write_batch", 1);
    add("tilize_from_window", plan.tfw ? 1 : 0);
    add("fill_before_weight", plan.fill_before_weight ? 1 : 0);
    add("tfw_window_depth", plan.tfw_window_depth);
    add("untilize_into_window", plan.uiw ? 1 : 0);
    add("uiw_progressive", plan.uiw_progressive ? 1 : 0);
    add("cb_window_stage", args::cb::WINDOW_STAGE);
    add("win_pitch", plan.win_pitch);
    add("win_origin", plan.win_origin);
    add("rowstream", plan.rowstream ? 1 : 0);
    add("rs_a_pages", plan.rs_a_pages);
    add("zero_im2col_ring", plan.zero_im2col_ring ? 1 : 0);
    add("nchw", g.nchw ? 1 : 0);
    add("cb_phase_scratch", args::cb::PHASE_SCRATCH);
    add("cb_phase_in", args::cb::PHASE_IN);
    add("cb_phase_out", args::cb::PHASE_OUT);
    add("cb_phase_rm", args::cb::PHASE_RM);
    add("cb_phase_g", args::cb::PHASE_G);
    add("cb_phase_tok_c", args::cb::PHASE_TOK_C);
    add("cb_phase_tok_w", args::cb::PHASE_TOK_W);
    add("phase_alias", plan.phase_alias ? 1 : 0);
    add("cb_phase_go", args::cb::PHASE_GO);
    add("alias_off_in", plan.alias_off[0]);
    add("alias_off_out", plan.alias_off[1]);
    add("alias_off_rm", plan.alias_off[2]);
    add("alias_off_g", plan.alias_off[3]);
    add("nchw_rm_pages", planner::NCHW_RM_PAGES);
    add("nchw_in_ring", planner::NCHW_IN_PAGES);
    add("nchw_out_ring", planner::NCHW_RING_TILES);
    add("nchw_out_group", kNchwOutGroup);
    add("nchw_g_tiles", planner::NCHW_G_TILES);
    add("nchw_k_in", plan.nchw_k_in);
    add("nchw_k_out", plan.nchw_k_out);
    add("nchw_scratch_bytes", 0);  // the poll words sit at the start of cb_phase_scratch
    // ys's byte offset inside the scratch tensor (plan-fixed, so a compile-time arg rather than a runtime arg; 0 on the
    // NHWC entry, whose ADDR_OUT is the output itself)
    add("ys_offset", plan.ys_offset_bytes);
    add("nchw_sem", nchw_sem);
    add("in_ht", tt::div_up(g.H, tile_w));
    add("out_ht", tt::div_up(g.H_out, tile_w));
    add("bias_tiles", tt::div_up(g.C_out, tile_w));
    add("fp32_sfpu", plan.sfpu ? 1 : 0);
    add("sfpu_tap_used", max_lead + g.band_cin);
    add("sfpu_max_q", planner::SFPU_MAX_Q);
    // The semaphore ids that follow the multicast's are appended below, once those exist.

    // ---- kernels ----
    KernelDescriptor reader;
    reader.kernel_source = conv_kernel_path("conv2d_nhwc_reader.cpp");
    reader.core_ranges = all_cores;
    TensorAccessorArgs(io.in).append_to(reader.compile_time_args);      // in (NCHW entry: xs)
    TensorAccessorArgs(io.weight).append_to(reader.compile_time_args);  // weight
    TensorAccessorArgs(io.bias).append_to(reader.compile_time_args);    // bias (placeholder when absent)
    TensorAccessorArgs(io.nchw_x).append_to(reader.compile_time_args);  // x (placeholder on the NHWC entry)
    TensorAccessorArgs(g.nchw ? io.out : nullptr).append_to(reader.compile_time_args);  // ys (NCHW entry)
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = conv_kernel_path("conv2d_nhwc_writer.cpp");
    writer.core_ranges = all_cores;
    TensorAccessorArgs(io.out).append_to(writer.compile_time_args);       // out (NCHW entry: ys)
    TensorAccessorArgs(io.in).append_to(writer.compile_time_args);        // in (NCHW entry: xs)
    TensorAccessorArgs(io.weight).append_to(writer.compile_time_args);    // weight
    TensorAccessorArgs(io.nchw_out).append_to(writer.compile_time_args);  // nchw output (placeholder on the NHWC entry)
    writer.config = WriterConfigDescriptor{};

    KernelDescriptor compute;
    compute.kernel_source = conv_kernel_path("conv2d_nhwc_compute.cpp");
    compute.core_ranges = all_cores;
    ComputeConfigDescriptor cfg{
        .math_fidelity = in.math_fidelity,
        .fp32_dest_acc_en = in.fp32_dest_acc_en,
        .dst_full_sync_en = plan.sfpu,
        .math_approx_mode = false,
    };
    cfg.unpack_to_dest_mode.assign(hal::get_num_dataflow_buffers(), UnpackToDestMode::Default);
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

    // Common args: every buffer address, then the values every core shares.
    const CoreCoord master = device->worker_core_from_logical_core(plan.assignment.front().core);
    auto address_args = [&]() {
        KernelDescriptor::RTArgList list;
        list.reserve(args::common_arg::COUNT);
        list.push_back(io.in);                            // ADDR_IN
        list.push_back(io.weight);                        // ADDR_WEIGHT
        list.push_back(io.bias);                          // ADDR_BIAS (0: none)
        list.push_back(io.out);                           // ADDR_OUT (the kernels add the named CT arg ys_offset)
        list.push_back(io.nchw_x);                        // ADDR_NCHW_X (0 on the NHWC entry)
        list.push_back(io.nchw_out);                      // ADDR_NCHW_OUT (0 on the NHWC entry)
        list.push_back(num_cores);                        // NUM_CORES
        list.push_back(static_cast<uint32_t>(master.x));  // MASTER_X
        list.push_back(static_cast<uint32_t>(master.y));  // MASTER_Y
        return list;
    };
    reader.emplace_common_runtime_args(address_args());
    writer.emplace_common_runtime_args(address_args());
    TT_FATAL(
        reader.common_runtime_args.size() == args::common_arg::COUNT,
        "aten_conv2d: common runtime argument layout is out of sync with aten_conv2d_args.hpp");
    std::vector<uint32_t> compute_common(args::compute_common_arg::COUNT);
    compute_common[args::compute_common_arg::NUM_CORES] = num_cores;
    compute.common_runtime_args = std::move(compute_common);

    // Per-core args, in the assignment's order.
    const auto grid_cores = corerange_to_cores(all_cores, std::nullopt, true);
    const CoreCoord wl_core = grid_cores.front();
    reader.runtime_args.reserve(num_cores);
    writer.runtime_args.reserve(num_cores);
    compute.runtime_args.reserve(num_cores);
    for (uint32_t core_idx = 0; core_idx < num_cores; ++core_idx) {
        const planner::CoreUnits& cu = plan.assignment[core_idx];
        const CoreCoord& core = cu.core;

        std::vector<uint32_t> r(args::reader_rt::COUNT);
        r[args::reader_rt::FIRST_UNIT] = cu.first_unit;
        r[args::reader_rt::NUM_UNITS] = cu.num_units;
        r[args::reader_rt::OWN_SHARD_ROW] = args::NO_SHARD;
        r[args::reader_rt::OWN_SLICE] = args::NO_SHARD;
        r[args::reader_rt::CORE_INDEX] = core_idx;
        reader.runtime_args.emplace_back(core, std::move(r));

        std::vector<uint32_t> w(args::writer_rt::COUNT);
        w[args::writer_rt::FIRST_UNIT] = cu.first_unit;
        w[args::writer_rt::NUM_UNITS] = cu.num_units;
        w[args::writer_rt::OWN_SHARD_ROW] = args::NO_SHARD;
        w[args::writer_rt::OWN_SLICE] = args::NO_SHARD;
        w[args::writer_rt::WL_INJECTOR] = (plan.weight_wl && core == wl_core) ? 1 : 0;
        w[args::writer_rt::CORE_INDEX] = core_idx;
        if (plan.fill_share) {
            // The group tail from share_rt_base: the core's band, then every member's virtual NoC coordinates.
            const uint32_t band = static_cast<uint32_t>(core.y) / plan.group_rows;
            TT_FATAL(cu.first_unit % plan.num_n_blocks == band, "a core's first unit names its band's n-block");
            w.push_back(band);
            for (uint32_t b = 0; b < plan.num_n_blocks; ++b) {
                const CoreCoord v = device->worker_core_from_logical_core(
                    CoreCoord(core.x, (b * plan.group_rows) + (static_cast<uint32_t>(core.y) % plan.group_rows)));
                w.push_back(static_cast<uint32_t>(v.x));
                w.push_back(static_cast<uint32_t>(v.y));
            }
        }
        writer.runtime_args.emplace_back(core, std::move(w));

        std::vector<uint32_t> c(args::compute_rt::COUNT);
        c[args::compute_rt::NUM_UNITS] = cu.num_units;
        c[args::compute_rt::FIRST_UNIT] = cu.first_unit;
        c[args::compute_rt::CORE_INDEX] = core_idx;
        compute.runtime_args.emplace_back(core, std::move(c));
    }

    // Weight multicast channel on the reader (attached after its own args, as the Python did).
    if (plan.weight_mcast || plan.weight_bcast) {
        const auto group_size = static_cast<uint32_t>(grid_cores.size()) / (plan.weight_mcast ? plan.mcast_groups : 1u);
        mc::McastSenderConfig sender_cfg;
        if (plan.weight_mcast && plan.mcast_rotate) {
            sender_cfg = mc::McastRotatingSenderConfig{};
        } else {
            const uint32_t groups = plan.weight_mcast ? plan.mcast_groups : 1u;
            std::vector<CoreCoord> senders;
            senders.reserve(groups);
            for (uint32_t k = 0; k < groups; ++k) {
                senders.push_back(grid_cores[k * group_size]);
            }
            sender_cfg = mc::McastExplicitFixedSenderConfig{.senders_per_group = std::move(senders)};
        }
        const mc::Mcast w_mcast(*device, mc::McastConfig{.handshake = true}, all_cores, group_size, sender_cfg);
        const std::array kernels{std::ref(reader)};
        w_mcast.attach(desc, "weight_mcast", kernels, mcast_first_sem);
    } else {
        mc::attach_absent_mcast(reader, "weight_mcast");
    }

    const uint32_t take_a_sem = g.nchw ? push_semaphore(desc, all_cores) : 0;
    const uint32_t take_c_sem = g.nchw ? push_semaphore(desc, all_cores) : 0;
    add("nchw_take_a_sem", take_a_sem);
    add("nchw_take_c_sem", take_c_sem);
    uint32_t share_ready = 0;
    uint32_t share_data = 0;
    if (plan.fill_share) {
        share_ready = push_semaphore(desc, all_cores);
        share_data = push_semaphore(desc, all_cores);
    }
    add("share_ready_sem", share_ready);
    add("share_data_sem", share_data);

    // Every kernel takes the same named args (reader's multicast offsets were appended by attach).
    for (KernelDescriptor* k : {&reader, &writer, &compute}) {
        k->named_compile_time_args.insert(k->named_compile_time_args.end(), named.begin(), named.end());
    }
    if (const char* defs = std::getenv("ATEN_CONV_DEFINES"); defs != nullptr) {  // DEBUG (local only): zones, ablations
        std::string list(defs);
        size_t pos = 0;
        while (pos < list.size()) {
            const size_t end = list.find(',', pos) == std::string::npos ? list.size() : list.find(',', pos);
            const std::string name = list.substr(pos, end - pos);
            for (KernelDescriptor* k : {&reader, &writer, &compute}) {
                k->defines.emplace_back(name, "1");
            }
            pos = end + 1;
        }
    }

    desc.kernels.resize(args::kernel::COUNT);
    desc.kernels[args::kernel::READER] = std::move(reader);
    desc.kernels[args::kernel::WRITER] = std::move(writer);
    desc.kernels[args::kernel::COMPUTE] = std::move(compute);
    return desc;
}

// A cache hit: the key pins every per-core arg, NUM_CORES and the barrier core, so only the buffer addresses (the
// slots before NUM_CORES) of the reader's and the writer's common args change, and only a slot whose address moved is
// written.
void patch_addresses(Program& program, const std::array<uint32_t, args::common_arg::NUM_CORES>& addrs) {
    for (const uint32_t kernel : {args::kernel::READER, args::kernel::WRITER}) {
        auto& common = GetCommonRuntimeArgs(program, kernel);
        for (uint32_t slot = 0; slot < addrs.size(); ++slot) {
            if (common[slot] != addrs[slot]) {
                common[slot] = addrs[slot];
            }
        }
    }
}

}  // namespace

ProgramDescriptor AtenConv2dProgramFactory::create_descriptor(
    const AtenConv2dParams& attrs, const AtenConv2dInputs& t, Tensor& output) {
    TT_FATAL(t.scratch.has_value(), "aten_conv2d: the scratch tensor must be resolved before the program is built");
    // The same inputs (hence the same memoized plan) as the scratch allocation and validate_on_program_cache_miss.
    const planner::ConvPlanInputs in = conv_plan_inputs(attrs, t.x, t.bias.has_value());
    const planner::ConvPlan& plan = planner::solve_conv_plan(in);
    Buffer* scratch = t.scratch->buffer();
    const ConvBuffers io{
        .in = scratch,
        .weight = t.weight.buffer(),
        .bias = t.bias.has_value() ? t.bias->buffer() : nullptr,
        .out = scratch,
        .nchw_x = t.x.buffer(),
        .nchw_out = output.buffer(),
    };
    return conv_descriptor(in, plan, t.x.device(), t.x.dtype(), io, /*fuse_relu=*/false);
}

void AtenConv2dProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenConv2dParams& /*attrs*/,
    const AtenConv2dInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    const uint32_t scratch = t.scratch->buffer()->address();
    patch_addresses(
        program,
        {
            scratch,
            t.weight.buffer()->address(),
            t.bias.has_value() ? t.bias->buffer()->address() : 0u,
            scratch,
            t.x.buffer()->address(),
            output.buffer()->address(),
        });
}

ProgramDescriptor AtenConv2dNhwcProgramFactory::create_descriptor(
    const AtenConv2dNhwcParams& attrs, const AtenConv2dNhwcInputs& t, Tensor& output) {
    // The same inputs (hence the same memoized plan) as the entry's solve and validate_on_program_cache_miss.
    const planner::ConvPlanInputs in = conv_nhwc_plan_inputs(attrs, t.input, t.bias.has_value());
    const planner::ConvPlan& plan = planner::solve_conv_plan(in);
    const ConvBuffers io{
        .in = t.input.buffer(),
        .weight = t.weight.buffer(),
        .bias = t.bias.has_value() ? t.bias->buffer() : nullptr,
        .out = output.buffer(),
        .nchw_x = nullptr,
        .nchw_out = nullptr,
    };
    return conv_descriptor(in, plan, t.input.device(), t.input.dtype(), io, attrs.fuse_relu);
}

void AtenConv2dNhwcProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenConv2dNhwcParams& /*attrs*/,
    const AtenConv2dNhwcInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    patch_addresses(
        program,
        {
            t.input.buffer()->address(),
            t.weight.buffer()->address(),
            t.bias.has_value() ? t.bias->buffer()->address() : 0u,
            output.buffer()->address(),
            0u,
            0u,
        });
}

// ---------------------------------------------------------------------------------------------------
// The weight preparation
// ---------------------------------------------------------------------------------------------------

ProgramDescriptor AtenConv2dPrepareWeightProgramFactory::create_descriptor(
    const AtenConv2dPrepareWeightParams& attrs, const AtenConv2dPrepareWeightInputs& t, Tensor& output) {
    TT_FATAL(
        args::prep_cb::OUT < hal::get_num_dataflow_buffers(),
        "aten_conv2d_prepare_weight: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        args::prep_cb::OUT,
        hal::get_num_dataflow_buffers());
    const DataType dtype = t.weight.dtype();
    const uint32_t tile_bytes = tt::tt_metal::tile_size(dtype);
    const bool src_2d = t.weight.logical_shape().rank() == 2;
    const planner::PreparePlan p =
        planner::solve_prepare_plan(attrs, src_2d, dtype, tile_bytes, hal::get_l1_alignment());
    const planner::ConvGeometry& g = p.g;

    const CoreCoord grid = t.weight.device()->compute_with_storage_grid_size();
    const auto [num_cores, all_cores, group_1, group_2, per_1, per_2] =
        split_work_to_cores(grid, p.num_units, /*row_wise=*/true);

    const tt::DataFormat fmt = datatype_to_dataformat_converter(dtype);
    auto cb = [&](uint32_t index, uint32_t total) {
        return CBDescriptor{
            .total_size = total,
            .core_ranges = all_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(index), .data_format = fmt, .page_size = total}},
        };
    };
    ProgramDescriptor desc;
    desc.cbs.push_back(cb(args::prep_cb::STAGE, p.stage_bytes));
    desc.cbs.push_back(cb(args::prep_cb::OUT, p.tap_batch * tile_bytes));

    KernelDescriptor kernel;
    kernel.kernel_source = conv_kernel_path("aten_conv2d_prepare_weight.cpp");
    kernel.core_ranges = all_cores;
    TensorAccessorArgs(t.weight.buffer()).append_to(kernel.compile_time_args);
    TensorAccessorArgs(output.buffer()).append_to(kernel.compile_time_args);
    kernel.named_compile_time_args = {
        {"src_2d", src_2d ? 1 : 0},
        {"elem_bytes", p.elem_bytes},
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
    KernelDescriptor::RTArgList common;
    common.push_back(t.weight.buffer());  // SRC_ADDR
    common.push_back(output.buffer());    // DST_ADDR
    kernel.emplace_common_runtime_args(common);
    TT_FATAL(
        kernel.common_runtime_args.size() == args::prep_common_arg::COUNT,
        "aten_conv2d_prepare_weight: common runtime argument layout is out of sync with aten_conv2d_args.hpp");
    kernel.config = ReaderConfigDescriptor{};

    kernel.runtime_args.reserve(num_cores);
    uint32_t start = 0;
    for (const auto& [group, per_core] : {std::pair{group_1, per_1}, std::pair{group_2, per_2}}) {
        if (per_core == 0) {
            continue;
        }
        for (const CoreCoord& core : corerange_to_cores(group, std::nullopt, true)) {
            std::vector<uint32_t> rt(args::prep_rt::COUNT);
            rt[args::prep_rt::FIRST_UNIT] = start;
            rt[args::prep_rt::NUM_UNITS] = per_core;
            kernel.runtime_args.emplace_back(core, std::move(rt));
            start += per_core;
        }
    }
    TT_FATAL(start == p.num_units, "aten_conv2d_prepare_weight: {} of {} units assigned", start, p.num_units);

    desc.kernels.push_back(std::move(kernel));
    return desc;
}

void AtenConv2dPrepareWeightProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenConv2dPrepareWeightParams& /*attrs*/,
    const AtenConv2dPrepareWeightInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins the unit split; a hit rewrites the two addresses.
    auto& common = GetCommonRuntimeArgs(program, args::prep_kernel::PREPARE);
    common[args::prep_common_arg::SRC_ADDR] = t.weight.buffer()->address();
    common[args::prep_common_arg::DST_ADDR] = output.buffer()->address();
}

}  // namespace ttnn::operations::aten_conv2d
