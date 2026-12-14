// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_mm_program_factory.hpp"

#include <cstdlib>
#include <algorithm>
#include <array>
#include <exception>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include "aten_mm_planner.hpp"
#include "kernels/aten_mm_args.hpp"
#include "kernels/aten_mm_split_k.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_mm {

using namespace tt::tt_metal;
using namespace ::aten_mm_args;
namespace mc = ttnn::kernel_lib::host;

namespace {

constexpr const char* kAtenMmKernelDir = "ttnn/cpp/ttnn/operations/aten_mm/device/kernels/";

std::string pf_kernel_path(const char* name) { return std::string(kAtenMmKernelDir) + name; }

using ArgList = std::vector<std::variant<uint32_t, Buffer*>>;

// The planner's inputs, as aten_mm.py's run() derives its MatmulGeometry and create_program_descriptor its sizes.
planner::PlanInputs pf_plan_inputs(const AtenMmParams& attrs, const AtenMmInputs& t, const Tensor& output) {
    const auto& as = t.a.logical_shape();
    const auto& bs = t.b.logical_shape();
    const int ar = static_cast<int>(as.rank());
    const int br = static_cast<int>(bs.rank());
    const uint32_t m = attrs.transpose_a ? as[ar - 1] : as[ar - 2];
    const uint32_t k = attrs.transpose_a ? as[ar - 2] : as[ar - 1];
    const uint32_t n = attrs.transpose_b ? bs[br - 2] : bs[br - 1];
    uint32_t batch = 1;
    for (int i = 0; i < ar - 2; ++i) {
        batch *= as[i];
    }
    bool b_batched = false;
    for (int i = 0; i < br - 2; ++i) {
        b_batched = b_batched || bs[i] > 1;
    }
    const uint32_t tile_h = tt::constants::TILE_HEIGHT;
    const uint32_t tile_w = tt::constants::TILE_WIDTH;
    planner::PlanInputs in;
    in.fp32 = t.a.dtype() == DataType::FLOAT32;
    in.batch = batch;
    in.m_tiles_per_image = tt::div_up(m, tile_h);
    in.tensor_k_tiles = tt::div_up(k, tile_w);
    in.k_pad_valid = k % tile_w;
    in.tensor_n_tiles = tt::div_up(n, tile_w);
    in.fold_batch = !b_batched;
    in.m_rows_last = (m % tile_h) != 0 ? m % tile_h : tile_h;
    in.transpose_a = attrs.transpose_a;
    in.transpose_b = attrs.transpose_b;
    in.has_bias = t.bias.has_value();
    in.has_residual = t.residual.has_value();
    in.tile_a = static_cast<uint32_t>(t.a.buffer()->page_size());
    in.tile_b = static_cast<uint32_t>(t.b.buffer()->page_size());
    in.tile_out = static_cast<uint32_t>(output.buffer()->page_size());
    in.tile_fp32 = tt::tt_metal::tile_size(DataType::FLOAT32);
    in.bias_page_bytes = t.bias.has_value() ? static_cast<uint32_t>(t.bias->buffer()->page_size()) : 0u;
    auto* device = t.a.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    in.grid_x = static_cast<uint32_t>(grid.x);
    in.grid_y = static_cast<uint32_t>(grid.y);
    const CoreCoord dram = device->dram_grid_size();
    in.num_dram_banks = static_cast<uint32_t>(dram.x * dram.y);
    in.math_fidelity = attrs.math_fidelity;
    in.dst_full_sync_en = attrs.dst_full_sync_en;
    return in;
}

CBDescriptor pf_cb(uint32_t index, DataType dtype, uint32_t page_size, uint32_t num_pages, const CoreRangeSet& cores) {
    CBDescriptor cb;
    cb.total_size = num_pages * page_size;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(CBFormatDescriptor{
        .buffer_index = static_cast<uint8_t>(index),
        .data_format = datatype_to_dataformat_converter(dtype),
        .page_size = page_size,
    });
    return cb;
}

// The channels of one McastPlan (one ttnn.Mcast per slice / ring slot), as the Python builds them.
std::vector<mc::Mcast> pf_make_channels(
    const distributed::MeshDevice& device, const planner::McastPlan& p, const CoreRangeSet& receivers) {
    std::vector<mc::Mcast> channels;
    if (p.count == 0) {
        return channels;  // an absent channel set (group_size 0): no channel, no sender
    }
    channels.reserve(p.count);
    for (uint32_t s = 0; s < p.count; ++s) {
        const uint32_t sender = (p.first_sender + (s * p.sender_stride)) % p.group_size;
        channels.emplace_back(
            device,
            mc::McastConfig{
                .noc = p.noc1 ? NOC::NOC_1 : NOC::NOC_0,
                .handshake = p.handshake,
                .data_ready = dataflow_kernel_lib::DataReadySignal::Flag},
            receivers,
            p.group_size,
            mc::McastFixedSenderConfig{
                .sender_index = sender,
                .placement = p.staggered ? mc::McastSenderPlacement::Staggered : mc::McastSenderPlacement::Uniform},
            p.row_major ? mc::McastCoreOrder::RowMajor : mc::McastCoreOrder::ColumnMajor);
    }
    return channels;
}

std::string pf_prefix(const char* base, uint32_t s) {
    return s == 0 ? std::string(base) : fmt::format("{}_s{}", base, s);
}

struct AssignedCore {
    CoreCoord core;
    uint32_t unit_start;
    uint32_t num_units;
};

}  // namespace

ProgramDescriptor AtenMmProgramFactory::create_descriptor(
    const AtenMmParams& attrs, const AtenMmInputs& t, Tensor& output) {
    TT_FATAL(
        cb::LAST < hal::get_num_dataflow_buffers(),
        "aten_mm: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cb::LAST,
        hal::get_num_dataflow_buffers());

    const planner::PlanInputs in = pf_plan_inputs(attrs, t, output);
    const planner::Plan& plan = planner::solve_plan(in);
    auto* device = t.a.device();
    const bool has_bias = t.bias.has_value();
    const bool has_residual = t.residual.has_value();
    // The epilogue's chunk: out_subblock_h tile rows by up to EPI_CHUNK_TILES / out_subblock_h columns (DEST's fp32
    // capacity: half-sync 4 tiles, full-sync 8); the residual CB is a ring of cb::RESIDUAL_SLOTS chunk slots.
    const uint32_t epi_chunk_tiles = plan.dest_tiles;
    const bool fp32_regime = plan.regime == planner::Regime::Fp32SfpuRank1;
    const uint32_t tile_h = tt::constants::TILE_HEIGHT;
    const uint32_t bm = plan.bm;
    const uint32_t bn = plan.bn;
    const uint32_t kt = in.tensor_k_tiles;
    const uint32_t num_blocks_m = plan.num_blocks_m;
    const uint32_t num_blocks_n = plan.num_blocks_n;
    const uint32_t num_grid_cores = in.grid_x * in.grid_y;
    const bool is_2d = plan.mcast_2d != planner::Orientation::None;
    const uint32_t n_subblocks = plan.n_subblocks;
    const uint32_t m_subblocks = plan.m_subblocks;
    const uint32_t core_cols = plan.core_cols;
    const uint32_t core_rows = plan.core_rows;
    // K-streamed map: a core's blocks are a rectangle of block-rows of n_subblocks blocks (the kernels' block run).
    const uint32_t block_run = is_2d && plan.b_stream_depth != 0 ? n_subblocks : 0u;

    // ---- Work split: the 2D map's block rectangle per core, or contiguous runs of units over the grid ----
    CoreRangeSet all_cores;
    std::vector<AssignedCore> assignment;
    if (is_2d) {
        // Core (block-column x, block-row y) runs m-blocks [y * m_subblocks, ..) x n-blocks [x * n_subblocks, ..) (a
        // ragged edge's trailing blocks are empty), the first at block id y * m_subblocks * num_blocks_n + x *
        // n_subblocks.
        const bool nm = plan.mcast_2d == planner::Orientation::NM;
        const uint32_t sub_w = nm ? core_cols : core_rows;
        const uint32_t sub_h = nm ? core_rows : core_cols;
        all_cores = CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(sub_w - 1, sub_h - 1)));
        for (uint32_t y = 0; y < core_rows; ++y) {
            for (uint32_t x = 0; x < core_cols; ++x) {
                const uint32_t block = (y * m_subblocks * num_blocks_n) + (x * n_subblocks);
                const CoreCoord core = nm ? CoreCoord(x, y) : CoreCoord(y, x);
                assignment.push_back({core, block, m_subblocks * n_subblocks});
            }
        }
    } else {
        const CoreCoord grid(in.grid_x, in.grid_y);
        const auto [num_cores, cores, group_1, group_2, per_core_1, per_core_2] =
            split_work_to_cores(grid, plan.num_units, /*row_wise=*/true);
        all_cores = cores;
        uint32_t unit_start = 0;
        for (const auto& [group, per_core] : {std::pair{group_1, per_core_1}, std::pair{group_2, per_core_2}}) {
            if (per_core == 0) {
                continue;
            }
            for (const CoreCoord& core : corerange_to_cores(group, std::nullopt, /*row_wise=*/true)) {
                assignment.push_back({core, unit_start, per_core});
                unit_start += per_core;
            }
        }
        TT_FATAL(
            unit_start == plan.num_units, "aten_mm: work split covered {} of {} units", unit_start, plan.num_units);
    }

    // ---- Multicast channels (built before anything depends on whether the 1D A multicast applies) ----
    const auto& mesh = *device;
    std::vector<mc::Mcast> a_channels;
    std::vector<mc::Mcast> a_stream_channels;
    std::vector<mc::Mcast> b_channels;
    if (is_2d) {
        a_channels = pf_make_channels(mesh, plan.a_mcast, all_cores);
        a_stream_channels = pf_make_channels(mesh, plan.a_stream_mcast, all_cores);
        b_channels = pf_make_channels(mesh, plan.b_mcast, all_cores);
    } else if (plan.a_mcast_candidate && !plan.stream_k && plan.num_row_slabs == 1) {
        // The Mcast groups receivers in (y, x) order: block ids must follow it for the groups to be block-rows.
        std::vector<AssignedCore> ranked = assignment;
        std::sort(ranked.begin(), ranked.end(), [](const AssignedCore& l, const AssignedCore& r) {
            return std::pair{l.core.y, l.core.x} < std::pair{r.core.y, r.core.x};
        });
        bool ordered = true;
        for (uint32_t rank = 0; rank < ranked.size(); ++rank) {
            ordered = ordered && ranked[rank].unit_start == rank;
        }
        if (ordered) {
            try {
                a_channels = pf_make_channels(mesh, plan.a_mcast, all_cores);
            } catch (const std::exception&) {
                // A group spanning more multicast rectangles than the helper supports: per-core A reads.
                a_channels.clear();
            }
        }
    } else if (plan.a_ring_1d) {
        // The 1D A ring's groups are block-rows too: the same (y, x) order check, the same fallback (per-core A reads).
        std::vector<AssignedCore> ranked = assignment;
        std::sort(ranked.begin(), ranked.end(), [](const AssignedCore& l, const AssignedCore& r) {
            return std::pair{l.core.y, l.core.x} < std::pair{r.core.y, r.core.x};
        });
        bool ordered = true;
        for (uint32_t rank = 0; rank < ranked.size(); ++rank) {
            ordered = ordered && ranked[rank].unit_start == rank && ranked[rank].num_units == 1;
        }
        if (ordered) {
            try {
                a_stream_channels = pf_make_channels(mesh, plan.a_stream_mcast, all_cores);
            } catch (const std::exception&) {
                a_stream_channels.clear();
            }
        }
    }
    const bool a_mcast = !a_channels.empty();
    const bool b_mcast = is_2d;
    const uint32_t num_a_slices = a_mcast ? static_cast<uint32_t>(a_channels.size()) : 0u;
    const uint32_t num_a_read_slices = a_mcast ? plan.num_a_read_slices : 0u;
    const uint32_t a_read_split = num_a_read_slices != 0 ? plan.a_read_split : 0u;
    const bool transpose_a_slice = plan.transpose_a_in_l1 && a_mcast;
    const bool transpose_a_window = plan.transpose_a_in_l1 && !a_mcast;
    const uint32_t a_in_cb = transpose_a_window ? cb::A_STORED : cb::A_CHUNK;
    const uint32_t k_chunk_tiles = plan.k_chunk_tiles;
    const uint32_t num_k_slices = plan.num_k_slices;
    const uint32_t block_tiles = bm * bn;
    // The K-streamed map's single-wave blocks of LAST_WINDOW_EPILOGUE_MIN_TILES tiles or more pack their output in
    // their last K window (compute's kmajor_last_window_block): every core stores its block at once at the end, so the
    // stores then overlap the last window instead of following it (BGE-M3 4096 x 4096 x 1024 HiFi3 227.5 -> 219.8 us,
    // 1500 x 5120 x 1280 143.2 -> 140.1). Smaller blocks' stores are short next to the last window's reload (2 x 257 x
    // 4096 x 1024's 6-tile blocks +1..4%); multi-wave cores already store their earlier blocks under the next one
    // (2048-row Llama projections 1-2% slower with it); the 1D maps keep the separate downcast.
    const bool last_window_epilogue = !fp32_regime && num_k_slices == 1 && !transpose_a_window &&
                                      plan.b_stream_depth != 0 && plan.n_subblocks * plan.m_subblocks == 1 &&
                                      block_tiles >= planner::LAST_WINDOW_EPILOGUE_MIN_TILES &&
                                      !(bm == plan.out_subblock_h && bn == plan.out_subblock_w);

    // ---- Circular buffers ----
    const uint32_t a_window_tiles = bm * k_chunk_tiles;
    uint32_t a_chunk_tiles = plan.a_chunk_tiles;
    if (!is_2d && plan.a_stream_depth == 0 && plan.b_stream_depth == 0) {
        const uint32_t depth = a_mcast            ? plan.num_k_chunks
                               : plan.splat_words ? planner::FP32_SPLAT_WORDS_A_CHUNK_DEPTH
                                                  : planner::A_CHUNK_DEPTH;
        a_chunk_tiles = depth * a_window_tiles;
    }
    // Trimmed A (decode): only on this reader's own 1D A reads or the 1D A ring's (no resident A multicast, no 2D map).
    const bool a_trim = !fp32_regime && !a_mcast && !is_2d && planner::a_trim_rows(in) != 0;
    // Pipelined 1D window stream (the reader's stream_windows_pipelined): this reader's own A and B, K tile-aligned (a
    // row bias read per block); up to pipe_depth windows on the wire ahead of compute, in rings of pipe_depth + 1
    // windows (A and B) that take no more L1 than the one-window-in-flight loop's 2 A + 3 B windows, or 512 KB. A
    // window's reads share one transaction id, whose counter holds at most NOC_MAX_TRANSACTION_ID_COUNT (255) reads.
    uint32_t pipe_depth = 0;
    uint32_t b_chunk_tiles = plan.b_chunk_tiles;
    if (!fp32_regime && !is_2d && plan.a_stream_depth == 0 && plan.b_stream_depth == 0 && !a_mcast &&
        in.k_pad_valid == 0 && !attrs.transpose_a && num_k_slices >= 1) {
        const uint32_t trim = a_trim ? planner::a_trim_rows(in) : 0u;
        const uint32_t a_reads_per_tile = trim == 0 ? 1u : (trim <= 16 ? 2u : 3u);
        const uint32_t a_reads = a_window_tiles * a_reads_per_tile;
        const uint32_t b_reads = k_chunk_tiles * bn;
        if (!a_stream_channels.empty()) {
            // The 1D A ring: the planner sized its windows (A_RING_1D_DEPTH A slots, A_RING_1D_B_SLOTS B slots, the
            // reads per window; the injector's A reads are tagged with their own ids).
            pipe_depth = planner::A_RING_1D_B_SLOTS - 1;
            a_chunk_tiles = planner::A_RING_1D_DEPTH * a_window_tiles;
            b_chunk_tiles = planner::A_RING_1D_B_SLOTS * k_chunk_tiles * bn;
        } else if (a_reads + b_reads <= 200) {  // A and B share the window's id
            const uint64_t a_win = static_cast<uint64_t>(a_window_tiles) * in.tile_a;
            const uint64_t b_win = static_cast<uint64_t>(k_chunk_tiles) * bn * in.tile_b;
            const uint64_t budget = std::max<uint64_t>(512 * 1024, (2 * a_win) + (3 * b_win));
            for (uint32_t d = 3; d >= 1; --d) {
                if ((d + 1) * (a_win + b_win) <= budget) {
                    pipe_depth = d;
                    break;
                }
            }
            if (pipe_depth != 0) {
                a_chunk_tiles = (pipe_depth + 1) * a_window_tiles;
                b_chunk_tiles = (pipe_depth + 1) * k_chunk_tiles * bn;
            }
        }
    }
    if (!is_2d && pipe_depth == 0) {
        a_stream_channels.clear();  // the 1D A ring runs on the pipelined window stream only
    }
    const bool a_ring_1d = !is_2d && !a_stream_channels.empty();
    // Bank-strided B columns ride the 1D A ring (the plan's blocking counts them; without the ring the work split would
    // not match the contiguous n-blocks the other paths read).
    TT_FATAL(plan.b_stride_banks == 0 || a_ring_1d, "aten_mm: bank-strided B columns without the 1D A ring");
    const uint32_t b_stride_banks = plan.b_stride_banks;
    // B NoC balance period: block-float B's small pages split evenly over the NoCs (planner.hpp).
    const uint32_t b_noc1_period =
        is_block_float(t.b.dtype()) ? planner::B_NOC1_PERIOD_BLOCK_FLOAT : planner::B_NOC1_PERIOD;
    ProgramDescriptor desc;
    // Split-K: the roots' gather semaphore on every core, pushed first (its id is a reader / writer compile-time arg);
    // the multicast channels take the ids after it.
    const CoreCoord first_core = all_cores.ranges().front().start_coord;
    uint32_t sem_partial_gather = 0;
    if (num_k_slices > 1) {
        const auto id = desc.find_available_semaphore_id(first_core, tt::CoreType::WORKER);
        TT_FATAL(id.has_value(), "aten_mm: no free semaphore for the split-K gather");
        sem_partial_gather = *id;
        desc.semaphores.push_back(
            SemaphoreDescriptor{.id = sem_partial_gather, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores});
    }
    {
        CBDescriptor a_cb = pf_cb(cb::A_CHUNK, t.a.dtype(), in.tile_a, a_chunk_tiles, all_cores);
        if (plan.transpose_a_in_l1) {
            CBFormatDescriptor alias = a_cb.format_descriptors[0];
            alias.buffer_index = static_cast<uint8_t>(cb::A_STORED);
            a_cb.format_descriptors.push_back(alias);
        }
        desc.cbs.push_back(std::move(a_cb));
    }
    desc.cbs.push_back(pf_cb(cb::B_CHUNK, t.b.dtype(), in.tile_b, b_chunk_tiles, all_cores));
    desc.cbs.push_back(
        pf_cb(cb::OUT_BLOCK, output.dtype(), in.tile_out, planner::OUT_BLOCK_DEPTH * plan.out_block_tiles, all_cores));
    if (!fp32_regime) {
        desc.cbs.push_back(pf_cb(cb::PARTIAL_ACC, DataType::FLOAT32, in.tile_fp32, plan.partial_tiles, all_cores));
    }
    if (num_k_slices > 1) {
        desc.cbs.push_back(
            pf_cb(cb::PARTIAL_GATHER, DataType::FLOAT32, in.tile_fp32, plan.max_children * block_tiles, all_cores));
    }
    if (transpose_a_slice) {
        desc.cbs.push_back(pf_cb(cb::A_TOKEN, t.a.dtype(), planner::CB_TOKEN_PAGE_BYTES, 1, all_cores));
    }
    if (plan.splat_words) {
        const uint32_t words_pages = 2 * bm * planner::SPLAT_WORDS_TILE_BYTES / in.tile_fp32;
        desc.cbs.push_back(pf_cb(cb::SPLAT_WORDS, DataType::FLOAT32, in.tile_fp32, words_pages, all_cores));
    }
    if (has_bias) {
        desc.cbs.push_back(pf_cb(cb::BIAS, t.bias->dtype(), in.bias_page_bytes, plan.bias_depth * bn, all_cores));
    }
    if (has_residual) {
        desc.cbs.push_back(
            pf_cb(cb::RESIDUAL, t.residual->dtype(), in.tile_out, cb::RESIDUAL_SLOTS * epi_chunk_tiles, all_cores));
    }
    if (num_a_read_slices != 0) {
        desc.cbs.push_back(
            pf_cb(cb::A_LANDED, t.a.dtype(), planner::CB_TOKEN_PAGE_BYTES, num_a_read_slices, all_cores));
    }

    // ---- Reader compile-time args ----
    const uint32_t group_m_tiles = in.group_m_tiles();
    KernelDescriptor reader;
    reader.kernel_source = pf_kernel_path("aten_mm_reader.cpp");
    reader.core_ranges = all_cores;
    reader.config = ReaderConfigDescriptor{};
    {
        std::vector<uint32_t> ct(reader_ct::COUNT);
        ct[reader_ct::BM] = bm;
        ct[reader_ct::BN] = bn;
        ct[reader_ct::NUM_BLOCKS_M] = num_blocks_m;
        ct[reader_ct::NUM_BLOCKS_N] = num_blocks_n;
        ct[reader_ct::GROUP_M_TILES] = group_m_tiles;
        ct[reader_ct::TENSOR_N_TILES] = in.tensor_n_tiles;
        ct[reader_ct::TENSOR_K_TILES] = kt;
        ct[reader_ct::K_CHUNK_TILES] = k_chunk_tiles;
        ct[reader_ct::A_BATCH_STRIDE_TILES] = in.a_batch_stride_tiles();
        ct[reader_ct::B_BATCH_STRIDE_TILES] = in.b_batch_stride_tiles();
        ct[reader_ct::TRANSPOSE_B] = attrs.transpose_b ? 1u : 0u;
        ct[reader_ct::CB_A_IN] = a_in_cb;
        ct[reader_ct::CB_B_CHUNK] = cb::B_CHUNK;
        ct[reader_ct::K_PAD_VALID] = in.k_pad_valid;
        ct[reader_ct::A_FROM_WRITER] = a_mcast ? 1u : 0u;
        ct[reader_ct::TRANSPOSE_A] = attrs.transpose_a ? 1u : 0u;
        ct[reader_ct::M_TILES_PER_IMAGE] = in.m_tiles_per_image;
        ct[reader_ct::NUM_K_SLICES] = num_k_slices;
        ct[reader_ct::CB_PARTIAL_GATHER] = cb::PARTIAL_GATHER;
        ct[reader_ct::SEM_PARTIAL_GATHER] = sem_partial_gather;
        ct[reader_ct::B_COLUMN_MAJOR_ISSUE] = attrs.transpose_b ? 1u : 0u;  // B_STORED_PAGE_ORDER
        ct[reader_ct::B_NOC1_PERIOD] = b_noc1_period;
        TensorAccessorArgs(*t.a.buffer()).append_to(ct);
        TensorAccessorArgs(*t.b.buffer()).append_to(ct);
        std::vector<uint32_t> bias_ct(reader_bias_ct::COUNT);
        bias_ct[reader_bias_ct::HAS_BIAS] = has_bias ? 1u : 0u;
        bias_ct[reader_bias_ct::CB_BIAS] = cb::BIAS;
        ct.insert(ct.end(), bias_ct.begin(), bias_ct.end());
        // B's accessor args stand in without a bias: the CT layout stays fixed.
        TensorAccessorArgs(has_bias ? *t.bias->buffer() : *t.b.buffer()).append_to(ct);
        std::vector<uint32_t> tail(reader_tail_ct::COUNT);
        tail[reader_tail_ct::B_MCAST_SLICES] = plan.b_stream_depth != 0 ? 0u : plan.num_b_slices;
        tail[reader_tail_ct::A_READ_SLICES] = num_a_read_slices;
        tail[reader_tail_ct::CB_A_LANDED] = cb::A_LANDED;
        tail[reader_tail_ct::A_SLICE_UNIT_ROWS] = plan.a_slice_unit_rows;
        tail[reader_tail_ct::A_READ_AHEAD] = planner::A_READ_AHEAD_SLICES_2D;
        tail[reader_tail_ct::A_READ_SPLIT] = a_read_split;
        tail[reader_tail_ct::A_READ_AFTER_B] = plan.a_read_after_b ? 1u : 0u;
        tail[reader_tail_ct::A_STREAM_DEPTH] = a_ring_1d ? planner::A_RING_1D_DEPTH : plan.a_stream_depth;
        tail[reader_tail_ct::A_STREAM_SLICE_ROWS] = plan.a_stream_slice_rows;
        tail[reader_tail_ct::A_STREAM_AHEAD] = 0u;  // A_STREAM_READ_AHEAD = K_STREAM_READ_AHEAD = 0
        tail[reader_tail_ct::B_STREAM_DEPTH] = plan.kstream_b_on_writer ? 0u : plan.b_stream_depth;
        tail[reader_tail_ct::KSTREAM_B_ON_WRITER] = plan.kstream_b_on_writer ? 1u : 0u;
        tail[reader_tail_ct::A_TRIM_ROWS] = a_trim ? planner::a_trim_rows(in) : 0u;
        tail[reader_tail_ct::A_TRIM_ZERO_TILES] = a_trim ? a_chunk_tiles : 0u;
        tail[reader_tail_ct::PIPE_DEPTH] = pipe_depth;
        tail[reader_tail_ct::B_STRIDE_BANKS] = b_stride_banks;
        tail[reader_tail_ct::BLOCK_RUN] = block_run;
        ct.insert(ct.end(), tail.begin(), tail.end());
        reader.compile_time_args = std::move(ct);
    }
    reader.emplace_common_runtime_args(
        {t.a.buffer(), t.b.buffer(), has_bias ? t.bias->buffer() : static_cast<Buffer*>(nullptr)});

    // ---- Writer compile-time args ----
    KernelDescriptor writer;
    writer.kernel_source = pf_kernel_path("aten_mm_writer.cpp");
    writer.core_ranges = all_cores;
    writer.config = WriterConfigDescriptor{};
    {
        std::vector<uint32_t> ct(writer_ct::COUNT);
        ct[writer_ct::BM] = bm;
        ct[writer_ct::BN] = bn;
        ct[writer_ct::NUM_BLOCKS_M] = num_blocks_m;
        ct[writer_ct::NUM_BLOCKS_N] = num_blocks_n;
        ct[writer_ct::GROUP_M_TILES] = group_m_tiles;
        ct[writer_ct::TENSOR_N_TILES] = in.tensor_n_tiles;
        ct[writer_ct::C_BATCH_STRIDE_TILES] = in.c_batch_stride_tiles();
        ct[writer_ct::CB_OUT_BLOCK] = cb::OUT_BLOCK;
        ct[writer_ct::TENSOR_K_TILES] = kt;
        ct[writer_ct::K_CHUNK_TILES] = k_chunk_tiles;
        ct[writer_ct::A_BATCH_STRIDE_TILES] = in.a_batch_stride_tiles();
        ct[writer_ct::CB_A_CHUNK] = cb::A_CHUNK;
        ct[writer_ct::K_PAD_VALID] = in.k_pad_valid;
        ct[writer_ct::TRANSPOSE_A] = attrs.transpose_a ? 1u : 0u;
        ct[writer_ct::M_TILES_PER_IMAGE] = in.m_tiles_per_image;
        ct[writer_ct::CB_PARTIAL] = fp32_regime ? cb::OUT_BLOCK : cb::PARTIAL_ACC;
        ct[writer_ct::NUM_K_SLICES] = num_k_slices;
        ct[writer_ct::CB_PARTIAL_GATHER] = cb::PARTIAL_GATHER;
        ct[writer_ct::SEM_PARTIAL_GATHER] = sem_partial_gather;
        ct[writer_ct::A_MCAST_SLICES] = num_a_slices;
        ct[writer_ct::TRANSPOSE_A_SLICE] = transpose_a_slice ? 1u : 0u;
        ct[writer_ct::CB_A_STORED] = cb::A_STORED;
        ct[writer_ct::CB_A_TOKEN] = cb::A_TOKEN;
        TensorAccessorArgs(*output.buffer()).append_to(ct);
        TensorAccessorArgs(*t.a.buffer()).append_to(ct);
        std::vector<uint32_t> tail(writer_tail_ct::COUNT);
        tail[writer_tail_ct::A_MULTI_INJECTOR] = 0u;  // A_MCAST_MULTI_INJECTOR = A_MCAST_2D_MULTI_INJECTOR = False
        tail[writer_tail_ct::A_ISSUE_STAGGER] = 0u;   // A_ISSUE_STAGGER = False
        tail[writer_tail_ct::A_READ_SPLIT] = a_read_split;
        tail[writer_tail_ct::CB_A_LANDED] = cb::A_LANDED;
        tail[writer_tail_ct::A_SLICE_UNIT_ROWS] = plan.a_slice_unit_rows;
        tail[writer_tail_ct::A_READ_AHEAD] = is_2d ? planner::A_READ_AHEAD_SLICES_2D : 0u;
        tail[writer_tail_ct::EARLY_DRAIN] = 0u;  // EARLY_STORE_DRAIN = False
        tail[writer_tail_ct::OUT_STRIDE_BANKS] = b_stride_banks;
        tail[writer_tail_ct::BLOCK_RUN] = block_run;
        tail[writer_tail_ct::B_STREAM_DEPTH] = plan.kstream_b_on_writer ? plan.b_stream_depth : 0u;
        tail[writer_tail_ct::CB_B_CHUNK] = cb::B_CHUNK;
        tail[writer_tail_ct::TRANSPOSE_B] = attrs.transpose_b ? 1u : 0u;
        tail[writer_tail_ct::HAS_RESIDUAL] = has_residual ? 1u : 0u;
        tail[writer_tail_ct::CB_RESIDUAL] = cb::RESIDUAL;
        tail[writer_tail_ct::RES_RG_ROWS] = plan.out_subblock_h;
        tail[writer_tail_ct::EPI_CHUNK_TILES] = epi_chunk_tiles;
        tail[writer_tail_ct::LAST_WINDOW_EPILOGUE] = last_window_epilogue ? 1u : 0u;
        ct.insert(ct.end(), tail.begin(), tail.end());
        TensorAccessorArgs(*t.b.buffer()).append_to(ct);
        TensorAccessorArgs(has_residual ? *t.residual->buffer() : *output.buffer()).append_to(ct);
        writer.compile_time_args = std::move(ct);
    }
    writer.emplace_common_runtime_args(
        {output.buffer(), t.a.buffer(), t.b.buffer(), has_residual ? t.residual->buffer() : output.buffer()});
    TT_FATAL(
        reader.common_runtime_args.size() == reader_common::COUNT &&
            writer.common_runtime_args.size() == writer_common::COUNT,
        "aten_mm: common runtime argument layout is out of sync with aten_mm_args.hpp");

    // ---- Compute ----
    KernelDescriptor compute;
    compute.core_ranges = all_cores;
    if (fp32_regime) {
        compute.kernel_source = pf_kernel_path("aten_mm_compute_fp32.cpp");
        std::vector<uint32_t> ct(compute_fp32_ct::COUNT);
        ct[compute_fp32_ct::BM] = bm;
        ct[compute_fp32_ct::BN] = bn;
        ct[compute_fp32_ct::K_CHUNK_TILES] = k_chunk_tiles;
        ct[compute_fp32_ct::NUM_K_CHUNKS] = plan.num_k_chunks;
        ct[compute_fp32_ct::LAST_K_CHUNK_TILES] = plan.last_k_chunk_tiles;
        ct[compute_fp32_ct::TRANSPOSE_B] = attrs.transpose_b ? 1u : 0u;
        ct[compute_fp32_ct::CB_A_CHUNK] = cb::A_CHUNK;
        ct[compute_fp32_ct::CB_B_CHUNK] = cb::B_CHUNK;
        ct[compute_fp32_ct::CB_OUT_BLOCK] = cb::OUT_BLOCK;
        ct[compute_fp32_ct::A_TILE_BYTES] = in.tile_a;
        ct[compute_fp32_ct::TRANSPOSE_A] = attrs.transpose_a ? 1u : 0u;
        ct[compute_fp32_ct::M_TILES_PER_IMAGE] = in.m_tiles_per_image;
        ct[compute_fp32_ct::M_ROWS_LAST] = in.m_rows_last;
        ct[compute_fp32_ct::GROUP_M_TILES] = group_m_tiles;
        ct[compute_fp32_ct::NUM_BLOCKS_M] = num_blocks_m;
        ct[compute_fp32_ct::NUM_BLOCKS_N] = num_blocks_n;
        ct[compute_fp32_ct::NUM_K_SLICES] = num_k_slices;
        ct[compute_fp32_ct::CB_PARTIAL_GATHER] = cb::PARTIAL_GATHER;
        ct[compute_fp32_ct::A_PANEL_RESIDENT] = a_mcast ? 1u : 0u;
        ct[compute_fp32_ct::TENSOR_K_TILES] = kt;
        ct[compute_fp32_ct::SPLAT_WORDS] = plan.splat_words ? 1u : 0u;
        ct[compute_fp32_ct::CB_SPLAT_WORDS] = cb::SPLAT_WORDS;
        ct[compute_fp32_ct::ROW_SLABS] = plan.num_row_slabs > 1 ? 1u : 0u;
        ct[compute_fp32_ct::HAS_BIAS] = has_bias ? 1u : 0u;
        ct[compute_fp32_ct::CB_BIAS] = cb::BIAS;
        compute.compile_time_args = std::move(ct);
    } else {
        compute.kernel_source = pf_kernel_path("aten_mm_compute.cpp");
        std::vector<uint32_t> ct(compute_ct::COUNT);
        ct[compute_ct::IN0_NUM_SUBBLOCKS] = bm / plan.out_subblock_h;
        ct[compute_ct::IN1_NUM_SUBBLOCKS] = bn / plan.out_subblock_w;
        ct[compute_ct::OUT_SUBBLOCK_H] = plan.out_subblock_h;
        ct[compute_ct::OUT_SUBBLOCK_W] = plan.out_subblock_w;
        ct[compute_ct::K_CHUNK_TILES] = k_chunk_tiles;
        ct[compute_ct::TRANSPOSE_B] = attrs.transpose_b ? 1u : 0u;
        ct[compute_ct::CB_A_CHUNK] = cb::A_CHUNK;
        ct[compute_ct::CB_B_CHUNK] = cb::B_CHUNK;
        ct[compute_ct::CB_PARTIAL_ACC] = cb::PARTIAL_ACC;
        ct[compute_ct::CB_OUT_BLOCK] = cb::OUT_BLOCK;
        ct[compute_ct::TRANSPOSE_A_WINDOW] = transpose_a_window ? 1u : 0u;
        ct[compute_ct::CB_A_STORED] = cb::A_STORED;
        ct[compute_ct::NUM_K_SLICES] = num_k_slices;
        ct[compute_ct::CB_PARTIAL_GATHER] = cb::PARTIAL_GATHER;
        ct[compute_ct::TRANSPOSE_A_SLICE] = transpose_a_slice ? 1u : 0u;
        ct[compute_ct::A_MCAST_SLICES] = num_a_slices;
        ct[compute_ct::CB_A_TOKEN] = cb::A_TOKEN;
        ct[compute_ct::HAS_BIAS] = has_bias ? 1u : 0u;
        ct[compute_ct::CB_BIAS] = cb::BIAS;
        ct[compute_ct::BIAS_EXACT] = 0u;  // BIAS_DOWNCAST_EXACT = False
        ct[compute_ct::A_SLICE_UNIT_ROWS] = plan.a_slice_unit_rows;
        ct[compute_ct::A_STREAM_SLICE_ROWS] = plan.a_stream_slice_rows;
        ct[compute_ct::ACTIVATION] = static_cast<uint32_t>(attrs.activation);
        ct[compute_ct::HAS_RESIDUAL] = has_residual ? 1u : 0u;
        ct[compute_ct::CB_RESIDUAL] = cb::RESIDUAL;
        ct[compute_ct::EPI_CHUNK_TILES] = epi_chunk_tiles;
        ct[compute_ct::LAST_WINDOW_EPILOGUE] = last_window_epilogue ? 1u : 0u;
        compute.compile_time_args = std::move(ct);
    }
    {
        ComputeConfigDescriptor config{
            .math_fidelity = attrs.math_fidelity,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = plan.full_sync,
            .math_approx_mode = attrs.math_approx_mode,
        };
        config.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        config.unpack_to_dest_mode[fp32_regime ? cb::B_CHUNK : cb::PARTIAL_ACC] = UnpackToDestMode::UnpackToDestFp32;
        if ((has_bias || has_residual) && !fp32_regime && (!last_window_epilogue || has_residual)) {
            // The FPU bias / residual add reads the partial through SrcA: no unpack-to-dest on it. (The last-window
            // epilogue reloads its partial into DEST losslessly instead, unless it adds a residual to it.)
            config.unpack_to_dest_mode[cb::PARTIAL_ACC] = UnpackToDestMode::Default;
        }
        if (has_bias && fp32_regime) {
            config.unpack_to_dest_mode[cb::BIAS] = UnpackToDestMode::UnpackToDestFp32;
        }
        if (num_k_slices > 1) {
            config.unpack_to_dest_mode[cb::PARTIAL_GATHER] = UnpackToDestMode::UnpackToDestFp32;
        }
        compute.config = std::move(config);
    }

    // ---- Per-core runtime args ----
    std::map<uint32_t, CoreCoord> unit_cores;
    for (const auto& entry : assignment) {
        unit_cores.emplace(entry.unit_start, entry.core);
    }
    std::map<std::pair<uint32_t, uint32_t>, std::pair<CoreCoord, uint32_t>> sk_parent;
    std::map<uint32_t, uint32_t> sk_children;
    if (plan.stream_k) {
        const auto runs = planner::stream_k_runs(plan.num_units, num_grid_cores);
        TT_FATAL(runs.size() == assignment.size(), "aten_mm: stream-K runs");
        for (uint32_t r = 0; r < runs.size(); ++r) {
            TT_FATAL(
                runs[r].first == assignment[r].unit_start && runs[r].second == assignment[r].num_units,
                "aten_mm: stream-K runs");
        }
        for (const auto& [blk, ps] : planner::stream_k_pieces(runs, kt)) {
            if (ps.size() < 2) {
                continue;
            }
            const uint32_t root_rank = std::get<2>(ps[0]);
            TT_FATAL(std::get<0>(ps[0]) == 0, "aten_mm: a stream-K block's root holds its K head");
            sk_children[root_rank] = static_cast<uint32_t>(ps.size() - 1);
            for (uint32_t slot = 0; slot + 1 < ps.size(); ++slot) {
                sk_parent[{blk, std::get<0>(ps[slot + 1])}] = {assignment[root_rank].core, slot};
            }
        }
    }
    const planner::CombineTree* tree = plan.stream_k ? nullptr : &planner::combine_tree(num_k_slices, plan.fan_in);

    for (uint32_t rank = 0; rank < assignment.size(); ++rank) {
        const auto& [core, unit_start, num_units_this_core] = assignment[rank];
        uint32_t root_x = 0;
        uint32_t root_y = 0;
        uint32_t gather_slot = 0;
        uint32_t num_children = 0;
        uint32_t row_begin = 0;
        uint32_t row_end = bm * tile_h;
        uint32_t block_start = 0;
        uint32_t num_blocks_this_core = 0;
        uint32_t k_tile_begin = 0;
        uint32_t k_tile_end = kt;
        uint32_t role = ::aten_mm::K_SLICE_WHOLE;
        uint32_t first_seg_k_end = 0;
        uint32_t rotation_k_tiles = 0;
        if (plan.num_row_slabs > 1) {
            TT_FATAL(num_units_this_core == 1, "aten_mm: row slabs run one (block, slab) unit per core");
            block_start = unit_start / plan.num_row_slabs;
            const uint32_t slab = unit_start % plan.num_row_slabs;
            num_blocks_this_core = 1;
            const uint32_t m_block = (block_start / num_blocks_n) % num_blocks_m;
            row_begin = plan.slab_bounds_by_m_block[m_block][slab];
            row_end = plan.slab_bounds_by_m_block[m_block][slab + 1];
        } else if (plan.stream_k) {
            const auto segs = planner::stream_k_segments(unit_start, num_units_this_core, kt);
            block_start = std::get<0>(segs.front());
            num_blocks_this_core = static_cast<uint32_t>(segs.size());
            k_tile_begin = std::get<1>(segs.front());
            k_tile_end = std::get<2>(segs.back());
            role = k_tile_begin > 0 ? ::aten_mm::K_SLICE_PEER : ::aten_mm::K_SLICE_WHOLE;
            if (role == ::aten_mm::K_SLICE_PEER) {
                const auto& [parent_core, slot] = sk_parent.at({block_start, k_tile_begin});
                const CoreCoord parent = device->worker_core_from_logical_core(parent_core);
                root_x = static_cast<uint32_t>(parent.x);
                root_y = static_cast<uint32_t>(parent.y);
                gather_slot = slot;
            }
            const auto it = sk_children.find(rank);
            num_children = it != sk_children.end() ? it->second : 0u;
            if (num_children != 0) {
                TT_FATAL(
                    std::get<1>(segs.back()) == 0 && std::get<2>(segs.back()) < kt,
                    "aten_mm: a stream-K root's last segment is a block's K head");
                role = role == ::aten_mm::K_SLICE_WHOLE ? ::aten_mm::K_SLICE_ROOT : role;
            }
            first_seg_k_end = std::get<2>(segs.front());
            for (const auto& seg : segs) {
                rotation_k_tiles = std::max(rotation_k_tiles, std::get<2>(seg) - std::get<1>(seg));
            }
        } else if (num_k_slices == 1) {
            block_start = unit_start;
            num_blocks_this_core = num_units_this_core;
        } else {
            TT_FATAL(num_units_this_core == 1, "aten_mm: split-K runs one (block, K slice) unit per core");
            const auto [blk, k_slice] = planner::split_k_unit(unit_start, num_blocks_n, num_k_slices);
            block_start = blk;
            num_blocks_this_core = 1;
            k_tile_begin = k_slice * plan.k_slice_tiles;
            k_tile_end = std::min(k_tile_begin + plan.k_slice_tiles, kt);
            const auto& parent_slice = tree->parent[k_slice];
            role = parent_slice.has_value() ? ::aten_mm::K_SLICE_PEER : ::aten_mm::K_SLICE_ROOT;
            num_children = static_cast<uint32_t>(tree->children[k_slice].size());
            if (parent_slice.has_value()) {
                const CoreCoord parent = device->worker_core_from_logical_core(
                    unit_cores.at(planner::split_k_unit_id(blk, *parent_slice, num_blocks_n, num_k_slices)));
                root_x = static_cast<uint32_t>(parent.x);
                root_y = static_cast<uint32_t>(parent.y);
                gather_slot = tree->slot[k_slice];
            }
        }
        if (!plan.stream_k) {
            first_seg_k_end = k_tile_end;
            rotation_k_tiles = k_tile_end - k_tile_begin;
        }
        const auto [core_k_chunks, core_last_k_chunk_tiles] =
            planner::k_windows(first_seg_k_end - k_tile_begin, k_chunk_tiles);
        std::optional<uint32_t> first_slice_windows;
        if (a_mcast) {
            first_slice_windows = std::max(1u, core_k_chunks / num_a_slices);
        }
        const uint32_t k_rotation = fp32_regime ? rank % planner::k_rotation_period(
                                                             tt::div_up(rotation_k_tiles, k_chunk_tiles),
                                                             k_chunk_tiles,
                                                             first_slice_windows,
                                                             in.num_dram_banks)
                                                : 0u;
        bool a_injector = false;
        if (is_2d) {
            a_injector = (unit_start % num_blocks_n) / n_subblocks ==
                         planner::mcast_2d_a_sender((unit_start / num_blocks_n) / m_subblocks, core_cols);
        } else {
            a_injector = a_mcast && unit_start % num_blocks_n == 0;
        }
        const uint32_t b_stream_tiles =
            (plan.stream_k ? num_units_this_core : (k_tile_end - k_tile_begin) * num_blocks_this_core) * bn;
        // (not with a residual: the writer reads its tiles on NoC1, whose read command buffer one RISC may use)
        const bool b_noc1_share =
            !b_mcast && !has_residual && (b_stream_tiles >= planner::B_NOC1_MIN_TILES || plan.num_row_slabs > 1);

        ArgList r(reader_rt::COUNT, 0u);
        r[reader_rt::BLOCK_START] = block_start;
        r[reader_rt::NUM_BLOCKS] = num_blocks_this_core;
        r[reader_rt::K_TILE_BEGIN] = k_tile_begin;
        r[reader_rt::K_TILE_END] = k_tile_end;
        r[reader_rt::NUM_K_CHUNKS] = core_k_chunks;
        r[reader_rt::LAST_K_CHUNK_TILES] = core_last_k_chunk_tiles;
        r[reader_rt::K_SLICE_ROLE] = role;
        r[reader_rt::B_ISSUE_ROTATION] = 0u;  // B_BANK_STAGGER = False
        r[reader_rt::NUM_CHILDREN] = num_children;
        r[reader_rt::B_NOC1_SHARE] = b_noc1_share ? 1u : 0u;
        r[reader_rt::B_NOC1_PHASE] = rank % b_noc1_period;
        r[reader_rt::K_ROTATION] = k_rotation;
        r[reader_rt::ROW_BEGIN] = row_begin;
        r[reader_rt::ROW_END] = row_end;
        r[reader_rt::A_INJECTOR] = a_injector ? 1u : 0u;
        reader.emplace_runtime_args(core, r);

        ArgList w(writer_rt::COUNT, 0u);
        w[writer_rt::BLOCK_START] = block_start;
        w[writer_rt::NUM_BLOCKS] = num_blocks_this_core;
        w[writer_rt::K_TILE_BEGIN] = k_tile_begin;
        w[writer_rt::K_TILE_END] = k_tile_end;
        w[writer_rt::NUM_K_CHUNKS] = core_k_chunks;
        w[writer_rt::LAST_K_CHUNK_TILES] = core_last_k_chunk_tiles;
        w[writer_rt::K_SLICE_ROLE] = role;
        w[writer_rt::ROOT_X] = root_x;
        w[writer_rt::ROOT_Y] = root_y;
        w[writer_rt::GATHER_SLOT] = gather_slot;
        w[writer_rt::ROW_BEGIN] = row_begin;
        w[writer_rt::ROW_END] = row_end;
        w[writer_rt::ROW_SLABS] = plan.num_row_slabs > 1 ? 1u : 0u;
        writer.emplace_runtime_args(core, w);

        ArgList c(compute_rt::COUNT, 0u);
        c[compute_rt::NUM_BLOCKS] = num_blocks_this_core;
        c[compute_rt::NUM_K_CHUNKS] = core_k_chunks;
        c[compute_rt::LAST_K_CHUNK_TILES] = core_last_k_chunk_tiles;
        c[compute_rt::K_SLICE_ROLE] = role;
        c[compute_rt::BLOCK_START] = block_start;
        c[compute_rt::NUM_CHILDREN] = num_children;
        c[compute_rt::A_INJECTOR] = a_injector ? 1u : 0u;
        c[compute_rt::K_ROTATION] = k_rotation;
        c[compute_rt::K_TILE_END] = k_tile_end;
        c[compute_rt::ROW_BEGIN] = row_begin;
        c[compute_rt::ROW_END] = row_end;
        compute.emplace_runtime_args(core, c);
    }

    // ---- Multicast channels: their semaphores chained from the first id the gather left free ----
    // Only the gather (on every core) is pushed so far, so the first core's free id is free on every core.
    const auto first_channel_sem = desc.find_available_semaphore_id(first_core, tt::CoreType::WORKER);
    TT_FATAL(first_channel_sem.has_value(), "aten_mm: no free semaphore for the multicast channels");
    uint32_t next_sem = *first_channel_sem;
    const std::array writer_targets{std::ref(writer)};
    const std::array reader_targets{std::ref(reader)};
    if (a_mcast) {
        for (uint32_t s = 0; s < a_channels.size(); ++s) {
            a_channels[s].attach(desc, pf_prefix(A_MCAST_PREFIX, s), writer_targets, next_sem);
            next_sem = a_channels[s].next_semaphore_id();
        }
    } else {
        mc::attach_absent_mcast(writer, A_MCAST_PREFIX);
    }
    if (!a_stream_channels.empty()) {
        for (uint32_t s = 0; s < a_stream_channels.size(); ++s) {
            a_stream_channels[s].attach(desc, pf_prefix(A_STREAM_PREFIX, s), reader_targets, next_sem);
            next_sem = a_stream_channels[s].next_semaphore_id();
        }
    } else {
        mc::attach_absent_mcast(reader, A_STREAM_PREFIX);
    }
    if (!b_channels.empty()) {
        for (uint32_t s = 0; s < b_channels.size(); ++s) {
            // The K-streamed B ring on the writer (NoC1) or the reader; a resident B panel on the reader.
            if (plan.kstream_b_on_writer) {
                b_channels[s].attach(desc, pf_prefix(B_MCAST_PREFIX, s), writer_targets, next_sem);
            } else {
                b_channels[s].attach(desc, pf_prefix(B_MCAST_PREFIX, s), reader_targets, next_sem);
            }
            next_sem = b_channels[s].next_semaphore_id();
            TT_FATAL(next_sem <= planner::NUM_PROGRAM_SEMAPHORES, "aten_mm: B channel semaphores");
        }
        if (plan.kstream_b_on_writer) {
            mc::attach_absent_mcast(reader, B_MCAST_PREFIX);
        } else {
            mc::attach_absent_mcast(writer, B_MCAST_PREFIX);
        }
    } else {
        mc::attach_absent_mcast(reader, B_MCAST_PREFIX);
        mc::attach_absent_mcast(writer, B_MCAST_PREFIX);
    }

    desc.kernels.resize(kernel::COUNT);
    desc.kernels[kernel::READER] = std::move(reader);
    desc.kernels[kernel::WRITER] = std::move(writer);
    desc.kernels[kernel::COMPUTE] = std::move(compute);
    return desc;
}

void AtenMmProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenMmParams& /*attrs*/,
    const AtenMmInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key (attributes + tensor specs) pins the plan, the work split, every CB and every other slot; a hit
    // writes only the tensor addresses: reader common A / B / bias, writer common OUT / A.
    const uint32_t a_addr = t.a.buffer()->address();
    auto& reader_common_args = GetCommonRuntimeArgs(program, kernel::READER);
    reader_common_args[reader_common::A_ADDR] = a_addr;
    reader_common_args[reader_common::B_ADDR] = t.b.buffer()->address();
    reader_common_args[reader_common::BIAS_ADDR] = t.bias.has_value() ? t.bias->buffer()->address() : 0u;
    auto& writer_common_args = GetCommonRuntimeArgs(program, kernel::WRITER);
    writer_common_args[writer_common::OUT_ADDR] = output.buffer()->address();
    writer_common_args[writer_common::A_ADDR] = a_addr;
    writer_common_args[writer_common::B_ADDR] = t.b.buffer()->address();
    writer_common_args[writer_common::RESIDUAL_ADDR] =
        t.residual.has_value() ? t.residual->buffer()->address() : output.buffer()->address();
}

}  // namespace ttnn::operations::aten_mm
